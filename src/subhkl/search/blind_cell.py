"""Unit cell and orientation from raw time-of-flight events.

Every event of a time-of-flight Laue run has a full scattering vector
q = (k_f - k_i) / lambda.  Histogram all events in the sample frame, take
the 3D Fourier transform, and the direct lattice appears: with the
reciprocal-space density rho(q) = sum_h w_h delta(q - h), the transform
G(x) = sum_h w_h exp(2 pi i h.x) adds coherently exactly when x is a
direct-lattice vector (Poisson summation).  This is the lattice ladder's
objective with |q| kept instead of integrated out, so it yields absolute
cell lengths as well as directions.  No reflection is located and no cell
is assumed.

``find_cell`` runs the whole step; ``write_seed`` stores its result as a
solve-style file in space group P 1 that seeds ``solve --bootstrap``.
"""

import contextlib
import functools
import itertools
from dataclasses import dataclass, field

import gemmi
import h5py
import numpy as np

from subhkl.config import beamlines, reduction_settings
from subhkl.instrument.detector import Detector
from subhkl.instrument.goniometer import Goniometer
from subhkl.io.events import ANGSTROM_M_PER_US, EventStore

EVENT_PAD = 1 << 25  # events per accumulation batch
EVENT_IMAGES = 64  # images per accumulation batch
EVENT_CACHE_BYTES = 48e9  # events of files up to this size stay in memory


def pixel_positions(instrument, bank, shape):
    """[m] lab position of every pixel of a bank, flat row-major, nominal geometry."""
    det = Detector(beamlines[instrument][str(int(bank))])
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    return det.pixel_to_lab(rows.ravel(), cols.ravel()).astype(np.float32)


def _accumulate_impl(grid, tof, ends, bank_of, rots, pos, l1, q_max, n):
    """Add a batch of events to the reciprocal-space histogram (sample frame).

    ``tof`` holds the events of up to ``EVENT_IMAGES`` images, sorted by
    (image, pixel); ``ends`` [images * pixels] is the running event count at
    the end of every pixel, so a search gives each event its image and pixel.
    ``pos`` [banks, pixels, 3] are the pixel positions, ``bank_of`` and
    ``rots`` the bank and rotation of each image of the batch.
    """
    import jax.numpy as jnp

    n_pix = pos.shape[1]
    slot = jnp.searchsorted(
        ends, jnp.arange(tof.shape[0], dtype=jnp.int32), side="right"
    )  # events beyond the batch's total are dropped below
    slot = jnp.minimum(slot, ends.shape[0] - 1)
    img, pix = slot // n_pix, slot % n_pix
    xyz = pos[bank_of[img], pix]
    l2 = jnp.linalg.norm(xyz, axis=1)
    lam = ANGSTROM_M_PER_US * tof / (l1 + l2)
    k_hat = xyz / l2[:, None]
    q_lab = (k_hat - jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)) / jnp.maximum(
        lam, 1e-6
    )[:, None]
    q = jnp.einsum("ej,ejk->ek", q_lab, rots[img])  # R^T q_lab: lab -> sample
    idx = jnp.floor((q + q_max) * (n / (2.0 * q_max))).astype(jnp.int32)
    ev = jnp.arange(tof.shape[0], dtype=jnp.int32)
    ok = (ev < ends[-1]) & (tof > 0) & jnp.all((idx >= 0) & (idx < n), axis=1)
    flat = jnp.where(ok, (idx[:, 0] * n + idx[:, 1]) * n + idx[:, 2], n * n * n)
    # Out-of-range events get an out-of-bounds index and are dropped: sending
    # them all to one spare slot makes the scatter collide on that slot and
    # run orders of magnitude slower.
    return grid.at[flat].add(1.0, mode="drop")


@functools.cache
def _accumulate_fn():
    import jax

    return jax.jit(_accumulate_impl, static_argnames=["n"])


EVENT_DEVICE_BYTES = 16e9  # events of files up to this size are kept on the device

_EVENTS = {}


def _event_entry(merged):
    """What is kept of an events file between calls: the images as pixel
    counts, the times of flight read so far (host), and, once all are read,
    a copy on the device."""
    key = _file_key(merged)
    entry = _EVENTS.get(key)
    if entry is None:
        with h5py.File(merged, "r") as f:
            images = f["images"][()]
            bank_ids = f["bank_ids"][()]
        with EventStore(merged) as store:
            offsets = np.asarray(store.offsets, dtype=np.int64)
            filename = store.filename
        total = int(offsets[-1])
        entry = {
            "shape": images.shape[1:],
            "counts": np.rint(images.reshape(len(images), -1)).astype(np.int64),
            "bank_ids": bank_ids,
            "offsets": offsets,
            "filename": filename,
            "tof": np.empty(total, dtype=np.float32),
            "have": np.zeros(len(images), bool),
            "dev": None,
            "rotation": None,
            "pos": {},
        }
        if total * 4 <= EVENT_CACHE_BYTES:
            _EVENTS.clear()  # one file at a time
            _EVENTS[key] = entry
    return entry


EVENT_READ_THREADS = 32  # chunks decompressed side by side when reading events


def _read_events(entry, wanted):
    """Read the events of the wanted images that are not there yet, with
    the event store's threaded chunk decoder; contiguous images as one range."""
    need = [i for i in wanted if not entry["have"][i]]
    offsets = entry["offsets"]
    ranges = []
    a = 0
    while a < len(need):
        b = a
        while b + 1 < len(need) and need[b + 1] == need[b] + 1:
            b += 1
        lo, hi = int(offsets[need[a]]), int(offsets[need[b] + 1])
        if hi > lo:
            ranges.append((lo, hi, lo))
        a = b + 1
    if ranges:
        with EventStore(entry["filename"], decode_threads=EVENT_READ_THREADS) as store:
            store.read_ranges(entry["tof"], ranges)
    entry["have"][need] = True


def prefetch_events(merged):
    """Read all events of a file in one go and put them on the device.

    A search over single runs followed by one over all of them
    (``align_runs``, ``determine_cell``) then reads the file once, its chunks
    decompressed in parallel, and every histogram slices the events where
    they are.
    Files too large for that are read as they are needed.
    """
    import jax.numpy as jnp

    entry = _event_entry(merged)
    total = len(entry["tof"])
    if total * 4 > EVENT_CACHE_BYTES:
        return
    _read_events(entry, range(len(entry["have"])))
    if (
        entry["dev"] is None
        and total * 4 <= EVENT_DEVICE_BYTES
        and total + EVENT_PAD < 2**31
    ):
        # a batch is a fixed-length slice: room for the last one
        entry["dev"] = jnp.concatenate(
            [jnp.asarray(entry["tof"]), jnp.zeros(EVENT_PAD, dtype=jnp.float32)]
        )


def event_batches(merged, frames=None):
    """The events of an images file in batches on the device.

    Yields ``(tof, ends, images, total)``: ``tof`` [microsecond] holds the
    events of up to ``EVENT_IMAGES`` images, sorted by (image, pixel) and
    padded to a fixed length; ``ends`` [EVENT_IMAGES * pixels] is the
    running event count at the end of every pixel (``total`` beyond the
    last image), so a search gives each event its image and pixel;
    ``images`` are the file's image indices of the batch.

    All images wanted: the file is read once, in parallel, and kept on the
    device (``prefetch_events``); a batch is then a slice of it.
    """
    import jax.numpy as jnp

    entry = _event_entry(merged)
    counts, offsets = entry["counts"], entry["offsets"]
    n_img, n_pix = counts.shape
    use = list(range(n_img)) if frames is None else [int(i) for i in frames]
    lens = offsets[1:] - offsets[:-1]
    for i in use:
        if counts[i].sum() != lens[i]:
            raise ValueError(
                f"image {i} of {merged} holds {counts[i].sum()} counts but {lens[i]} "
                "events; the image is no longer the histogram of its events"
            )
    if len(use) == n_img:
        prefetch_events(merged)
    else:
        _read_events(entry, use)
    tof_all, tof_dev = entry["tof"], entry["dev"]
    a = 0
    while a < len(use):
        # as many images as fit a batch (one oversized image gets its own)
        b, total = a, 0
        while (
            b < len(use)
            and b - a < EVENT_IMAGES
            and (b == a or total + lens[use[b]] <= EVENT_PAD)
        ):
            total += int(lens[use[b]])
            b += 1
        group = use[a:b]
        size = EVENT_PAD if total <= EVENT_PAD else _bucket(total)
        first = int(offsets[group[0]])
        together = all(j == i + 1 for i, j in itertools.pairwise(group))
        ends = np.full(EVENT_IMAGES * n_pix, total, dtype=np.int32)
        ends[: len(group) * n_pix] = np.cumsum(counts[group].ravel())
        if together and tof_dev is not None and first + size <= tof_dev.shape[0]:
            # what lies beyond ``total`` is ignored through ``ends``
            tof = tof_dev[first : first + size]
        elif together and first + size <= len(tof_all):
            tof = jnp.asarray(tof_all[first : first + size])
        else:
            host = np.zeros(size, dtype=np.float32)
            at = 0
            for i in group:
                lo = int(offsets[i])
                host[at : at + lens[i]] = tof_all[lo : lo + lens[i]]
                at += int(lens[i])
            tof = jnp.asarray(host)
        yield tof, jnp.asarray(ends), group, total
        a = b


def batch_tables(group, bank_ids, bank_row, per_image):
    """Bank row and a per-image (3, 3) matrix for the images of a batch,
    padded to ``EVENT_IMAGES``."""
    bank_of = np.zeros(EVENT_IMAGES, dtype=np.int32)
    bank_of[: len(group)] = [bank_row[int(bank_ids[i])] for i in group]
    mats = np.tile(np.eye(3, dtype=np.float32), (EVENT_IMAGES, 1, 1))
    mats[: len(group)] = per_image[group]
    return bank_of, mats


def reciprocal_histogram(merged, instrument, d_min, n, frames=None, rotations=None):
    """Event density on an n^3 grid over |q_i| <= 1/d_min, sample frame.

    Args:
        merged: images file with pixel-sorted events and goniometer angles
        instrument: instrument name (nominal detector geometry and L1)
        d_min: [Angstrom] the grid spans |q_i| <= 1 / d_min
        n: [-] grid points per axis
        frames: optional image indices to use (for example one run)
        rotations: optional (n_images, 3, 3) goniometer rotations to use
            instead of the ones in the file
    Returns:
        (grid [counts] (n, n, n), q_max [1/Angstrom], events read)
    """
    import jax.numpy as jnp

    l1 = float(reduction_settings[instrument]["L1"])
    q_max = 1.0 / d_min
    entry = _event_entry(merged)
    bank_ids = entry["bank_ids"]
    n_img = len(bank_ids)
    if rotations is not None:
        rot = np.asarray(rotations)
    else:
        if entry["rotation"] is None:
            with h5py.File(merged, "r") as f:
                rot = Goniometer.from_h5_file(f).rotation
            if rot.ndim == 2:
                rot = np.broadcast_to(rot, (n_img, 3, 3))
            entry["rotation"] = np.asarray(rot, dtype=float)
        rot = entry["rotation"]
    use = list(range(n_img)) if frames is None else [int(i) for i in frames]
    banks = sorted({int(bank_ids[i]) for i in use})
    bank_row = {b: k for k, b in enumerate(banks)}
    # pixel positions on the device, kept while the geometry stays the same
    geometry = tuple(
        (b, *np.round(beamlines[instrument][str(b)]["center"], 9))
        + tuple(np.round(beamlines[instrument][str(b)]["uhat"], 9))
        + tuple(np.round(beamlines[instrument][str(b)]["vhat"], 9))
        + (
            beamlines[instrument][str(b)]["width"],
            beamlines[instrument][str(b)]["height"],
        )
        for b in banks
    )
    if geometry not in entry["pos"]:
        entry["pos"].clear()
        entry["pos"][geometry] = jnp.asarray(
            np.stack([pixel_positions(instrument, b, entry["shape"]) for b in banks])
        )
    pos = entry["pos"][geometry]
    acc = _accumulate_fn()
    grid = jnp.zeros(n * n * n, dtype=jnp.float32)
    n_events = 0
    for tof, ends, group, total in event_batches(merged, use):
        bank_of, rots = batch_tables(group, bank_ids, bank_row, rot)
        grid = acc(
            grid,
            tof,
            ends,
            jnp.asarray(bank_of),
            jnp.asarray(rots),
            pos,
            jnp.float32(l1),
            jnp.float32(q_max),
            n=n,
        )
        n_events += total
    return grid.reshape(n, n, n), q_max, n_events


LAUE_PIXEL_PAD = 1 << 14
LAUE_SAMPLES = 64
LAUE_IMAGE_BATCH = 32

# Reductions of an images file that do not depend on geometry or rotations
# (which pixels are reflections, which count bins are significant) are kept
# for the life of the process: the detector shift search and the rounds of
# ``determine_cell`` ask for them dozens of times.
_REDUCTIONS = {}
_REDUCTIONS_MAX = 6


def _file_key(path):
    import os

    st = os.stat(path)
    return (os.path.realpath(path), st.st_mtime_ns, st.st_size)


def _cached(key, build):
    if key not in _REDUCTIONS:
        while len(_REDUCTIONS) >= _REDUCTIONS_MAX:
            _REDUCTIONS.pop(next(iter(_REDUCTIONS)))
        _REDUCTIONS[key] = build()
    return _REDUCTIONS[key]


def clear_reductions():
    """Forget the cached image reductions and events (after an images file
    changed in place, or to free the memory)."""
    _REDUCTIONS.clear()
    _EVENTS.clear()


def _gauss_taps(sigma):
    r = int(4.0 * sigma + 0.5)  # the truncation of scipy.ndimage.gaussian_filter
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32), r


@functools.cache
def _reflection_filter():
    """Jitted: (B, H, W) images -> (z, excess, is local maximum of the fine smooth)."""
    import jax
    import jax.numpy as jnp

    k_fine, r_fine = _gauss_taps(1.5)
    k_coarse, r_coarse = _gauss_taps(10.0)

    def smooth(img, k, r):
        # separable Gaussian with the mirrored border of scipy's "reflect"
        x = jnp.pad(img, ((0, 0), (r, r), (r, r)), mode="symmetric")[:, None]
        kj = jnp.asarray(k)
        x = jax.lax.conv_general_dilated(x, kj[None, None, :, None], (1, 1), "VALID")
        x = jax.lax.conv_general_dilated(x, kj[None, None, None, :], (1, 1), "VALID")
        return x[:, 0]

    def run(img):
        fine, coarse = smooth(img, k_fine, r_fine), smooth(img, k_coarse, r_coarse)
        excess = fine - coarse
        z = excess / jnp.sqrt(jnp.maximum(coarse, 0.05) / (4.0 * jnp.pi * 1.5**2))
        top = jax.lax.reduce_window(
            fine, -jnp.inf, jax.lax.max, (1, 9, 9), (1, 1, 1), "SAME"
        )
        return z, excess, fine == top

    return jax.jit(run)


def _reflections_maxima(merged, min_z):
    """One entry per reflection of every image: the local maximum of a patch
    standing ``min_z`` standard errors above a smooth local background.

    Returns:
        dict with ``image`` (N,), ``row``, ``col`` [Pixel], ``weight``
        (excess counts), ``shape`` (H, W)
    """
    import jax.numpy as jnp

    filt = _reflection_filter()
    out = {"image": [], "row": [], "col": [], "weight": []}
    with h5py.File(merged, "r") as f:
        dset = f["images"]
        n_img, h, w = dset.shape
        edge = max(4, h // 32)
        for a in range(0, n_img, LAUE_IMAGE_BATCH):
            img = dset[a : a + LAUE_IMAGE_BATCH].astype(np.float32)
            m = len(img)
            if m < LAUE_IMAGE_BATCH:  # one compiled shape
                img = np.concatenate(
                    [img, np.zeros((LAUE_IMAGE_BATCH - m, h, w), np.float32)]
                )
            z, excess, top = filt(jnp.asarray(img))
            sig = np.array((z > min_z) & top)[:m]
            sig[:, :edge], sig[:, -edge:], sig[:, :, :edge], sig[:, :, -edge:] = (
                False,
                False,
                False,
                False,
            )
            ii, rr, cc = np.nonzero(sig)
            out["image"].append(ii + a)
            out["row"].append(rr)
            out["col"].append(cc)
            out["weight"].append(np.asarray(excess)[ii, rr, cc])
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["shape"] = (h, w)
    return res


def _count_bins(merged, binning=None, threshold=0.5):
    """Significant count bins of every image, with the weights of the
    orientation search (``blind_band.count_search_weights``).

    Returns:
        dict with ``image`` (N,), ``row``, ``col`` [Pixel] (bin centres),
        ``weight``, ``shape`` (H, W)
    """
    from scipy.ndimage import median_filter

    from subhkl.search.blind_band import count_search_weights

    out = {"image": [], "row": [], "col": [], "weight": []}
    with h5py.File(merged, "r") as f:
        dset = f["images"]
        n_img, h, w = dset.shape
        b = binning or (8 if min(h, w) >= 512 else 4)
        hb, wb = h // b, w // b
        for a in range(0, n_img, LAUE_IMAGE_BATCH):
            img = dset[a : a + LAUE_IMAGE_BATCH].astype(np.float64)
            y = (
                img[:, : hb * b, : wb * b]
                .reshape(len(img), hb, b, wb, b)
                .sum(axis=(2, 4))
            )
            mu = np.maximum(median_filter(y, size=(1, 7, 7), mode="nearest"), 0.5)
            with np.errstate(divide="ignore", invalid="ignore"):
                dev = 2.0 * (np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu))
            dev = np.where(y > mu, dev, 0.0)
            wgt = np.stack([count_search_weights(d) for d in dev])
            wgt[:, 0], wgt[:, -1], wgt[:, :, 0], wgt[:, :, -1] = 0.0, 0.0, 0.0, 0.0
            ii, br, bc = np.nonzero(wgt > threshold)
            out["image"].append(ii + a)
            out["row"].append(br * b + b // 2)
            out["col"].append(bc * b + b // 2)
            out["weight"].append(wgt[ii, br, bc])
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["shape"] = (h, w)
    return res


def _pixel_xyz(instrument, bank_of, row, col):
    """[m] lab positions of pixels given by bank, row and column, with the
    detector geometry currently in force."""
    xyz = np.zeros((len(row), 3))
    for bank in np.unique(bank_of):
        m = bank_of == bank
        det = Detector(beamlines[instrument][str(int(bank))])
        xyz[m] = det.pixel_to_lab(row[m], col[m])
    return xyz


def _file_layout(merged, rotations=None):
    with h5py.File(merged, "r") as f:
        n_img = f["images"].shape[0]
        bank_ids = f["bank_ids"][()]
        offsets = f["file_offsets"][()] if "file_offsets" in f else np.array([0])
        rot = Goniometer.from_h5_file(f).rotation
    if rot.ndim == 2:
        rot = np.broadcast_to(rot, (n_img, 3, 3))
    if rotations is not None:
        rot = np.asarray(rotations)
    run_of = np.searchsorted(offsets, np.arange(n_img), side="right") - 1
    return n_img, bank_ids, run_of, np.asarray(rot, dtype=float)


def _drop_fixed(image, row, col, bank_ids, run_of, shape, reach=2):
    """Mask of entries to keep: those not recurring at the same detector
    position (within ``reach`` pixels) in three or more runs.  A reflection
    moves when the crystal turns, a feature fixed in the laboratory does
    not."""
    keep = np.ones(len(image), dtype=bool)
    h, w = shape
    bank_of, run = bank_ids[image], run_of[image]
    offs = np.arange(-reach, reach + 1)
    dr, dc = (v.ravel() for v in np.meshgrid(offs, offs, indexing="ij"))
    for bank in np.unique(bank_of):
        sel = np.flatnonzero(bank_of == bank)
        runs = np.unique(run[sel])
        if len(runs) < 3:
            continue
        seen = np.zeros((h, w), dtype=np.int16)
        for r in runs:
            s = sel[run[sel] == r]
            near = np.zeros((h, w), dtype=bool)
            rr = np.clip(row[s][:, None] + dr[None, :], 0, h - 1)
            cc = np.clip(col[s][:, None] + dc[None, :], 0, w - 1)
            near[rr, cc] = True
            seen += near
        keep[sel] = seen[row[sel], col[sel]] < 3
    return keep


def _streak_impl(grid, weight, q_dir, lam, shape, q_max, n):
    """Add reflections, each spread along its radial streak over the
    wavelength samples, to the reciprocal-space histogram.  ``q_dir`` is the
    scattering vector times the wavelength, sample frame."""
    import jax.numpy as jnp

    q = q_dir[:, None, :] / lam[None, :, None]
    w = weight[:, None] * shape[None, :]
    both = jnp.concatenate([q, -q], axis=0).reshape(-1, 3)  # Friedel mate too
    w = jnp.concatenate([w, w], axis=0).ravel()
    idx = jnp.floor((both + q_max) * (n / (2.0 * q_max))).astype(jnp.int32)
    ok = (w > 0) & jnp.all((idx >= 0) & (idx < n), axis=1)
    flat = jnp.where(ok, (idx[:, 0] * n + idx[:, 1]) * n + idx[:, 2], n * n * n)
    return grid.at[flat].add(w, mode="drop")


@functools.cache
def _streak_fn():
    import jax

    return jax.jit(_streak_impl, static_argnames=["n"])


def laue_histogram(
    merged,
    instrument,
    wavelength,
    d_min,
    n,
    frames=None,
    rotations=None,
    spectrum=None,
    min_z=4.0,
    weighting="maxima",
    binning=None,
):
    """Reciprocal-space density for data without wavelengths.

    A count on the detector fixes the direction of its scattering vector but
    not its length, which lies between 2 sin(theta) / lam_max and
    2 sin(theta) / lam_min.  Each significant pixel is therefore spread along
    that radial streak, weighted by the spectrum.  The Fourier transform of
    the result is the same direct-space map as for time-of-flight events
    (``reciprocal_histogram``): Poisson summation with the unknown wavelength
    integrated over the band.

    A pixel counts when it is the local maximum of a patch standing
    ``min_z`` standard errors above a smooth local background.  Maxima that
    recur at the same place in three or more runs are left out: a reflection moves when
    the crystal turns, a feature fixed in the laboratory does not.

    The search for those pixels does not depend on geometry or rotations; it
    runs once per images file and is kept (``clear_reductions``).

    Args:
        merged: images file with goniometer angles (no events needed)
        instrument: instrument name (pixel positions)
        wavelength: [Angstrom] (lam_min, lam_max)
        d_min: [Angstrom] the grid spans |q_i| <= 1 / d_min
        n: [-] grid points per axis
        frames: optional image indices to use
        rotations: optional (n_images, 3, 3) goniometer rotations
        spectrum: optional (wavelengths [Angstrom], relative weights) of the
            scattered intensity; default a smooth bump over the band, which
            avoids the ringing that sharp band edges cause in the map
        min_z: [-] significance of a pixel (``weighting="maxima"``)
        weighting: "deviance" uses every count bin with the weight of the
            orientation search (``blind_band.count_search_weights``): the
            images are binned so that a reflection fills about one bin, each
            bin's Poisson deviance D against the local background is
            computed, and the weight grows as sqrt(D) with background
            fluctuations suppressed.  That is a significance, not an
            intensity, so strong reflections do not outweigh the lattice.
            "maxima" uses one entry per significant local maximum with the
            excess counts, capped, as weight.
            On IMAGINE-X only "maxima" has found the lattice so far (there
            are about six times more significant bins than reflections);
            on MANDI both do.
        binning: [Pixel] bin size for "deviance"; default 8 for panels of
            512 pixels and more, else 4
    Returns:
        (grid (n, n, n), q_max [1/Angstrom], number of bins or pixels used)
    """
    import jax.numpy as jnp

    q_max = 1.0 / d_min
    lam_lo, lam_hi = float(wavelength[0]), float(wavelength[1])
    lam = lam_lo + (np.arange(LAUE_SAMPLES) + 0.5) * (lam_hi - lam_lo) / LAUE_SAMPLES
    if spectrum is None:
        shape = np.sin(np.pi * (np.arange(LAUE_SAMPLES) + 0.5) / LAUE_SAMPLES) ** 2
    else:
        shape = np.interp(
            lam, np.asarray(spectrum[0]), np.asarray(spectrum[1]), left=0.0, right=0.0
        )
    shape = np.maximum(shape, 0.0) / shape.sum()
    n_img, bank_ids, run_of, rot = _file_layout(merged, rotations)
    if weighting == "deviance":
        red = _cached(
            ("bins", _file_key(merged), binning, 1.0),
            lambda: _count_bins(merged, binning, threshold=1.0),
        )
    else:
        red = _cached(
            ("maxima", _file_key(merged), float(min_z)),
            lambda: _reflections_maxima(merged, min_z),
        )
    image, row, col, wgt = red["image"], red["row"], red["col"], red["weight"]
    if frames is not None:
        use = np.zeros(n_img, dtype=bool)
        use[list(frames)] = True
        sel = use[image]
        image, row, col, wgt = image[sel], row[sel], col[sel], wgt[sel]
    grid = jnp.zeros(n * n * n, dtype=jnp.float32)
    if len(image) == 0:
        return grid.reshape(n, n, n), q_max, 0
    # A few very strong reflections must not dominate the map: every lattice
    # point counts, so the weights are capped at their 95th percentile.
    if weighting != "deviance":  # a deviance weight is already a significance
        wgt = np.minimum(wgt, float(np.quantile(wgt, 0.95)))
    keep = _drop_fixed(
        image,
        row,
        col,
        bank_ids,
        run_of,
        red["shape"],
        reach=0 if weighting == "deviance" else 2,
    )
    image, row, col, wgt = image[keep], row[keep], col[keep], wgt[keep]
    xyz = _pixel_xyz(instrument, bank_ids[image], row, col)
    q_dir = xyz / np.linalg.norm(xyz, axis=1)[:, None] - np.array([0.0, 0.0, 1.0])
    q_dir = np.einsum("nj,njk->nk", q_dir, rot[image])  # lab -> sample
    acc = _streak_fn()
    lam_j, shape_j = jnp.asarray(lam, jnp.float32), jnp.asarray(shape, jnp.float32)
    for a in range(0, len(image), LAUE_PIXEL_PAD):
        w_p = np.zeros(LAUE_PIXEL_PAD, dtype=np.float32)
        q_p = np.ones((LAUE_PIXEL_PAD, 3), dtype=np.float32)
        m = min(LAUE_PIXEL_PAD, len(image) - a)
        w_p[:m] = wgt[a : a + m]
        q_p[:m] = q_dir[a : a + m]
        grid = acc(
            grid,
            jnp.asarray(w_p),
            jnp.asarray(q_p),
            lam_j,
            shape_j,
            jnp.float32(q_max),
            n=n,
        )
    return grid.reshape(n, n, n), q_max, len(image)


def merge_radial_peaks(pos, height, angle_deg=2.0, rel_length=0.12):
    """One peak per lattice vector.

    In the map of a Laue pattern a lattice vector shows as two or three
    maxima along its own direction (fringes of the average over the band).
    Peaks within ``angle_deg`` in direction and ``rel_length`` in length are
    replaced by their height-weighted mean.
    """
    if len(pos) == 0:
        return pos, height
    length = np.linalg.norm(pos, axis=1)
    unit = pos / length[:, None]
    used = np.zeros(len(pos), dtype=bool)
    out_p, out_h = [], []
    for i in range(len(pos)):
        if used[i]:
            continue
        same = (
            (~used)
            & (unit @ unit[i] > np.cos(np.radians(angle_deg)))
            & (np.abs(length / length[i] - 1.0) < rel_length)
        )
        used |= same
        w = height[same]
        out_p.append((pos[same] * w[:, None]).sum(0) / w.sum())
        out_h.append(height[same].max())
    out_p, out_h = np.array(out_p), np.array(out_h)
    order = np.argsort(-out_h)
    return out_p[order], out_h[order]


@contextlib.contextmanager
def scaled_detectors(instrument, radial=0.0, axial=None, shift=(0.0, 0.0, 0.0)):
    """Temporarily move every panel of an instrument outwards.

    The panel midpoints are scaled by ``1 + radial`` across the beam axis
    plane (x, z) and by ``1 + axial`` along y, the panels keep their size and
    orientation: the two leading terms of an uncalibrated geometry, in the
    parametrisation of the blind orientation search
    (``blind_band.discover``).

    Args:
        radial: [-] relative change of the panel distances in x and z
        axial: [-] relative change in y; default the same as ``radial``
        shift: [m] translation of all panels, i.e. minus the displacement of
            the sample from the nominal centre
    """
    from subhkl.config import beamlines

    axial = radial if axial is None else axial
    saved = {}
    scale = np.array([1.0 + radial, 1.0 + axial, 1.0 + radial])
    for bank, cfg in beamlines[instrument].items():
        if not isinstance(cfg, dict) or "center" not in cfg:
            continue
        saved[bank] = list(cfg["center"])
        half = 0.5 * cfg["width"] * np.array(cfg["uhat"]) + 0.5 * cfg[
            "height"
        ] * np.array(cfg["vhat"])
        cfg["center"] = (
            (np.array(cfg["center"]) + half) * scale
            - half
            + np.asarray(shift, dtype=float)
        ).tolist()
    try:
        yield
    finally:
        for bank, center in saved.items():
            beamlines[instrument][bank]["center"] = center


def laue_observations(
    merged,
    instrument,
    wavelength,
    d_min,
    frames=None,
    rotations=None,
    binning=None,
    max_bins=65536,
):
    """Count bins as the orientation search sees them, for scoring lattices.

    The images are binned so that a reflection fills about one bin; each bin
    gets the weight of ``blind_band.count_search_weights`` (the square root
    of its Poisson deviance against the local background, with background
    fluctuations suppressed), its scattering-vector direction in the sample
    frame, and the interval of |q| the wavelength band allows.

    Which bins are significant does not depend on geometry or rotations; that
    part runs once per images file and is kept (``clear_reductions``).

    Returns:
        dict with ``dirs`` (M, 3), ``q_lo``, ``q_hi`` [1/Angstrom] and
        ``weights`` (sum 1)
    """
    lam_lo, lam_hi = float(wavelength[0]), float(wavelength[1])
    n_img, bank_ids, _run_of, rot = _file_layout(merged, rotations)
    red = _cached(
        ("bins", _file_key(merged), binning, 0.5),
        lambda: _count_bins(merged, binning, threshold=0.5),
    )
    image, row, col, wts = red["image"], red["row"], red["col"], red["weight"]
    if frames is not None:
        use = np.zeros(n_img, dtype=bool)
        use[list(frames)] = True
        sel = use[image]
        image, row, col, wts = image[sel], row[sel], col[sel], wts[sel]
    if len(image) == 0:
        raise ValueError("No count bin stands above its background.")
    xyz = _pixel_xyz(instrument, bank_ids[image], row, col)
    q = xyz / np.linalg.norm(xyz, axis=1)[:, None] - np.array([0.0, 0.0, 1.0])
    two_sin = np.linalg.norm(q, axis=1)
    dirs = np.einsum("nj,njk->nk", q / two_sin[:, None], rot[image])
    qlo = two_sin / lam_hi
    qhi = np.minimum(two_sin / lam_lo, 1.0 / d_min)
    ok = qhi > 1.02 * qlo
    dirs, wts, qlo, qhi = dirs[ok], wts[ok], qlo[ok], qhi[ok]
    if len(wts) == 0:
        raise ValueError("No count bin stands above its background.")
    if len(wts) > max_bins:
        top = np.argsort(-wts, kind="stable")[:max_bins]
        dirs, wts, qlo, qhi = dirs[top], wts[top], qlo[top], qhi[top]
    return {"dirs": dirs, "q_lo": qlo, "q_hi": qhi, "weights": wts / wts.sum()}


def candidate_lattices(
    pos, height, n_peaks=30, n_fit=80, tol=0.15, max_candidates=300, min_length=0.0
):
    """Lattices that triples of the strongest map peaks span.

    Each triple of non-coplanar peaks is taken as a basis, refined by least
    squares on the peaks it indexes, and reduced.  Duplicates (the same
    lattice within 3% and 2 degrees) are dropped.  The map alone cannot say
    which of them is the lattice (a strong peak at half a lattice vector, or
    a missing short one, gives sub- and superlattices that index the peaks
    almost as well); ``ladder_scores`` decides.

    ``min_length`` [Angstrom] drops lattices with a shorter basis vector.

    Returns:
        list of (basis, share of the peak weight it indexes), best share first
    """
    import itertools

    keep = [i for i in range(len(pos)) if tuple(pos[i]) > tuple(-pos[i])]
    pos, height = np.asarray(pos)[keep], np.asarray(height)[keep]
    top = pos[:n_peaks]
    fit_p, fit_h = pos[:n_fit], height[:n_fit]
    if len(top) < 3:
        return []
    trip = np.array(list(itertools.combinations(range(len(top)), 3)))
    A = np.stack([top[trip[:, 0]], top[trip[:, 1]], top[trip[:, 2]]], axis=2)  # columns
    ok = np.abs(np.linalg.det(A)) >= 0.15 * np.prod(np.linalg.norm(A, axis=1), axis=1)
    A = A[ok]
    alive = np.ones(len(A), dtype=bool)
    good = np.zeros((len(A), len(fit_p)), dtype=bool)
    for _ in range(2):
        # all triples at once; a triple whose fit broke down keeps its last basis
        with np.errstate(all="ignore"):
            c = np.einsum("tij,nj->tni", np.linalg.inv(A), fit_p)
        nint = np.rint(c)
        g = (np.abs(c - nint).max(axis=2) < tol) & (np.abs(nint).sum(axis=2) > 0)
        good = np.where(alive[:, None], g, good)
        alive &= good.sum(axis=1) >= 4
        nw = nint * (good * fit_h[None, :])[:, :, None]
        M = np.einsum("tni,tnj->tij", nw, nint)
        XN = np.einsum("ni,tnj->tij", fit_p, nw)
        solvable = alive & (np.abs(np.linalg.det(M)) >= 1e-9)
        Minv = np.linalg.inv(np.where(solvable[:, None, None], M, np.eye(3)))
        A = np.where(solvable[:, None, None], XN @ Minv, A)
        alive &= solvable | (good.sum(axis=1) >= 4)
        if not solvable.any():
            break
    share = (good * fit_h[None, :]).sum(axis=1) / fit_h.sum()
    found = []
    for t in np.flatnonzero(good.sum(axis=1) >= 4):
        B = reduce_basis(A[t])
        # The peaks were searched beyond ``min_length`` only; a basis with a
        # shorter vector is a combination of errors, and the score would
        # favour it, because every bin satisfies the Laue condition of a
        # vector that is short enough.
        if np.linalg.norm(B, axis=0).min() < min_length:
            continue
        found.append((B, float(share[t])))
    found.sort(key=lambda t: -t[1])
    if not found:
        return []
    cells = np.array([cell_of(B) for B, _s in found])
    unique, kept_cells, kept_inv = [], np.zeros((0, 6)), np.zeros((0, 3, 3))
    for (B, s), cell in zip(found, cells):
        same = False
        if len(unique):
            alike = np.all(
                np.abs(kept_cells[:, :3] - cell[:3])
                <= 0.03 * np.abs(kept_cells[:, :3]),
                axis=1,
            ) & np.all(np.abs(kept_cells[:, 3:] - cell[3:]) <= 2.0, axis=1)
            if alike.any():
                T = kept_inv[alike] @ B
                same = bool((np.abs(T - np.rint(T)).max(axis=(1, 2)) < 0.15).any())
        if not same:
            unique.append((B, s))
            kept_cells = np.concatenate([kept_cells, cell[None]])
            kept_inv = np.concatenate([kept_inv, np.linalg.inv(B)[None]])
        if len(unique) >= max_candidates:
            break
    return unique


_LADDER_UVW = None


def _ladder_vectors(A, n_zones):
    """The ``n_zones`` shortest primitive lattice vectors of a basis and
    their weights 1/|x| (normalised)."""
    global _LADDER_UVW
    if _LADDER_UVW is None:
        r = range(-4, 5)
        _LADDER_UVW = np.array(
            [
                (a, b, c)
                for a in r
                for b in r
                for c in r
                if np.gcd.reduce([abs(a), abs(b), abs(c)]) == 1
                and (a, b, c) > (0, 0, 0)
            ]
        )
    X = _LADDER_UVW @ np.asarray(A).T
    length = np.linalg.norm(X, axis=1)
    order = np.argsort(length, kind="stable")[:n_zones]
    w = 1.0 / length[order]
    return X[order], w / w.sum(), _LADDER_UVW[order]


def _bucket(n, floor=4096):
    """Padded length: the next power of two, so that few shapes are compiled."""
    return max(floor, 1 << int(np.ceil(np.log2(max(n, 1)))))


def _padded_obs(obs, size=None):
    """Observations as float32 device arrays padded with zero weights."""
    import jax.numpy as jnp

    m = len(obs["weights"])
    size = size or _bucket(m)
    pad = size - m
    return tuple(
        jnp.asarray(
            np.pad(obs[k], [(0, pad)] + [(0, 0)] * (obs[k].ndim - 1)), jnp.float32
        )
        for k in ("dirs", "q_lo", "q_hi", "weights")
    )


@functools.cache
def _ladder_fns():
    """Jitted once per process; data and lattices are arguments, not closures."""
    import jax
    import jax.numpy as jnp

    from subhkl.search.scan_band import band_sum, rodrigues_jax

    def many(X, ZW, D, LO, HI, W):  # X (C, K, 3), ZW (C, K)
        return jax.lax.map(
            lambda a: band_sum(a[0], D, LO, HI, W, a[1]), (X, ZW), batch_size=8
        )

    def free(delta, A0, uvw, zw, D, LO, HI, W):  # all nine components of the basis
        return -band_sum(uvw @ (A0 + delta.reshape(3, 3)).T, D, LO, HI, W, zw)

    def turned(
        delta, A0, uvw, zw, D, LO, HI, W
    ):  # the basis turned by a rotation vector
        return band_sum(uvw @ (rodrigues_jax(delta) @ A0).T, D, LO, HI, W, zw)

    def turned_many(G, A0, uvw, zw, D, LO, HI, W):
        return jax.lax.map(
            lambda d: turned(d, A0, uvw, zw, D, LO, HI, W), G, batch_size=32
        )

    def scaled(F, X, zw, D, LO, HI, W):
        return jax.lax.map(
            lambda f: band_sum(f * X, D, LO, HI, W, zw), F, batch_size=16
        )

    def shares(
        F, A, dirs, q_lo, q_hi, w, tol, t
    ):  # indexed share at every scale factor
        q = q_lo[:, None] + t[None, :] * (q_hi - q_lo)[:, None]
        h0 = (dirs @ A)[:, None, :] * q[:, :, None]

        def one(f):
            h = f * h0
            miss = jnp.min(jnp.max(jnp.abs(h - jnp.round(h)), axis=2), axis=1)
            return jnp.sum(w * (miss < tol)) / jnp.sum(w)

        return jax.lax.map(one, F, batch_size=8)

    def neg_turned(d, A0, uvw, zw, D, LO, HI, W):
        return -turned(d, A0, uvw, zw, D, LO, HI, W)

    def per_run(fn, n_lead):
        """Map ``fn(lead..., A0, uvw, zw, D, LO, HI, W)`` over runs: the leading
        arguments and the observations carry a run axis, the lattice does not."""
        return jax.vmap(fn, in_axes=(0,) * n_lead + (None, None, None, 0, 0, 0, 0))

    def share_turned(turns, A, dirs, q_lo, q_hi, w, tol, t):  # turns (3, 3, 3)
        q = q_lo[:, None] + t[None, :] * (q_hi - q_lo)[:, None]

        def one(M):
            h = (dirs @ (M @ A))[:, None, :] * q[:, :, None]
            miss = jnp.min(jnp.max(jnp.abs(h - jnp.round(h)), axis=2), axis=1)
            return jnp.sum(w * (miss < tol)) / jnp.maximum(jnp.sum(w), 1e-30)

        return jax.lax.map(one, turns)

    return {
        "runs_value": jax.jit(per_run(turned, 1)),
        "runs_grid": jax.jit(
            jax.vmap(turned_many, in_axes=(None, None, None, None, 0, 0, 0, 0))
        ),
        "runs_grad": jax.jit(
            per_run(
                jax.vmap(jax.value_and_grad(neg_turned), in_axes=(0,) + (None,) * 7), 1
            )
        ),
        "runs_share": jax.jit(
            jax.vmap(share_turned, in_axes=(0, None, 0, 0, 0, 0, None, None))
        ),
        "many": jax.jit(many),
        "free": jax.jit(jax.value_and_grad(free)),
        "turned": jax.jit(turned),
        "turned_many": jax.jit(turned_many),
        "turned_grad": jax.jit(jax.value_and_grad(lambda d, *a: -turned(d, *a))),
        "scaled": jax.jit(scaled),
        "shares": jax.jit(shares),
    }


def ladder_scores(bases, obs, n_zones=60, n_null=24, polish=True):
    """The orientation search's band objective for a list of lattices.

    For a lattice vector x and a count bin with direction d and |q| between
    q_lo and q_hi, the Laue condition x.q = integer is averaged over that
    interval (``scan_band.band_sum``); the score sums it over the bins and
    over the ``n_zones`` shortest lattice vectors with weights 1/|x|.  A
    lattice with a spurious short vector, or with a true one missing, scores
    lower than the lattice itself, and so does one at the wrong scale.

    Args:
        bases: list of (3, 3) direct bases, columns [Angstrom], sample frame
        obs: output of ``laue_observations``
        n_null: random orientations of the best lattice for its z-score
        polish: refine the best lattice on the objective
    Returns:
        (scores (len(bases),), index of the best, its basis after the
        polish, its score, its z-score against random orientations)
    """
    import jax.numpy as jnp
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation

    fns = _ladder_fns()
    data = _padded_obs(obs)

    def many(vectors, weights):
        # padded to a multiple of 32 lattices so that few shapes are compiled
        c = len(vectors)
        size = -(-c // 32) * 32
        X = np.zeros((size, n_zones, 3), np.float32)
        Z = np.zeros((size, n_zones), np.float32)
        X[:c], Z[:c] = vectors, weights
        X[c:], Z[c:] = X[0], Z[0]
        return np.asarray(
            fns["many"](jnp.asarray(X), jnp.asarray(Z), *data), dtype=float
        )[:c]

    vec = [_ladder_vectors(A, n_zones) for A in bases]
    scores = many([v[0] for v in vec], [v[1] for v in vec])
    best = int(np.argmax(scores))
    A = np.array(bases[best], dtype=float)
    top = float(scores[best])
    if polish:
        _X, zw, uvw = _ladder_vectors(A, n_zones)
        fixed = (
            jnp.asarray(A, jnp.float32),
            jnp.asarray(uvw, jnp.float32),
            jnp.asarray(zw, jnp.float32),
            *data,
        )

        def f(delta):
            v, g = fns["free"](jnp.asarray(delta, jnp.float32), *fixed)
            return float(v), np.asarray(g, dtype=np.float64)

        res = minimize(
            f, np.zeros(9), jac=True, method="L-BFGS-B", options={"maxiter": 60}
        )
        if -res.fun > top:
            # The polish is kept for shape and orientation only.  The objective
            # assumes a flat spectrum between the band limits and gains a few
            # percent by shrinking the lattice when the real spectrum is
            # narrower, so the volume is put back to what the map gave.
            moved = A + res.x.reshape(3, 3)
            moved = moved * (abs(np.linalg.det(A)) / abs(np.linalg.det(moved))) ** (
                1 / 3
            )
            A, top = reduce_basis(moved), float(-res.fun)
    X, zw, _uvw = _ladder_vectors(A, n_zones)
    turns = Rotation.random(n_null, random_state=1).as_matrix()
    null = many([X @ Rn.T for Rn in turns], [zw] * n_null)
    z = (top - null.mean()) / max(float(null.std()), 1e-12)
    return scores, best, A, top, float(z)


def bragg_excess(grid, sigma=4.0, k=5.0):
    """Counts above the local background, zero elsewhere.

    The background is most of the events, and the detector gaps and band
    edges cut it into a pattern whose own Fourier transform has strong
    peaks (along the goniometer axis for a rotation scan).  Keep only what
    stands ``k`` standard deviations above a Gaussian-smoothed copy of the
    density: Bragg peaks are a few voxels wide and survive, the background
    and most of its edges do not.
    """
    import jax.numpy as jnp

    n = grid.shape[0]
    f = jnp.fft.fftfreq(n)
    k2 = f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2
    smooth = jnp.fft.ifftn(
        jnp.fft.fftn(grid) * jnp.exp(-2.0 * jnp.pi**2 * sigma**2 * k2)
    ).real
    smooth = jnp.maximum(smooth, 0.0)
    excess = grid - smooth
    return jnp.where(excess > k * jnp.sqrt(smooth + 1.0), excess, 0.0)


def direct_space_map(density, voxel, half_extent=330.0, to_host=True):
    """|G(x)| on the conjugate grid (voxel size 1 / (2 q_max)), cropped to
    +-half_extent [Angstrom] around the origin.

    With ``to_host=False`` the map stays on the device: ``find_peaks`` and
    ``lattice_basis`` read the few hundred values they need from it there,
    and several hundred megabytes are not copied to the host and back for
    every search.
    """
    import jax.numpy as jnp

    g = jnp.fft.fftshift(jnp.abs(jnp.fft.fftn(density)))
    n = g.shape[0]
    half = min(n // 2, int(half_extent / voxel))
    c = n // 2
    g = g[c - half : c + half, c - half : c + half, c - half : c + half]
    return np.array(g) if to_host else g


@functools.cache
def _peak_fn():
    """Jitted: the ``n_keep`` highest local maxima of a map inside a shell."""
    import jax
    import jax.numpy as jnp

    def run(g, r2_min, r2_max, n_keep, size):
        n = g.shape[0]
        half = size // 2
        ax = (jnp.arange(n) - n // 2).astype(jnp.float32)
        r2 = ax[:, None, None] ** 2 + ax[None, :, None] ** 2 + ax[None, None, :] ** 2
        wrapped = jnp.pad(g, half, mode="wrap")
        top = jax.lax.reduce_window(
            wrapped, -jnp.inf, jax.lax.max, (size,) * 3, (1, 1, 1), "VALID"
        )
        is_max = (g == top) & (r2 > r2_min) & (r2 < r2_max)
        return jax.lax.top_k(jnp.where(is_max, g, -1.0).ravel(), n_keep)

    return jax.jit(run, static_argnames=["n_keep", "size"])


def find_peaks(g, voxel, x_min=12.0, x_max=None, n_keep=400, size=5):
    """Local maxima of |G| away from the origin, strongest first.

    Returns positions [Angstrom] (refined to a fraction of a voxel) and heights.
    """
    import jax.numpy as jnp

    n = g.shape[0]  # ``g`` may be a host or a device array
    c = n // 2
    x_max = x_max or (0.5 * n * voxel - 3 * voxel)
    h, flat = _peak_fn()(
        jnp.asarray(g),
        jnp.float32((x_min / voxel) ** 2),
        jnp.float32((x_max / voxel) ** 2),
        n_keep=int(min(n_keep, int(np.prod(g.shape)))),
        size=size,
    )
    h, flat = np.asarray(h, dtype=np.float32), np.asarray(flat)
    h, flat = h[h >= 0], flat[h >= 0]
    idx = np.stack(np.unravel_index(flat, tuple(g.shape)), axis=1)
    pos = idx.astype(float)

    def at(index):  # a few hundred values, wherever the map lives
        return np.asarray(g[index[:, 0], index[:, 1], index[:, 2]], dtype=float)

    y0 = np.log(at(idx) + 1e-9)
    for a in range(3):  # parabola through the logarithm along each axis
        lo, hi = idx.copy(), idx.copy()
        lo[:, a] = (lo[:, a] - 1) % n
        hi[:, a] = (hi[:, a] + 1) % n
        ym, yp = np.log(at(lo) + 1e-9), np.log(at(hi) + 1e-9)
        den = ym - 2 * y0 + yp
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.clip(0.5 * (ym - yp) / den, -0.5, 0.5)
        pos[:, a] += np.where(den < 0, step, 0.0)
    return (pos - c) * voxel, h


def _map_at(g, voxel, x):
    """Largest |G| within one voxel of each position x [Angstrom] (0 outside
    the map).  ``g`` may be a host or a device array: all positions are read
    in one indexed access."""
    n = g.shape[0]
    c = n // 2
    idx = np.rint(np.atleast_2d(x) / voxel).astype(int) + c
    inside = np.all((idx >= 1) & (idx < n - 1), axis=1)
    out = np.zeros(len(idx))
    if not inside.any():
        return out
    off = np.array(
        [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    )
    near = idx[inside][:, None, :] + off[None, :, :]
    vals = np.asarray(g[near[..., 0], near[..., 1], near[..., 2]], dtype=float)
    out[inside] = vals.max(axis=1)
    return out


def lattice_basis(pos, height, g, voxel, tol=0.15):
    """A basis of the lattice the peaks lie on, columns [Angstrom].

    G is the Patterson function of the crystal: besides its origin peak
    repeated on every lattice vector it has weaker interatomic peaks, so a
    peak alone is not evidence of a lattice vector.  A lattice vector is
    one whose whole comb is occupied.

    - The first two axes are the two shortest independent peaks among the
      dominant ones (within a factor 2.5 of the strongest).
    - The third is the out-of-plane peak whose translates by the first two
      and whose multiples carry the most weight, scored on the map itself.
    - Every peak the basis then indexes refines it by least squares.

    Returns:
        (A, indexed mask, diagnostics): diagnostics holds the comb score of
        the third axis relative to the strongest peak, the share of peak
        weight indexed, and the rms misfit [Angstrom]
    """
    order = np.argsort(np.linalg.norm(pos, axis=1))
    dominant = [i for i in order if height[i] >= 0.4 * height.max()]
    a1 = pos[dominant[0]]
    a2 = next(
        pos[i]
        for i in dominant
        if np.linalg.norm(np.cross(a1, pos[i]))
        > 0.3 * np.linalg.norm(a1) * np.linalg.norm(pos[i])
    )
    normal = np.cross(a1, a2)
    normal /= np.linalg.norm(normal)
    in_plane = [a1 * i + a2 * j for i in (-1, 0, 1) for j in (-1, 0, 1)]
    best, best_score = None, -1.0
    out_of_plane = [
        i for i in order if abs(pos[i] @ normal) >= 0.25 * np.linalg.norm(a1)
    ]
    combs = np.array(
        [[m * pos[i] + t for m in (1, 2) for t in in_plane] for i in out_of_plane]
    ).reshape(-1, 3)
    comb_vals = (
        _map_at(g, voxel, combs).reshape(len(out_of_plane), -1)
        if out_of_plane
        else np.zeros((0, 18))
    )
    for i, vals in zip(out_of_plane, comb_vals):
        v = pos[i]
        inside = vals > 0
        if inside.sum() < 9:
            continue
        score = vals[inside].mean()
        if score > 1.15 * best_score:  # ties go to the shorter vector
            best, best_score = v, score
    if best is None:
        raise ValueError(
            "No third lattice axis found in the direct-space map: the events "
            "show two-dimensional order at most. Check d_min and the grid."
        )
    A = np.stack([a1, a2, best], 1)
    for _ in range(3):
        coords = np.linalg.solve(A, pos.T).T
        nint = np.rint(coords)
        good = (np.abs(coords - nint).max(axis=1) < tol) & (
            np.abs(nint).sum(axis=1) > 0
        )
        N, X, W = nint[good].T, pos[good].T, height[good]
        A = (X * W) @ N.T @ np.linalg.inv((N * W) @ N.T)
    diagnostics = {
        "third_axis_score": float(best_score / height.max()),
        "indexed_weight": float(height[good].sum() / height.sum()),
        "rms_misfit": float(np.sqrt(np.mean(np.sum((X - A @ N) ** 2, axis=0)))),
    }
    return A, good, diagnostics


def node_excess(A, density, q_max, box=2):
    """Bragg excess at every reciprocal-lattice node of a direct basis.

    Args:
        A: (3, 3) direct basis, columns [Angstrom]
        density: (n, n, n) counts above the local background (``bragg_excess``)
            over |q_i| <= q_max
        box: [voxel] half-width of the cube summed around a node at low q;
            it grows with |q|, since a rotation error moves a node in
            proportion to it
    Returns:
        (hkl (N, 3), excess (N,)) for the nodes inside the grid, origin and
        Friedel mates left out
    """
    import jax.numpy as jnp

    n = density.shape[0]
    dq = 2.0 * q_max / n
    recip = np.linalg.inv(np.asarray(A, dtype=float)).T  # columns a*, b*, c*
    hmax = np.ceil(0.95 * q_max * np.linalg.norm(A, axis=0)).astype(int)
    grids = np.meshgrid(*[np.arange(-m, m + 1) for m in hmax], indexing="ij")
    hkl = np.stack([v.ravel() for v in grids], axis=1)
    # one of each Friedel pair: the first non-zero index positive
    lead = np.where(
        hkl[:, 0] != 0, hkl[:, 0], np.where(hkl[:, 1] != 0, hkl[:, 1], hkl[:, 2])
    )
    hkl = hkl[lead > 0]
    q = hkl @ recip.T
    inside = np.linalg.norm(q, axis=1) < 0.95 * q_max
    hkl, q = hkl[inside], q[inside]
    # half the distance to the nearest other node bounds the cube
    spacing = min(np.linalg.norm(recip[:, k]) for k in range(3)) / dq
    limit = max(1, int(0.4 * spacing))
    centre = np.clip(np.rint((q + q_max) / dq - 0.5).astype(int), 0, n - 1)
    radius = np.clip(np.rint(0.02 * np.linalg.norm(q, axis=1) / dq), box, limit).astype(
        int
    )
    excess = np.zeros(len(hkl))
    dens = jnp.asarray(density)
    flat = jnp.asarray((centre[:, 0] * n + centre[:, 1]) * n + centre[:, 2])
    for r in np.unique(radius):
        # the sum over the cube around every voxel, one axis at a time
        summed = _box_sum_fn()(dens, int(r))
        sel = radius == r
        excess[sel] = np.asarray(summed.ravel()[flat])[sel]
    return hkl, excess


@functools.cache
def _box_sum_fn():
    import jax

    def run(x, r):
        w = 2 * r + 1
        for axis in range(3):
            dims, pads = [1, 1, 1], [(0, 0)] * 3
            dims[axis], pads[axis] = w, (r, r)
            x = jax.lax.reduce_window(x, 0.0, jax.lax.add, tuple(dims), (1, 1, 1), pads)
        return x

    return jax.jit(run, static_argnames=["r"])


def finest_lattice(A, density, q_max, level=0.03, min_nodes=6, nodes=None):
    """The lattice itself, given a basis that may span only part of it.

    A basis read off some peaks of the direct-space map can be a multiple
    of the true cell: a centred lattice taken for a primitive one, an axis
    doubled.  With a small cell this is the rule, because thousands of
    lattice vectors are equally strong and the peak list holds an arbitrary
    few.

    The height of the map cannot decide it.  Atoms on special positions
    form sublattices of their own (the cations of garnet), and the map then
    has almost full-height peaks at fractions of the cell: pseudo-
    translations.  What distinguishes a lattice vector is an extinction:
    if x is a lattice vector, every reflection with h.x not an integer is
    absent, not merely weak.  So for every point inside the cell at halves,
    thirds and quarters of the basis vectors, the Bragg excess at the nodes
    it would forbid is compared with that at the nodes it allows
    (``node_excess``).  Where the forbidden nodes are empty the vector is
    added and the basis reduced, until the cell holds no more.

    Args:
        A: (3, 3) basis, columns [Angstrom]
        density, q_max: counts above the local background on the reciprocal
            grid, and its extent [1/Angstrom]
        level: [-] largest mean excess of the forbidden nodes, as a share of
            the allowed nodes', for a lattice vector
        min_nodes: fewest forbidden nodes inside the grid for a verdict
        nodes: optional result of ``node_excess`` for the reduced form of
            ``A`` on this density, if the caller has it already
    Returns:
        (basis, index, tested): the reduced basis of the finer lattice, how
        many times smaller its cell is (1 if ``A`` was primitive already),
        and for every vector accepted the share its forbidden nodes carried
    """
    given = np.asarray(A, dtype=float)
    A = reduce_basis(given)
    index, accepted = 1, []
    for step in range(6):
        hkl, excess = (
            nodes
            if (step == 0 and nodes is not None)
            else node_excess(A, density, q_max)
        )
        best, best_share = None, level
        for div in (2, 3, 4):
            for f in itertools.product(range(div), repeat=3):
                if f == (0, 0, 0) or np.gcd.reduce((*f, div)) != 1:
                    continue
                forbidden = (hkl @ np.array(f)) % div != 0
                if forbidden.sum() < min_nodes or (~forbidden).sum() < min_nodes:
                    continue
                allowed = excess[~forbidden].mean()
                if allowed <= 0:
                    continue
                # With few reflections the forbidden nodes can be empty by
                # chance: the nodes that do carry excess must make that
                # unlikely (each could have fallen on a forbidden node).
                n_seen = int((excess > 0).sum())
                if (1.0 - forbidden.mean()) ** n_seen > 0.01:
                    continue
                share = excess[forbidden].mean() / allowed
                if share < best_share:
                    best, best_share = A @ (np.array(f) / div), share
            if best is not None:
                break  # the coarsest division first: a half before a quarter
        if best is None:
            break
        # the lattice generated by the basis and the new vector
        gens = np.column_stack([A, best])
        cand = [gens[:, list(c)] for c in itertools.combinations(range(4), 3)]
        cand = [c for c in cand if abs(np.linalg.det(c)) > 1e-6]
        A_new = min(cand, key=lambda c: abs(np.linalg.det(c)))
        coords = np.linalg.solve(A_new, gens)
        if np.abs(coords - np.rint(coords)).max() > 0.05:
            break  # not a lattice with the old one: leave it
        index *= round(abs(np.linalg.det(A)) / abs(np.linalg.det(A_new)))
        accepted.append(float(best_share))
        A = reduce_basis(A_new)
    if index == 1:
        return given, 1, []  # nothing found: the basis is left as it was
    return A, index, accepted


def refine_basis(A, q, w, extent=330.0):
    """Refine the basis on the data itself, off the voxel grid.

    The lattice Fourier sum F(x) = sum_i w_i cos(2 pi q_i . x) over the
    Bragg-excess voxels peaks at every direct-lattice vector.  The basis is
    moved to maximise the sum of F over all its lattice points within
    ``extent``: the many combinations pin down each axis far better than
    its own peak does, which matters for a long axis whose peak is weak.

    Returns:
        (A, score before, score after), scores as a share of the maximum
    """
    import jax.numpy as jnp
    from scipy.optimize import minimize

    r = range(-4, 5)
    n_all = np.array(
        [(i, j, k) for i in r for j in r for k in r if (i, j, k) > (0, 0, 0)]
    )
    n_use = n_all[np.linalg.norm(n_all @ A.T, axis=1) < extent]
    # padded with zero weights so that one compiled function serves all calls
    q_size, n_size = _bucket(len(w), 1 << 16), -(-len(n_use) // 64) * 64
    qj = jnp.asarray(np.pad(np.asarray(q, np.float32), ((0, q_size - len(w)), (0, 0))))
    wj = jnp.asarray(np.pad(np.asarray(w, np.float32), (0, q_size - len(w))))
    nj = jnp.asarray(
        np.pad(n_use.astype(np.float32), ((0, n_size - len(n_use)), (0, 0)))
    )
    mj = jnp.asarray((np.arange(n_size) < len(n_use)).astype(np.float32))
    norm = jnp.float32(float(np.sum(w)) * len(n_use))
    A0 = jnp.asarray(A, dtype=jnp.float32)
    fun = _refine_basis_fn()

    def f(delta):
        v, g = fun(jnp.asarray(delta, dtype=jnp.float32), A0, qj, wj, nj, mj, norm)
        return float(v), np.array(g, dtype=np.float64)

    before = -f(np.zeros(9))[0]
    res = minimize(
        f, np.zeros(9), jac=True, method="L-BFGS-B", options={"maxiter": 200}
    )
    after = -float(res.fun)
    if after < before:
        return A, before, before
    return A + res.x.reshape(3, 3), before, after


@functools.cache
def _refine_basis_fn():
    import jax
    import jax.numpy as jnp

    def neg_score(delta, A0, q, w, n_use, mask, norm):
        # The phase is evaluated for the starting basis plus a small change,
        # and reduced to a turn before the cosine, to stay accurate in
        # single precision (q.x reaches a hundred turns).
        x = n_use @ (A0 + delta.reshape(3, 3)).T  # lattice points [Angstrom]
        turns = q @ x.T
        c = jnp.cos(2.0 * jnp.pi * (turns - jnp.round(turns)))
        return -jnp.sum(w[:, None] * c * mask[None, :]) / norm

    return jax.jit(jax.value_and_grad(neg_score))


def reduce_basis(A):
    """Shortest-vector (Minkowski) reduction of a 3D basis, right-handed,
    with the angles to the first axis obtuse."""
    A = np.array(A, dtype=float)
    changed = True
    while changed:
        changed = False
        order = np.argsort(np.linalg.norm(A, axis=0))
        A = A[:, order]
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                m = np.rint(A[:, i] @ A[:, j] / (A[:, j] @ A[:, j]))
                if m != 0:
                    cand = A[:, i] - m * A[:, j]
                    if np.linalg.norm(cand) < np.linalg.norm(A[:, i]) - 1e-9:
                        A[:, i] = cand
                        changed = True
    a, b, c = A[:, 0], A[:, 1], A[:, 2]
    if a @ b > 0:
        b = -b
    if a @ c > 0:
        c = -c
    A = np.stack([a, b, c], 1)
    if np.linalg.det(A) < 0:
        A = -A
    return A


def cell_of(A):
    """(a, b, c [Angstrom], alpha, beta, gamma [degree]) of a basis (columns)."""
    lengths = np.linalg.norm(A, axis=0)

    def ang(u, v):
        return np.degrees(
            np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))
        )

    return (
        *(float(v) for v in lengths),
        float(ang(A[:, 1], A[:, 2])),
        float(ang(A[:, 0], A[:, 2])),
        float(ang(A[:, 0], A[:, 1])),
    )


def lattice_operations(cell, max_obliquity=3.0):
    """Rotations of the lattice itself.

    Returns:
        (list of integer matrices M acting on Miller indices, h' = M h;
        name of the rotation group)
    """
    ops = gemmi.find_lattice_symmetry(gemmi.UnitCell(*cell), "P", max_obliquity)
    mats = []
    for op in ops.sym_ops:
        w = np.array(op.rot, dtype=float) / gemmi.Op.DEN  # on fractional coordinates
        mats.append(np.rint(np.linalg.inv(w).T).astype(int))
    group = gemmi.find_spacegroup_by_ops(ops)
    return mats, (group.hm if group is not None else "unknown")


def symmetrized_cell(A, mats):
    """Cell of the basis with its metric averaged over the lattice
    rotations: the nearest cell that has the lattice symmetry exactly
    (for example a = b and gamma = 120 for a hexagonal lattice)."""
    G = A.T @ A
    acc = np.zeros((3, 3))
    for M in mats:
        W = np.linalg.inv(np.asarray(M, dtype=float)).T  # on direct coordinates
        acc += W.T @ G @ W
    G = acc / len(mats)
    a, b, c = np.sqrt(np.diag(G))
    ang = lambda i, j: float(
        np.degrees(np.arccos(np.clip(G[i, j] / np.sqrt(G[i, i] * G[j, j]), -1, 1)))
    )
    return float(a), float(b), float(c), ang(1, 2), ang(0, 2), ang(0, 1)


def _axis_vector(W):
    """Shortest lattice vector (integer direct coordinates) along the axis
    of a rotation W acting on direct coordinates."""
    vals, vecs = np.linalg.eig(W)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    v = v / np.abs(v).max()
    for m in range(1, 13):
        u = v * m
        if np.allclose(u, np.rint(u), atol=1e-6):
            u = np.rint(u).astype(int)
            break
    else:
        return None
    u = u // np.gcd.reduce(np.abs(u))
    return max(tuple(-u), tuple(u))


def conventional_basis(A, max_obliquity=3.0):
    """Conventional basis of a primitive basis, from the lattice's own rotations.

    The axes are the shortest lattice vectors along rotation axes:

    - monoclinic: b along the two-fold; a and c the two shortest vectors of
      the lattice plane perpendicular to it, beta obtuse (the cell is then
      P, C, A or I, whichever the lattice gives)
    - orthorhombic: along the three two-folds, shortest first
    - tetragonal: c along the four-fold, a and b along the shortest
      perpendicular two-folds (P or I)
    - trigonal and hexagonal: c along the three- or six-fold, a and b along
      the shortest perpendicular two-folds, 120 degrees apart (P, or R in
      the obverse setting)
    - cubic: along the three four-folds (P, I or F)
    - triclinic: unchanged

    Returns:
        (C, T, multiplicity): C = A @ T (columns [Angstrom]); Miller indices
        transform as h_conventional = T^T h_primitive
    """
    cell = cell_of(A)
    ops = gemmi.find_lattice_symmetry(gemmi.UnitCell(*cell), "P", max_obliquity)
    axes = {}
    twofold = None
    for op in ops.sym_ops:
        w = np.array(op.rot, dtype=float) / gemmi.Op.DEN
        order = next(
            (
                n
                for n in (1, 2, 3, 4, 6)
                if np.allclose(np.linalg.matrix_power(w, n), np.eye(3), atol=1e-6)
            ),
            None,
        )
        if order in (None, 1):
            continue
        u = _axis_vector(w)
        if u is None:
            continue
        axes[u] = max(order, axes.get(u, 0))
        if order == 2:
            twofold = w
    n_rot = len(ops.sym_ops)
    length = lambda u: float(np.linalg.norm(A @ np.array(u, dtype=float)))
    cosine = lambda u, v: float(
        (A @ np.array(u, float)) @ (A @ np.array(v, float)) / (length(u) * length(v))
    )
    by_len = lambda us: sorted(us, key=length)
    chosen = None
    if n_rot == 2 and twofold is not None:
        (bvec,) = axes
        r = range(-3, 4)
        plane = [
            (i, j, k)
            for i in r
            for j in r
            for k in r
            if (i, j, k) != (0, 0, 0)
            and not np.any(np.rint((twofold + np.eye(3)) @ np.array([i, j, k])))
        ]
        plane = by_len(plane)
        avec = plane[0]
        cvec = next(v for v in plane if abs(cosine(avec, v)) < 0.999)
        if cosine(avec, cvec) > 0:
            cvec = tuple(-np.array(cvec))
        chosen = [avec, bvec, cvec]
    elif n_rot == 4:
        chosen = by_len(axes)
    elif n_rot in (6, 8, 12):
        main = next(
            u for u, o in axes.items() if o == (4 if n_rot == 8 else max(axes.values()))
        )
        perp = by_len(
            [u for u, o in axes.items() if u != main and abs(cosine(u, main)) < 0.05]
        )
        avec = perp[0]
        want = 0.0 if n_rot == 8 else -0.5
        cands = [v for u in perp for v in (u, tuple(-np.array(u)))]
        bvec = next(
            (
                v
                for v in cands
                if abs(cosine(avec, v) - want) < 0.05
                and abs(length(v) / length(avec) - 1) < 0.03
            ),
            None,
        )
        if bvec is not None:
            chosen = [avec, bvec, main]
    elif n_rot == 24:
        four = by_len([u for u, o in axes.items() if o == 4])
        if len(four) == 3:
            chosen = four
    identity = np.eye(3)
    if chosen is None:
        return A, identity, 1
    T = np.array(chosen, dtype=float).T
    if abs(np.linalg.det(T)) < 0.5:
        return A, identity, 1
    if np.linalg.det(T) < 0:
        T[:, 1 if n_rot == 2 else 2] *= -1
    # rhombohedral lattice: use the obverse setting
    if n_rot == 6 and centring_of(T)[0] == "R(reverse)":
        T[:, :2] *= -1
    return A @ T, T, round(abs(np.linalg.det(T)))


def centring_of(T):
    """Centring of the conventional cell A @ T: (letter, list of fractional
    lattice points inside the cell besides the origin)."""
    Ti = np.linalg.inv(np.asarray(T, dtype=float))
    r = range(-3, 4)
    pts = {
        tuple(np.round((Ti @ np.array([i, j, k])) % 1.0, 6) % 1.0)
        for i in r
        for j in r
        for k in r
    }
    pts.discard((0.0, 0.0, 0.0))
    key = frozenset(tuple(round(float(x) * 6) for x in p) for p in pts)
    names = {
        frozenset(): "P",
        frozenset({(3, 3, 0)}): "C",
        frozenset({(0, 3, 3)}): "A",
        frozenset({(3, 0, 3)}): "B",
        frozenset({(3, 3, 3)}): "I",
        frozenset({(3, 3, 0), (0, 3, 3), (3, 0, 3)}): "F",
        frozenset({(4, 2, 2), (2, 4, 4)}): "R",
        frozenset({(2, 4, 2), (4, 2, 4)}): "R(reverse)",
    }
    return names.get(key, "?"), sorted(pts)


def lattice_group_of(A, T, max_obliquity=3.0):
    """Symbol of the lattice's rotation group in the conventional setting,
    with its centring (for example "I 1 2 1"), or "unknown"."""
    ops = gemmi.find_lattice_symmetry(gemmi.UnitCell(*cell_of(A)), "P", max_obliquity)
    Ti = np.linalg.inv(T)
    cen = [[0, 0, 0]] + [
        [round(x * gemmi.Op.DEN) for x in p] for p in centring_of(T)[1]
    ]
    full = []
    for op in ops.sym_ops:
        w = Ti @ (np.array(op.rot, dtype=float) / gemmi.Op.DEN) @ T
        for shift in cen:
            o = gemmi.Op()
            o.rot = np.rint(w * gemmi.Op.DEN).astype(int).tolist()
            o.tran = shift
            full.append(o)
    try:
        group = gemmi.find_spacegroup_by_ops(gemmi.GroupOps(full))
    except (RuntimeError, ValueError):
        group = None
    return group.xhm() if group is not None else "unknown"


P1_SYMBOLS = {"P": "P 1", "C": "C 1", "A": "A 1", "B": "B 1", "I": "I 1", "F": "F 1"}


def operations_in_basis(mats, T):
    """Miller-index operations after a change of basis h' = T^T h."""
    Tt = np.asarray(T, dtype=float).T
    Ti = np.linalg.inv(Tt)
    return [np.rint(Tt @ np.asarray(M, dtype=float) @ Ti).astype(int) for M in mats]


def wavelength_band(merged, instrument, n_sample=4_000_000):
    """[Angstrom] wavelength range the events cover, to one decimal."""
    l1 = float(reduction_settings[instrument]["L1"])
    with h5py.File(merged, "r") as f:
        tof = f["events/tof"]
        step = max(1, tof.shape[0] // n_sample)
        t = tof[::step][:n_sample]
    lam = np.percentile(t, [0.5, 99.5]) * ANGSTROM_M_PER_US / (l1 + 0.42)
    return float(np.round(lam[0], 1)), float(np.round(lam[1], 1))


@dataclass
class BlindCell:
    """Result of ``find_cell``.

    ``basis`` is the reduced primitive basis.  ``setting_basis`` is the
    basis the rest of the pipeline should index in: the conventional cell
    where the lattice is centred and a centred P 1 symbol exists
    (``p1_symbol``, e.g. "I 1"), otherwise the primitive one.
    """

    basis: np.ndarray  # reduced primitive basis, columns [Angstrom], sample frame
    cell: tuple  # a, b, c [Angstrom], alpha, beta, gamma [degree] of ``basis``
    conventional_basis: np.ndarray
    conventional_cell: tuple
    to_conventional: np.ndarray  # T: h_conventional = T^T h_primitive
    multiplicity: int  # lattice points per conventional cell
    centring: str  # P, C, A, B, I, F or R
    operations: list  # lattice rotations on primitive Miller indices
    lattice_group: str  # rotation group of the lattice, conventional setting
    setting_basis: np.ndarray
    setting_cell: tuple  # with the lattice symmetry imposed on the metric
    setting_operations: list  # lattice rotations on the setting's Miller indices
    p1_symbol: str  # space group for the one integration without symmetry
    setting_group: str  # lattice rotation group valid for ``setting_cell`` (constrains the refinement)
    diagnostics: dict = field(default_factory=dict)


def describe_lattice(A):
    """Everything ``BlindCell`` holds besides the diagnostics, from a primitive basis."""
    A = reduce_basis(A)
    cell = cell_of(A)
    mats, primitive_group = lattice_operations(cell)
    C, T, mult = conventional_basis(A)
    letter = centring_of(T)[0]
    conv_ops = operations_in_basis(mats, T)
    if mult == 1:
        group = lattice_group_of(A, T)
        if group == "unknown":
            group = primitive_group
        setting, ops, p1 = C, conv_ops, "P 1"
    else:
        group = lattice_group_of(A, T)
        if letter in P1_SYMBOLS and gemmi.find_spacegroup_by_name(P1_SYMBOLS[letter]):
            setting, ops, p1 = C, conv_ops, P1_SYMBOLS[letter]
        else:  # e.g. rhombohedral: integrate in the primitive cell
            setting, ops, p1 = A, mats, "P 1"
    return {
        "basis": A,
        "cell": cell,
        "conventional_basis": C,
        "conventional_cell": cell_of(C),
        "to_conventional": T,
        "multiplicity": mult,
        "centring": letter,
        "operations": mats,
        "lattice_group": group,
        "setting_basis": setting,
        "setting_cell": symmetrized_cell(setting, ops),
        "setting_operations": ops,
        "p1_symbol": p1,
        "setting_group": group
        if setting is C
        else (primitive_group if primitive_group != "unknown" else "P 1"),
    }


def find_cell(
    merged,
    instrument,
    d_min=3.0,
    grid=768,
    x_min=12.0,
    log=None,
    frames=None,
    rotations=None,
    wavelength=None,
    spectrum=None,
    min_z=8.0,
    weighting="maxima",
    volume=None,
    length=None,
):
    """Unit cell, scale and orientation from raw data, with nothing given.

    With events (time of flight) every count is a point in reciprocal
    space.  Without them (``wavelength`` given) every significant pixel is
    a radial streak over the band (``laue_histogram``).  From there the two
    are the same: Fourier transform, peaks on the direct lattice, a basis
    that indexes them, refinement on the data.

    For Laue data the overall scale is only as good as the band and the
    spectrum; the shape of the cell does not depend on them.

    Args:
        merged: images file with goniometer angles, and pixel-sorted events
            unless ``wavelength`` is given
        instrument: instrument name
        d_min: [Angstrom] resolution of the reciprocal-space histogram; the
            direct-space map then has voxels of d_min / 2
        grid: [-] grid points per axis; the map reaches grid * d_min / 4
            from the origin and must hold a few cell lengths
        x_min: [Angstrom] shortest lattice vector considered
        log: optional callable for progress lines
        frames: optional image indices to use (for example one run)
        rotations: optional (n_images, 3, 3) goniometer rotations to use
            instead of the ones in the file
        wavelength: [Angstrom] (lam_min, lam_max) of a Laue measurement; the
            events are then not used
        spectrum: optional (wavelengths, relative weights) for Laue data
        min_z: [-] significance of a pixel for Laue data (weighting "maxima")
        weighting: "deviance" or "maxima" for Laue data, see ``laue_histogram``
        volume: [Angstrom^3] for Laue data, the volume of the conventional
            cell if known (for example from one time-of-flight run of the
            same crystal form); sets the overall scale, which Laue data hold
            only in their band limits (``laue_scale``)
        length: [Angstrom] for Laue data, one edge of the conventional cell
            if known; the edge closest to it is set to it
    Returns:
        BlindCell
    """
    from subhkl.search.spherical import enable_jax_compilation_cache

    enable_jax_compilation_cache()  # compiled once per machine, not per process
    say = log or (lambda *_: None)
    if wavelength is None:
        counts, q_max, n_events = reciprocal_histogram(
            merged, instrument, d_min, grid, frames=frames, rotations=rotations
        )
        voxel = 1.0 / (2.0 * q_max)
        density = bragg_excess(counts)
        if log is not None:  # two device round trips: only when someone listens
            say(
                f"{float(counts.sum()):.3g} of {n_events:.3g} events inside |q_i| <= {q_max:.3f} 1/A; "
                f"{float(density.sum()):.3g} counts above the local background"
            )
        g = direct_space_map(density, voxel, to_host=False)
        pos, height = find_peaks(g, voxel, x_min=x_min)
    else:
        density, q_max, n_events = laue_histogram(
            merged,
            instrument,
            wavelength,
            d_min,
            grid,
            frames=frames,
            rotations=rotations,
            spectrum=spectrum,
            min_z=min_z,
            weighting=weighting,
        )
        voxel = 1.0 / (2.0 * q_max)
        say(
            f"{n_events} significant pixels spread over {wavelength[0]:g}-{wavelength[1]:g} A"
        )
        g = direct_space_map(
            density, voxel, half_extent=0.5 * grid * voxel - 2 * voxel, to_host=False
        )
        pos, height = merge_radial_peaks(*find_peaks(g, voxel, x_min=x_min, n_keep=300))
    if len(pos) < 3:
        raise ValueError(
            "Fewer than three peaks in the direct-space map: no lattice in the events."
        )
    if wavelength is not None:
        # The map proposes, the ladder objective decides: a linear map takes
        # every structure in the data for a peak, whereas a score of a whole
        # lattice on the count bins averages out what does not belong to it.
        cands = candidate_lattices(pos, height, min_length=0.8 * x_min)
        if not cands:
            raise ValueError(
                "No three independent peaks in the direct-space map: no lattice in the images."
            )
        obs = laue_observations(
            merged, instrument, wavelength, d_min, frames=frames, rotations=rotations
        )
        scores, best, A, top, z = ladder_scores([c[0] for c in cands], obs)
        factor, contrast, scale_found = laue_scale(A, obs)
        scale_source = "band limits" if scale_found else "map"
        if volume is not None or length is not None:
            conv = np.array(describe_lattice(A)["conventional_cell"])
            if volume is not None:
                al, be, ga = np.radians(conv[3:])
                v = np.prod(conv[:3]) * np.sqrt(
                    1
                    - np.cos(al) ** 2
                    - np.cos(be) ** 2
                    - np.cos(ga) ** 2
                    + 2 * np.cos(al) * np.cos(be) * np.cos(ga)
                )
                factor = float((volume / v) ** (1.0 / 3.0))
            else:
                edge = conv[:3][np.argmin(np.abs(np.log(conv[:3] / length)))]
                factor = float(length / edge)
            scale_found, scale_source = True, "given"
        A = factor * A
        order = np.argsort(-scores)
        other = next(
            (
                float(scores[i])
                for i in order[1:]
                if abs(
                    abs(np.linalg.det(np.linalg.solve(cands[best][0], cands[i][0])))
                    - 1.0
                )
                > 0.2
            ),
            float("nan"),
        )
        diag = {
            "candidates": len(cands),
            "ladder_score": top,
            "ladder_z": z,
            "next_other_lattice_score": other,
            "map_share_of_winner": cands[best][1],
            "map_rank_of_winner": int(best),
            "bins": len(obs["weights"]),
            "scale_factor": factor,
            "scale_contrast": contrast,
            "scale_determined": scale_found,
            "scale_source": scale_source,
            "events": n_events,
        }
        say(
            f"{len(cands)} candidate lattices from the map, scored on {len(obs['weights'])} count bins: "
            f"best {1e3 * top:.2f} (z {z:.0f} against random orientations), next different lattice "
            f"{1e3 * other:.2f}; the map alone ranked it {best + 1}"
        )
        say(
            f"scale from the {scale_source}: factor {factor:.3f} (contrast of the band limits {contrast:.2f})"
            if scale_found
            else f"the band limits do not fix the scale (contrast {contrast:.2f}): the scale is the map's, good to about 10%"
        )
    else:
        A, good, diag = lattice_basis(pos, height, g, voxel)
        say(
            f"lattice: {int(good.sum())} of {len(pos)} map peaks indexed "
            f"({100 * diag['indexed_weight']:.0f}% of the peak weight), "
            f"rms misfit {diag['rms_misfit']:.2f} A, third-axis comb {diag['third_axis_score']:.2f}"
        )
        if wavelength is None:
            # A small cell has few reflections inside the grid of the cell
            # search (a dozen for a 12 A cell at 3 A): the extinction test
            # then reads a finer-resolution histogram of the same events.
            dens_test, q_test, d_test = density, q_max, d_min
            reduced = reduce_basis(A)
            nodes = node_excess(reduced, dens_test, q_test)
            while d_test > 1.0 and int((nodes[1] > 0).sum()) < 60:
                d_test = max(1.0, 0.7 * d_test)
                fine, q_test, _n = reciprocal_histogram(
                    merged, instrument, d_test, grid, frames=frames, rotations=rotations
                )
                dens_test = bragg_excess(fine)
                nodes = node_excess(reduced, dens_test, q_test)
            diag["centring_test_d_min"] = float(d_test)
            A, index, combs = finest_lattice(A, dens_test, q_test, nodes=nodes)
            diag["sublattice_index"] = int(index)
            if index > 1:
                coords = np.linalg.solve(A, pos.T).T
                on = np.abs(coords - np.rint(coords)).max(axis=1) < 0.15
                diag["indexed_weight"] = float(height[on].sum() / height.sum())
                say(
                    f"the peaks chosen spanned every {index}th lattice point only: lattice vectors "
                    f"found inside that cell (the reflections they forbid carry "
                    + ", ".join(f"{100 * c:.1f}%" for c in combs)
                    + f" of the allowed ones'); {100 * diag['indexed_weight']:.0f}% of the peak weight now indexed"
                )
        # the heaviest voxels carry the lattice (and are all there is to
        # refine on when streaks fill many of them)
        q_pts, wts = heavy_voxels(density, q_max)
        extent = 330.0 if wavelength is None else min(330.0, 0.45 * grid * voxel)
        A, before, after = refine_basis(A, q_pts, wts, extent=extent)
        diag.update(fourier_sum_before=before, fourier_sum_after=after, events=n_events)
    info = describe_lattice(A)
    say(
        "primitive cell: a={:.2f} b={:.2f} c={:.2f} alpha={:.2f} beta={:.2f} gamma={:.2f}".format(
            *info["cell"]
        )
    )
    say(
        "conventional cell: a={:.2f} b={:.2f} c={:.2f} alpha={:.2f} beta={:.2f} gamma={:.2f}".format(
            *info["conventional_cell"]
        )
        + f"; centring {info['centring']}; lattice rotations: {len(info['operations'])} ({info['lattice_group']})"
    )
    return BlindCell(**info, diagnostics=diag)


def heavy_voxels(density, q_max, n_keep=400000):
    """The heaviest voxels of a reciprocal-space density: they carry the
    lattice, and are what a basis is refined on.

    Returns:
        (q (n, 3) [1/Angstrom] voxel centres, weights (n,))
    """
    import jax

    grid = density.shape[0]
    wts, flat = jax.lax.top_k(density.ravel(), min(n_keep, density.size))
    wts, flat = np.asarray(wts, dtype=np.float64), np.asarray(flat)
    nz = np.stack(np.unravel_index(flat[wts > 0], density.shape), axis=1)
    return (nz + 0.5) * (2.0 * q_max / grid) - q_max, wts[wts > 0]


def _nearest_rotation(M):
    u, _s, vt = np.linalg.svd(M)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def _rotation_angle(Rm):
    return float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1.0) / 2.0, -1.0, 1.0))))


def relate_lattices(basis, reference, tol=0.05):
    """Rotation M with basis ~ M @ reference, for two bases of one lattice
    that may differ by an integer change of basis and a small rotation.

    Returns:
        (M, ok): ok is False when no integer change of basis of determinant
        +-1 relates them, or the lattices do not coincide after the rotation
        to within ``tol`` of the shortest axis.
    """
    T = np.rint(np.linalg.solve(basis, reference))
    if abs(round(float(np.linalg.det(T)))) != 1:
        return np.eye(3), False
    M = _nearest_rotation(basis @ T @ np.linalg.inv(reference))
    resid = np.abs(M.T @ basis @ T - reference).max()
    if resid > tol * np.linalg.norm(reference, axis=0).min():
        return np.eye(3), False
    return M, True


MIN_STANDOUT = 3.0  # map height on a placed lattice over the height off it
ROTATION_POINTS = (
    1024  # lattice points a map is read at when a known lattice is turned onto it
)


def _lattice_points(A, extent, n_max=ROTATION_POINTS, short=100.0):
    """Direct-lattice points of a basis within ``extent``, one of each +-pair:
    all the short ones first (they find the orientation), then an even
    sample of the longer ones (they pin it down).

    Returns:
        (points (n, 3) [Angstrom], lengths (n,))
    """
    A = np.asarray(A, dtype=float)
    recip = np.linalg.inv(A)  # rows: reciprocal vectors
    reach = np.ceil(extent * np.linalg.norm(recip, axis=1)).astype(int)
    grids = np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing="ij")
    n = np.stack([v.ravel() for v in grids], axis=1)
    lead = np.where(n[:, 0] != 0, n[:, 0], np.where(n[:, 1] != 0, n[:, 1], n[:, 2]))
    n = n[lead > 0]
    x = n @ A.T
    r = np.linalg.norm(x, axis=1)
    keep = r < extent
    x, r = x[keep], r[keep]
    order = np.argsort(r, kind="stable")
    x, r = x[order], r[order]
    near = np.flatnonzero(r <= short)[: n_max // 4]
    far = np.setdiff1d(np.arange(len(r)), near)
    if len(far) > n_max - len(near):
        far = far[np.linspace(0, len(far) - 1, n_max - len(near)).astype(int)]
    pick = np.sort(np.concatenate([near, far]))
    return x[pick], r[pick]


@functools.cache
def _rotation_search_fn():
    """Jitted: the rotation that carries lattice points onto the maxima of a
    direct-space map, by nested grids of rotation vectors."""
    import jax
    import jax.numpy as jnp
    from jax.scipy.ndimage import map_coordinates

    from subhkl.search.scan_band import rodrigues_jax

    def run(g, pts, w_short, w_mid, w_all, voxel, grids):
        centre = g.shape[0] // 2

        def score(M, w):
            coords = (pts @ M.T) / voxel + centre
            vals = map_coordinates(
                g, [coords[:, 0], coords[:, 1], coords[:, 2]], order=1, mode="constant"
            )
            return jnp.sum(w * vals) / jnp.maximum(jnp.sum(w), 1e-30)

        M = jnp.eye(3, dtype=jnp.float32)
        for G, w in zip(grids, (w_short, w_mid, w_all, w_all)):
            M0 = M
            scores = jax.lax.map(
                lambda d, M0=M0, w=w: score(rodrigues_jax(d) @ M0, w), G, batch_size=512
            )
            best = jnp.argmax(scores)
            M = rodrigues_jax(G[best]) @ M0
        off = 0.5 * (score(1.06 * M, w_all) + score(0.94 * M, w_all))
        return M, score(M, w_all), score(jnp.eye(3, dtype=jnp.float32), w_all), off

    return jax.jit(run)


def _rotation_grids(span_deg):
    """Nested grids of rotation vectors [rad]: from +-span down to a few
    thousandths of a degree."""
    out = []
    for half, step in ((span_deg, 0.75), (0.75, 0.15), (0.15, 0.03), (0.03, 0.006)):
        v = np.radians(np.arange(-half, half + 1e-9, step))
        out.append(
            np.array([(a, b, c) for a in v for b in v for c in v], dtype=np.float32)
        )
    return out


def rotation_from_map(g, voxel, basis, span_deg=6.0, extent=330.0):
    """How a known lattice is turned in a direct-space map.

    The map of a run has a peak on every direct-lattice vector.  If the
    lattice is known (from another run of the same crystal), the run's own
    orientation is the rotation that carries the lattice points onto those
    peaks: no peak search, no basis selection, no refinement of the cell.
    The rotation is found by reading the map (interpolated) at the rotated
    lattice points on nested grids of rotation vectors, the short lattice
    vectors first, in one call on the device.

    Args:
        g, voxel: direct-space map (``direct_space_map``) and its voxel [Angstrom]
        basis: (3, 3) the known direct basis, columns [Angstrom]
        span_deg: [degree] largest rotation searched, per component
        extent: [Angstrom] lattice points up to this length are used
    Returns:
        (M, standout, heights): the rotation (the run's lattice is
        ``M @ basis``); the mean map height at the rotated lattice points
        over that at the points of the same lattice 6% larger and smaller
        (about 1 when the lattice is not in the map); and the mean height
        at the lattice points after and before the rotation
    """
    import jax.numpy as jnp

    reach = min(float(extent), (g.shape[0] // 2 - 4) * voxel)
    pts, r = _lattice_points(basis, reach)
    if len(pts) < 6:
        raise ValueError("Too few lattice points inside the map to place the lattice.")
    pad = ROTATION_POINTS - len(pts)
    pts_p = np.pad(pts, ((0, pad), (0, 0))).astype(np.float32)

    def weights(limit):
        w = np.pad((r <= limit).astype(np.float32), (0, pad))
        return w if w.sum() >= 6 else np.pad(np.ones(len(r), np.float32), (0, pad))

    key = float(span_deg)
    if key not in _ROTATION_GRIDS:
        _ROTATION_GRIDS[key] = [jnp.asarray(G) for G in _rotation_grids(span_deg)]
    M, after, before, off = _rotation_search_fn()(
        g,
        jnp.asarray(pts_p),
        jnp.asarray(weights(100.0)),
        jnp.asarray(weights(200.0)),
        jnp.asarray(np.pad(np.ones(len(r), np.float32), (0, pad))),
        jnp.float32(voxel),
        tuple(_ROTATION_GRIDS[key]),
    )
    standout = float(after) / max(float(off), 1e-30)
    return np.asarray(M, dtype=float), standout, (float(after), float(before))


def place_lattice(
    merged,
    instrument,
    basis,
    frames=None,
    rotations=None,
    d_min=3.0,
    grid=768,
    min_standout=MIN_STANDOUT,
):
    """The lattice of some frames, given the lattice of the same crystal
    from other frames: turned onto this map, then refined on its events.

    A run of a scan holds the same crystal as the run before it, turned by
    a little more or less than the goniometer says.  Its lattice then needs
    no search of its own: the known basis is turned onto the run's
    direct-space map (``rotation_from_map``) and refined on the run's
    heaviest reciprocal-space voxels, as the basis of a full search is.
    That is a histogram, three transforms and two compiled calls, against
    the peak search, basis selection and centring test of ``find_cell``.

    Args:
        merged, instrument, frames, rotations, d_min, grid: as for ``find_cell``
        basis: (3, 3) direct basis of the crystal from other frames [Angstrom]
        min_standout: least ratio of the map at the lattice points to the
            map off them for the lattice to count as found
    Returns:
        (basis (3, 3) of these frames, standout)
    Raises:
        ValueError: the lattice does not stand out of this map
    """
    counts, q_max, _n = reciprocal_histogram(
        merged, instrument, d_min, grid, frames=frames, rotations=rotations
    )
    voxel = 1.0 / (2.0 * q_max)
    density = bragg_excess(counts)
    g = direct_space_map(density, voxel, to_host=False)
    M, standout, _heights = rotation_from_map(g, voxel, basis)
    if not standout >= min_standout:
        raise ValueError(
            f"The lattice does not stand out of this map (ratio {standout:.2f})."
        )
    q_pts, wts = heavy_voxels(density, q_max)
    A, _before, _after = refine_basis(
        M @ np.asarray(basis, dtype=float), q_pts, wts, extent=330.0
    )
    return A, standout


_ROTATION_GRIDS = {}


@dataclass
class RunAlignment:
    """Result of ``align_runs``."""

    rotations: np.ndarray  # (n_images, 3, 3) corrected goniometer rotations
    corrections: list  # per run: rotation applied in the nominal sample frame
    angles: list  # [degree] size of each correction
    aligned: list  # per run: False where the run's lattice could not be related
    cells: list  # per run: reduced cell found from that run alone
    axis: (
        np.ndarray | None
    )  # lab-frame axis of the run-to-run rotations, if they share one
    axis_nominal: np.ndarray | None
    axis_tilt: float | None  # [degree] between the two


def align_runs(
    merged,
    instrument,
    d_min=3.0,
    grid=768,
    x_min=12.0,
    log=None,
    wavelength=None,
    min_z=8.0,
):
    """Goniometer corrections from the data, with no cell and no model of
    the goniometer.

    Combining runs needs the rotation between them, and a goniometer whose
    axes are a few degrees off spoils that (the lattices of the runs no
    longer coincide and the pooled cell search blurs).  But each run on its
    own gives the lattice in its own nominal sample frame.  The same crystal
    was measured throughout, so the rotation that carries the lattice of the
    first run onto the lattice of run r is the error of run r's rotation
    relative to the first.  The lattices may come out in equivalent bases;
    the integer change of basis is found first, which works while the error
    is small against the angles between lattice vectors.

    Args:
        merged: images file with pixel-sorted events, goniometer angles and
            ``file_offsets`` (first image of each run)
        instrument: instrument name
        d_min, grid, x_min: as for ``find_cell``, applied to single runs
        log: optional callable for progress lines
        wavelength: [Angstrom] (lam_min, lam_max) for Laue data; each run's
            lattice then comes from ``find_cell`` in Laue mode
        min_z: [-] for Laue data, a run's lattice is only used if its ladder
            score stands this many standard deviations above random
            orientations
    Returns:
        RunAlignment.  ``rotations`` goes to ``find_cell(rotations=...)``.
        When the run-to-run rotations share one axis, it is reported with
        its tilt from the nominal axis: a goniometer calibration.
    """
    say = log or (lambda *_: None)
    with h5py.File(merged, "r") as f:
        n_img = f["images"].shape[0]
        offsets = f["file_offsets"][()].tolist() if "file_offsets" in f else [0]
        r_nom = Goniometer.from_h5_file(f).rotation
    if r_nom.ndim == 2:
        r_nom = np.broadcast_to(r_nom, (n_img, 3, 3))
    r_nom = np.array(r_nom, dtype=float)
    bounds = [*offsets, n_img]
    runs = [range(bounds[r], bounds[r + 1]) for r in range(len(offsets))]
    if wavelength is None:
        prefetch_events(merged)  # every run and then all of them: read once

    bases, cells = [], []
    known = None  # the first lattice found: later runs are placed with it
    for r, frames in enumerate(runs):
        if known is not None:
            try:
                A, _standout = place_lattice(
                    merged, instrument, known, frames=frames, d_min=d_min, grid=grid
                )
                bases.append(A)
                cells.append(tuple(cell_of(A)))
                continue
            except ValueError:
                pass  # not where the goniometer says: search this run in full
        try:
            found = find_cell(
                merged,
                instrument,
                d_min=d_min,
                grid=grid,
                x_min=x_min,
                frames=frames,
                wavelength=wavelength,
            )
            if (
                wavelength is not None
                and found.diagnostics.get("ladder_z", 0.0) < min_z
            ):
                raise ValueError("no lattice stands out in this run")
            bases.append(found.basis)
            cells.append(found.cell)
            if wavelength is None and known is None:
                known = found.basis
        except ValueError:
            bases.append(None)
            cells.append(None)
    first = next((r for r, b in enumerate(bases) if b is not None), None)
    if first is None:
        raise ValueError("No run gave a lattice on its own.")
    corrections, aligned = [], []
    for r, basis in enumerate(bases):
        ok, M = basis is not None, np.eye(3)
        if ok and r != first:
            if wavelength is None:
                M, ok = relate_lattices(basis, bases[first])
            else:
                # In Laue mode the scale of a single run is only good to a
                # few percent: compare the lattices at equal volume.
                same = basis * (
                    abs(np.linalg.det(bases[first])) / abs(np.linalg.det(basis))
                ) ** (1.0 / 3.0)
                M, ok = relate_lattices(same, bases[first], tol=0.1)
        corrections.append(M)
        aligned.append(bool(ok))
        say(
            f"run {r}: "
            + (
                f"correction {_rotation_angle(M):.2f} deg"
                if ok
                else "not aligned (its lattice does not match the first run's)"
            )
        )
    rotations = r_nom.copy()
    for r, frames in enumerate(runs):
        for i in frames:
            rotations[i] = r_nom[i] @ corrections[r]

    # Do the corrected run-to-run rotations share one axis?  (lab frame)
    def rel_axes(rot):
        out = []
        for r in range(len(runs)):
            if r == first or not aligned[r]:
                continue
            rel = rot[runs[r][0]] @ rot[runs[first][0]].T
            v = np.array(
                [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
            )
            if np.linalg.norm(v) > 0.03:  # more than about a degree apart
                out.append(v / np.linalg.norm(v))
        return np.array(out)

    axis = axis_nom = tilt = None
    ax, ax_n = rel_axes(rotations), rel_axes(r_nom)
    if len(ax) >= 2 and len(ax) == len(ax_n):
        ax = ax * np.sign(np.sum(ax * ax_n, axis=1))[:, None]  # same sense as nominal
        mean, mean_n = ax.mean(0), ax_n.mean(0)
        mean, mean_n = mean / np.linalg.norm(mean), mean_n / np.linalg.norm(mean_n)
        scatter = np.degrees(np.arccos(np.clip(ax @ mean, -1, 1)))
        scatter_n = np.degrees(np.arccos(np.clip(ax_n @ mean_n, -1, 1)))
        if scatter.max() < 0.5 and scatter_n.max() < 0.5:
            axis, axis_nom = mean, mean_n
            tilt = float(np.degrees(np.arccos(np.clip(mean @ mean_n, -1, 1))))
            say(
                f"the runs rotate about one axis, [{mean[0]:+.3f} {mean[1]:+.3f} {mean[2]:+.3f}] "
                f"in the lab frame, {tilt:.2f} deg from the nominal one"
            )
    if axis is not None and not all(aligned):
        # A run that gave no lattice of its own is placed with the axis the
        # other runs share, turned by its nominal angle from the first run.
        from scipy.spatial.transform import Rotation

        i0 = runs[first][0]
        for r, frames in enumerate(runs):
            if aligned[r]:
                continue
            rel = r_nom[frames[0]] @ r_nom[i0].T
            v = np.array(
                [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
            )
            theta = np.radians(_rotation_angle(rel)) * np.sign(v @ axis_nom)
            fixed = Rotation.from_rotvec(theta * axis).as_matrix() @ r_nom[i0]
            corrections[r] = r_nom[frames[0]].T @ fixed
            for i in frames:
                rotations[i] = r_nom[i] @ corrections[r]
            say(
                f"run {r}: placed with the common axis ({_rotation_angle(corrections[r]):.2f} deg)"
            )
    return RunAlignment(
        rotations=rotations,
        corrections=corrections,
        angles=[_rotation_angle(M) for M in corrections],
        aligned=aligned,
        cells=cells,
        axis=axis,
        axis_nominal=axis_nom,
        axis_tilt=tilt,
    )


def ladder_scale(basis, obs, n_zones=60, span=0.25, steps=101):
    """The ladder objective as a function of the lattice's overall scale.

    Returns:
        (scale factors (steps,), scores (steps,)); the lattice is
        ``factor * basis``
    """
    import jax.numpy as jnp

    X, zw, _uvw = _ladder_vectors(basis, n_zones)
    factors = np.linspace(1.0 - span, 1.0 + span, steps)
    scores = _ladder_fns()["scaled"](
        jnp.asarray(factors, jnp.float32),
        jnp.asarray(X, jnp.float32),
        jnp.asarray(zw, jnp.float32),
        *_padded_obs(obs),
    )
    return factors, np.asarray(scores)


def indexed_share(basis, obs, turn=None, tol=0.08, samples=81):
    """Share of the count-bin weight that the full lattice indexes.

    A bin is indexed if, for some |q| in its interval, the scattering vector
    lies within ``tol`` of a reciprocal lattice point in every index.  The
    ladder objective looks at low-order lattice vectors only and has false
    maxima a few degrees from the truth; this test uses the whole lattice,
    and a wrong orientation falls to the chance level.

    Args:
        turn: optional (3, 3) rotation applied to the lattice
    Returns:
        share [-] between 0 and 1
    """
    A = np.asarray(basis, dtype=float) if turn is None else np.asarray(turn) @ basis
    w = obs["weights"]
    t = np.linspace(0.0, 1.0, samples)[None, :]
    q = obs["q_lo"][:, None] + t * (obs["q_hi"] - obs["q_lo"])[:, None]
    h = (obs["dirs"] @ A)[:, None, :] * q[:, :, None]
    miss = np.abs(h - np.rint(h)).max(axis=2).min(axis=1)
    return float((w * (miss < tol)).sum() / w.sum())


def laue_scale(
    basis, obs, span=0.15, steps=61, tol=0.05, max_bins=6000, min_contrast=0.25
):
    """Overall scale of a lattice from Laue count bins, where they hold it.

    Directions fix the shape of a lattice but not its size; the size is in
    the band limits only.  A bin whose |q| interval is shorter than the
    spacing of lattice points along its ray is indexed at some scales and
    not at others, so the share of bins the full lattice indexes
    (``indexed_share``) has a maximum at the right scale.  How clear that
    maximum is depends on the band: clear for a band of 3.0 to 4.3 Angstrom,
    absent for one spanning an octave, where every ray has a lattice point
    inside every interval.

    Returns:
        (factor, contrast, determined): the lattice is ``factor * basis``;
        ``contrast`` is (max - min) / max of the share over the scan;
        ``determined`` says whether it reaches ``min_contrast`` (otherwise
        the factor is 1)
    """
    top = np.argsort(-obs["weights"])[:max_bins]
    import jax.numpy as jnp

    sub = {k: v[top] for k, v in obs.items()}
    factors = np.linspace(1.0 - span, 1.0 + span, steps)
    dirs, q_lo, q_hi, w = _padded_obs(sub, _bucket(max_bins))
    share = np.asarray(
        _ladder_fns()["shares"](
            jnp.asarray(factors, jnp.float32),
            jnp.asarray(basis, jnp.float32),
            dirs,
            q_lo,
            q_hi,
            w,
            jnp.float32(tol),
            jnp.linspace(0.0, 1.0, 81, dtype=jnp.float32),
        ),
        dtype=float,
    )
    contrast = float((share.max() - share.min()) / max(share.max(), 1e-12))
    if contrast < min_contrast:
        return 1.0, contrast, False
    # middle of the plateau: steadier than the highest point of a flat top
    high = factors[share >= share.max() - 0.25 * (share.max() - share.min())]
    return float(0.5 * (high.min() + high.max())), contrast, True


def refine_run_rotations(
    merged,
    instrument,
    basis,
    wavelength,
    rotations=None,
    d_min=3.0,
    n_zones=60,
    span_deg=3.0,
    max_bins=8192,
    log=None,
    runs=None,
):
    """Orientation of every run against one shared lattice, for Laue data.

    The lattices of single runs (``align_runs``) give the rotation between
    runs to about a degree.  With the cell fixed, a run has only its
    orientation left to determine, and the ladder objective pins that down
    much better: for every run the lattice is turned by a small rotation
    that maximises the band objective on that run's count bins (a grid over
    +-``span_deg`` and a gradient polish propose; the share of bins the full
    lattice indexes, ``indexed_share``, accepts or rejects).  The result
    is a correction of each run's rotation, in the same sense as
    ``align_runs``, which ``goniometer_angles_for`` turns into motor angles.

    Args:
        merged: images file with goniometer angles and ``file_offsets``
        basis: (3, 3) shared direct basis, columns [Angstrom], sample frame
        wavelength: [Angstrom] (lam_min, lam_max)
        rotations: (n_images, 3, 3) current rotations; default the nominal ones
        span_deg: [degree] half-width of the search around each run's
            current orientation
        max_bins: count bins used per run (the most significant)
        runs: optional run indices to refine; the others are left alone
        runs: optional run indices to refine; the others are left alone
    Returns:
        (rotations (n_images, 3, 3), angles [degree] per run, per run the
        score before and after and the share of bins indexed before and
        after (n_runs, 4))
    """
    import jax.numpy as jnp
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation

    say = log or (lambda *_: None)
    with h5py.File(merged, "r") as f:
        n_img = f["images"].shape[0]
        offsets = f["file_offsets"][()].tolist() if "file_offsets" in f else [0]
        r_nom = Goniometer.from_h5_file(f).rotation
    if r_nom.ndim == 2:
        r_nom = np.broadcast_to(r_nom, (n_img, 3, 3))
    rot = np.array(r_nom if rotations is None else rotations, dtype=float)
    bounds = [*offsets, n_img]
    _X, zw, uvw = _ladder_vectors(basis, n_zones)
    fns = _ladder_fns()
    lattice = (
        jnp.asarray(basis, jnp.float32),
        jnp.asarray(uvw, jnp.float32),
        jnp.asarray(zw, jnp.float32),
    )
    steps = np.arange(-span_deg, span_deg + 0.01, 1.0)
    G = jnp.asarray(
        np.radians([(a, b, c) for a in steps for b in steps for c in steps]),
        jnp.float32,
    )
    n_runs = len(offsets)
    angles = [0.0] * n_runs
    gains = [(np.nan, np.nan, np.nan, np.nan)] * n_runs
    # every run's bins side by side, so that all runs are refined in one call
    size = _bucket(max_bins)
    todo, stack = [], []
    for r in range(n_runs):
        if runs is not None and r not in runs:
            continue
        try:
            obs = laue_observations(
                merged,
                instrument,
                wavelength,
                d_min,
                frames=range(bounds[r], bounds[r + 1]),
                rotations=rot,
                max_bins=max_bins,
            )
        except ValueError:
            continue
        todo.append(r)
        stack.append(
            [
                np.pad(
                    obs[k],
                    [(0, size - len(obs["weights"]))] + [(0, 0)] * (obs[k].ndim - 1),
                )
                for k in ("dirs", "q_lo", "q_hi", "weights")
            ]
        )
    out = rot.copy()
    if not todo:
        return out, angles, np.array(gains)
    slots = -(-len(todo) // 8) * 8  # padded with empty runs: few compiled shapes
    data = tuple(
        jnp.asarray(
            np.concatenate(
                [
                    np.stack([run[k] for run in stack]),
                    np.zeros((slots - len(todo), *stack[0][k].shape)),
                ]
            ),
            jnp.float32,
        )
        for k in range(4)
    )
    # Two proposals per run, the nearest maximum and the best of the grid; the
    # share of bins the full lattice indexes decides between them and
    # staying put (the objective alone has false maxima).
    coarse = np.asarray(fns["runs_grid"](G, *lattice, *data))
    starts = np.zeros((slots, 2, 3), np.float32)
    starts[:, 1] = np.asarray(G)[np.argmax(coarse, axis=1)]
    # All runs and both starts are independent problems; they are polished
    # together, as one sum, so that every step is a single call.
    last = {}

    def f(x):
        v, g = fns["runs_grad"](
            jnp.asarray(x.reshape(slots, 2, 3), jnp.float32), *lattice, *data
        )
        last["x"], last["v"] = x.copy(), np.asarray(v, dtype=float)
        return float(last["v"].sum()), np.asarray(g, dtype=np.float64).ravel()

    res = minimize(
        f,
        starts.ravel().astype(float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 300},
    )
    if not np.array_equal(last["x"], res.x):
        f(res.x)
    polished, value = res.x.reshape(slots, 2, 3), -last["v"]
    trial = np.concatenate([np.zeros((slots, 1, 3)), polished], axis=1)  # (slots, 3, 3)
    turn = (
        Rotation.from_rotvec(trial.reshape(-1, 3)).as_matrix().reshape(slots, 3, 3, 3)
    )
    share = np.asarray(
        fns["runs_share"](
            jnp.asarray(turn, jnp.float32),
            lattice[0],
            *data,
            jnp.float32(0.08),
            jnp.linspace(0.0, 1.0, 81, dtype=jnp.float32),
        ),
        dtype=float,
    )
    before = np.asarray(
        fns["runs_value"](jnp.zeros((slots, 3), jnp.float32), *lattice, *data)
    )
    for k, r in enumerate(todo):
        delta, after, best = np.zeros(3), float(before[k]), share[k, 0]
        for c in (1, 2):
            if share[k, c] > best:
                delta, after, best = trial[k, c], float(value[k, c - 1]), share[k, c]
        M = Rotation.from_rotvec(delta).as_matrix()
        for i in range(bounds[r], bounds[r + 1]):
            out[i] = rot[i] @ M
        angles[r] = float(np.degrees(np.linalg.norm(delta)))
        gains[r] = (float(before[k]), after, float(share[k, 0]), float(best))
        say(
            f"run {r}: turned by {angles[r]:.2f} deg, score {1e3 * before[k]:.2f} -> {1e3 * after:.2f}, "
            f"bins indexed {100 * share[k, 0]:.0f}% -> {100 * best:.0f}%"
        )
    return out, angles, np.array(gains)


def has_events(merged):
    """Whether an images file carries time-of-flight events."""
    try:
        with h5py.File(merged, "r") as f:
            first = f["images"][0]
        with EventStore(merged) as store:
            store.image_events(0, first)
    except (KeyError, OSError, ValueError, IndexError):
        return False
    return True


def search_detector_shift(
    merged, instrument, wavelength, radial=0.0, axial=None, step=0.010, log=None, **kw
):
    """Translation of the detector against the sample from the lattice score.

    The cell search needs pixel directions good to well under a degree.  A
    sample 10 mm from the nominal centre turns them by 1.5 degrees at 0.4 m,
    and the lattice is lost.  The score of the best lattice
    (``find_cell(...).diagnostics["ladder_score"]``) falls off with the
    error, so it is scanned: a grid of ``step`` in x and z and half of it in
    y, then two rounds of half steps around the best.

    Args:
        radial, axial: [-] as for ``scaled_detectors``
        step: [m] grid step
        kw: passed to ``find_cell``
    Returns:
        (shift [m] (3,), score, {shift: score})
    """
    say = log or (lambda *_: None)
    kw.setdefault("grid", 384)  # the Laue settings of ``determine_cell``
    kw.setdefault("x_min", 35.0)

    def score(shift):
        with scaled_detectors(instrument, radial, axial, shift=shift):
            try:
                d = find_cell(
                    merged, instrument, wavelength=wavelength, **kw
                ).diagnostics
            except ValueError:
                return 0.0
        say(
            f"shift [mm] {np.round(1e3 * np.array(shift), 1).tolist()}: "
            f"score {1e3 * d['ladder_score']:.1f} (z {d['ladder_z']:.0f})"
        )
        return d["ladder_score"] if d["ladder_z"] >= 8 else 0.0

    tried = {}
    for x in (-step, 0.0, step):
        for y in (0.0, 0.5 * step):
            for z in (-step, 0.0, step):
                tried[(x, y, z)] = score((x, y, z))
    best = max(tried, key=tried.get)
    for h in (0.5 * step, 0.25 * step):
        for axis in range(3):
            for sign in (-1.0, 1.0):
                t = list(best)
                t[axis] += sign * h
                t = tuple(round(v, 5) for v in t)
                if t not in tried:
                    tried[t] = score(t)
        best = max(tried, key=tried.get)
    return np.array(best), tried[best], tried


def determine_cell(
    merged,
    instrument,
    wavelength=None,
    rounds=3,
    d_min=3.0,
    grid=None,
    x_min=None,
    volume=None,
    length=None,
    log=None,
    runs=None,
):
    """Cell and per-run rotations with nothing given: the whole chain.

    ``runs`` restricts the Laue chain to those run indices (one run gives a
    cell without any goniometer, if it has enough reflections).

    With events (``wavelength`` None): ``align_runs`` for the rotation
    errors between runs, then ``find_cell`` on all runs.  Without
    (``wavelength`` the band): ``find_cell`` in Laue mode alternated with
    ``refine_run_rotations`` for ``rounds`` rounds, starting from the logged
    goniometer angles.

    Returns:
        (BlindCell, rotations (n_images, 3, 3))
    """
    say = log or (lambda *_: None)
    if wavelength is None:
        kw = {"d_min": d_min, "grid": grid or 768, "x_min": x_min or 12.0}
        runs = align_runs(merged, instrument, log=log, **kw)
        return find_cell(
            merged, instrument, rotations=runs.rotations, log=log, **kw
        ), runs.rotations
    kw = {
        "d_min": d_min,
        "grid": grid or 384,
        "x_min": x_min or 35.0,
        "wavelength": wavelength,
        "volume": volume,
        "length": length,
    }
    frames = None
    if runs is not None:
        with h5py.File(merged, "r") as f:
            n_img = f["images"].shape[0]
            offsets = f["file_offsets"][()].tolist() if "file_offsets" in f else [0]
        bounds = [*offsets, n_img]
        frames = [i for r in runs for i in range(bounds[r], bounds[r + 1])]
    frames = None
    if runs is not None:
        with h5py.File(merged, "r") as f:
            n_img = f["images"].shape[0]
            offsets = f["file_offsets"][()].tolist() if "file_offsets" in f else [0]
        bounds = [*offsets, n_img]
        frames = [i for r in runs for i in range(bounds[r], bounds[r + 1])]
    rotations, found, volumes = None, None, []
    for k in range(rounds + 1):
        found = find_cell(merged, instrument, rotations=rotations, frames=frames, **kw)
        d = found.diagnostics
        volumes.append(abs(np.linalg.det(found.basis)))
        say(
            f"round {k}: "
            + " ".join(f"{v:.2f}" for v in found.conventional_cell)
            + f"  {found.centring}, {found.lattice_group}; score {1e3 * d['ladder_score']:.1f}"
            f" (z {d['ladder_z']:.0f}); scale from the {d['scale_source']}"
        )
        if k == rounds or (runs is not None and len(runs) == 1):
            break  # one run has nothing to align
        rotations, angles, stats = refine_run_rotations(
            merged,
            instrument,
            found.basis,
            wavelength,
            rotations=rotations,
            d_min=d_min,
            runs=runs,
        )
        say(
            "   runs turned by [deg]: "
            + " ".join(f"{a:.2f}" for a in angles)
            + f";  bins indexed {100 * np.nanmedian(stats[:, 2]):.0f}% -> "
            f"{100 * np.nanmedian(stats[:, 3]):.0f}%"
        )
    if not found.diagnostics["scale_determined"] and len(volumes) > 2:
        # No scale in the data: hold the median volume of the rounds.
        later = volumes[1:]
        factor = (np.median(later) / volumes[-1]) ** (1.0 / 3.0)
        spread = (max(later) / min(later)) ** (1.0 / 3.0) - 1.0
        say(
            f"the band limits do not fix the scale: median volume of the rounds taken, "
            f"lengths spread {100 * spread:.0f}% between rounds"
        )
        diagnostics = dict(found.diagnostics, scale_spread=float(spread))
        found = BlindCell(
            diagnostics=diagnostics, **describe_lattice(factor * found.basis)
        )
    if rotations is None:
        with h5py.File(merged, "r") as f:
            rotations = np.array(Goniometer.from_h5_file(f).rotation, dtype=float)
    return found, rotations


def goniometer_angles_for(rotations, axes, start):
    """Motor angles that reproduce the given rotations.

    The goniometer has three axes, so any rotation can be written as three
    angles about them; they are found numerically from the nominal angles.
    This is how a correction measured as a rotation is handed to code that
    reads goniometer angles.

    Args:
        rotations: (n, 3, 3) target rotations
        axes: goniometer axes as stored with the images (direction and sense)
        start: (n, 3) nominal angles [degree]
    Returns:
        (angles [degree] (n, 3), largest remaining misfit [degree])
    """
    from scipy.optimize import least_squares

    from subhkl.instrument.goniometer import calc_goniometer_rotation_matrix

    rotations, start = (
        np.asarray(rotations, dtype=float),
        np.asarray(start, dtype=float),
    )
    out = np.array(start, dtype=float)
    worst = 0.0
    cache = {}
    for i in range(len(rotations)):
        key = (rotations[i].round(9).tobytes(), start[i].round(9).tobytes())
        if key not in cache:

            def resid(a, target=rotations[i]):
                return (calc_goniometer_rotation_matrix(axes, a) - target).ravel()

            fit = least_squares(resid, start[i], xtol=1e-12, ftol=1e-14, gtol=1e-14)
            got = calc_goniometer_rotation_matrix(axes, fit.x)
            cache[key] = (fit.x, _rotation_angle(got @ rotations[i].T))
        out[i], miss = cache[key]
        worst = max(worst, miss)
    return out, worst


def write_aligned_images(merged, rotations, out):
    """An images file that links all data of ``merged`` and carries
    goniometer angles reproducing ``rotations`` (from ``align_runs``), so
    that every later step (cell search, refinement, prediction,
    integration) starts from the corrected rotations.

    Returns:
        largest misfit [degree] between the rotations asked for and those
        the written angles give
    """
    import os

    merged = os.path.abspath(merged)
    with h5py.File(merged, "r") as src:
        axes = src["goniometer/axes"][()]
        nominal = np.atleast_2d(src["goniometer/angles"][()])
        angles, worst = goniometer_angles_for(rotations, axes, nominal)
        with h5py.File(out, "w") as dst:
            for key in src:
                if key != "goniometer":
                    dst[key] = h5py.ExternalLink(merged, "/" + key)
            g = dst.create_group("goniometer")
            for key in src["goniometer"]:
                g[key] = angles if key == "angles" else src["goniometer"][key][()]
            g["angles_nominal"] = nominal
            for k, v in src.attrs.items():
                dst.attrs[k] = v
    return worst


def write_seed(found, merged, instrument, out):
    """Store a ``BlindCell`` as a solve-style file without point symmetry.

    The file carries the cell and orientation of ``found.setting_basis``
    (``sample/U``, ``sample/B``), the space group ``found.p1_symbol``, the
    wavelength band read off the events, the goniometer of the images
    file, and under ``blind/`` the basis and the lattice rotations in that
    indexing.  It seeds ``solve --refinement band --bootstrap``.
    """
    UB = np.linalg.inv(found.setting_basis).T  # q_sample = UB h
    U, B = np.linalg.qr(UB)
    sign = np.sign(np.diag(B))
    U, B = U * sign, (B.T * sign).T
    band = wavelength_band(merged, instrument)
    with h5py.File(merged, "r") as fm, h5py.File(out, "w") as f:
        f.attrs["instrument"] = instrument
        f.attrs["source"] = str(merged)
        for name, value in zip(
            ("a", "b", "c", "alpha", "beta", "gamma"), cell_of(found.setting_basis)
        ):
            f[f"sample/{name}"] = float(value)
        f["sample/space_group"] = np.bytes_(found.p1_symbol.encode())
        f["sample/U"] = U
        f["sample/B"] = B
        f["instrument/wavelength"] = np.array(band)
        for key in (
            "goniometer/axes",
            "goniometer/angles",
            "goniometer/names",
            "bank_ids",
            "files",
            "file_offsets",
        ):
            if key in fm:
                fm.copy(fm[key], f, key)
        g = f.create_group("blind")
        g["direct_basis"] = found.setting_basis
        g["primitive_basis"] = found.basis
        g["lattice_operations"] = np.array(found.setting_operations)
        g.attrs["lattice_group"] = found.lattice_group
        g.attrs["centring"] = found.centring
    return band
