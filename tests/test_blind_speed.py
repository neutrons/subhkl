"""The fast paths of the blind cell search give what the plain ones gave:
parallel event reads, batched event histograms, peak search on the device,
vectorised lattice candidates."""

import contextlib
import itertools
import types

import h5py
import numpy as np
import pytest
from scipy.ndimage import maximum_filter
from scipy.spatial.transform import Rotation

from subhkl.config import beamlines, reduction_settings
from subhkl.instrument.goniometer import Goniometer
from subhkl.io import events
from subhkl.io.events import ANGSTROM_M_PER_US, write_events
from subhkl.search import blind_cell
from subhkl.search.blind_cell import (
    candidate_lattices,
    cell_of,
    find_peaks,
    pixel_positions,
    reciprocal_histogram,
    reduce_basis,
)


def _events_file(path, n_events, seed=0):
    rng = np.random.default_rng(seed)
    tof = rng.uniform(1000.0, 16000.0, n_events).astype(np.float32)
    with h5py.File(path, "w") as f:
        write_events(f, [tof])
    return tof


def test_threaded_event_read_matches_a_direct_read(tmp_path):
    """Ranges that start and end inside chunks, several at once, with any
    number of threads, give what h5py gives."""
    path = tmp_path / "events.h5"
    tof = _events_file(path, 3_300_000)
    lo, hi = 123_457, 3_211_003  # neither on a chunk boundary
    for threads in (None, 1, 3, 32):
        with events.EventStore(path, decode_threads=threads) as store:
            assert store._fast_lzf  # the file is written as the decoder expects
            out = np.zeros(len(tof), dtype=np.float32)
            store.read_ranges(out, [(lo, hi, lo)])
            assert np.array_equal(out[lo:hi], tof[lo:hi])
            assert not out[:lo].any() and not out[hi:].any()
            # two ranges into one buffer, one of them inside a single chunk,
            # and an empty one
            pair = np.zeros(2000, dtype=np.float32)
            store.read_ranges(
                pair, [(5, 1005, 0), (2_100_000, 2_101_000, 1000), (7, 7, 0)]
            )
            assert np.array_equal(pair[:1000], tof[5:1005])
            assert np.array_equal(pair[1000:], tof[2_100_000:2_101_000])


def _tof_instrument(monkeypatch):
    panels = {}
    for bank, phi in enumerate(np.radians([40.0, 95.0, 150.0]), start=1):
        mid = np.array([0.4 * np.sin(phi), 0.02 * bank, 0.4 * np.cos(phi)])
        uhat = np.array([np.cos(phi), 0.0, -np.sin(phi)])
        vhat = np.array([0.0, 1.0, 0.0])
        panels[str(bank)] = {
            "panel": "flat",
            "center": (mid - 0.08 * uhat - 0.08 * vhat).tolist(),
            "uhat": uhat.tolist(),
            "vhat": vhat.tolist(),
            "width": 0.16,
            "height": 0.16,
            "m": 24,
            "n": 24,
            "offset": 0,
        }
    monkeypatch.setitem(beamlines, "TESTTOF", panels)
    monkeypatch.setitem(reduction_settings, "TESTTOF", {"L1": 20.0})
    return "TESTTOF"


def _tof_file(path, seed=3):
    """Two runs of three banks, a few thousand events each, uneven sizes."""
    rng = np.random.default_rng(seed)
    means = [3.0, 0.5, 9.0, 1.0, 0.2, 4.0]
    images = np.stack([rng.poisson(m, (24, 24)) for m in means]).astype(np.float32)
    tof = [
        np.sort(rng.uniform(9000.0, 21000.0, int(im.sum()))).astype(np.float32)
        for im in images
    ]
    # events are stored sorted by (pixel, tof): any order within a pixel will do
    with h5py.File(path, "w") as f:
        f["images"] = images
        f["bank_ids"] = [1, 2, 3, 1, 2, 3]
        f["file_offsets"] = [0, 3]
        f["goniometer/axes"] = np.array([[0.0, 1.0, 0.0, 1.0]])
        f["goniometer/angles"] = np.array([[0.0]] * 3 + [[35.0]] * 3)
        f["goniometer/names"] = [b"omega"]
        write_events(f, tof, l1=20.0)
    return images, tof


def _direct_histogram(path, instrument, images, tof, d_min, n, frames, rot):
    q_max = 1.0 / d_min
    grid = np.zeros((n, n, n))
    for i in frames:
        with h5py.File(path, "r") as f:
            bank = int(f["bank_ids"][i])
        pos = pixel_positions(instrument, bank, images[i].shape).astype(np.float64)
        pix = np.repeat(np.arange(images[i].size), images[i].astype(int).ravel())
        xyz = pos[pix]
        l2 = np.linalg.norm(xyz, axis=1)
        lam = ANGSTROM_M_PER_US * tof[i].astype(np.float64) / (20.0 + l2)
        q = (xyz / l2[:, None] - [0.0, 0.0, 1.0]) / lam[:, None] @ rot[i]
        idx = np.floor((q + q_max) * (n / (2.0 * q_max))).astype(int)
        ok = np.all((idx >= 0) & (idx < n), axis=1)
        np.add.at(grid, tuple(idx[ok].T), 1.0)
    return grid


def test_event_histogram_in_batches_matches_a_direct_binning(tmp_path, monkeypatch):
    """Whatever the batching (several images to a batch, one image larger
    than a batch, a run on its own), every event lands in its voxel."""
    instrument = _tof_instrument(monkeypatch)
    path = tmp_path / "tof.h5"
    images, tof = _tof_file(path)
    with h5py.File(path, "r") as f:
        rot = np.array(Goniometer.from_h5_file(f).rotation, dtype=float)
    reads = []
    real = events.EventStore.read_ranges
    monkeypatch.setattr(
        events.EventStore,
        "read_ranges",
        lambda self, out, ranges: (reads.append(list(ranges)), real(self, out, ranges))[
            1
        ],
    )
    blind_cell.clear_reductions()
    for pad, per_batch in ((1 << 25, 64), (2048, 2), (1024, 64)):
        monkeypatch.setattr(blind_cell, "EVENT_PAD", pad)
        monkeypatch.setattr(blind_cell, "EVENT_IMAGES", per_batch)
        for frames in (None, [3, 4, 5], [0, 2, 5]):
            use = range(6) if frames is None else frames
            want = _direct_histogram(path, instrument, images, tof, 1.2, 48, use, rot)
            grid, q_max, n_events = reciprocal_histogram(
                path, instrument, 1.2, 48, frames=frames
            )
            got = np.asarray(grid, dtype=float)
            assert q_max == 1.0 / 1.2
            assert n_events == sum(len(tof[i]) for i in use)
            # single against double precision moves a handful of events
            # across a voxel face
            assert abs(got.sum() - want.sum()) <= 3
            assert np.abs(got - want).sum() <= 0.004 * want.sum() + 4
    # the events were read once and kept for the later calls
    assert len(reads) == 1
    turned = rot @ Rotation.from_euler("y", 20, degrees=True).as_matrix()
    want = _direct_histogram(path, instrument, images, tof, 1.2, 48, range(6), turned)
    got = np.asarray(
        reciprocal_histogram(path, instrument, 1.2, 48, rotations=turned)[0]
    )
    assert np.abs(got - want).sum() <= 0.004 * want.sum() + 4
    blind_cell.clear_reductions()
    reciprocal_histogram(path, instrument, 1.2, 48, frames=[1])
    assert len(reads) == 2


def test_peak_search_matches_a_plain_search():
    rng = np.random.default_rng(11)
    n, voxel = 40, 1.5
    g = rng.random((n, n, n)).astype(np.float32) * 0.05
    ax = np.arange(n)
    planted = rng.uniform(4, n - 4, (25, 3))
    for k, p in enumerate(planted):
        r2 = (
            (ax[:, None, None] - p[0]) ** 2
            + (ax[None, :, None] - p[1]) ** 2
            + (ax[None, None, :] - p[2]) ** 2
        )
        g += (1.0 + 0.1 * k) * np.exp(-r2 / 3.0).astype(np.float32)
    pos, height = find_peaks(g, voxel, x_min=6.0, n_keep=40)

    c = n // 2
    r2 = (
        ((ax - c) * voxel)[:, None, None] ** 2
        + ((ax - c) * voxel)[None, :, None] ** 2
        + ((ax - c) * voxel)[None, None, :] ** 2
    )
    x_max = 0.5 * n * voxel - 3 * voxel
    is_max = (
        (g == maximum_filter(g, size=5, mode="wrap")) & (r2 > 36.0) & (r2 < x_max**2)
    )
    want_h = np.sort(g[is_max])[::-1][:40]
    assert np.allclose(height, want_h)
    assert np.all(np.diff(height) <= 0)
    # each refined position lies within a voxel of its grid maximum
    idx = np.argwhere(is_max)
    for p, h in zip(pos[:10], height[:10]):
        near = idx[np.isclose(g[is_max], h)][0]
        assert np.abs(p / voxel + c - near).max() <= 0.5 + 1e-6
    # and next to a planted centre for the strongest ones
    d = np.linalg.norm(pos[:5, None, :] / voxel + c - planted[None, :, :], axis=2).min(
        axis=1
    )
    assert d.max() < 0.6


def _candidates_one_by_one(pos, height, n_peaks, n_fit, tol, min_length):
    """The plain loop the vectorised version replaced."""
    keep = [i for i in range(len(pos)) if tuple(pos[i]) > tuple(-pos[i])]
    pos, height = pos[keep], height[keep]
    top, fit_p, fit_h = pos[:n_peaks], pos[:n_fit], height[:n_fit]
    found = []
    for i, j, k in itertools.combinations(range(len(top)), 3):
        A = np.stack([top[i], top[j], top[k]], 1)
        if abs(np.linalg.det(A)) < 0.15 * np.prod(np.linalg.norm(A, axis=0)):
            continue
        good = None
        for _ in range(2):
            c = np.linalg.solve(A, fit_p.T).T
            nint = np.rint(c)
            good = (np.abs(c - nint).max(axis=1) < tol) & (np.abs(nint).sum(axis=1) > 0)
            if good.sum() < 4:
                break
            N, X, W = nint[good].T, fit_p[good].T, fit_h[good]
            M = (N * W) @ N.T
            if abs(np.linalg.det(M)) < 1e-9:
                break
            A = (X * W) @ N.T @ np.linalg.inv(M)
        if good is None or good.sum() < 4:
            continue
        A = reduce_basis(A)
        if np.linalg.norm(A, axis=0).min() < min_length:
            continue
        found.append((A, float(fit_h[good].sum() / fit_h.sum())))
    found.sort(key=lambda t: -t[1])
    unique = []
    for A, share in found:
        cell = np.array(cell_of(A))
        same = False
        for B, _s in unique:
            other = np.array(cell_of(B))
            if np.allclose(cell[:3], other[:3], rtol=0.03) and np.allclose(
                cell[3:], other[3:], atol=2.0
            ):
                T = np.linalg.solve(B, A)
                if np.abs(T - np.rint(T)).max() < 0.15:
                    same = True
                    break
        if not same:
            unique.append((A, share))
    return unique


def test_candidate_lattices_match_the_one_by_one_search():
    """Peaks of a lattice, a few of them at half vectors, some strays: the
    vectorised search returns the lattices of the plain loop, in its order."""
    rng = np.random.default_rng(29)
    A = Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix() @ np.array(
        [[41.0, 0.0, -14.0], [0.0, 53.0, 0.0], [0.0, 0.0, 64.0]]
    )
    r = range(-2, 3)
    n = np.array([(a, b, c) for a in r for b in r for c in r if (a, b, c) != (0, 0, 0)])
    pos = n @ A.T + rng.normal(0.0, 0.25, (len(n), 3))
    pos = np.concatenate([pos, 0.5 * pos[:6], rng.uniform(-120, 120, (10, 3))])
    height = 1.0 / np.linalg.norm(pos, axis=1) + rng.uniform(0.0, 0.004, len(pos))
    order = np.argsort(-height)
    pos, height = pos[order], height[order]
    got = candidate_lattices(pos, height, n_peaks=14, n_fit=60, min_length=25.0)
    want = _candidates_one_by_one(pos, height, 14, 60, 0.15, 25.0)
    assert len(got) == len(want) > 3
    for (a, share_a), (b, share_b) in zip(got, want):
        assert np.allclose(cell_of(a), cell_of(b), rtol=1e-6, atol=1e-6)
        assert abs(share_a - share_b) < 1e-9


def test_node_counts_on_the_device_match_a_direct_count(tmp_path, monkeypatch):
    """Counts near and between reciprocal-lattice nodes, event by event in
    double precision, against the batched device version; and the answer is
    kept for the next identical question."""
    from subhkl.search import space_group
    from subhkl.search.space_group import R_IN, R_OUT, event_node_counts

    instrument = _tof_instrument(monkeypatch)
    path = tmp_path / "tof.h5"
    images, tof = _tof_file(path)
    with h5py.File(path, "r") as f:
        rot = np.array(Goniometer.from_h5_file(f).rotation, dtype=float)
        bank_ids = f["bank_ids"][()]
    basis = Rotation.from_euler(
        "xyz", [10, 25, -40], degrees=True
    ).as_matrix() @ np.diag([9.0, 11.0, 14.0])
    d_min = 1.3
    hmax = np.ceil(np.linalg.norm(basis, axis=0) / d_min).astype(int) + 1
    shape = tuple(2 * hmax + 1)
    sig, bkg, kept = np.zeros(shape), np.zeros(shape), 0
    for i in range(len(images)):
        pos = pixel_positions(instrument, int(bank_ids[i]), images[i].shape).astype(
            np.float64
        )
        xyz = pos[np.repeat(np.arange(images[i].size), images[i].astype(int).ravel())]
        l2 = np.linalg.norm(xyz, axis=1)
        lam = ANGSTROM_M_PER_US * tof[i].astype(np.float64) / (20.0 + l2)
        q = (xyz / l2[:, None] - [0.0, 0.0, 1.0]) / lam[:, None]
        q = q[np.linalg.norm(q, axis=1) <= 1.0 / d_min]
        h = q @ (rot[i] @ basis)
        node = np.rint(h).astype(int)
        dist = np.linalg.norm(h - node, axis=1)
        ok = np.all(np.abs(node) <= hmax, axis=1)
        kept += int(ok.sum())
        np.add.at(sig, tuple((node[ok & (dist < R_IN)] + hmax).T), 1.0)
        shell = ok & (dist > R_OUT[0]) & (dist < R_OUT[1])
        np.add.at(bkg, tuple((node[shell] + hmax).T), 1.0)
    ratio = R_IN**3 / (R_OUT[1] ** 3 - R_OUT[0] ** 3)
    want = sig - ratio * bkg

    blind_cell.clear_reductions()
    space_group._NODE_COUNTS.clear()
    for pad, per_batch in ((1 << 25, 64), (2048, 2)):
        monkeypatch.setattr(blind_cell, "EVENT_PAD", pad)
        monkeypatch.setattr(blind_cell, "EVENT_IMAGES", per_batch)
        space_group._NODE_COUNTS.clear()
        nodes = event_node_counts(path, instrument, basis, rot, d_min)
        assert nodes.net.shape == shape and np.array_equal(nodes.hmax, hmax)
        assert abs(nodes.events - kept) <= 3
        # single against double precision moves a few events across a sphere
        assert np.abs(nodes.net - want).sum() <= 0.01 * np.abs(want).sum() + 3
        assert not nodes.covered[tuple(hmax)]
    assert sig.sum() > 50 and bkg.sum() > 50  # the comparison is not empty

    # asked again: the same object, without touching the events
    def no_batches(*args, **kwargs):
        raise AssertionError("node counts were recomputed")

    monkeypatch.setattr(blind_cell, "event_batches", no_batches)
    assert event_node_counts(path, instrument, basis, rot, d_min) is nodes
    with pytest.raises(AssertionError):
        event_node_counts(path, instrument, basis, rot, d_min + 0.1)


def test_unique_rows_matches_numpy():
    from subhkl.search.space_group import _unique_rows

    rng = np.random.default_rng(31)
    for a in (
        rng.integers(0, 3, (500, 3)),
        rng.random((400, 6)) < 0.3,
        np.zeros((5, 2), int),
    ):
        keys, inverse = _unique_rows(a)
        want = np.unique(a, axis=0)
        assert sorted(map(tuple, keys.tolist())) == sorted(map(tuple, want.tolist()))
        assert np.array_equal(keys[inverse], a)


def test_requested_band_is_checked_against_the_events(tmp_path, monkeypatch):
    """A band reaching beyond the wavelengths the events cover is replaced
    by the measured one, with a note; a narrower one is kept; without
    events nothing is touched."""
    from subhkl.viz.blind_workflow import tof_wavelength_range

    instrument = _tof_instrument(monkeypatch)
    path = tmp_path / "tof.h5"
    _tof_file(path)  # times of flight 9000 to 21000 microseconds at 20.4 m
    measured = blind_cell.wavelength_band(path, instrument)
    assert 1.6 < measured[0] < 1.9 and 3.9 < measured[1] < 4.2

    band, note = tof_wavelength_range(path, instrument, (3.0, 5.0))
    assert band == measured and "CORRECTED" in note and "3.00-5.00" in note
    band, note = tof_wavelength_range(path, instrument, (0.5, 3.0))
    assert band == measured and note
    # inside the measured band: a deliberate narrowing
    assert tof_wavelength_range(path, instrument, (2.2, 3.5)) == ((2.2, 3.5), None)
    assert tof_wavelength_range(path, instrument, measured) == (measured, None)
    # nothing requested: the events decide
    band, note = tof_wavelength_range(path, instrument, None)
    assert band == measured and "read from the events" in note
    # no events, no file, no instrument: left alone
    plain = tmp_path / "images.h5"
    with h5py.File(plain, "w") as f:
        f["images"] = np.zeros((1, 4, 4))
    assert tof_wavelength_range(plain, instrument, (2.0, 4.0)) == ((2.0, 4.0), None)
    assert (
        tof_wavelength_range(tmp_path / "missing.h5", instrument, (2.0, 4.0))[1] is None
    )
    assert tof_wavelength_range(path, None, (2.0, 4.0)) == ((2.0, 4.0), None)


def test_pixel_grids_are_mapped_to_observations_as_by_a_plain_loop():
    """Every observation takes dev, weight and validity from the grid of its
    own (run, bank); pairs without a grid keep the fallback values."""
    from types import SimpleNamespace

    from subhkl.search.pixel_em import PixelEMClassifier

    rng = np.random.default_rng(0)
    hb = wb = 16
    runs, banks = range(5), [1, 5, 12, 33, 58]
    dev_rb = {
        (r, b): rng.random((hb, wb)) for r in runs for b in banks if (r, b) != (3, 12)
    }
    weight_rb = {k: rng.normal(size=(hb, wb)) for k in dev_rb}
    gamma = {b: (rng.random((hb, wb)) > 0.2).astype(float) for b in banks}
    em = SimpleNamespace(
        b=8, hb=hb, wb=wb, dev_rb=dev_rb, weight_rb=weight_rb, gamma_valid=gamma
    )
    for n in (0, 1, 4000):
        obs_banks = rng.choice([*banks, 99], n)  # 99: a bank without grids
        obs_runs = rng.integers(0, 6, n)  # run 5 has none either
        pr = rng.integers(0, 140, n).astype(float)  # beyond the grid: clipped
        pc = rng.integers(0, 140, n).astype(float)
        fallback_dev, fallback_w = rng.random(n), rng.random(n)
        dev, w, gv = PixelEMClassifier.map_to_observations(
            em, obs_banks, pr, pc, obs_runs, fallback_dev, fallback_w
        )
        want_dev, want_w, want_gv = fallback_dev.copy(), fallback_w.copy(), np.ones(n)
        br = np.clip((pr // 8).astype(int), 0, hb - 1)
        bc = np.clip((pc // 8).astype(int), 0, wb - 1)
        for i in range(n):
            key = (int(obs_runs[i]), int(obs_banks[i]))
            if key in dev_rb:
                want_dev[i] = dev_rb[key][br[i], bc[i]]
                want_w[i] = weight_rb[key][br[i], bc[i]]
                want_gv[i] = gamma[key[1]][br[i], bc[i]]
        assert np.array_equal(dev, want_dev)
        assert np.array_equal(w, want_w)
        assert np.array_equal(gv, want_gv)
    # nothing to map from: the fallback comes back untouched
    empty = SimpleNamespace(b=8, hb=hb, wb=wb, dev_rb={}, weight_rb={}, gamma_valid={})
    dev, w, gv = PixelEMClassifier.map_to_observations(
        empty,
        np.array([1, 5]),
        np.zeros(2),
        np.zeros(2),
        np.array([0, 0]),
        np.ones(2),
        np.ones(2),
    )
    assert np.array_equal(dev, np.ones(2)) and np.array_equal(gv, np.ones(2))


def _lattice_map(basis, n=160, voxel=1.5, width=1.5):
    """A direct-space map with a peak on every lattice point of a basis."""
    half = n // 2
    reach = np.ceil(half * voxel * np.linalg.norm(np.linalg.inv(basis), axis=1)).astype(
        int
    )
    idx = np.stack(
        [
            v.ravel()
            for v in np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing="ij")
        ],
        axis=1,
    )
    x = idx @ basis.T / voxel + half
    g = np.zeros((n, n, n), np.float32)
    near = np.arange(-3, 4)
    for dx in near:
        for dy in near:
            for dz in near:
                c = np.rint(x).astype(int) + (dx, dy, dz)
                ok = ((c >= 0) & (c < n)).all(axis=1)
                d2 = ((c[ok] - x[ok]) ** 2).sum(axis=1) * voxel**2
                np.add.at(
                    g, tuple(c[ok].T), np.exp(-0.5 * d2 / width**2).astype(np.float32)
                )
    return g


def test_known_lattice_is_turned_onto_a_map():
    """A run of the same crystal needs no cell search: its map gives the
    rotation of the known lattice, and tells a lattice that is not there."""
    from scipy.spatial.transform import Rotation

    from subhkl.search.blind_cell import MIN_STANDOUT, rotation_from_map

    basis = np.array([[31.0, -14.0, 2.0], [3.0, 27.0, -5.0], [1.0, 4.0, 43.0]]).T
    turn = Rotation.from_rotvec(np.radians([2.1, -3.3, 1.2])).as_matrix()
    g = _lattice_map(turn @ basis)
    M, standout, (after, before) = rotation_from_map(g, 1.5, basis)
    off = np.degrees(np.arccos(np.clip((np.trace(M.T @ turn) - 1) / 2, -1, 1)))
    assert off < 0.1
    assert standout > MIN_STANDOUT and after > 3 * before
    # another cell is not in this map, however it is turned
    _M, other, _h = rotation_from_map(g, 1.5, basis @ np.diag([1.13, 0.9, 1.07]))
    assert other < MIN_STANDOUT


def test_later_runs_are_placed_with_the_first_lattice(monkeypatch):
    """align_runs searches the first run in full and places the others with
    its lattice; a run where that fails is searched in full."""
    import h5py

    from subhkl.search import blind_cell

    basis = np.diag([40.0, 50.0, 60.0])
    turns = [np.eye(3), _rot(1.0), _rot(2.0), _rot(-1.5)]
    calls = {"full": [], "placed": []}

    def fake_find_cell(merged, instrument, frames=None, **_kw):
        r = frames[0] // 2
        calls["full"].append(r)
        return types.SimpleNamespace(
            basis=turns[r] @ basis,
            cell=(40.0, 50.0, 60.0, 90.0, 90.0, 90.0),
            diagnostics={},
        )

    def fake_place(merged, instrument, known, frames=None, **_kw):
        r = frames[0] // 2
        if r == 2:
            raise ValueError("does not stand out")
        calls["placed"].append(r)
        np.testing.assert_allclose(known, basis)
        return turns[r] @ basis, 9.0

    monkeypatch.setattr(blind_cell, "find_cell", fake_find_cell)
    monkeypatch.setattr(blind_cell, "place_lattice", fake_place)
    monkeypatch.setattr(blind_cell, "prefetch_events", lambda *_a, **_k: None)
    f = h5py.File("align.h5", "w", driver="core", backing_store=False)
    f["images"] = np.zeros((8, 2, 2), np.uint8)
    f["file_offsets"] = np.arange(0, 8, 2)
    monkeypatch.setattr(
        blind_cell.h5py, "File", lambda *_a, **_k: contextlib.nullcontext(f)
    )
    monkeypatch.setattr(
        blind_cell.Goniometer,
        "from_h5_file",
        lambda _f: types.SimpleNamespace(rotation=np.eye(3)),
    )
    out = blind_cell.align_runs("align.h5", "MANDI")
    assert calls == {"full": [0, 2], "placed": [1, 3]}
    assert out.aligned == [True] * 4
    np.testing.assert_allclose(out.angles, [0.0, 1.0, 2.0, 1.5], atol=1e-6)
    for r in range(4):
        np.testing.assert_allclose(out.rotations[2 * r], turns[r], atol=1e-9)


def _rot(deg):
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.radians(deg) * np.array([0.0, 0.6, 0.8])).as_matrix()
