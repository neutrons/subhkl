"""Zonal error of an indexing solution.

The orientation search and the band refinement never look at single
reflections.  They score zone axes: for a direct-lattice vector x, the count
bins whose scattering vector q satisfies x.q = integer somewhere in the
wavelength band (``scan_band.band_sum``).  The natural measure of how well a
solution describes the data is therefore taken on the same objects.

For every zone axis the solution predicts, the single-zone objective is
evaluated on a patch of directions around the prediction.  The zone counts as
*observed* if a maximum lies close to the prediction and stands out from the
patch; its *zonal error* is the angle between prediction and maximum,

    Delta Theta = arccos(x_hat_observed . x_hat_predicted).

Two numbers summarise a run: the share of predicted zones observed, and the
median zonal error among those.  The share separates a right solution from a
wrong one sharply (about 55 to 60% against under 10% for the same
orientation on an uncalibrated detector).  The angle has a floor of 0.2 to
0.3 degrees set by the width of a single zone's maximum, so it is a
consistency figure rather than the accuracy of the refinement, which pools
all zones.
"""

import contextlib
import functools
import warnings

import h5py
import numpy as np

from subhkl.config import beamlines

ZONES = 40
PATCH_DEG = 2.0  # half-width of the patch a maximum must stand out from
PATCH_STEP_DEG = 0.2
CAPTURE_DEG = 0.6  # a maximum further than this from the prediction is another zone's
CAPTURE_STEP_DEG = 0.05
RIM_DEG = 0.55  # a maximum on the rim of the capture disc is not resolved
MAX_BINS = 4096


@contextlib.contextmanager
def calibrated_detectors(instrument, solve_file):
    """Temporarily use the refined detector positions stored in a solve file
    (``detector_calibration``); nothing changes if the file has none."""
    saved = {}
    with h5py.File(solve_file, "r") as f:
        if "detector_calibration" in f:
            for key, grp in f["detector_calibration"].items():
                bank = key.replace("bank_", "")
                cfg = beamlines.get(instrument, {}).get(bank)
                if cfg is None:
                    continue
                saved[bank] = {
                    k: cfg[k] for k in ("center", "uhat", "vhat", "width", "height")
                }
                cfg["center"] = grp["center"][()].tolist()
                cfg["uhat"] = grp["uhat"][()].tolist()
                cfg["vhat"] = grp["vhat"][()].tolist()
                if "width" in grp and "height" in grp:
                    cfg["width"] = float(grp["width"][()])
                    cfg["height"] = float(grp["height"][()])
    try:
        yield
    finally:
        for bank, old in saved.items():
            beamlines[instrument][bank].update(old)


def _patch_offsets():
    """Tangent-plane offsets [rad] of the two patches, flattened."""
    c = np.radians(np.arange(-PATCH_DEG, PATCH_DEG + 1e-9, PATCH_STEP_DEG))
    f = np.radians(np.arange(-CAPTURE_DEG, CAPTURE_DEG + 1e-9, CAPTURE_STEP_DEG))
    cu, cv = (v.ravel() for v in np.meshgrid(c, c, indexing="ij"))
    fu, fv = (v.ravel() for v in np.meshgrid(f, f, indexing="ij"))
    inside = fu**2 + fv**2 <= np.radians(CAPTURE_DEG) ** 2
    return (cu, cv), (fu[inside], fv[inside])


@functools.cache
def _zone_fn():
    """Jitted: the single-zone band objective at many directions.

    Arguments: unit directions (Z, P, 3), zone lengths (Z,) [Angstrom], and
    the count bins.  Returns (Z, P).
    """
    import jax
    import jax.numpy as jnp

    from subhkl.search.scan_band import band_sum

    one = jnp.ones(1, jnp.float32)

    def run(dirs, lengths, D, LO, HI, W):
        flat = (dirs * lengths[:, None, None]).reshape(-1, 3)
        out = jax.lax.map(
            lambda x: band_sum(x[None, :], D, LO, HI, W, one), flat, batch_size=1024
        )
        return out.reshape(dirs.shape[:2])

    return jax.jit(run)


def zone_errors(zones, lengths, obs):
    """Zonal error of predicted zone axes against count bins of one run.

    Args:
        zones: (Z, 3) predicted zone-axis unit directions, sample frame
        lengths: (Z,) [Angstrom] lengths of the lattice vectors
        obs: count bins of the run (``blind_cell.laue_observations``)
    Returns:
        dict of (Z,) arrays: ``observed`` (bool), ``delta_deg`` (zonal error,
        NaN where not observed), ``significance`` (height of the nearest
        maximum above the patch median, in robust standard deviations)
    """
    import jax.numpy as jnp

    from subhkl.search.blind_cell import _padded_obs

    zones = np.asarray(zones, dtype=float)
    n_zone = len(zones)
    (cu, cv), (fu, fv) = _patch_offsets()
    # tangent frame of every zone
    helper = np.where(np.abs(zones[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    e1 = np.cross(zones, helper)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(zones, e1)
    u, v = np.concatenate([cu, fu]), np.concatenate([cv, fv])
    d = (
        zones[:, None, :]
        + u[None, :, None] * e1[:, None, :]
        + v[None, :, None] * e2[:, None, :]
    )
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    size = -(-n_zone // 8) * 8  # few compiled shapes
    d_pad = np.concatenate([d, np.repeat(d[:1], size - n_zone, axis=0)])
    l_pad = np.concatenate([lengths, np.repeat(lengths[:1], size - n_zone)])
    top = np.argsort(-obs["weights"], kind="stable")[:MAX_BINS]
    data = _padded_obs({k: val[top] for k, val in obs.items()}, MAX_BINS)
    s = np.asarray(
        _zone_fn()(
            jnp.asarray(d_pad, jnp.float32), jnp.asarray(l_pad, jnp.float32), *data
        ),
        dtype=float,
    )[:n_zone]
    coarse, fine = s[:, : len(cu)], s[:, len(cu) :]
    best = np.argmax(fine, axis=1)
    peak = fine[np.arange(n_zone), best]
    off = np.hypot(fu[best], fv[best])
    median = np.median(coarse, axis=1)
    mad = 1.4826 * np.median(np.abs(coarse - median[:, None]), axis=1)
    observed = (peak > np.quantile(coarse, 0.99, axis=1)) & (off <= np.radians(RIM_DEG))
    # centroid of the top of the maximum
    near = (fu[None, :] - fu[best][:, None]) ** 2 + (
        fv[None, :] - fv[best][:, None]
    ) ** 2 < (np.radians(0.2) ** 2)
    w = np.clip(fine - np.quantile(coarse, 0.9, axis=1)[:, None], 0.0, None) * near
    norm = np.maximum(w.sum(axis=1), 1e-30)
    du, dv = (w * fu[None, :]).sum(axis=1) / norm, (w * fv[None, :]).sum(axis=1) / norm
    delta = np.degrees(np.hypot(du, dv))
    return {
        "observed": observed,
        "delta_deg": np.where(observed, delta, np.nan),
        "significance": (peak - median) / np.maximum(mad, 1e-30),
    }


def solution_zones(U, B, space_group, n_zones=ZONES):
    """The zone axes the indexer scores for a solution, shortest first.

    Returns:
        (unit directions (Z, 3) in the sample frame, lengths (Z,) [Angstrom],
        uvw (Z, 3) in the cell of ``B``; fractional for a centred lattice)
    """
    from subhkl.search.spherical import direct_lattice_vectors

    dirs, lengths, uvw = direct_lattice_vectors(B, space_group=space_group)
    dirs, lengths, uvw = dirs[:n_zones], lengths[:n_zones], uvw[:n_zones]
    return dirs @ np.asarray(U, dtype=float).T, lengths, uvw


def solve_zonal_errors(
    frames, solve_file, instrument=None, wavelength=None, d_min=3.0, runs=None
):
    """Zonal error and zone share of a solve result, per run.

    Uses the solve's own cell, orientation, per-image rotations and refined
    detector positions, and the count bins of the images.

    Args:
        frames: images file the solve was run on
        solve_file: its result
        instrument: default the one recorded in the images file
        wavelength: [Angstrom] (lam_min, lam_max); default the band of the solve
        d_min: [Angstrom] bins beyond this resolution are left out
        runs: optional run indices; default the runs the solve refined
    Returns:
        dict with per-run arrays ``runs``, ``zone_share``, ``median_deg``,
        ``rms_deg``, ``n_observed``; per-zone arrays ``uvw`` (Z, 3),
        ``length`` (Z,), ``observed`` (R, Z), ``delta_deg`` (R, Z),
        ``significance`` (R, Z); and scalars ``zone_share_all``,
        ``median_deg_all``
    """
    from subhkl.search.blind_cell import laue_observations

    with h5py.File(solve_file, "r") as f:
        U, B = f["sample/U"][()], f["sample/B"][()]
        sg = f["sample/space_group"][()]
        sg = sg.decode() if isinstance(sg, bytes) else str(sg)
        R = f["goniometer/R"][()]
        offsets = f["file_offsets"][()].tolist() if "file_offsets" in f else [0]
        if wavelength is None:
            wavelength = tuple(
                float(v)
                for v in (
                    f["scan_refinement/band_wavelength"][()]
                    if "scan_refinement/band_wavelength" in f
                    else f["instrument/wavelength"][()]
                )[:2]
            )
        if runs is None and "scan_refinement/runs" in f:
            runs = [int(r) for r in f["scan_refinement/runs"][()]]
    with h5py.File(frames, "r") as f:
        n_img = f["images"].shape[0]
        if instrument is None:
            instrument = f.attrs.get("instrument")
            instrument = (
                instrument.decode()
                if isinstance(instrument, bytes)
                else str(instrument)
            )
    if R.ndim == 2:
        R = np.broadcast_to(R, (n_img, 3, 3))
    bounds = [*offsets, n_img]
    runs = list(range(len(offsets))) if runs is None else list(runs)
    zones, lengths, uvw = solution_zones(U, B, sg)
    rows = {"observed": [], "delta_deg": [], "significance": []}
    with calibrated_detectors(instrument, solve_file):
        for r in runs:
            try:
                obs = laue_observations(
                    frames,
                    instrument,
                    wavelength,
                    d_min,
                    frames=range(bounds[r], bounds[r + 1]),
                    rotations=R,
                    max_bins=MAX_BINS,
                )
                res = zone_errors(zones, lengths, obs)
            except ValueError:  # a run without a significant bin
                res = {
                    "observed": np.zeros(len(zones), bool),
                    "delta_deg": np.full(len(zones), np.nan),
                    "significance": np.zeros(len(zones)),
                }
            for k, row in rows.items():
                row.append(res[k])
    observed = np.array(rows["observed"])
    delta = np.array(rows["delta_deg"])
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # runs without an observed zone
        median = np.nanmedian(delta, axis=1)
        rms = np.sqrt(np.nanmean(delta**2, axis=1))
        median_all = float(np.nanmedian(delta)) if observed.any() else float("nan")
    return {
        "runs": np.array(runs, dtype=np.int64),
        "zone_share": observed.mean(axis=1),
        "median_deg": median,
        "rms_deg": rms,
        "n_observed": observed.sum(axis=1),
        "uvw": np.asarray(uvw, dtype=float),
        "length": np.asarray(lengths, dtype=float),
        "observed": observed,
        "delta_deg": delta,
        "significance": np.array(rows["significance"]),
        "zone_share_all": float(observed.mean()),
        "median_deg_all": median_all,
    }


def write_zonal(solve_file, result):
    """Store the result of ``solve_zonal_errors`` in the solve file (group
    ``zonal``; an older one is replaced)."""
    with h5py.File(solve_file, "a") as f:
        if "zonal" in f:
            del f["zonal"]
        g = f.create_group("zonal")
        for key, value in result.items():
            if np.ndim(value) == 0:
                g.attrs[key] = value
            else:
                g[key] = value
        g.attrs["zones"] = len(result["uvw"])
        g.attrs["capture_deg"] = CAPTURE_DEG
        g.attrs["patch_deg"] = PATCH_DEG
        g.attrs["description"] = (
            "zonal error: angle between each predicted zone axis and the nearest maximum "
            "of the single-zone band objective on the count bins; zone_share is the share "
            "of predicted zones with such a maximum"
        )


def read_zonal(solve_file):
    """The stored zonal result of a solve file, or None."""
    with h5py.File(solve_file, "r") as f:
        if "zonal" not in f:
            return None
        g = f["zonal"]
        out = {k: g[k][()] for k in g}
        out.update(
            {k: (v.item() if hasattr(v, "item") else v) for k, v in g.attrs.items()}
        )
        return out
