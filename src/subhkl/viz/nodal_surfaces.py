"""Discrete Bragg spin-flip interference antinodes and 3D Reciprocal Lattice JS controller.

Provides:
- Space-group-accurate complex structure-factor expansion F(hkl) = |F| exp(i*phi) from phased .mtz files
  (preserving screw/glide translation phase shifts and Friedel Hermiticity F(-h) = F*(h)).
- Heterodyne spin-flip interference evaluation with a phased reference F_0 .mtz directly at discrete
  Bragg reflections (h, k, l) within d >= d_min:
    * "single"  : Re(F(h))
    * "delta"   : Re(F_0*(h) * (s * F(h) - F_0(h)))   [two full models, e.g. protonated vs reference]
    * "diff"    : Re(s * F(h) - F_0(h))
    * "product" : Re(F_0*(h) * F(h))                  [primary .mtz is already a difference map Delta F]
- Self-contained JavaScript controller/renderer (`get_nodal_surfaces_js()`) for:
    * 3D Reciprocal Space Bragg lattice view with integer-dyadic coherence-window LOD, stationary
      Lab-frame polychromatic Ewald detector horns, Laue zone planes, and reciprocal basis axes,
    * Top-percentile discrete Bragg antinode highlighting (+Re bright yellow, -Re bright purple) across
      3D Reciprocal Space, Wulff Stereogram, and 2D Detector Panels,
    * Smooth 3D camera centering / bidirectional click-on-peak synchronization with the 2D Detector.
"""

from __future__ import annotations

import base64
import os
import re
from collections import OrderedDict
from typing import Any

import numpy as np

_F_LABEL_PRIORITY: tuple[str, ...] = (
    "F",
    "FP",
    "FC",
    "FWT",
    "F_CALC",
    "FCALC",
    "FMODEL",
    "F_MODEL",
    "FC_ALL",
    "DELFWT",
    "FOFCWT",
)

_PHI_LABEL_PRIORITY: tuple[str, ...] = (
    "PHIC",
    "PHIF_CALC",
    "PHIFCALC",
    "PHWT",
    "PHI",
    "PHIFMODEL",
    "PHIF_MODEL",
    "PHFC",
    "PHDELWT",
    "PHFOFCWT",
)

_PHASED_FIELD_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_GLOBAL_BRAGG_ANTINODE_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = (
    OrderedDict()
)
_MAX_FIELD_CACHE_ENTRIES = 12
_SUBSTRUCTURE_NAME_RE = re.compile(
    r"(?:only[_-]?h|[_-]h[_-]|substruct|fofc|delfwt|diff[_-]?map)", re.IGNORECASE
)
_VALID_HETERODYNE_MODES = ("delta", "diff", "product", "single")


def infer_default_heterodyne_mode(
    primary_name: str | None,
    *,
    primary_field: dict[str, Any] | None = None,
    ref_field: dict[str, Any] | None = None,
) -> str:
    """Return 'product' when primary .mtz is an isolated substructure map, else 'delta' [F0*(F - F0)]."""
    if primary_field is not None and ref_field is not None:
        q75_f = float(primary_field.get("q75_f") or 0.0)
        q75_0 = float(ref_field.get("q75_f") or 0.0)
        if q75_f > 1e-9 and q75_0 > 1e-9:
            ratio = q75_f / q75_0
            # Two full-structure models on comparable scale (e.g. 5vnq_no_HIS31_delta vs 5vnq)
            # must subtract F_0 first; otherwise |F_0|^2 > 0 dominates Re(F_0* F) everywhere.
            if 0.65 <= ratio <= 1.50:
                return "delta"
    if primary_name and _SUBSTRUCTURE_NAME_RE.search(str(primary_name)):
        return "product"
    return "delta"


def detect_mtz_f_and_phase_columns(mtz: Any) -> tuple[Any | None, Any | None]:
    """Locate the best matching (amplitude 'F', phase 'P') column pair in a gemmi.Mtz object."""
    f_cols = [c for c in mtz.columns if c.type == "F"]
    p_cols = [c for c in mtz.columns if c.type == "P"]
    if not f_cols:
        return None, None

    f_col = None
    by_upper_f = {c.label.upper(): c for c in f_cols}
    for pref in _F_LABEL_PRIORITY:
        if pref in by_upper_f:
            f_col = by_upper_f[pref]
            break
    if f_col is None:
        f_col = f_cols[0]

    if not p_cols:
        return f_col, None

    f_up = f_col.label.upper()
    by_upper_p = {c.label.upper(): c for c in p_cols}
    # Prefer a phase column paired to the chosen amplitude stem (e.g. f_calc -> PHIf_calc, FWT -> PHWT)
    stem_candidates = [
        f"PHI{f_up}",
        f"PH{f_up}",
        f"PHI_{f_up}",
        f_up.replace("F", "PHI", 1) if f_up.startswith("F") else "",
        f_up.replace("F", "PH", 1) if f_up.startswith("F") else "",
    ]
    for cand in stem_candidates:
        if cand and cand in by_upper_p:
            return f_col, by_upper_p[cand]

    for pref in _PHI_LABEL_PRIORITY:
        if pref in by_upper_p:
            return f_col, by_upper_p[pref]

    return f_col, p_cols[0]


def load_phased_structure_factor_field(
    mtz_path: str | os.PathLike[str],
    *,
    space_group_override: str | None = None,
    d_min_floor: float = 1.35,
    max_half_index: int = 56,
) -> dict[str, Any]:
    """Load and symmetry-expand a phased .mtz onto the discrete integer Miller lattice F_int(h, k, l).

    Returns metadata (`has_phases`, `f_column`, `phi_column`, `q75_f`, `asu_amp_map`, ...)
    and, when phases are present, the symmetry-expanded complex integer-lattice array `F_int` and mask `occ_int`.
    """
    import gemmi

    resolved = os.path.realpath(str(mtz_path))
    st = os.stat(resolved)
    cache_key = (
        resolved,
        int(st.st_mtime_ns),
        int(st.st_size),
        str(space_group_override or "").strip(),
        round(float(d_min_floor), 3),
        int(max_half_index),
    )
    cached = _PHASED_FIELD_CACHE.get(cache_key)
    if cached is not None:
        _PHASED_FIELD_CACHE.move_to_end(cache_key)
        return cached

    mtz = gemmi.read_mtz_file(resolved)
    f_col, phi_col = detect_mtz_f_and_phase_columns(mtz)
    mtz_sg = mtz.spacegroup or (
        gemmi.find_spacegroup_by_name(space_group_override)
        if space_group_override
        else None
    )
    if mtz_sg is None:
        mtz_sg = gemmi.find_spacegroup_by_name("P 1")

    cell_params = [float(x) for x in mtz.cell.parameters]
    base_info: dict[str, Any] = {
        "path": resolved,
        "name": os.path.basename(resolved),
        "space_group": mtz_sg.hm,
        "is_centrosymmetric": bool(mtz_sg.is_centrosymmetric()),
        "cell": cell_params,
        "f_column": f_col.label if f_col is not None else None,
        "phi_column": phi_col.label if phi_col is not None else None,
        "has_phases": bool(f_col is not None and phi_col is not None),
    }
    if f_col is None or phi_col is None:
        return base_info

    arr = np.array(mtz, copy=False)
    col_labels = [c.label for c in mtz.columns]
    h_idx = col_labels.index("H")
    k_idx = col_labels.index("K")
    l_idx = col_labels.index("L")
    f_idx = col_labels.index(f_col.label)
    p_idx = col_labels.index(phi_col.label)

    hkl_raw = arr[:, [h_idx, k_idx, l_idx]].astype(np.float64)
    f_raw = arr[:, f_idx].astype(np.float64)
    phi_deg_raw = arr[:, p_idx].astype(np.float64)

    valid = (
        np.all(np.isfinite(hkl_raw), axis=1)
        & np.isfinite(f_raw)
        & (f_raw >= 0.0)
        & np.isfinite(phi_deg_raw)
    )
    hkl = np.rint(hkl_raw[valid]).astype(np.int32)
    f_amp = f_raw[valid]
    phi_rad = np.deg2rad(phi_deg_raw[valid])

    # Remove (0,0,0) if present and apply resolution floor + index cap
    non_origin = np.any(hkl != 0, axis=1)
    hkl = hkl[non_origin]
    f_amp = f_amp[non_origin]
    phi_rad = phi_rad[non_origin]

    if len(hkl) == 0:
        base_info["has_phases"] = False
        return base_info

    frac_mat = np.array(mtz.cell.frac.mat, dtype=np.float64)
    g_vecs_mtz = hkl @ frac_mat
    inv_d = np.linalg.norm(g_vecs_mtz, axis=1)
    if d_min_floor and d_min_floor > 0.0:
        keep_res = inv_d <= (1.0 / float(d_min_floor)) * 1.0001
        if np.count_nonzero(keep_res) >= 8:
            hkl = hkl[keep_res]
            f_amp = f_amp[keep_res]
            phi_rad = phi_rad[keep_res]

    pos_amps = f_amp[f_amp > 0.0]
    q75_f = float(np.percentile(pos_amps, 75.0)) if len(pos_amps) > 0 else 1.0
    if not np.isfinite(q75_f) or q75_f <= 1e-12:
        q75_f = 1.0

    f_norm = f_amp / q75_f
    z_asu = f_norm * np.exp(1j * phi_rad)

    # Build raw ASU amplitude map (in native MTZ amplitude units) for physical heterodyne scale matching
    ops = mtz_sg.operations()
    asu_helper = gemmi.ReciprocalAsu(mtz_sg)
    asu_amp_map: dict[tuple[int, int, int], float] = {}
    step_sample = max(1, len(hkl) // 25000)
    for idx_s in range(0, len(hkl), step_sample):
        hk_list = [int(hkl[idx_s, 0]), int(hkl[idx_s, 1]), int(hkl[idx_s, 2])]
        asu_hkl, _ = asu_helper.to_asu(hk_list, ops)
        asu_amp_map[(int(asu_hkl[0]), int(asu_hkl[1]), int(asu_hkl[2]))] = float(
            f_amp[idx_s]
        )

    # Vectorized space-group expansion with exact translation phase shifts:
    # F(h * R) = F(h) * exp(-2*pi*i * h . t)
    rot_h_list: list[np.ndarray] = []
    rot_z_list: list[np.ndarray] = []
    for op in ops:
        rot = np.array(op.rot, dtype=np.int32) // op.DEN
        tran = np.array(op.tran, dtype=np.float64) / float(op.DEN)
        h_eq = hkl @ rot
        phase_shift = -2.0 * np.pi * (hkl @ tran)
        z_eq = z_asu * np.exp(1j * phase_shift)
        rot_h_list.append(h_eq)
        rot_z_list.append(z_eq)

    H_sym = np.concatenate(rot_h_list, axis=0)
    Z_sym = np.concatenate(rot_z_list, axis=0)

    in_cap = np.all(np.abs(H_sym) <= int(max_half_index), axis=1)
    H_sym = H_sym[in_cap]
    Z_sym = Z_sym[in_cap]
    if len(H_sym) == 0:
        base_info["has_phases"] = False
        return base_info

    hmax = np.max(np.abs(H_sym), axis=0).astype(np.int32)
    hmax = np.maximum(hmax, 1)
    dims = (int(2 * hmax[0] + 1), int(2 * hmax[1] + 1), int(2 * hmax[2] + 1))

    grid_sum = np.zeros(dims, dtype=np.complex128)
    grid_cnt = np.zeros(dims, dtype=np.int32)
    idx_pos = (
        H_sym[:, 0] + hmax[0],
        H_sym[:, 1] + hmax[1],
        H_sym[:, 2] + hmax[2],
    )
    np.add.at(grid_sum, idx_pos, Z_sym)
    np.add.at(grid_cnt, idx_pos, 1)

    F_int = np.zeros(dims, dtype=np.complex128)
    occ = grid_cnt > 0
    F_int[occ] = grid_sum[occ] / grid_cnt[occ]

    # Fill missing Friedel mates (-h,-k,-l) via F(-h) = conj(F(h)) while preserving explicit anomalous pairs
    F_friedel = np.conj(F_int[::-1, ::-1, ::-1])
    occ_friedel = occ[::-1, ::-1, ::-1]
    missing_mate = (~occ) & occ_friedel
    F_int[missing_mate] = F_friedel[missing_mate]
    occ_full = occ | missing_mate

    result = {
        **base_info,
        "q75_f": q75_f,
        "n_asu_reflections": len(hkl),
        "n_expanded": int(np.count_nonzero(occ_full)),
        "hmax": [int(x) for x in hmax],
        "dims": dims,
        "F_int": F_int,
        "occ_int": occ_full,
        "asu_amp_map": asu_amp_map,
    }
    _PHASED_FIELD_CACHE[cache_key] = result
    while len(_PHASED_FIELD_CACHE) > _MAX_FIELD_CACHE_ENTRIES:
        _PHASED_FIELD_CACHE.popitem(last=False)
    return result


def compute_shared_scale_ratio(
    primary_field: dict[str, Any],
    ref_field: dict[str, Any],
) -> float:
    """Compute multiplier `s` in `s * F_norm - F0_norm` so subtraction preserves true physical ΔF = F_raw - F0_raw.

    Since `F_norm = F_raw / q75_f` and `F0_norm = F0_raw / q75_0`:
    - When both MTZs share a compatible physical scale (`0.1 <= q75_shared_raw(F) / q75_shared_raw(F0) <= 10.0`,
      e.g. `f_calc` for all atoms vs heavy atoms), exact unnormalized subtraction `(F_raw - F0_raw) / q75_0`
      requires `s = q75_f / q75_0` (NOT forcing `|F|` and `|F0|` to have equal Q75, which would leak F0 into ΔF).
    - Only when raw scales differ by >10x (arbitrary unscaled experimental amplitudes vs model amplitudes)
      do we align shared-ASU Q75 amplitudes via `s = (q75_f / q75_0) * (q75_shared_0 / q75_shared_f)`.
    """
    q75_f_global = float(primary_field.get("q75_f") or 1.0)
    q75_0_global = float(ref_field.get("q75_f") or 1.0)
    raw_unit_ratio = (
        q75_f_global / q75_0_global
        if (q75_f_global > 1e-12 and q75_0_global > 1e-12)
        else 1.0
    )

    map_f = primary_field.get("asu_amp_map") or {}
    map_0 = ref_field.get("asu_amp_map") or {}
    if not map_f or not map_0:
        return float(raw_unit_ratio) if 0.1 <= raw_unit_ratio <= 10.0 else 1.0

    shared_f: list[float] = []
    shared_0: list[float] = []
    it_small, it_large, flip = (
        (map_f, map_0, False) if len(map_f) <= len(map_0) else (map_0, map_f, True)
    )
    for k, v_s in it_small.items():
        v_l = it_large.get(k)
        if v_l is not None and v_s > 1e-6 and v_l > 1e-6:
            if flip:
                shared_0.append(v_s)
                shared_f.append(v_l)
            else:
                shared_f.append(v_s)
                shared_0.append(v_l)
    if len(shared_f) < 5:
        return float(raw_unit_ratio) if 0.1 <= raw_unit_ratio <= 10.0 else 1.0

    arr_f = np.asarray(shared_f, dtype=np.float64)
    arr_0 = np.asarray(shared_0, dtype=np.float64)
    sh_q75_f = float(np.percentile(arr_f, 75.0))
    sh_q75_0 = float(np.percentile(arr_0, 75.0))
    if sh_q75_f > 1e-9 and sh_q75_0 > 1e-9:
        shared_raw_ratio = sh_q75_f / sh_q75_0
        if 0.1 <= shared_raw_ratio <= 10.0:
            return float(raw_unit_ratio)
        aligned = raw_unit_ratio * (sh_q75_0 / sh_q75_f)
        if np.isfinite(aligned) and 0.05 <= aligned <= 20.0:
            return float(aligned)
    return 1.0


def _compute_quantile_tables(abs_vals: np.ndarray) -> dict[str, list[float]]:
    """Build linear + 5-decade log-tail quantile lookup tables for 0..100% antinode percentile thresholding."""
    clean = np.asarray(abs_vals, dtype=np.float64)
    clean = clean[np.isfinite(clean) & (clean >= 0.0)]
    if clean.size == 0:
        return {
            "quantiles": [0.0] * 101,
            "tail_quantiles": [0.0] * 101,
            "apex_quantiles": [0.0] * 101,
            "log_tail_quantiles": [0.0] * 251,
        }
    q_main = [
        round(float(x), 6) for x in np.quantile(clean, np.linspace(0.0, 1.0, 101))
    ]
    q_tail = [
        round(float(x), 6) for x in np.quantile(clean, np.linspace(0.90, 1.0, 101))
    ]
    q_apex = [
        round(float(x), 6) for x in np.quantile(clean, np.linspace(0.99, 1.0, 101))
    ]
    # 5-decade log-tail quantiles: k in [1.0 .. 6.0] => q = 10^(-k) from 1e-1 (90%) to 1e-6 (99.9999%)
    log_p = 1.0 - np.power(10.0, -np.linspace(1.0, 6.0, 251))
    q_log_tail = [round(float(x), 6) for x in np.quantile(clean, log_p)]
    return {
        "quantiles": q_main,
        "tail_quantiles": q_tail,
        "apex_quantiles": q_apex,
        "log_tail_quantiles": q_log_tail,
    }


def _compute_discrete_bragg_antinodes(
    primary_field: dict[str, Any],
    ref_field: dict[str, Any] | None,
    *,
    heterodyne_mode: str,
    f_to_f0_scale: float,
    ub_matrix: np.ndarray,
    g_max: float,
) -> dict[str, Any]:
    """Evaluate signed discrete Bragg antinode scores directly at integer Miller indices (h, k, l) in d >= d_min.

    When a phased reference F_0 is loaded in heterodyne interference mode ("delta" or "product"), ranks each
    Bragg reflection directly by its signed spin-flip interference amplitude Re(F_0*(h) * Delta F(h))
    (or Re(F_0*(h) * F(h)) in "product" mode). Without F_0 ("single" mode), uses Re(F(h)).
    """
    f_int = primary_field["F_int"]
    occ_f = primary_field.get("occ_int")
    if occ_f is None:
        occ_f = np.abs(f_int) > 1e-12
    hmax_f = [int(x) for x in primary_field["hmax"]]

    use_het = (
        ref_field is not None
        and bool(ref_field.get("has_phases"))
        and heterodyne_mode != "single"
    )
    if not use_het or ref_field is None:
        q_lo = hmax_f
        valid_occ = occ_f
        z_grid = np.where(valid_occ, f_int, 0.0j)
        metric_label = "Re(F)"
    else:
        f0_int = ref_field["F_int"]
        occ_0 = ref_field.get("occ_int")
        if occ_0 is None:
            occ_0 = np.abs(f0_int) > 1e-12
        hmax_0 = [int(x) for x in ref_field["hmax"]]
        q_lo = [min(hmax_f[d], hmax_0[d]) for d in range(3)]

        f_crop = f_int[
            hmax_f[0] - q_lo[0] : hmax_f[0] + q_lo[0] + 1,
            hmax_f[1] - q_lo[1] : hmax_f[1] + q_lo[1] + 1,
            hmax_f[2] - q_lo[2] : hmax_f[2] + q_lo[2] + 1,
        ]
        occf_crop = occ_f[
            hmax_f[0] - q_lo[0] : hmax_f[0] + q_lo[0] + 1,
            hmax_f[1] - q_lo[1] : hmax_f[1] + q_lo[1] + 1,
            hmax_f[2] - q_lo[2] : hmax_f[2] + q_lo[2] + 1,
        ]
        f0_crop = f0_int[
            hmax_0[0] - q_lo[0] : hmax_0[0] + q_lo[0] + 1,
            hmax_0[1] - q_lo[1] : hmax_0[1] + q_lo[1] + 1,
            hmax_0[2] - q_lo[2] : hmax_0[2] + q_lo[2] + 1,
        ]
        occ0_crop = occ_0[
            hmax_0[0] - q_lo[0] : hmax_0[0] + q_lo[0] + 1,
            hmax_0[1] - q_lo[1] : hmax_0[1] + q_lo[1] + 1,
            hmax_0[2] - q_lo[2] : hmax_0[2] + q_lo[2] + 1,
        ]

        mode = str(heterodyne_mode or "delta").lower()
        valid_occ = occ0_crop & occf_crop
        if mode == "product":
            z_grid = np.where(valid_occ, np.conj(f0_crop) * f_crop, 0.0j)
            metric_label = "Re(F₀*·F)"
        elif mode == "diff":
            z_grid = np.where(
                valid_occ,
                float(f_to_f0_scale) * f_crop - f0_crop,
                0.0j,
            )
            metric_label = "Re(ΔF)"
        else:
            df_crop = float(f_to_f0_scale) * f_crop - f0_crop
            z_grid = np.where(valid_occ, np.conj(f0_crop) * df_crop, 0.0j)
            metric_label = "Re(F₀*·ΔF)"

    signed_grid = np.real(z_grid)
    ub = np.asarray(ub_matrix, dtype=np.float64)
    ijk = np.argwhere(valid_occ)
    if len(ijk) == 0:
        empty_q = _compute_quantile_tables(np.zeros(0, dtype=np.float64))
        return {
            "is_real_only": True,
            "bragg_antinodes_count": 0,
            "bragg_antinodes_b64": "",
            "bragg_antinodes_metric_label": metric_label,
            "bragg_antinode_quantiles": empty_q["quantiles"],
            "bragg_antinode_tail_quantiles": empty_q["tail_quantiles"],
            "bragg_antinode_apex_quantiles": empty_q["apex_quantiles"],
            "bragg_antinode_log_tail_quantiles": empty_q["log_tail_quantiles"],
        }

    hkl_int = ijk.astype(np.int32) - np.array(q_lo, dtype=np.int32)[None, :]
    non_origin = np.any(hkl_int != 0, axis=1)
    ijk = ijk[non_origin]
    hkl_int = hkl_int[non_origin]

    gn = np.linalg.norm(hkl_int.astype(np.float64) @ ub.T, axis=1)
    in_sph = (gn > 1e-6) & (gn <= float(g_max) * 1.0001)
    ijk = ijk[in_sph]
    hkl_sph = hkl_int[in_sph]

    if len(hkl_sph) == 0:
        empty_q = _compute_quantile_tables(np.zeros(0, dtype=np.float64))
        return {
            "is_real_only": True,
            "bragg_antinodes_count": 0,
            "bragg_antinodes_b64": "",
            "bragg_antinodes_metric_label": metric_label,
            "bragg_antinode_quantiles": empty_q["quantiles"],
            "bragg_antinode_tail_quantiles": empty_q["tail_quantiles"],
            "bragg_antinode_apex_quantiles": empty_q["apex_quantiles"],
            "bragg_antinode_log_tail_quantiles": empty_q["log_tail_quantiles"],
        }

    z_sph = z_grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    amp_ref = float(np.percentile(np.abs(z_sph), 90.0)) if z_sph.size > 0 else 0.0
    is_real_only = bool(
        float(np.max(np.abs(np.imag(z_sph)))) <= 1e-4 * max(amp_ref, 1e-12)
    )

    vals_sph = signed_grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(np.float64)
    q_tbls = _compute_quantile_tables(np.abs(vals_sph))

    nz = np.abs(vals_sph) > 1e-12
    hkl_nz = hkl_sph[nz]
    vals_nz = vals_sph[nz]
    ord_desc = np.argsort(-np.abs(vals_nz), kind="mergesort")
    hkl_sorted = hkl_nz[ord_desc]
    vals_sorted = vals_nz[ord_desc]

    n_pack = len(vals_sorted)
    if n_pack > 0:
        buf = np.empty((n_pack, 4), dtype="<f4")
        buf[:, 0] = hkl_sorted[:, 0]
        buf[:, 1] = hkl_sorted[:, 1]
        buf[:, 2] = hkl_sorted[:, 2]
        buf[:, 3] = vals_sorted
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    else:
        b64 = ""

    return {
        "is_real_only": is_real_only,
        "bragg_antinodes_count": int(n_pack),
        "bragg_antinodes_b64": b64,
        "bragg_antinodes_metric_label": metric_label,
        "bragg_antinode_quantiles": q_tbls["quantiles"],
        "bragg_antinode_tail_quantiles": q_tbls["tail_quantiles"],
        "bragg_antinode_apex_quantiles": q_tbls["apex_quantiles"],
        "bragg_antinode_log_tail_quantiles": q_tbls["log_tail_quantiles"],
    }


def compute_nodal_surfaces_payload(
    mtz_path: str | os.PathLike[str],
    ub_matrix: np.ndarray | list[list[float]],
    *,
    d_min: float = 1.5,
    space_group_override: str | None = None,
    ref_mtz_path: str | os.PathLike[str] | None = None,
    heterodyne_mode: str = "delta",
    **_ignored_kwargs: Any,
) -> dict[str, Any]:
    """Compute discrete Bragg spin-flip interference antinode scores across the full resolution sphere (d >= d_min)."""
    ub = np.asarray(ub_matrix, dtype=np.float64)
    if ub.shape != (3, 3):
        raise ValueError("ub_matrix must be a 3x3 matrix.")

    d_min_eff = max(0.5, float(d_min or 1.5))
    g_max = 1.0 / d_min_eff

    astar_norms = np.linalg.norm(ub, axis=0)
    mean_g_star = float(np.mean(astar_norms))
    if not np.isfinite(mean_g_star) or mean_g_star <= 1e-6:
        mean_g_star = 0.05

    primary = load_phased_structure_factor_field(
        mtz_path,
        space_group_override=space_group_override,
        d_min_floor=min(d_min_eff, 1.5),
    )
    if not primary.get("has_phases"):
        return {
            "has_phases": False,
            "primary_name": primary.get("name"),
            "f_column": primary.get("f_column"),
            "phi_column": None,
            "ref_name": None,
            "ref_has_phases": False,
            "heterodyne_active": False,
            "heterodyne_mode": "single",
        }

    ref_field: dict[str, Any] | None = None
    ref_warning: str | None = None
    if ref_mtz_path and os.path.isfile(str(ref_mtz_path)):
        if os.path.abspath(str(ref_mtz_path)) == os.path.abspath(str(mtz_path)):
            ref_warning = (
                f"Reference MTZ '{os.path.basename(str(ref_mtz_path))}' matches the primary MTZ; "
                "showing single-field F(hkl)."
            )
        else:
            ref_loaded = load_phased_structure_factor_field(
                ref_mtz_path,
                space_group_override=space_group_override,
                d_min_floor=min(d_min_eff, 1.5),
            )
            if ref_loaded.get("has_phases"):
                ref_field = ref_loaded
            else:
                ref_warning = (
                    f"Reference MTZ '{ref_loaded.get('name')}' has no phase column (type 'P'); "
                    "showing single-MTZ Bragg antinodes."
                )

    req_het = str(heterodyne_mode or "delta").lower()
    if req_het == "auto":
        req_het = infer_default_heterodyne_mode(
            primary.get("name"),
            primary_field=primary,
            ref_field=ref_field,
        )
    het_active = bool(ref_field is not None and req_het != "single")
    eff_het_mode = req_het if het_active else "single"
    if eff_het_mode not in _VALID_HETERODYNE_MODES:
        eff_het_mode = (
            infer_default_heterodyne_mode(
                primary.get("name"),
                primary_field=primary,
                ref_field=ref_field,
            )
            if het_active
            else "single"
        )

    f_to_f0_scale = (
        compute_shared_scale_ratio(primary, ref_field)
        if (ref_field is not None and eff_het_mode in ("delta", "diff"))
        else 1.0
    )

    b_cache_key = (
        primary.get("path"),
        primary.get("q75_f"),
        ref_field.get("path") if ref_field is not None else None,
        ref_field.get("q75_f") if ref_field is not None else None,
        eff_het_mode,
        round(float(f_to_f0_scale), 8),
        round(float(g_max), 4),
        tuple(np.round(ub.ravel(), 5).tolist()),
    )
    cached_gb = _GLOBAL_BRAGG_ANTINODE_CACHE.get(b_cache_key)
    if cached_gb is not None:
        _GLOBAL_BRAGG_ANTINODE_CACHE.move_to_end(b_cache_key)
        bragg_anti_info = cached_gb
    else:
        bragg_anti_info = _compute_discrete_bragg_antinodes(
            primary,
            ref_field,
            heterodyne_mode=eff_het_mode,
            f_to_f0_scale=f_to_f0_scale,
            ub_matrix=ub,
            g_max=g_max,
        )
        _GLOBAL_BRAGG_ANTINODE_CACHE[b_cache_key] = bragg_anti_info
        while len(_GLOBAL_BRAGG_ANTINODE_CACHE) > _MAX_FIELD_CACHE_ENTRIES:
            _GLOBAL_BRAGG_ANTINODE_CACHE.popitem(last=False)

    if eff_het_mode == "delta":
        formula_label = "F₀*·(F − F₀)"
    elif eff_het_mode == "diff":
        formula_label = "ΔF = F − F₀"
    elif eff_het_mode == "product":
        formula_label = "F₀*·F"
    else:
        formula_label = "F(G)"

    return {
        "has_phases": True,
        "is_real_only": bragg_anti_info["is_real_only"],
        "primary_name": primary.get("name"),
        "f_column": primary.get("f_column"),
        "phi_column": primary.get("phi_column"),
        "ref_name": ref_field.get("name") if ref_field is not None else None,
        "ref_f_column": ref_field.get("f_column") if ref_field is not None else None,
        "ref_phi_column": ref_field.get("phi_column")
        if ref_field is not None
        else None,
        "ref_has_phases": bool(ref_field is not None),
        "ref_warning": ref_warning,
        "heterodyne_active": het_active,
        "heterodyne_mode": eff_het_mode,
        "f_to_f0_scale": round(float(f_to_f0_scale), 5),
        "formula_label": formula_label,
        "mean_g_star": round(mean_g_star, 6),
        "g_max": round(g_max, 5),
        "bragg_antinodes_count": bragg_anti_info["bragg_antinodes_count"],
        "bragg_antinodes_b64": bragg_anti_info["bragg_antinodes_b64"],
        "bragg_antinodes_metric_label": bragg_anti_info["bragg_antinodes_metric_label"],
        "bragg_antinode_quantiles": list(bragg_anti_info["bragg_antinode_quantiles"]),
        "bragg_antinode_tail_quantiles": list(
            bragg_anti_info["bragg_antinode_tail_quantiles"]
        ),
        "bragg_antinode_apex_quantiles": list(
            bragg_anti_info["bragg_antinode_apex_quantiles"]
        ),
        "bragg_antinode_log_tail_quantiles": list(
            bragg_anti_info["bragg_antinode_log_tail_quantiles"]
        ),
    }


def process_nodal_surfaces_api_request(
    req_json: dict[str, Any],
    *,
    mtz_path: str | None,
    ref_mtz_path: str | None,
    heterodyne_mode: str = "delta",
    payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int, str | None, str]:
    """Process a `POST /api/nodal_surfaces` request and return `(response_doc, status_code, next_ref_path, next_het_mode)`."""
    next_ref = ref_mtz_path
    is_new_ref = False
    if req_json.get("clear_ref_mtz"):
        next_ref = None
        if isinstance(payload, dict):
            payload["ref_mtz_overlay_name"] = None
    elif req_json.get("ref_mtz_path"):
        cand_ref = str(req_json["ref_mtz_path"]).strip()
        if not os.path.isfile(cand_ref):
            return (
                {"ok": False, "error": f"Reference .mtz file not found: {cand_ref}"},
                400,
                next_ref,
                heterodyne_mode,
            )
        is_new_ref = cand_ref != ref_mtz_path
        next_ref = cand_ref

    raw_req_het = req_json.get("heterodyne_mode")
    if req_json.get("clear_ref_mtz") or not next_ref:
        next_het = "single"
    elif raw_req_het == "auto" or (is_new_ref and not raw_req_het):
        next_het = "auto"
    else:
        next_het = str(raw_req_het or heterodyne_mode or "delta").lower()
        if next_het not in _VALID_HETERODYNE_MODES:
            next_het = "delta"

    if not mtz_path or not os.path.isfile(mtz_path):
        return (
            {
                "ok": False,
                "error": "Load a primary .mtz file first before loading Reference F₀.",
            },
            400,
            next_ref,
            next_het,
        )

    cur_p = payload or {}
    ref_asu_lu: dict[str, list[float]] | None = None
    ref_ex_lu: dict[str, list[float]] | None = None
    ref_n_refl = 0
    if next_ref and os.path.isfile(next_ref):
        try:
            from subhkl.viz.rainbow_zones import extract_ref_mtz_intensity_lookup

            ref_asu_lu, ref_ex_lu, ref_n_refl = extract_ref_mtz_intensity_lookup(
                next_ref,
                str(cur_p.get("space_group") or "P 1"),
                mtz_global_i_scale=float(cur_p.get("mtz_global_i_scale") or 1.0),
                prefer_i_col=bool(
                    cur_p.get("mtz_has_i_column") and not cur_p.get("mtz_has_f_column")
                ),
            )
            if not ref_asu_lu:
                ref_asu_lu = None
        except (OSError, ValueError, RuntimeError):
            ref_asu_lu = None
            ref_ex_lu = None

    ref_base_name = os.path.basename(next_ref) if next_ref else None
    if isinstance(payload, dict):
        payload["ref_mtz_overlay_name"] = ref_base_name
        payload["ref_mtz_i_asu_lookup"] = ref_asu_lu
        payload["ref_mtz_i_exact_lookup"] = ref_ex_lu

    ub_raw = req_json.get("ub_matrix") or cur_p.get("ub_matrix")
    if ub_raw is None:
        if req_json.get("ref_mtz_path") or req_json.get("clear_ref_mtz"):
            return (
                {
                    "ok": True,
                    "nodal_data": None,
                    "ref_mtz_overlay_name": ref_base_name,
                    "ref_mtz_reflections": ref_n_refl,
                    "ref_mtz_i_asu_lookup": ref_asu_lu,
                    "ref_mtz_i_exact_lookup": ref_ex_lu,
                },
                200,
                next_ref,
                next_het,
            )
        return (
            {
                "ok": False,
                "error": "Active crystal orientation matrix UB is required to evaluate reciprocal-space reflections.",
            },
            400,
            next_ref,
            next_het,
        )

    d_min_val = float(req_json.get("d_min") or cur_p.get("d_min") or 1.2)
    nodal_data = compute_nodal_surfaces_payload(
        mtz_path=mtz_path,
        ub_matrix=ub_raw,
        d_min=d_min_val,
        ref_mtz_path=next_ref,
        heterodyne_mode=next_het,
    )
    if isinstance(payload, dict):
        payload["nodal_data"] = nodal_data
        payload["ref_mtz_overlay_name"] = ref_base_name
    resolved_het = str(nodal_data.get("heterodyne_mode") or next_het)
    if resolved_het not in _VALID_HETERODYNE_MODES:
        resolved_het = "delta"
    if not nodal_data.get("has_phases"):
        if req_json.get("ref_mtz_path") or req_json.get("clear_ref_mtz"):
            return (
                {
                    "ok": True,
                    "nodal_data": nodal_data,
                    "ref_mtz_overlay_name": ref_base_name,
                    "ref_mtz_reflections": ref_n_refl,
                    "ref_mtz_i_asu_lookup": ref_asu_lu,
                    "ref_mtz_i_exact_lookup": ref_ex_lu,
                },
                200,
                next_ref,
                resolved_het,
            )
        return (
            {
                "ok": False,
                "error": nodal_data.get("reason")
                or "Primary .mtz has no phase column (type 'P').",
                "nodal_data": nodal_data,
            },
            400,
            next_ref,
            resolved_het,
        )
    return (
        {
            "ok": True,
            "nodal_data": nodal_data,
            "ref_mtz_overlay_name": ref_base_name,
            "ref_mtz_reflections": ref_n_refl,
            "ref_mtz_i_asu_lookup": ref_asu_lu,
            "ref_mtz_i_exact_lookup": ref_ex_lu,
        },
        200,
        next_ref,
        resolved_het,
    )


def get_nodal_surfaces_js() -> str:
    """Return self-contained JS defining `createNodalSurfacesController(deps)` for 3D Reciprocal Lattice & Antinode rendering.

    Note: Returned as plain JS (not an f-string) so braces require no escaping when interpolated into
    `rainbow_zones.py` via `{nodal_surfaces_js}`.
    """
    return r"""
  function createNodalSurfacesController(deps) {
    let nodalData = deps.initialNodalData || null;
    let dataSeq = nodalData ? 1 : 0;
    let decodedCacheSig = "";
    let last3DRenderSig = "";
    let screenPeakHits3D = [];
    let screenAntinodeHitsDet = [];
    let activeBraggMapCacheSig = "";
    let activeBraggMapCache = new Map();
    let braggAntinodeMap = new Map();
    let braggAntinodeRecords = [];
    let braggAntinodeHkls = [];
    let topBraggAntinodeSet = new Set();
    let topBraggAntinodeHkls = [];
    let lastDetectorAntinodeSummary = null;
    let lastAntinode3DSummary = { total: 0, inView: 0, byKey: {}, tau: 0.0, metricLabel: "Re(F)" };
    let fetchInFlight = 0;
    const modePayloadCache = new Map();
    let lastSingleData = (nodalData && nodalData.has_phases && !nodalData.ref_has_phases) ? nodalData : null;

    const initPanG = (deps.state && Array.isArray(deps.state.nodalPanCenterG) && deps.state.nodalPanCenterG.length === 3)
      ? deps.state.nodalPanCenterG.slice(0, 3)
      : [0.0, 0.0, 0.0];
    let panCenterG = [
      Number(initPanG[0]) || 0.0,
      Number(initPanG[1]) || 0.0,
      Number(initPanG[2]) || 0.0,
    ];
    let hasCustomPanOffset = Boolean(
      deps.state && Array.isArray(deps.state.nodalPanCenterG) && deps.state.nodalPanCenterG.length === 3
    );
    let focusedOnSelectedPeak = false;
    let animCenterG = [panCenterG[0], panCenterG[1], panCenterG[2]];
    let glideAnimRafId = null;
    let lastGlideCanvas = null;

    function makeModeCacheKey(nd) {
      if (!nd || !nd.has_phases) return "";
      const refPart = nd.ref_has_phases ? (nd.ref_name || "ref") : "";
      return `${nd.primary_name || ""}|${refPart}|${nd.heterodyne_mode || "single"}`;
    }

    function storeModePayloadInCache(nd) {
      if (!nd || !nd.has_phases) return;
      const key = makeModeCacheKey(nd);
      if (key) {
        if (modePayloadCache.has(key)) modePayloadCache.delete(key);
        modePayloadCache.set(key, nd);
        while (modePayloadCache.size > 12) {
          const oldest = modePayloadCache.keys().next().value;
          modePayloadCache.delete(oldest);
        }
      }
      if (!nd.ref_has_phases) {
        lastSingleData = nd;
      }
    }

    if (nodalData && nodalData.has_phases) {
      storeModePayloadInCache(nodalData);
    }

    function computeMeanGStarFromUb(ub) {
      if (!ub) return 0.04;
      const a = Math.hypot(ub[0][0], ub[1][0], ub[2][0]);
      const b = Math.hypot(ub[0][1], ub[1][1], ub[2][1]);
      const c = Math.hypot(ub[0][2], ub[1][2], ub[2][2]);
      return Math.max(1e-4, (a + b + c) / 3.0);
    }

    function computePeakCenterG(sp, ubOpt) {
      if (!sp) return null;
      const ub = ubOpt !== undefined ? ubOpt : deps.getActiveUbMatrix();
      if (Array.isArray(sp.hkl) && sp.hkl.length === 3 && ub && (sp.hkl[0] || sp.hkl[1] || sp.hkl[2])) {
        return [
          ub[0][0] * sp.hkl[0] + ub[0][1] * sp.hkl[1] + ub[0][2] * sp.hkl[2],
          ub[1][0] * sp.hkl[0] + ub[1][1] * sp.hkl[1] + ub[1][2] * sp.hkl[2],
          ub[2][0] * sp.hkl[0] + ub[2][1] * sp.hkl[1] + ub[2][2] * sp.hkl[2],
        ];
      }
      if (Array.isArray(sp.q_hat) && sp.q_hat.length >= 3 && Number(sp.d_spacing) > 1e-6) {
        const invD = 1.0 / Number(sp.d_spacing);
        return [sp.q_hat[0] * invD, sp.q_hat[1] * invD, sp.q_hat[2] * invD];
      }
      return null;
    }

    function resolveCameraCenterG() {
      const st = deps.state;
      if (hasCustomPanOffset) {
        return [panCenterG[0], panCenterG[1], panCenterG[2]];
      }
      if (focusedOnSelectedPeak) {
        const spG = computePeakCenterG(st && st.selectedPeakObj);
        if (spG) {
          panCenterG = [spG[0], spG[1], spG[2]];
          return [spG[0], spG[1], spG[2]];
        }
        return [panCenterG[0], panCenterG[1], panCenterG[2]];
      }
      return [0.0, 0.0, 0.0];
    }

    function decodeBase64Float32(b64) {
      if (!b64 || typeof b64 !== "string") return new Float32Array(0);
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return new Float32Array(bytes.buffer);
    }

    function buildBraggAntinodeIndex(nd) {
      const hklMap = new Map();
      const allRecords = [];
      const allHkls = [];
      const topSet = new Set();
      const topHkls = [];
      if (!nd || !nd.has_phases || !nd.bragg_antinodes_b64) {
        braggAntinodeMap = hklMap;
        braggAntinodeRecords = allRecords;
        braggAntinodeHkls = allHkls;
        topBraggAntinodeSet = topSet;
        topBraggAntinodeHkls = topHkls;
        activeBraggMapCacheSig = "";
        activeBraggMapCache = new Map();
        return;
      }
      const raw = decodeBase64Float32(nd.bragg_antinodes_b64);
      const nRows = Math.floor(raw.length / 4);
      for (let i = 0; i < nRows; i++) {
        const o = i * 4;
        const ih = Math.round(raw[o]);
        const ik = Math.round(raw[o + 1]);
        const il = Math.round(raw[o + 2]);
        const score = Number(raw[o + 3]) || 0.0;
        const absVal = Math.abs(score);
        if (!(absVal > 0.0) || (ih === 0 && ik === 0 && il === 0)) continue;
        const key = `${ih},${ik},${il}`;
        if (hklMap.has(key)) continue;
        const rec = {
          hkl: [ih, ik, il],
          key,
          friedelKey: `${-ih},${-ik},${-il}`,
          score,
          absVal,
        };
        hklMap.set(key, rec);
        allRecords.push(rec);
        allHkls.push([ih, ik, il]);
      }
      allRecords.sort((a, b) => b.absVal - a.absVal);
      const topKeep = Math.min(allRecords.length, Math.max(512, Math.min(2048, Math.ceil(allRecords.length * 0.02))));
      for (let i = 0; i < topKeep; i++) {
        topSet.add(allRecords[i].key);
        topHkls.push(allRecords[i].hkl);
      }
      braggAntinodeMap = hklMap;
      braggAntinodeRecords = allRecords;
      braggAntinodeHkls = allHkls;
      topBraggAntinodeSet = topSet;
      topBraggAntinodeHkls = topHkls;
      activeBraggMapCacheSig = "";
      activeBraggMapCache = new Map();
    }

    function ensureBraggAntinodeIndex() {
      if (!nodalData || !nodalData.has_phases) {
        braggAntinodeMap = new Map();
        braggAntinodeRecords = [];
        braggAntinodeHkls = [];
        topBraggAntinodeSet = new Set();
        topBraggAntinodeHkls = [];
        activeBraggMapCacheSig = "";
        activeBraggMapCache = new Map();
        screenAntinodeHitsDet = [];
        lastDetectorAntinodeSummary = null;
        decodedCacheSig = "";
        return;
      }
      const sig = [
        makeModeCacheKey(nodalData),
        nodalData.bragg_antinodes_count || 0,
        (nodalData.bragg_antinodes_b64 || "").slice(0, 32),
      ].join("|");
      if (sig === decodedCacheSig) return;
      decodedCacheSig = sig;
      buildBraggAntinodeIndex(nodalData);
      last3DRenderSig = "";
    }

    function resolveQuantileTableTau(pct, qArr, qTail, qApex, qLogTail, extraMax, allowExactApex) {
      let globalMax = Math.max(0.0, Number(extraMax) || 0.0);
      if (Array.isArray(qArr) && qArr.length > 0) {
        globalMax = Math.max(globalMax, Number(qArr[qArr.length - 1]) || 0.0);
      }
      if (Array.isArray(qTail) && qTail.length > 0) {
        globalMax = Math.max(globalMax, Number(qTail[qTail.length - 1]) || 0.0);
      }
      if (Array.isArray(qApex) && qApex.length > 0) {
        globalMax = Math.max(globalMax, Number(qApex[qApex.length - 1]) || 0.0);
      }
      if (Array.isArray(qLogTail) && qLogTail.length > 0) {
        globalMax = Math.max(globalMax, Number(qLogTail[qLogTail.length - 1]) || 0.0);
      }
      const apexCap = allowExactApex ? globalMax : globalMax * 0.9995;

      function interpTable(tbl, u01, capAtGlobalMax) {
        const fIdx = Math.max(0.0, Math.min(1.0, u01)) * (tbl.length - 1);
        const i0 = Math.floor(fIdx);
        const i1 = Math.min(tbl.length - 1, i0 + 1);
        const frac = fIdx - i0;
        const v0 = Math.max(0.0, Number(tbl[i0]) || 0.0);
        const v1 = (capAtGlobalMax && i1 === tbl.length - 1) ? globalMax : Math.max(0.0, Number(tbl[i1]) || 0.0);
        return Math.min(apexCap, v0 * (1.0 - frac) + v1 * frac);
      }

      let tau = 0.0;
      if (pct > 0.0) {
        const tailQ = Math.max(0.0, 1.0 - pct);
        if (tailQ <= 1e-7 && globalMax > 0.0) {
          tau = apexCap;
        } else if (pct >= 0.90 && Array.isArray(qLogTail) && qLogTail.length > 1) {
          const kMax = qLogTail.length >= 250 ? 6.0 : 5.0;
          const qMinTbl = Math.pow(10.0, -kMax);
          if (tailQ >= qMinTbl) {
            const kDecade = -Math.log10(tailQ);
            tau = interpTable(qLogTail, (kDecade - 1.0) / (kMax - 1.0), false);
          } else {
            const vMin = Math.min(apexCap, Math.max(0.0, Number(qLogTail[qLogTail.length - 1]) || 0.0));
            const alpha = tailQ / qMinTbl;
            tau = vMin * alpha + apexCap * (1.0 - alpha);
          }
        } else if (pct >= 0.99995 && globalMax > 0.0) {
          tau = apexCap;
        } else if (pct >= 0.99 && Array.isArray(qApex) && qApex.length > 1) {
          tau = interpTable(qApex, (pct - 0.99) / 0.01, true);
        } else if (pct >= 0.90 && Array.isArray(qTail) && qTail.length > 1) {
          tau = interpTable(qTail, (pct - 0.90) / 0.10, true);
        } else if (Array.isArray(qArr) && qArr.length > 1) {
          tau = interpTable(qArr, pct, true);
        } else if (globalMax > 0.0) {
          tau = globalMax * Math.min(allowExactApex ? 1.0 : 0.9995, pct);
        }
      }
      return { pct, tau, globalMaxAbs: Math.max(globalMax, 1e-6) };
    }

    function resolveBraggAntinodeThreshold() {
      ensureBraggAntinodeIndex();
      const rawPct = Number(deps.state && deps.state.antinodePercentile);
      const pct = Math.max(0.0, Math.min(1.0, Number.isFinite(rawPct) ? rawPct : 0.9995));
      const metricLabel = (nodalData && nodalData.bragg_antinodes_metric_label) || "Re(F)";
      if (!nodalData || !nodalData.has_phases || braggAntinodeRecords.length === 0) {
        return { pct, tau: 0.0, maxAbs: 1.0, metricLabel };
      }
      const topRecAbs = braggAntinodeRecords[0].absVal;
      if (pct >= 1.0) {
        return { pct, tau: topRecAbs, maxAbs: Math.max(topRecAbs, 1e-6), metricLabel };
      }
      const gTh = resolveQuantileTableTau(
        pct,
        nodalData.bragg_antinode_quantiles,
        nodalData.bragg_antinode_tail_quantiles,
        nodalData.bragg_antinode_apex_quantiles,
        nodalData.bragg_antinode_log_tail_quantiles,
        topRecAbs,
        true
      );
      return { pct, tau: Math.min(topRecAbs, gTh.tau), maxAbs: gTh.globalMaxAbs, metricLabel };
    }

    function getActiveBraggAntinodeMap(preThresh) {
      if (!nodalData || !nodalData.has_phases) return new Map();
      ensureBraggAntinodeIndex();
      const th = preThresh || resolveBraggAntinodeThreshold();
      const sig = `${dataSeq}|${th.pct.toPrecision(8)}|${th.tau.toPrecision(9)}`;
      if (sig === activeBraggMapCacheSig) return activeBraggMapCache;
      const mp = new Map();
      const cutoff = th.tau <= 0.0 ? 0.0 : th.tau * (1.0 - 2e-7);
      for (let i = 0; i < braggAntinodeRecords.length; i++) {
        const rec = braggAntinodeRecords[i];
        if (rec.absVal < cutoff) break;
        mp.set(rec.key, rec);
      }
      activeBraggMapCacheSig = sig;
      activeBraggMapCache = mp;
      return mp;
    }

    function getPeakBraggAntinode(hkl, preThresh) {
      if (!nodalData || !nodalData.has_phases || !Array.isArray(hkl) || hkl.length !== 3) {
        return null;
      }
      ensureBraggAntinodeIndex();
      const rec = braggAntinodeMap.get(`${hkl[0]},${hkl[1]},${hkl[2]}`);
      if (!rec) return null;
      const th = preThresh || resolveBraggAntinodeThreshold();
      const cutoff = th.tau <= 0.0 ? 0.0 : th.tau * (1.0 - 2e-7);
      return rec.absVal >= cutoff ? rec : null;
    }

    function getPeakRawBraggAntinode(hkl) {
      if (!nodalData || !nodalData.has_phases || !Array.isArray(hkl) || hkl.length !== 3) {
        return null;
      }
      ensureBraggAntinodeIndex();
      return braggAntinodeMap.get(`${hkl[0]},${hkl[1]},${hkl[2]}`) || null;
    }

    // Camera matrix matching projectToWulff right-handed SO(3) lab camera coupled with R_gonio
    function buildCameraTransform(Rg) {
      const st = deps.state;
      const yawRad = (st.wulffYawDeg || 0.0) * Math.PI / 180.0;
      const pitchRad = (st.wulffPitchDeg || 0.0) * Math.PI / 180.0;
      const cy = Math.cos(yawRad), sy = Math.sin(yawRad);
      const cp = Math.cos(pitchRad), sp = Math.sin(pitchRad);
      const Rc = [
        [cy, 0.0, -sy],
        [-sp * sy, cp, -sp * cy],
        [cp * sy, sp, cp * cy],
      ];
      return deps.mat3Mul(Rc, Rg);
    }

    function get3DZoom() {
      const z = Number(deps.state && deps.state.recip3dZoom);
      if (!Number.isFinite(z) || z <= 0.0) return 1.0;
      return Math.max(0.01, Math.min(16.0, z));
    }

    function resolveMeanGStar() {
      if (nodalData && Number(nodalData.mean_g_star) > 0) {
        return Number(nodalData.mean_g_star);
      }
      return computeMeanGStarFromUb(deps.getActiveUbMatrix());
    }

    function get3DSceneBounds() {
      const st = deps.state;
      const invDmin = 1.0 / Math.max(0.4, Number(st && st.dMin) || 1.5);
      const meanGStar = resolveMeanGStar();
      // Anchor scene radius to the crystal reciprocal lattice scale (~3.5× mean a⋆) when phased MTZ is active.
      const latticeScaleR = Math.min(invDmin, Math.max(0.015, meanGStar * 3.5));
      const radius = nodalData && nodalData.has_phases ? latticeScaleR : invDmin;
      const cx = Number.isFinite(animCenterG[0]) ? animCenterG[0] : 0.0;
      const cy = Number.isFinite(animCenterG[1]) ? animCenterG[1] : 0.0;
      const cz = Number.isFinite(animCenterG[2]) ? animCenterG[2] : 0.0;
      return { center: [cx, cy, cz], radius: Math.max(0.008, radius), invDmin };
    }

    function compute3DCamParams(center, invScale) {
      const st = deps.state;
      const invDmin = 1.0 / Math.max(0.4, Number(st && st.dMin) || 1.5);
      const cMag = Array.isArray(center)
        ? Math.hypot(center[0] || 0.0, center[1] || 0.0, center[2] || 0.0)
        : 0.0;
      const zSpan = Math.max(2.8, (invDmin + cMag) * invScale + 0.8);
      const camDist = Math.max(4.5, zSpan * 1.35 + 1.6);
      const kD = Math.sqrt(camDist * camDist - 1.0);
      const zScale = 0.92 / zSpan;
      return { camDist, kD, zSpan, zScale, invDmin };
    }

    function projectPoint3D(gSample, Rtot, center, invScale, cx, cy, Rpx, zoom, camDistOpt) {
      const dx = (gSample[0] - center[0]) * invScale;
      const dy = (gSample[1] - center[1]) * invScale;
      const dz = (gSample[2] - center[2]) * invScale;
      const px = Rtot[0][0] * dx + Rtot[0][1] * dy + Rtot[0][2] * dz;
      const py = Rtot[1][0] * dx + Rtot[1][1] * dy + Rtot[1][2] * dz;
      const pz = Rtot[2][0] * dx + Rtot[2][1] * dy + Rtot[2][2] * dz;
      const D = (typeof camDistOpt === "number" && camDistOpt > 1.5)
        ? camDistOpt
        : compute3DCamParams(center, invScale).camDist;
      const kD = Math.sqrt(D * D - 1.0);
      const eyeDist = D - pz;
      const dist = Math.max(0.28, eyeDist);
      const persp = kD / dist;
      const scale = Rpx * zoom;
      const sx = cx + px * persp * scale;
      const sy = cy - py * persp * scale;
      const vis = eyeDist >= 0.28 && Number.isFinite(sx) && Number.isFinite(sy);
      return [sx, sy, pz, D / dist, vis];
    }

    function render3DReciprocalView(stereoCanvas, forceRedraw) {
      const st = deps.state;
      if (!st.showStereo || st.stereoViewMode !== "recip3d") return false;
      const rect = stereoCanvas.getBoundingClientRect();
      if (rect.width < 20 || rect.height < 20) return true;
      const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
      const targetW = Math.round(rect.width * dpr);
      const targetH = Math.round(rect.height * dpr);
      const Rg = deps.getActiveGoniometerR();
      const ub = deps.getActiveUbMatrix();
      const meanGStar = (nodalData && Number(nodalData.mean_g_star) > 0)
        ? Number(nodalData.mean_g_star)
        : computeMeanGStarFromUb(ub);

      if (!Number.isFinite(panCenterG[0]) || !Number.isFinite(panCenterG[1]) || !Number.isFinite(panCenterG[2])) {
        panCenterG = [0.0, 0.0, 0.0];
      }
      const tgtCenterG = resolveCameraCenterG();
      if (!Number.isFinite(animCenterG[0]) || !Number.isFinite(animCenterG[1]) || !Number.isFinite(animCenterG[2])) {
        animCenterG = [tgtCenterG[0], tgtCenterG[1], tgtCenterG[2]];
      }
      const zoom3d = get3DZoom();

      // Smoothly glide 3D camera center toward tgtCenterG when clicking a peak or resetting to Origin (0,0,0)
      lastGlideCanvas = stereoCanvas;
      const remDist = Math.hypot(
        tgtCenterG[0] - animCenterG[0],
        tgtCenterG[1] - animCenterG[1],
        tgtCenterG[2] - animCenterG[2]
      );
      let animStillGliding = false;
      if (remDist > 1e-6) {
        const snapEps = Math.max(1e-5, meanGStar * 0.008);
        if (remDist <= snapEps || typeof requestAnimationFrame !== "function") {
          animCenterG = [tgtCenterG[0], tgtCenterG[1], tgtCenterG[2]];
        } else {
          const alpha = 0.32;
          animCenterG = [
            animCenterG[0] + (tgtCenterG[0] - animCenterG[0]) * alpha,
            animCenterG[1] + (tgtCenterG[1] - animCenterG[1]) * alpha,
            animCenterG[2] + (tgtCenterG[2] - animCenterG[2]) * alpha,
          ];
          animStillGliding = true;
        }
      }
      if (animStillGliding && glideAnimRafId === null && typeof requestAnimationFrame === "function") {
        glideAnimRafId = requestAnimationFrame(() => {
          glideAnimRafId = null;
          if (lastGlideCanvas && deps.state.showStereo && deps.state.stereoViewMode === "recip3d") {
            render3DReciprocalView(lastGlideCanvas, true);
          }
        });
      }

      const hovRef = st.hoveredPeakObj ? `${st.hoveredPeakObj.id}:${(st.hoveredPeakObj.hkl || []).join(",")}` : String(st.hoveredPeakId);
      const selRef = st.selectedPeakObj ? `${st.selectedPeakObj.id}:${(st.selectedPeakObj.hkl || []).join(",")}` : String(st.selectedPeakId);
      const zonesKey = st.showZoneArcs ? `${st.selectedZoneId || ""}:${Array.from(st.activeZones || []).join(",")}` : "off";
      const mtzOverlaySig = typeof deps.getMtzOverlaySig === "function" ? deps.getMtzOverlaySig() : "";
      const sig = [
        targetW, targetH,
        (st.wulffYawDeg || 0).toFixed(3),
        (st.wulffPitchDeg || 0).toFixed(3),
        zoom3d.toFixed(4),
        st.wulffExpanded ? 1 : 0,
        st.wulffScope,
        st.wulffColorMode,
        Number(st.colorPercentile ?? 0.50).toFixed(3),
        deps.getColorCrossover().toFixed(3),
        st.showWulffFriedel ? 1 : 0,
        st.showNodalPoints ? 1 : 0,
        st.showBraggPeaks === false ? 0 : 1,
        st.showAntinodes ? 1 : 0,
        Number(st.antinodePercentile ?? 0.9995).toFixed(6),
        animCenterG[0].toFixed(5), animCenterG[1].toFixed(5), animCenterG[2].toFixed(5),
        st.dMin, st.lamMin, st.lamMax,
        st.selectedBank === null || st.selectedBank === undefined ? "all" : st.selectedBank,
        zonesKey, hovRef, selRef,
        dataSeq,
        mtzOverlaySig,
        decodedCacheSig,
        st.goniometerLocked === false ? 0 : 1,
        Array.isArray(st.gonioAxisLocks) ? st.gonioAxisLocks.map(b => (b ? 1 : 0)).join("") : "",
        Rg[0][0].toFixed(5), Rg[0][1].toFixed(5), Rg[0][2].toFixed(5),
        Rg[1][0].toFixed(5), Rg[1][1].toFixed(5), Rg[1][2].toFixed(5),
        Rg[2][0].toFixed(5), Rg[2][1].toFixed(5), Rg[2][2].toFixed(5),
      ].join("|");

      if (!forceRedraw && sig === last3DRenderSig && stereoCanvas.width === targetW && stereoCanvas.height === targetH) {
        return true;
      }
      last3DRenderSig = sig;
      if (stereoCanvas.width !== targetW || stereoCanvas.height !== targetH) {
        stereoCanvas.width = targetW;
        stereoCanvas.height = targetH;
      }

      const ctx = stereoCanvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const w = rect.width;
      const h = rect.height;
      ctx.clearRect(0, 0, w, h);

      // Deep space reciprocal background
      const bg = ctx.createRadialGradient(w * 0.5, h * 0.5, 8, w * 0.5, h * 0.5, Math.max(w, h) * 0.68);
      bg.addColorStop(0, "rgba(13, 20, 40, 0.97)");
      bg.addColorStop(1, "rgba(5, 8, 18, 0.99)");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.5;
      const Rpx = Math.min(w, h) * 0.41;
      const zoom = zoom3d;
      const isExp = Boolean(st.wulffExpanded);
      const Rtot = buildCameraTransform(Rg);
      const bounds = get3DSceneBounds();
      const center = bounds.center;
      const sceneR = bounds.radius;
      const invScale = 1.0 / sceneR;
      const camParams = compute3DCamParams(center, invScale);

      // Subtle outer 1/d_min resolution sphere silhouette centered at reciprocal origin (0,0,0)
      const camRight = [Rtot[0][0], Rtot[0][1], Rtot[0][2]];
      const camUp = [Rtot[1][0], Rtot[1][1], Rtot[1][2]];
      if (bounds.invDmin > 1e-6) {
        ctx.save();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.16)";
        ctx.lineWidth = 1.0;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        const nSeg = 64;
        for (let s = 0; s <= nSeg; s++) {
          const th = (2.0 * Math.PI * s) / nSeg;
          const ct = Math.cos(th), stt = Math.sin(th);
          const gp = [
            bounds.invDmin * (ct * camRight[0] + stt * camUp[0]),
            bounds.invDmin * (ct * camRight[1] + stt * camUp[1]),
            bounds.invDmin * (ct * camRight[2] + stt * camUp[2]),
          ];
          const pr = projectPoint3D(gp, Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
          if (s === 0) ctx.moveTo(pr[0], pr[1]);
          else ctx.lineTo(pr[0], pr[1]);
        }
        ctx.stroke();
        ctx.restore();
      }

      // 1. Stationary Lab-frame polychromatic Ewald "horns" (detector active scattering volume)
      if (typeof deps.getLabEwaldHorns === "function") {
        const hornGeom = deps.getLabEwaldHorns();
        if (hornGeom && Array.isArray(hornGeom.banks) && hornGeom.banks.length > 0) {
          const RgT = [
            [Rg[0][0], Rg[1][0], Rg[2][0]],
            [Rg[0][1], Rg[1][1], Rg[2][1]],
            [Rg[0][2], Rg[1][2], Rg[2][2]],
          ];
          const projectLab3D = (gLab) => {
            const gS = [
              RgT[0][0] * gLab[0] + RgT[0][1] * gLab[1] + RgT[0][2] * gLab[2],
              RgT[1][0] * gLab[0] + RgT[1][1] * gLab[1] + RgT[1][2] * gLab[2],
              RgT[2][0] * gLab[0] + RgT[2][1] * gLab[1] + RgT[2][2] * gLab[2],
            ];
            return projectPoint3D(gS, Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
          };
          const unlocked = st.goniometerLocked === false;
          const manyBanks = hornGeom.banks.length > 14;
          ctx.save();
          if (unlocked && Array.isArray(hornGeom.kiLab) && hornGeom.kiLab.length === 3) {
            const beamLen = sceneR * 0.34;
            const p0 = projectLab3D([
              -hornGeom.kiLab[0] * beamLen,
              -hornGeom.kiLab[1] * beamLen,
              -hornGeom.kiLab[2] * beamLen,
            ]);
            const p1 = projectLab3D([
              hornGeom.kiLab[0] * beamLen * 0.55,
              hornGeom.kiLab[1] * beamLen * 0.55,
              hornGeom.kiLab[2] * beamLen * 0.55,
            ]);
            if (p0[4] && p1[4]) {
              ctx.strokeStyle = "rgba(251, 191, 36, 0.50)";
              ctx.lineWidth = isExp ? 1.3 : 1.0;
              ctx.setLineDash([3, 3]);
              ctx.beginPath();
              ctx.moveTo(p0[0], p0[1]);
              ctx.lineTo(p1[0], p1[1]);
              ctx.stroke();
              ctx.setLineDash([]);
            }
          }
          for (let bi = 0; bi < hornGeom.banks.length; bi++) {
            const bk = hornGeom.banks[bi];
            const inLoop = bk.innerLoopLab;
            const outLoop = bk.outerLoopLab;
            if (!Array.isArray(inLoop) || !Array.isArray(outLoop) || inLoop.length < 3 || outLoop.length !== inLoop.length) {
              continue;
            }
            const nPts = inLoop.length;
            const prIn = new Array(nPts);
            const prOut = new Array(nPts);
            for (let k = 0; k < nPts; k++) {
              prIn[k] = projectLab3D(inLoop[k]);
              prOut[k] = projectLab3D(outLoop[k]);
            }
            if (unlocked && !manyBanks) {
              ctx.fillStyle = "rgba(251, 191, 36, 0.045)";
              for (let k = 0; k < nPts; k++) {
                const kn = (k + 1) % nPts;
                if (!prIn[k][4] || !prIn[kn][4] || !prOut[k][4] || !prOut[kn][4]) continue;
                ctx.beginPath();
                ctx.moveTo(prIn[k][0], prIn[k][1]);
                ctx.lineTo(prIn[kn][0], prIn[kn][1]);
                ctx.lineTo(prOut[kn][0], prOut[kn][1]);
                ctx.lineTo(prOut[k][0], prOut[k][1]);
                ctx.closePath();
                ctx.fill();
              }
            }
            const corners = Array.isArray(bk.cornerIdx) ? bk.cornerIdx : [0];
            if (unlocked || !manyBanks) {
              ctx.strokeStyle = unlocked ? "rgba(251, 191, 36, 0.42)" : "rgba(56, 189, 248, 0.14)";
              ctx.lineWidth = unlocked ? (isExp ? 1.1 : 0.9) : 0.7;
              ctx.beginPath();
              for (let ci = 0; ci < corners.length; ci++) {
                const idx = corners[ci];
                if (idx >= 0 && idx < nPts && prIn[idx][4] && prOut[idx][4]) {
                  ctx.moveTo(prIn[idx][0], prIn[idx][1]);
                  ctx.lineTo(prOut[idx][0], prOut[idx][1]);
                }
              }
              ctx.stroke();
            }
            ctx.strokeStyle = unlocked ? "rgba(45, 212, 191, 0.62)" : "rgba(45, 212, 191, 0.16)";
            ctx.lineWidth = unlocked ? (isExp ? 1.25 : 1.0) : 0.75;
            ctx.setLineDash([3, 3]);
            ctx.beginPath();
            let penDown = false;
            for (let k = 0; k <= nPts; k++) {
              const pt = prIn[k % nPts];
              if (!pt[4]) { penDown = false; continue; }
              if (!penDown) { ctx.moveTo(pt[0], pt[1]); penDown = true; }
              else ctx.lineTo(pt[0], pt[1]);
            }
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.strokeStyle = unlocked ? "rgba(251, 191, 36, 0.76)" : "rgba(56, 189, 248, 0.22)";
            ctx.lineWidth = unlocked ? (isExp ? 1.45 : 1.15) : 0.85;
            ctx.beginPath();
            penDown = false;
            for (let k = 0; k <= nPts; k++) {
              const pt = prOut[k % nPts];
              if (!pt[4]) { penDown = false; continue; }
              if (!penDown) { ctx.moveTo(pt[0], pt[1]); penDown = true; }
              else ctx.lineTo(pt[0], pt[1]);
            }
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // 2. Active Laue Zone reciprocal planes (G . t_uvw = 0 through origin) & zone-intersection axes
      const actZones = deps.getActiveZoneObjects();
      if (st.showZoneArcs && ub && Array.isArray(actZones) && actZones.length > 0) {
        const invUb = deps.mat3Inv(ub);
        if (invUb) {
          const planeR = sceneR * 0.92;
          const zNormals = [];
          ctx.save();
          for (let zi = 0; zi < Math.min(actZones.length, 6); zi++) {
            const z = actZones[zi];
            if (!Array.isArray(z.uvw) || z.uvw.length !== 3) continue;
            const u = z.uvw[0], v = z.uvw[1], ww = z.uvw[2];
            const tx = invUb[0][0] * u + invUb[1][0] * v + invUb[2][0] * ww;
            const ty = invUb[0][1] * u + invUb[1][1] * v + invUb[2][1] * ww;
            const tz = invUb[0][2] * u + invUb[1][2] * v + invUb[2][2] * ww;
            const tn = Math.hypot(tx, ty, tz);
            if (tn < 1e-8) continue;
            const nHat = [tx / tn, ty / tn, tz / tn];
            zNormals.push({ nHat, color: z.rainbow_color || "#38bdf8", label: z.label });
            const ref = Math.abs(nHat[0]) < 0.85 ? [1, 0, 0] : [0, 1, 0];
            let e1x = nHat[1] * ref[2] - nHat[2] * ref[1];
            let e1y = nHat[2] * ref[0] - nHat[0] * ref[2];
            let e1z = nHat[0] * ref[1] - nHat[1] * ref[0];
            const e1n = Math.hypot(e1x, e1y, e1z) || 1.0;
            e1x /= e1n; e1y /= e1n; e1z /= e1n;
            const e2x = nHat[1] * e1z - nHat[2] * e1y;
            const e2y = nHat[2] * e1x - nHat[0] * e1z;
            const e2z = nHat[0] * e1y - nHat[1] * e1x;

            ctx.beginPath();
            const nSeg = 48;
            for (let s = 0; s <= nSeg; s++) {
              const th = (2.0 * Math.PI * s) / nSeg;
              const ct = Math.cos(th), stt = Math.sin(th);
              const gp = [
                planeR * (ct * e1x + stt * e2x),
                planeR * (ct * e1y + stt * e2y),
                planeR * (ct * e1z + stt * e2z),
              ];
              const pr = projectPoint3D(gp, Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
              if (s === 0) ctx.moveTo(pr[0], pr[1]);
              else ctx.lineTo(pr[0], pr[1]);
            }
            ctx.closePath();
            ctx.fillStyle = "rgba(56, 189, 248, 0.045)";
            ctx.fill();
            ctx.strokeStyle = z.rainbow_color || "#38bdf8";
            ctx.globalAlpha = 0.58;
            ctx.lineWidth = st.selectedZoneId === z.zone_id ? 2.0 : 1.15;
            ctx.stroke();
            ctx.globalAlpha = 1.0;
          }

          if (st.showNodalPoints && zNormals.length >= 2) {
            ctx.setLineDash([4, 3]);
            for (let i = 0; i < zNormals.length; i++) {
              for (let j = i + 1; j < zNormals.length; j++) {
                const a = zNormals[i].nHat, b = zNormals[j].nHat;
                const lx = a[1] * b[2] - a[2] * b[1];
                const ly = a[2] * b[0] - a[0] * b[2];
                const lz = a[0] * b[1] - a[1] * b[0];
                const ln = Math.hypot(lx, ly, lz);
                if (ln < 1e-4) continue;
                const ux = (lx / ln) * planeR, uy = (ly / ln) * planeR, uz = (lz / ln) * planeR;
                const pA = projectPoint3D([-ux, -uy, -uz], Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
                const pB = projectPoint3D([ux, uy, uz], Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
                ctx.beginPath();
                ctx.moveTo(pA[0], pA[1]);
                ctx.lineTo(pB[0], pB[1]);
                ctx.strokeStyle = "rgba(251, 191, 36, 0.52)";
                ctx.lineWidth = 1.2;
                ctx.stroke();
              }
            }
            ctx.setLineDash([]);
          }
          ctx.restore();
        }
      }

      // 3. Reciprocal lattice basis axes {a*, b*, c*} through origin (0,0,0)
      if (ub) {
        const axisCols = ["#f87171", "#4ade80", "#60a5fa"];
        const axisNames = ["a⋆", "b⋆", "c⋆"];
        const pOrig = projectPoint3D([0, 0, 0], Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
        ctx.save();
        for (let d = 0; d < 3; d++) {
          const axVec = [ub[0][d], ub[1][d], ub[2][d]];
          const axNorm = Math.hypot(axVec[0], axVec[1], axVec[2]) || 1.0;
          const lenG = Math.min(sceneR * 0.85, Math.max(axNorm * 2.0, sceneR * 0.35));
          const tip = [(axVec[0] / axNorm) * lenG, (axVec[1] / axNorm) * lenG, (axVec[2] / axNorm) * lenG];
          const pTip = projectPoint3D(tip, Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
          if (!pOrig[4] || !pTip[4]) continue;
          ctx.beginPath();
          ctx.moveTo(pOrig[0], pOrig[1]);
          ctx.lineTo(pTip[0], pTip[1]);
          ctx.strokeStyle = axisCols[d];
          ctx.lineWidth = 1.8;
          ctx.stroke();
          ctx.font = isExp ? "bold 10.5px monospace" : "bold 9px monospace";
          ctx.fillStyle = axisCols[d];
          ctx.fillText(axisNames[d], pTip[0] + 4, pTip[1] - 3);
        }
        ctx.restore();
      }

      // 4. Collect & render 3D Bragg reflections with integer-dyadic coherence-window LOD
      const antiThresh3D = (nodalData && nodalData.has_phases && st.showAntinodes)
        ? resolveBraggAntinodeThreshold()
        : null;
      const activeAntiMap3D = antiThresh3D ? getActiveBraggAntinodeMap(antiThresh3D) : null;
      const hasActiveAnti3D = Boolean(activeAntiMap3D && activeAntiMap3D.size > 0);

      lastAntinode3DSummary = {
        total: 0,
        inView: 0,
        byKey: {},
        tau: antiThresh3D ? antiThresh3D.tau : 0.0,
        metricLabel: antiThresh3D ? antiThresh3D.metricLabel : ((nodalData && nodalData.bragg_antinodes_metric_label) || "Re(F)"),
      };
      const antiInViewByLookupKey = new Map();
      const isInViewFn = typeof deps.isAntinodePeakInView3D === "function" ? deps.isAntinodePeakInView3D : null;
      const evalAntiInView = (gx, gy, gz, hkKey, isFriedel) => {
        const lk = `${isFriedel ? "-" : "+"}:${hkKey}`;
        const cached = antiInViewByLookupKey.get(lk);
        if (cached !== undefined) return cached;
        const inV = Boolean(isInViewFn ? isInViewFn([gx, gy, gz], hkKey, isFriedel) : false);
        antiInViewByLookupKey.set(lk, inV);
        return inV;
      };

      screenPeakHits3D = [];
      const drawList = [];
      if (ub) {
        const showOrdinaryPeaks = st.showBraggPeaks !== false;
        const emittedPeakSet = new Set();
        const emittedAntiKeys = new Set();
        const lookupFn = typeof deps.getPeakByHklKey === "function" ? deps.getPeakByHklKey : null;
        const hasExplicitPool = Boolean(lookupFn || typeof deps.getRecip3DPeakPool === "function");
        let fallbackByHkl = null;
        const getPeakForKey = (hk) => {
          if (lookupFn) return lookupFn(hk);
          if (!fallbackByHkl) {
            fallbackByHkl = new Map();
            const rawP = (typeof deps.getRecip3DPeakPool === "function")
              ? (deps.getRecip3DPeakPool() || [])
              : ((deps.getWulffVisiblePool(w, h) || {}).visiblePeaks || []);
            for (let i = 0; i < rawP.length; i++) {
              const p = rawP[i];
              if (p && Array.isArray(p.hkl) && p.hkl.length === 3) {
                fallbackByHkl.set(p._hklKey || `${p.hkl[0]},${p.hkl[1]},${p.hkl[2]}`, p);
              }
            }
          }
          const found = fallbackByHkl.get(hk);
          if (found || hasExplicitPool) return found || null;
          const rec = braggAntinodeMap.get(hk);
          if (!rec) return null;
          const gx = ub[0][0] * rec.hkl[0] + ub[0][1] * rec.hkl[1] + ub[0][2] * rec.hkl[2];
          const gy = ub[1][0] * rec.hkl[0] + ub[1][1] * rec.hkl[1] + ub[1][2] * rec.hkl[2];
          const gz = ub[2][0] * rec.hkl[0] + ub[2][1] * rec.hkl[1] + ub[2][2] * rec.hkl[2];
          const gNorm = Math.hypot(gx, gy, gz);
          if (!(gNorm > 1e-8) || (1.0 / gNorm) < (Number(st.dMin) || 0.0) - 1e-6) return null;
          const syn = { id: -(fallbackByHkl.size + 1), hkl: rec.hkl.slice(), _hklKey: hk };
          fallbackByHkl.set(hk, syn);
          return syn;
        };

        if (hasActiveAnti3D) {
          activeAntiMap3D.forEach((aHit, hk) => {
            let p = getPeakForKey(hk);
            let isFr = false;
            if (!p && st.showWulffFriedel && aHit.friedelKey) {
              p = getPeakForKey(aHit.friedelKey);
              isFr = Boolean(p);
            }
            if (!p || !Array.isArray(p.hkl) || p.hkl.length !== 3) return;
            const sgn = isFr ? -1.0 : 1.0;
            const gx = sgn * (ub[0][0] * p.hkl[0] + ub[0][1] * p.hkl[1] + ub[0][2] * p.hkl[2]);
            const gy = sgn * (ub[1][0] * p.hkl[0] + ub[1][1] * p.hkl[1] + ub[1][2] * p.hkl[2]);
            const gz = sgn * (ub[2][0] * p.hkl[0] + ub[2][1] * p.hkl[1] + ub[2][2] * p.hkl[2]);
            const inV = evalAntiInView(gx, gy, gz, hk, isFr);
            lastAntinode3DSummary.total += 1;
            if (inV) lastAntinode3DSummary.inView += 1;
            lastAntinode3DSummary.byKey[hk] = inV;
          });
        }

        const r00 = Rtot[0][0], r01 = Rtot[0][1], r02 = Rtot[0][2];
        const r10 = Rtot[1][0], r11 = Rtot[1][1], r12 = Rtot[1][2];
        const r20 = Rtot[2][0], r21 = Rtot[2][1], r22 = Rtot[2][2];
        const c0 = center[0], c1 = center[1], c2 = center[2];
        const camD = camParams.camDist;
        const camKD = camParams.kD;
        const projScale = Rpx * zoom;

        // Screen-space pixel footprint Δq(z) = z tan(Δθ) relative to a* (coherence length L_coh(z) = 2π / Δq(z)):
        // Integer dyadic sublattice stride S(z) = 2^max(0, floor(log2(Δq(z) / a*))) renders only h ≡ k ≡ l ≡ 0 (mod S).
        const tauPx = isExp ? 62.0 : 47.0;
        const wFadeOctaves = 0.55;
        const fadeHiRatio = Math.pow(2.0, wFadeOctaves);
        const invWFadeOctaves = 1.0 / wFadeOctaves;
        let dqPerEyeDistOverAStar = tauPx / Math.max(
          1e-9,
          Math.max(1e-5, meanGStar) * invScale * projScale * camKD
        );

        const tryPushSpot = (p, gx, gy, gz, isFocus, isFriedel, aHit, hkKey, shellStride = 0, mustKeep = true) => {
          const dx = (gx - c0) * invScale;
          const dy = (gy - c1) * invScale;
          const dz = (gz - c2) * invScale;
          const pz = r20 * dx + r21 * dy + r22 * dz;
          const eyeDist = camD - pz;
          if (eyeDist < 0.28) return false;
          const px = r00 * dx + r01 * dy + r02 * dz;
          const py = r10 * dx + r11 * dy + r12 * dz;
          let lodFade = 1.0;
          if (!mustKeep && shellStride > 0) {
            const rEye = Math.hypot(px, py, eyeDist);
            const dqOverAStar = dqPerEyeDistOverAStar * rEye;
            const twoS = 2.0 * shellStride;
            if (dqOverAStar >= twoS) return false;
            if (dqOverAStar * fadeHiRatio > twoS) {
              const t01 = Math.log2(twoS / Math.max(1e-9, dqOverAStar)) * invWFadeOctaves;
              lodFade = t01 * t01 * (3.0 - 2.0 * t01);
            }
          }
          const persp = camKD / eyeDist;
          const ps = persp * projScale;
          const sx = cx + px * ps;
          if (sx < -20 || sx > w + 20) return false;
          const sy = cy - py * ps;
          if (sy < -20 || sy > h + 20) return false;
          if (!Number.isFinite(sx) || !Number.isFinite(sy)) return false;
          const antiInView = aHit ? evalAntiInView(gx, gy, gz, hkKey, isFriedel) : false;
          drawList.push({
            p,
            x: sx,
            y: sy,
            z: pz,
            sc: camD / eyeDist,
            lodFade,
            isFocus,
            isFriedel,
            aHit,
            antiInView,
          });
          return true;
        };

        if (showOrdinaryPeaks) {
          const peaks = (typeof deps.getRecip3DPeakPool === "function")
            ? (deps.getRecip3DPeakPool() || [])
            : ((deps.getWulffVisiblePool(w, h) || {}).visiblePeaks || []);
          const lodInfo = (typeof deps.getRecip3DLodInfo === "function") ? deps.getRecip3DLodInfo() : null;
          const hasLatticeLod = Boolean(lodInfo && lodInfo.order && lodInfo.order.length === peaks.length);
          if (hasLatticeLod && lodInfo.aStar > 1e-6) {
            dqPerEyeDistOverAStar = tauPx / Math.max(1e-9, lodInfo.aStar * invScale * projScale * camKD);
          }
          const gMaxPool = (hasLatticeLod && lodInfo.maxGMag > 1e-6)
            ? lodInfo.maxGMag
            : (1.0 / Math.max(0.25, Number(st.dMin) || 1.5));
          const pairedRatio = hasLatticeLod ? (lodInfo.pairedRatio || 0.0) : 0.0;
          const friedelMult = st.showWulffFriedel ? Math.max(1.0, 2.0 - pairedRatio) : 1.0;
          const baseMinCount = Math.max(24, Math.round((isExp ? 160 : 100) / friedelMult));
          const cMag = Math.hypot(c0, c1, c2);
          const minEyeDist = Math.max(0.28, camD - (gMaxPool + cMag) * invScale);
          const maxEyeDist = camD + (gMaxPool + cMag) * invScale;
          const minDqOverAStar = dqPerEyeDistOverAStar * minEyeDist;
          const maxDqOverAStar = dqPerEyeDistOverAStar * maxEyeDist;

          const emitPeakByIdx = (idx, shellStride) => {
            const p = peaks[idx];
            if (!p || emittedPeakSet.has(p) || !Array.isArray(p.hkl) || p.hkl.length !== 3) return;
            const hk = p._hklKey || `${p.hkl[0]},${p.hkl[1]},${p.hkl[2]}`;
            const aHit = hasActiveAnti3D ? (activeAntiMap3D.get(hk) || null) : null;
            const isFocus = deps.isSameReflection(p, st.selectedPeakObj) || deps.isSameReflection(p, st.hoveredPeakObj);
            const mustKeep = Boolean(aHit || isFocus);

            const gx = hasLatticeLod ? lodInfo.gx[idx] : (ub[0][0] * p.hkl[0] + ub[0][1] * p.hkl[1] + ub[0][2] * p.hkl[2]);
            const gy = hasLatticeLod ? lodInfo.gy[idx] : (ub[1][0] * p.hkl[0] + ub[1][1] * p.hkl[1] + ub[1][2] * p.hkl[2]);
            const gz = hasLatticeLod ? lodInfo.gz[idx] : (ub[2][0] * p.hkl[0] + ub[2][1] * p.hkl[1] + ub[2][2] * p.hkl[2]);
            let emittedDirect = false;
            if (tryPushSpot(p, gx, gy, gz, isFocus, false, aHit, hk, shellStride, mustKeep)) {
              emittedDirect = true;
              if (aHit) emittedAntiKeys.add(hk);
            }

            if (st.showWulffFriedel) {
              const mIdx = hasLatticeLod && lodInfo.mateIdx ? lodInfo.mateIdx[idx] : -1;
              if (mIdx < 0) {
                const fKey = p._friedelKey || `${-p.hkl[0]},${-p.hkl[1]},${-p.hkl[2]}`;
                const aHitF = hasActiveAnti3D ? (activeAntiMap3D.get(fKey) || null) : null;
                if (tryPushSpot(p, -gx, -gy, -gz, false, true, aHitF, fKey, shellStride, Boolean(aHitF))) {
                  if (aHitF) emittedAntiKeys.add(fKey);
                }
              }
            }
            if (emittedDirect) emittedPeakSet.add(p);
          };

          if (hasLatticeLod && lodInfo.levelEnds && lodInfo.levelEnds.length > 0) {
            const ord = lodInfo.order;
            const ends = lodInfo.levelEnds;
            const strides = lodInfo.levelStride;
            let baseSkeletonLvl = 0;
            while (baseSkeletonLvl + 1 < ends.length && ends[baseSkeletonLvl] < baseMinCount) {
              baseSkeletonLvl++;
            }
            let stoppedBeforeFull = false;
            let startRank = 0;
            for (let sh = 0; sh < ends.length; sh++) {
              const endRank = ends[sh];
              let shellStride = 0;
              if (peaks.length > 600 && sh > baseSkeletonLvl) {
                shellStride = (strides && strides[sh] > 0) ? strides[sh] : 1;
                if (minDqOverAStar >= 2.0 * shellStride) {
                  stoppedBeforeFull = true;
                  break;
                }
                if (maxDqOverAStar * fadeHiRatio > 2.0 * shellStride) {
                  stoppedBeforeFull = true;
                }
              }
              for (let r = startRank; r < endRank; r++) {
                emitPeakByIdx(ord[r], shellStride);
              }
              startRank = endRank;
            }
            if (stoppedBeforeFull) {
              const focusCandidates = [st.selectedPeakObj, st.hoveredPeakObj];
              for (let fc = 0; fc < focusCandidates.length; fc++) {
                const fp = focusCandidates[fc];
                if (!fp || !Array.isArray(fp.hkl) || fp.hkl.length !== 3) continue;
                const matchP = getPeakForKey(`${fp.hkl[0]},${fp.hkl[1]},${fp.hkl[2]}`);
                if (matchP && !emittedPeakSet.has(matchP)) {
                  emittedPeakSet.add(matchP);
                  const hk = matchP._hklKey || `${matchP.hkl[0]},${matchP.hkl[1]},${matchP.hkl[2]}`;
                  const aHit = hasActiveAnti3D ? (activeAntiMap3D.get(hk) || null) : null;
                  if (aHit) emittedAntiKeys.add(hk);
                  const gx = ub[0][0] * matchP.hkl[0] + ub[0][1] * matchP.hkl[1] + ub[0][2] * matchP.hkl[2];
                  const gy = ub[1][0] * matchP.hkl[0] + ub[1][1] * matchP.hkl[1] + ub[1][2] * matchP.hkl[2];
                  const gz = ub[2][0] * matchP.hkl[0] + ub[2][1] * matchP.hkl[1] + ub[2][2] * matchP.hkl[2];
                  tryPushSpot(matchP, gx, gy, gz, true, false, aHit, hk, 0.0, true);
                }
              }
            }
          } else {
            for (let i = 0; i < peaks.length; i++) {
              emitPeakByIdx(i, 0.0);
            }
          }
        }

        // Always emit active top-percentile Bragg antinode peaks even when Peaks is OFF or zoomed out
        if (hasActiveAnti3D) {
          activeAntiMap3D.forEach((aHit, hk) => {
            if (emittedAntiKeys.has(hk)) return;
            let p = getPeakForKey(hk);
            let isFriedel = false;
            if (!p && st.showWulffFriedel && aHit.friedelKey) {
              p = getPeakForKey(aHit.friedelKey);
              isFriedel = Boolean(p);
            }
            if (!p || !Array.isArray(p.hkl) || p.hkl.length !== 3) return;
            emittedAntiKeys.add(hk);
            const sgn = isFriedel ? -1.0 : 1.0;
            const gx = sgn * (ub[0][0] * p.hkl[0] + ub[0][1] * p.hkl[1] + ub[0][2] * p.hkl[2]);
            const gy = sgn * (ub[1][0] * p.hkl[0] + ub[1][1] * p.hkl[1] + ub[1][2] * p.hkl[2]);
            const gz = sgn * (ub[2][0] * p.hkl[0] + ub[2][1] * p.hkl[1] + ub[2][2] * p.hkl[2]);
            const isFocus = !isFriedel && (deps.isSameReflection(p, st.selectedPeakObj) || deps.isSameReflection(p, st.hoveredPeakObj));
            tryPushSpot(p, gx, gy, gz, isFocus, isFriedel, aHit, hk);
          });
        }

        drawList.sort((a, b) => a.z - b.z);
        const zoomDotScale = Math.max(0.48, Math.min(1.22, Math.pow(Math.max(0.25, zoom), 0.25)));
        for (let i = 0; i < drawList.length; i++) {
          const it = drawList[i];
          const fadeHit = it.lodFade ?? 1.0;
          if ((!it.isFriedel || it.aHit) && fadeHit >= 0.25) {
            const rBase = (isExp ? 3.5 : 2.7) * zoomDotScale * Math.max(0.58, Math.min(1.55, it.sc));
            const rad = it.isFocus ? rBase + 2.4 : rBase;
            screenPeakHits3D.push({
              peak: it.p,
              x: it.x,
              y: it.y,
              r: Math.max(6.5, rad + 3.5),
              z: it.z,
              isFriedel: Boolean(it.isFriedel),
            });
          }
        }
      }

      if (drawList.length > 0) {
        const drawOutlineOnNormalSpots = drawList.length <= 3200;
        const zoomDotScale = Math.max(0.48, Math.min(1.22, Math.pow(Math.max(0.25, zoom), 0.25)));
        ctx.save();
        for (let i = 0; i < drawList.length; i++) {
          const it = drawList[i];
          const aHit = it.aHit;
          const aInView = Boolean(aHit && it.antiInView);
          const outOfHorn = it.p && it.p._inEwaldHorn === false && !aHit;
          const fade = (it.isFocus || aHit) ? 1.0 : (it.lodFade ?? 1.0);
          const rBase = (isExp ? 3.5 : 2.7) * zoomDotScale * Math.max(0.58, Math.min(1.55, it.sc));
          const rawRad = it.isFocus
            ? rBase + 2.4
            : (aInView
                ? rBase * 1.32
                : (aHit ? rBase * 1.08 : (it.isFriedel ? rBase * 0.78 : (outOfHorn ? rBase * 0.76 : rBase))));
          const rad = fade < 0.999 ? rawRad * (0.42 + 0.58 * fade) : rawRad;
          const isPosRe = aHit ? (aHit.score >= 0.0) : true;
          const col = aInView
            ? (isPosRe ? "#fde047" : "#e879f9")
            : deps.getWulffPeakColor(it.p);
          if (aHit) {
            const ringCol = aInView
              ? (isPosRe ? "#fef08a" : "#f0abfc")
              : (isPosRe ? "#f59e0b" : "#c084fc");
            ctx.beginPath();
            ctx.arc(it.x, it.y, rad + (aInView ? 1.85 : 1.9), 0, Math.PI * 2);
            ctx.strokeStyle = ringCol;
            ctx.globalAlpha = aInView ? 0.98 : 0.84;
            ctx.lineWidth = isExp ? (aInView ? 1.85 : 1.45) : (aInView ? 1.5 : 1.15);
            ctx.stroke();
          }
          const depth01 = Math.max(0.0, Math.min(1.0, 0.5 + 0.5 * (it.z / camParams.zSpan)));
          const baseAlpha = aHit
            ? (aInView ? 1.0 : 0.86)
            : (0.54 + 0.36 * depth01);
          const normalAlpha = outOfHorn ? baseAlpha * 0.28 : baseAlpha;
          ctx.beginPath();
          ctx.arc(it.x, it.y, rad, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.globalAlpha = (it.isFocus ? 1.0 : (it.isFriedel ? 0.36 * normalAlpha : normalAlpha)) * fade;
          ctx.fill();
          if (it.isFocus || aHit || (!outOfHorn && st.goniometerLocked === false) || drawOutlineOnNormalSpots) {
            ctx.lineWidth = it.isFocus ? 1.8 : (aInView ? 1.1 : (outOfHorn ? 0.55 : 0.75));
            ctx.strokeStyle = it.isFocus
              ? "#ffffff"
              : (!outOfHorn && st.goniometerLocked === false && !aHit ? "rgba(254, 240, 138, 0.85)" : "rgba(7, 9, 19, 0.85)");
            ctx.stroke();
          }
          if (it.isFocus && Array.isArray(it.p.hkl)) {
            ctx.globalAlpha = 1.0;
            const lbl = `(${it.p.hkl.join(",")})`;
            ctx.font = isExp ? "bold 10px monospace" : "bold 8.5px monospace";
            ctx.fillStyle = "#070913";
            ctx.fillText(lbl, it.x + rad + 4, it.y - 3);
            ctx.fillStyle = "#fde047";
            ctx.fillText(lbl, it.x + rad + 3, it.y - 4);
          }
        }
        ctx.globalAlpha = 1.0;
        ctx.restore();
      }

      // Subtle crosshair when free-panned away from Origin (0,0,0)
      if (hasCustomPanOffset && Math.hypot(center[0], center[1], center[2]) > 1e-5) {
        const pLook = projectPoint3D(center, Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
        ctx.save();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.65)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(pLook[0] - 5, pLook[1]); ctx.lineTo(pLook[0] + 5, pLook[1]);
        ctx.moveTo(pLook[0], pLook[1] - 5); ctx.lineTo(pLook[0], pLook[1] + 5);
        ctx.stroke();
        ctx.restore();
      }

      // 5. Compact Status Pill Overlay in 3D View
      ctx.save();
      ctx.font = isExp ? "bold 9.5px monospace" : "bold 8px monospace";
      const pills = [];
      const zoomTag = Math.abs(zoom - 1.0) > 0.03 ? ` • ${zoom.toFixed(2)}×` : "";
      if (nodalData && nodalData.has_phases) {
        if (st.showAntinodes && antiThresh3D) {
          const pVal = antiThresh3D.pct * 100;
          const pctTxt = pVal >= 99.99995
            ? "100"
            : (pVal >= 99.989
                ? pVal.toFixed(3).replace(/0+$/, "").replace(/\.$/, "")
                : (pVal >= 98.999
                    ? pVal.toFixed(2).replace(/0+$/, "").replace(/\.$/, "")
                    : pVal.toFixed(1).replace(/0+$/, "").replace(/\.$/, "")));
          const inViewNote = lastAntinode3DSummary.total > 0
            ? ` • ${lastAntinode3DSummary.inView}/${lastAntinode3DSummary.total} in view`
            : "";
          const mLbl = lastAntinode3DSummary.metricLabel || antiThresh3D.metricLabel || "Re(F)";
          pills.push({
            txt: `Antinodes |${mLbl}|≥P${pctTxt}${inViewNote}${zoomTag}`,
            col: lastAntinode3DSummary.inView > 0 ? "#fde047" : "#f59e0b",
          });
        } else {
          const fLbl = nodalData.formula_label || "F(G)";
          pills.push({ txt: `3D Reciprocal Lattice • ${fLbl}${zoomTag}`, col: "#38bdf8" });
        }
      } else {
        pills.push({ txt: `3D Reciprocal Lattice${zoomTag}`, col: "#94a3b8" });
      }
      let py = 8;
      const bh = isExp ? 16 : 13.5;
      for (let i = 0; i < pills.length; i++) {
        const pl = pills[i];
        const tw = ctx.measureText(pl.txt).width + 18;
        ctx.fillStyle = "rgba(7, 9, 19, 0.84)";
        ctx.strokeStyle = "rgba(148, 163, 184, 0.32)";
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") ctx.roundRect(8, py, tw, bh, 4);
        else ctx.rect(8, py, tw, bh);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = pl.col;
        ctx.beginPath();
        ctx.arc(15, py + bh * 0.5, 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillText(pl.txt, 22, py + (isExp ? 11.5 : 9.8));
        py += bh + 3;
      }
      ctx.restore();
      return true;
    }

    function findNearestPeak3D(mx, my, maxPx) {
      let best = null;
      let bestScore = (typeof maxPx === "number" && Number.isFinite(maxPx)) ? maxPx : 14.0;
      for (let i = screenPeakHits3D.length - 1; i >= 0; i--) {
        const h = screenPeakHits3D[i];
        const d = Math.hypot(mx - h.x, my - h.y);
        const effScore = h.isFriedel ? d + 0.5 : d;
        if (d <= h.r && effScore < bestScore) {
          bestScore = effScore;
          best = h.peak;
        }
      }
      return best;
    }

    // Highlight top-percentile DNP-sensitive Bragg reflections directly on the 2D Detector
    // with signed rings (+Re bright yellow #fde047, -Re bright purple #e879f9).
    function renderDetectorAntinodePeaks(ctx, w, h, detOpts) {
      screenAntinodeHitsDet = [];
      lastDetectorAntinodeSummary = null;
      const st = deps.state;
      if (!nodalData || !nodalData.has_phases || !st.showAntinodes) return 0;
      ensureBraggAntinodeIndex();
      if (braggAntinodeMap.size === 0) return 0;

      const peaks = (detOpts && Array.isArray(detOpts.peaks)) ? detOpts.peaks : [];
      const thresh = resolveBraggAntinodeThreshold();
      if (peaks.length === 0) {
        lastDetectorAntinodeSummary = {
          totalMatched: 0,
          onScreenMatched: 0,
          bestPeak: null,
          bestMatch: null,
          tau: thresh.tau,
          pct: thresh.pct,
          metricLabel: thresh.metricLabel,
        };
        return 0;
      }

      const isSph = deps.isSphericalDetectorView();
      const hasAffine = Boolean(
        detOpts &&
        Number.isFinite(detOpts.affScaleX) &&
        Number.isFinite(detOpts.affOffsetX) &&
        Number.isFinite(detOpts.affScaleY) &&
        Number.isFinite(detOpts.affOffsetY)
      );
      const affScaleX = hasAffine ? detOpts.affScaleX : 1.0;
      const affOffsetX = hasAffine ? detOpts.affOffsetX : 0.0;
      const affScaleY = hasAffine ? detOpts.affScaleY : 1.0;
      const affOffsetY = hasAffine ? detOpts.affOffsetY : 0.0;
      const baseR = (detOpts && Number.isFinite(detOpts.baseR)) ? detOpts.baseR : 3.2;
      const getVert = (detOpts && typeof detOpts.getPeakVert === "function")
        ? detOpts.getPeakVert
        : ((p) => (isSph ? p.det_el : p.det_y));
      const isHoveredFn = (detOpts && typeof detOpts.isPeakHighlighted === "function")
        ? detOpts.isPeakHighlighted
        : (() => false);
      const showOrdinaryPeaks = st.showBraggPeaks !== false;

      function toScreenXY(detX, detV) {
        if (hasAffine) {
          return [affScaleX * detX + affOffsetX, affScaleY * detV + affOffsetY];
        }
        return deps.detToScreen(detX, detV, w, h, 0.45);
      }

      const shiftList = [0.0, -360.0, 360.0];
      let drawnCount = 0;
      let totalMatched = 0;
      let bestPeak = null;
      let bestMatch = null;

      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      for (let pIdx = 0; pIdx < peaks.length; pIdx++) {
        const p = peaks[pIdx];
        if (!p || !Array.isArray(p.hkl) || p.hkl.length !== 3) continue;
        const match = getPeakBraggAntinode(p.hkl, thresh);
        if (!match) continue;

        totalMatched++;
        if (!bestMatch || match.absVal > bestMatch.absVal) {
          bestMatch = match;
          bestPeak = p;
        }

        const isPos = match.score >= 0.0;
        const ringCol = isPos ? "#fde047" : "#e879f9";
        const glowCol = isPos ? "#f59e0b" : "#c084fc";
        const isHov = Boolean(isHoveredFn(p));
        const py = getVert(p);
        const ringR = Math.max(5.2, baseR + (isHov ? 4.2 : 3.0));
        let anyWrapOnScreen = false;

        for (let sIdx = 0; sIdx < 3; sIdx++) {
          const scPk = toScreenXY(p.det_x + shiftList[sIdx], py);
          const xPk = scPk[0];
          const yPk = scPk[1];
          if (xPk < -48 || xPk > w + 48 || yPk < -48 || yPk > h + 48) continue;
          anyWrapOnScreen = true;

          ctx.beginPath();
          ctx.arc(xPk, yPk, ringR + 2.2, 0, Math.PI * 2);
          ctx.globalAlpha = isHov ? 0.28 : 0.17;
          ctx.fillStyle = glowCol;
          ctx.fill();

          if (!showOrdinaryPeaks) {
            const coreR = Math.max(2.6, isHov ? baseR + 1.4 : baseR);
            ctx.beginPath();
            ctx.arc(xPk, yPk, coreR, 0, Math.PI * 2);
            ctx.globalAlpha = 0.96;
            ctx.fillStyle = ringCol;
            ctx.fill();
            ctx.lineWidth = 1.0;
            ctx.strokeStyle = "rgba(7, 9, 19, 0.90)";
            ctx.stroke();
          }

          ctx.globalAlpha = isHov ? 1.0 : 0.95;
          ctx.beginPath();
          ctx.arc(xPk, yPk, ringR, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(7, 9, 19, 0.92)";
          ctx.lineWidth = isHov ? 4.0 : 3.2;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(xPk, yPk, ringR, 0, Math.PI * 2);
          ctx.strokeStyle = ringCol;
          ctx.lineWidth = isHov ? 2.25 : 1.85;
          ctx.stroke();

          screenAntinodeHitsDet.push({
            peak: p,
            antinode: match,
            x: xPk,
            y: yPk,
            r: Math.max(8.0, ringR + 3.5),
          });
        }

        if (anyWrapOnScreen) drawnCount++;
      }

      lastDetectorAntinodeSummary = {
        totalMatched,
        onScreenMatched: drawnCount,
        bestPeak,
        bestMatch,
        tau: thresh.tau,
        pct: thresh.pct,
        metricLabel: thresh.metricLabel,
      };
      ctx.globalAlpha = 1.0;
      ctx.restore();
      return drawnCount;
    }

    function findNearestDetectorAntinodePeak(mx, my) {
      if (!deps.state || !deps.state.showAntinodes || screenAntinodeHitsDet.length === 0) {
        return null;
      }
      let best = null;
      let bestScore = 1e9;
      for (let i = 0; i < screenAntinodeHitsDet.length; i++) {
        const h = screenAntinodeHitsDet[i];
        const d = Math.hypot(mx - h.x, my - h.y);
        if (d <= h.r && d < bestScore) {
          bestScore = d;
          best = h.peak;
        }
      }
      return best;
    }

    async function requestNodalUpdate(extraBody) {
      const st = deps.state;
      const reqSeq = ++fetchInFlight;
      last3DRenderSig = "";
      const body = Object.assign({
        heterodyne_mode: st.heterodyneMode || "delta",
      }, extraBody || {});
      try {
        const r = await fetch("api/nodal_surfaces", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const doc = await r.json().catch(() => null);
        if (reqSeq !== fetchInFlight) return doc;
        if (r.ok && doc) {
          if (doc.nodal_data !== undefined) {
            setNodalData(doc.nodal_data);
          } else {
            last3DRenderSig = "";
          }
          deps.onUpdated(doc.nodal_data !== undefined ? doc.nodal_data : nodalData, doc);
        } else if (doc && doc.error && typeof deps.setStatusLine === "function") {
          deps.setStatusLine("[ANTINODES]", `<span style="color:#f87171;">${doc.error}</span>`);
        }
        return doc;
      } catch (_err) {
        return null;
      }
    }

    function applyCachedHeterodyneMode(wantMode) {
      if (!nodalData || !nodalData.has_phases) return null;
      const curRef = nodalData.ref_has_phases ? (nodalData.ref_name || "") : "";
      const key = `${nodalData.primary_name || ""}|${curRef}|${wantMode || "single"}`;
      const hit = modePayloadCache.get(key);
      if (hit) {
        setNodalData(hit);
        deps.onUpdated(hit);
        return hit;
      }
      return null;
    }

    function focusOnPeak(peakObj) {
      const pg = computePeakCenterG(peakObj);
      if (!pg) return false;
      panCenterG = [pg[0], pg[1], pg[2]];
      hasCustomPanOffset = false;
      focusedOnSelectedPeak = true;
      last3DRenderSig = "";
      return true;
    }

    function clearCustomPanOffset() {
      hasCustomPanOffset = false;
      const pg = computePeakCenterG(deps.state && deps.state.selectedPeakObj);
      if (pg) {
        panCenterG = [pg[0], pg[1], pg[2]];
        focusedOnSelectedPeak = true;
      } else {
        panCenterG = [0.0, 0.0, 0.0];
        focusedOnSelectedPeak = false;
      }
      last3DRenderSig = "";
    }

    function panByScreenDelta(dxPx, dyPx, canvasW, canvasH) {
      const dx = Math.max(-80.0, Math.min(80.0, Number(dxPx) || 0.0));
      const dy = Math.max(-80.0, Math.min(80.0, Number(dyPx) || 0.0));
      if (dx === 0.0 && dy === 0.0) return;
      const cw = (Number.isFinite(canvasW) && canvasW > 20.0) ? canvasW : 360.0;
      const ch = (Number.isFinite(canvasH) && canvasH > 20.0) ? canvasH : 360.0;
      const curCenter = resolveCameraCenterG();
      panCenterG = [curCenter[0], curCenter[1], curCenter[2]];
      hasCustomPanOffset = true;
      focusedOnSelectedPeak = false;
      if (glideAnimRafId !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(glideAnimRafId);
        glideAnimRafId = null;
      }
      const Rg = deps.getActiveGoniometerR();
      const Rtot = buildCameraTransform(Rg);
      const bounds = get3DSceneBounds();
      const Rpx = Math.min(cw, ch) * 0.41;
      const zoom = get3DZoom();
      const camP = compute3DCamParams(bounds.center, 1.0 / bounds.radius);
      const persp0 = camP.kD / camP.camDist;
      const pxPerNorm = Math.max(12.0, Rpx * zoom * persp0);
      const dCamX = -dx / pxPerNorm;
      const dCamY = dy / pxPerNorm;
      const scaleG = bounds.radius;
      let nx = panCenterG[0] + scaleG * (Rtot[0][0] * dCamX + Rtot[1][0] * dCamY);
      let ny = panCenterG[1] + scaleG * (Rtot[0][1] * dCamX + Rtot[1][1] * dCamY);
      let nz = panCenterG[2] + scaleG * (Rtot[0][2] * dCamX + Rtot[1][2] * dCamY);
      const maxPanR = Math.max(0.20, bounds.invDmin * 1.25);
      const nNorm = Math.hypot(nx, ny, nz);
      if (nNorm > maxPanR && nNorm > 1e-8) {
        const k = maxPanR / nNorm;
        nx *= k; ny *= k; nz *= k;
      }
      panCenterG = [nx, ny, nz];
      animCenterG = [nx, ny, nz];
      last3DRenderSig = "";
    }

    function resetPanToOrigin() {
      if (glideAnimRafId !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(glideAnimRafId);
        glideAnimRafId = null;
      }
      panCenterG = [0.0, 0.0, 0.0];
      animCenterG = [0.0, 0.0, 0.0];
      hasCustomPanOffset = false;
      focusedOnSelectedPeak = false;
      last3DRenderSig = "";
    }

    function resetView3D() {
      resetPanToOrigin();
      if (deps.state) {
        deps.state.recip3dZoom = 1.0;
      }
      last3DRenderSig = "";
    }

    // Keep Lab-space camera look-at point C_lab = Rg * center fixed when rotating the virtual goniometer
    function rebindLabFixedCenter(RgOld, RgNew) {
      if (!Array.isArray(RgOld) || !Array.isArray(RgNew)) return;
      const rebindVec = (v) => {
        if (!Array.isArray(v) || Math.hypot(v[0], v[1], v[2]) < 1e-9) return [0.0, 0.0, 0.0];
        const lx = RgOld[0][0] * v[0] + RgOld[0][1] * v[1] + RgOld[0][2] * v[2];
        const ly = RgOld[1][0] * v[0] + RgOld[1][1] * v[1] + RgOld[1][2] * v[2];
        const lz = RgOld[2][0] * v[0] + RgOld[2][1] * v[1] + RgOld[2][2] * v[2];
        return [
          RgNew[0][0] * lx + RgNew[1][0] * ly + RgNew[2][0] * lz,
          RgNew[0][1] * lx + RgNew[1][1] * ly + RgNew[2][1] * lz,
          RgNew[0][2] * lx + RgNew[1][2] * ly + RgNew[2][2] * lz,
        ];
      };
      const cur = resolveCameraCenterG();
      if (Math.hypot(cur[0], cur[1], cur[2]) > 1e-9) {
        hasCustomPanOffset = true;
        focusedOnSelectedPeak = false;
      }
      panCenterG = rebindVec(cur);
      animCenterG = rebindVec(animCenterG);
      last3DRenderSig = "";
    }

    async function clearRefMtz() {
      const st = deps.state;
      st.heterodyneMode = "single";
      const clearedMeta = {
        clear_ref_mtz: true,
        ref_mtz_overlay_name: null,
        ref_mtz_i_asu_lookup: null,
        ref_mtz_i_exact_lookup: null,
      };
      if (lastSingleData && nodalData && lastSingleData.primary_name === nodalData.primary_name) {
        setNodalData(lastSingleData);
        deps.onUpdated(lastSingleData, clearedMeta);
      } else if (nodalData) {
        const clearedLocal = Object.assign({}, nodalData, {
          ref_name: null,
          ref_has_phases: false,
          ref_f_column: null,
          ref_phi_column: null,
          ref_warning: null,
          heterodyne_active: false,
          heterodyne_mode: "single",
          formula_label: "F(G)",
        });
        setNodalData(clearedLocal);
        deps.onUpdated(clearedLocal, clearedMeta);
      } else {
        setNodalData(null);
        deps.onUpdated(null, clearedMeta);
      }
      const doc = await requestNodalUpdate({
        heterodyne_mode: "single",
        clear_ref_mtz: true,
      });
      return (doc && doc.nodal_data) ? doc.nodal_data : nodalData;
    }

    async function uploadAndSetRefMtz(file, onLoadingState) {
      if (!file) return;
      if (typeof onLoadingState === "function") onLoadingState(true, file.name);
      if (typeof deps.setStatusLine === "function") {
        deps.setStatusLine("[REF F₀ MTZ]", `Loading reference <strong>${file.name}</strong>...`);
      }
      try {
        let resolvedPath = null;
        try {
          const rr = await fetch("api/pipeline/resolve_local_files", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ files: [{ name: file.name, size: file.size, lastModified: file.lastModified }] }),
          });
          if (rr.ok) {
            const rdoc = await rr.json();
            if (Array.isArray(rdoc.matched_paths) && rdoc.matched_paths.length === 1) {
              resolvedPath = rdoc.matched_paths[0];
            }
          }
        } catch (_e) {}

        if (!resolvedPath) {
          const fd = new FormData();
          fd.append("files", file, file.name);
          const ur = await fetch("api/pipeline/upload_h5", { method: "POST", body: fd });
          if (ur.ok) {
            const udoc = await ur.json();
            const sp = udoc.saved_paths || udoc.uploaded_paths || [];
            if (sp.length > 0) resolvedPath = sp[0];
          }
        }
        if (!resolvedPath) {
          if (typeof deps.setStatusLine === "function") {
            deps.setStatusLine("[REF F₀ MTZ]", `<span style="color:#f87171;">Could not stage ${file.name}</span>`);
          }
          return;
        }
        const doc = await requestNodalUpdate({ ref_mtz_path: resolvedPath, heterodyne_mode: "auto" });
        if (doc && doc.ok && typeof deps.setStatusLine === "function") {
          const nd = doc.nodal_data;
          if (nd && nd.has_phases && nd.ref_has_phases) {
            deps.setStatusLine(
              "[HETERODYNE F₀]",
              `Loaded <strong>${nd.ref_name}</strong> (${nd.ref_f_column}, ${nd.ref_phi_column}) • Spin-flip interference: <strong>${nd.formula_label}</strong> (Spot Color: <strong>ΔI (F−F₀)</strong> also available)`
            );
          } else if (doc.ref_mtz_i_asu_lookup) {
            const refNm = doc.ref_mtz_overlay_name || file.name;
            const nRefl = Number(doc.ref_mtz_reflections || Object.keys(doc.ref_mtz_i_asu_lookup).length).toLocaleString();
            deps.setStatusLine(
              "[REF F₀ CONTRAST]",
              `Loaded <strong>${refNm}</strong> (${nRefl} ASU reflections) • Coloring spots by <strong>ΔI (F − F₀)</strong>`
            );
          } else if (nd && nd.ref_warning) {
            deps.setStatusLine("[REF F₀ MTZ]", `<span style="color:#fbbf24;">${nd.ref_warning}</span>`);
          }
        }
      } finally {
        if (typeof onLoadingState === "function") onLoadingState(false, file.name);
      }
    }

    function setNodalData(nextData) {
      nodalData = nextData || null;
      if (nodalData && nodalData.has_phases) {
        storeModePayloadInCache(nodalData);
      }
      dataSeq += 1;
      decodedCacheSig = "";
      activeBraggMapCacheSig = "";
      last3DRenderSig = "";
      ensureBraggAntinodeIndex();
    }

    return {
      getNodalData: () => nodalData,
      getDataSeq: () => dataSeq,
      setNodalData,
      hasPhases: () => Boolean(nodalData && nodalData.has_phases),
      invalidate3D: () => { last3DRenderSig = ""; },
      get3DSceneBounds,
      getCameraCenterG: () => resolveCameraCenterG(),
      focusOnPeak,
      clearCustomPanOffset,
      applyCachedHeterodyneMode,
      panByScreenDelta,
      resetPanToOrigin,
      resetView3D,
      rebindLabFixedCenter,
      clearRefMtz,
      render3DReciprocalView,
      findNearestPeak3D,
      hasAnyBraggAntinode: (hkKey) => {
        ensureBraggAntinodeIndex();
        return braggAntinodeMap.has(hkKey);
      },
      hasTopBraggAntinode: (hkKey) => {
        ensureBraggAntinodeIndex();
        return topBraggAntinodeSet.has(hkKey);
      },
      resolveBraggAntinodeThreshold,
      getActiveBraggAntinodeMap,
      getPeakBraggAntinode,
      getPeakRawBraggAntinode,
      getAllBraggAntinodeHkls: () => {
        ensureBraggAntinodeIndex();
        return braggAntinodeHkls;
      },
      getTopBraggAntinodeHkls: () => {
        ensureBraggAntinodeIndex();
        return topBraggAntinodeHkls;
      },
      getLastDetectorAntinodeSummary: () => lastDetectorAntinodeSummary,
      getLastAntinode3DSummary: () => lastAntinode3DSummary,
      renderDetectorAntinodePeaks,
      findNearestDetectorAntinodePeak,
      requestNodalUpdate,
      uploadAndSetRefMtz,
    };
  }
"""
