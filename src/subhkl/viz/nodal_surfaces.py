"""Complex structure-factor nodal surfaces, 1D phase vortices, and 3D/Wulff/Detector JS renderer.

Provides:
- Space-group-accurate complex structure-factor expansion F(hkl) = |F| exp(i*phi) from phased .mtz files
  (preserving screw/glide translation phase shifts and Friedel Hermiticity F(-h) = F*(h)).
- Band-limited Whittaker-Shannon continuous interpolation Z(G) via centered real-space Fourier synthesis
  and fast separable BLAS tensor contractions on arbitrary 3D regions of interest (ROIs).
- Heterodyne interference modes with a phased reference F_0 .mtz:
    * "single"  : Z(G) = F(G)
    * "delta"   : Z(G) = F_0*(G) * (F(G) - F_0(G))   [two full models, e.g. protonated vs reference]
    * "product" : Z(G) = F_0*(G) * F(G)              [primary .mtz is already a difference map Delta F]
- Scoped 3D ROI Marching Cubes triangulation of Re(Z)=0 and Im(Z)=0 nodal surfaces with analytical
  reciprocal-space normals nabla_G S = (UB)^(-T) nabla_h S.
- Gauge-invariant 3D plaquette phase-winding extraction (Re(Z)=0 intersect Im(Z)=0) with sub-voxel
  Newton refinement and flux-conserving polyline chaining for 1D phase vortices.
- Self-contained JavaScript controller/renderer (`get_nodal_surfaces_js()`) for:
    * 3D Reciprocal Space view (WebGL translucent dual-surface + depth-buffered peaks/planes/vortices
      with automatic Canvas2D painter fallback),
    * Wulff Net <-> 3D Reciprocal Space view toggle,
    * Real-time 1D vortex curve projections onto both the Wulff sphere and 3D detector panels.
"""

from __future__ import annotations

import base64
import math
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
_GLOBAL_VORTEX_CACHE: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
_GLOBAL_BRAGG_ANTINODE_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = (
    OrderedDict()
)
_BRICK_PAYLOAD_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_MAX_FIELD_CACHE_ENTRIES = 10
_MAX_BRICK_CACHE_ENTRIES = 16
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
    """Load and symmetry-expand a phased .mtz into a band-limited 3D Whittaker-Shannon field.

    Returns a dictionary containing metadata (`has_phases`, `f_col`, `phi_col`, `q75_f`, `asu_map`, ...)
    and, when phases are present, centered unit-cell Fourier density `rho` on [-1/2, 1/2)^3.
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

    # Remove (0,0,0) if present and apply resolution floor + index cap for fast bounded synthesis
    non_origin = np.any(hkl != 0, axis=1)
    hkl = hkl[non_origin]
    f_amp = f_amp[non_origin]
    phi_rad = phi_rad[non_origin]

    if len(hkl) == 0:
        base_info["has_phases"] = False
        return base_info

    # Resolution filter using MTZ unit cell
    frac_mat = np.array(mtz.cell.frac.mat, dtype=np.float64)
    # In gemmi, cell.calculate_1_d2(hkl) = |B * hkl|^2 where B = frac.mat.T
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

    # Centered real-space density on x_d in [-1/2, 1/2):
    # F(h) = sum_j rho[j] * exp(+2*pi*i * h . x[j]), exact at all integer Bragg indices
    rho = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(F_int))) / float(F_int.size)
    x_coords = [
        (np.arange(dims[d], dtype=np.float64) - float(hmax[d])) / float(dims[d])
        for d in range(3)
    ]

    result = {
        **base_info,
        "q75_f": q75_f,
        "n_asu_reflections": len(hkl),
        "n_expanded": int(np.count_nonzero(occ | missing_mate)),
        "hmax": [int(x) for x in hmax],
        "dims": dims,
        "F_int": F_int,
        "occ_int": (occ | missing_mate),
        "rho": rho,
        "x_coords": x_coords,
        "asu_amp_map": asu_amp_map,
    }
    _PHASED_FIELD_CACHE[cache_key] = result
    while len(_PHASED_FIELD_CACHE) > _MAX_FIELD_CACHE_ENTRIES:
        _PHASED_FIELD_CACHE.popitem(last=False)
    return result


def evaluate_field_on_hkl_grid(
    field: dict[str, Any],
    h0: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
) -> np.ndarray:
    """Evaluate Whittaker-Shannon interpolated complex F(h0, h1, h2) on a 3D rectilinear Miller grid."""
    rho = field["rho"]
    x0, x1, x2 = field["x_coords"]
    e0 = np.exp(2j * np.pi * np.outer(np.asarray(h0, dtype=np.float64), x0))
    e1 = np.exp(2j * np.pi * np.outer(np.asarray(h1, dtype=np.float64), x1))
    e2 = np.exp(2j * np.pi * np.outer(np.asarray(h2, dtype=np.float64), x2))
    # Separable 3-mode contraction: O(G*N0*N1*N2 + G^2*N1*N2 + G^3*N2)
    t0 = np.tensordot(e0, rho, axes=([1], [0]))  # (G0, N1, N2)
    t1 = np.tensordot(e1, t0, axes=([1], [1])).transpose(1, 0, 2)  # (G0, G1, N2)
    return np.tensordot(t1, e2, axes=([2], [1]))  # (G0, G1, G2)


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
            # Same physical scale (e.g. F_all vs F_heavy): preserve exact F_raw - F0_raw!
            return float(raw_unit_ratio)
        # Wildly different arbitrary scales: align shared ASU Q75 before subtracting
        aligned = raw_unit_ratio * (sh_q75_0 / sh_q75_f)
        if np.isfinite(aligned) and 0.05 <= aligned <= 20.0:
            return float(aligned)
    return 1.0


def evaluate_combined_complex_grid(
    primary_field: dict[str, Any],
    h0: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    *,
    ref_field: dict[str, Any] | None = None,
    heterodyne_mode: str = "delta",
    f_to_f0_scale: float = 1.0,
) -> np.ndarray:
    """Evaluate single or heterodyne complex interference field Z(h) on (h0, h1, h2).

    Crucially, F(h) and F_0(h) are band-limited interpolated separately BEFORE forming the
    quadratic interference product so double-bandwidth aliasing is avoided and 1D phase vortices
    sit exactly along the simultaneous zeros of F_0* and Delta F (or F).
    """
    F_grid = evaluate_field_on_hkl_grid(primary_field, h0, h1, h2)
    if (
        ref_field is None
        or not ref_field.get("has_phases")
        or heterodyne_mode == "single"
    ):
        return F_grid
    F0_grid = evaluate_field_on_hkl_grid(ref_field, h0, h1, h2)
    mode = str(heterodyne_mode or "delta").lower()
    if mode == "product":
        return np.conj(F0_grid) * F_grid
    diff_grid = float(f_to_f0_scale) * F_grid - F0_grid
    if mode == "diff":
        return diff_grid
    # Default "delta": F_0*(G) * (s * F(G) - F_0(G))
    return np.conj(F0_grid) * diff_grid


def _refine_bilinear_zero(
    z00: np.ndarray,
    z10: np.ndarray,
    z11: np.ndarray,
    z01: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2-step Newton solver for Z(u,v) = (1-u)(1-v)z00 + u(1-v)z10 + uv*z11 + (1-u)v*z01 = 0."""
    u = np.full(z00.shape, 0.5, dtype=np.float64)
    v = np.full(z00.shape, 0.5, dtype=np.float64)
    a = z00
    b = z10 - z00
    c = z01 - z00
    d = z00 - z10 + z11 - z01
    for _ in range(3):
        f_val = a + b * u + c * v + d * (u * v)
        df_du = b + d * v
        df_dv = c + d * u
        j00, j01 = df_du.real, df_dv.real
        j10, j11 = df_du.imag, df_dv.imag
        det = j00 * j11 - j01 * j10
        ok = np.abs(det) > 1e-18
        du = np.where(
            ok, (f_val.real * j11 - f_val.imag * j01) / np.where(ok, det, 1.0), 0.0
        )
        dv = np.where(
            ok, (j00 * f_val.imag - j10 * f_val.real) / np.where(ok, det, 1.0), 0.0
        )
        u = np.clip(u - du, 0.05, 0.95)
        v = np.clip(v - dv, 0.05, 0.95)
    return u, v


def extract_vortex_polylines(
    Z: np.ndarray,
    h0: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    ub_matrix: np.ndarray,
    *,
    g_max: float | None = None,
    roi_center_g: np.ndarray | None = None,
    roi_radius_g: float | None = None,
    slab_normal_g: np.ndarray | None = None,
    slab_offset_g: float = 0.0,
    slab_half_thickness_g: float | None = None,
    max_polylines: int = 320,
) -> list[dict[str, Any]]:
    """Extract oriented 1D phase-vortex curves (Re Z = 0 intersect Im Z = 0) via 3D plaquette winding.

    Every punctured voxel face carries topological charge w in {-1, +1}; flux conservation
    (div w == 0 on every 3D voxel) chains face punctures into continuous directed 1D curves in
    reciprocal space G = UB * h (in A^-1).
    """
    abs_z = np.abs(Z)
    amp_ref = float(np.percentile(abs_z, 90.0)) if abs_z.size > 0 else 0.0
    if not np.isfinite(amp_ref) or amp_ref <= 1e-12:
        return []
    # Strictly real fields (e.g. centrosymmetric origin with real scattering lengths) have Im === 0
    # everywhere and codimension-1 sheets rather than isolated codimension-2 phase vortices.
    if float(np.max(np.abs(Z.imag))) <= 1e-4 * amp_ref:
        return []
    if float(np.max(np.abs(Z.real))) <= 1e-4 * amp_ref:
        return []

    def _dphi(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
        return np.angle(zb * np.conj(za))

    # Plaquette winding numbers on faces normal to +axis 0, +axis 1, +axis 2
    z0_00, z0_10, z0_11, z0_01 = (
        Z[:, :-1, :-1],
        Z[:, 1:, :-1],
        Z[:, 1:, 1:],
        Z[:, :-1, 1:],
    )
    w0 = (
        _dphi(z0_00, z0_10)
        + _dphi(z0_10, z0_11)
        + _dphi(z0_11, z0_01)
        + _dphi(z0_01, z0_00)
    ) / (2.0 * np.pi)
    max0 = np.maximum(
        np.maximum(np.abs(z0_00), np.abs(z0_10)),
        np.maximum(np.abs(z0_11), np.abs(z0_01)),
    )
    q0 = np.where(max0 > 1e-5 * amp_ref, np.rint(w0).astype(np.int8), np.int8(0))

    z1_00, z1_10, z1_11, z1_01 = (
        Z[:-1, :, :-1],
        Z[:-1, :, 1:],
        Z[1:, :, 1:],
        Z[1:, :, :-1],
    )
    w1 = (
        _dphi(z1_00, z1_10)
        + _dphi(z1_10, z1_11)
        + _dphi(z1_11, z1_01)
        + _dphi(z1_01, z1_00)
    ) / (2.0 * np.pi)
    max1 = np.maximum(
        np.maximum(np.abs(z1_00), np.abs(z1_10)),
        np.maximum(np.abs(z1_11), np.abs(z1_01)),
    )
    q1 = np.where(max1 > 1e-5 * amp_ref, np.rint(w1).astype(np.int8), np.int8(0))

    z2_00, z2_10, z2_11, z2_01 = (
        Z[:-1, :-1, :],
        Z[1:, :-1, :],
        Z[1:, 1:, :],
        Z[:-1, 1:, :],
    )
    w2 = (
        _dphi(z2_00, z2_10)
        + _dphi(z2_10, z2_11)
        + _dphi(z2_11, z2_01)
        + _dphi(z2_01, z2_00)
    ) / (2.0 * np.pi)
    max2 = np.maximum(
        np.maximum(np.abs(z2_00), np.abs(z2_10)),
        np.maximum(np.abs(z2_11), np.abs(z2_01)),
    )
    q2 = np.where(max2 > 1e-5 * amp_ref, np.rint(w2).astype(np.int8), np.int8(0))

    G0, G1, G2 = Z.shape
    dh0 = float(h0[1] - h0[0]) if G0 > 1 else 1.0
    dh1 = float(h1[1] - h1[0]) if G1 > 1 else 1.0
    dh2 = float(h2[1] - h2[0]) if G2 > 1 else 1.0

    # Build punctured face table: face_key -> (puncture_id, hkl_pos, charge_sign)
    puncture_hkl: list[np.ndarray] = []
    # Directed voxel graph: voxel (i,j,k) has incoming puncture_ids and outgoing puncture_ids
    voxel_in: dict[tuple[int, int, int], list[int]] = {}
    voxel_out: dict[tuple[int, int, int], list[int]] = {}
    next_voxel_of_puncture: dict[int, tuple[int, int, int] | None] = {}
    is_boundary_entry: set[int] = set()

    def _register_punctures(
        q_arr: np.ndarray,
        axis: int,
        z_a: np.ndarray,
        z_b: np.ndarray,
        z_c: np.ndarray,
        z_d: np.ndarray,
    ) -> None:
        ii, jj, kk = np.nonzero(q_arr)
        if len(ii) == 0:
            return
        u_sub, v_sub = _refine_bilinear_zero(
            z_a[ii, jj, kk], z_b[ii, jj, kk], z_c[ii, jj, kk], z_d[ii, jj, kk]
        )
        charges = q_arr[ii, jj, kk]
        for idx_p in range(len(ii)):
            i_v = int(ii[idx_p])
            j_v = int(jj[idx_p])
            k_v = int(kk[idx_p])
            ch = int(charges[idx_p])
            u_f = float(u_sub[idx_p])
            v_f = float(v_sub[idx_p])
            if axis == 0:
                pt_h = np.array(
                    [h0[i_v], h1[j_v] + u_f * dh1, h2[k_v] + v_f * dh2],
                    dtype=np.float64,
                )
                vox_neg = (i_v - 1, j_v, k_v) if i_v > 0 else None
                vox_pos = (i_v, j_v, k_v) if i_v < G0 - 1 else None
            elif axis == 1:
                pt_h = np.array(
                    [h0[i_v] + v_f * dh0, h1[j_v], h2[k_v] + u_f * dh2],
                    dtype=np.float64,
                )
                vox_neg = (i_v, j_v - 1, k_v) if j_v > 0 else None
                vox_pos = (i_v, j_v, k_v) if j_v < G1 - 1 else None
            else:
                pt_h = np.array(
                    [h0[i_v] + u_f * dh0, h1[j_v] + v_f * dh1, h2[k_v]],
                    dtype=np.float64,
                )
                vox_neg = (i_v, j_v, k_v - 1) if k_v > 0 else None
                vox_pos = (i_v, j_v, k_v) if k_v < G2 - 1 else None

            n_mult = min(abs(ch), 2)
            sgn = 1 if ch > 0 else -1
            # Positive winding on +axis face means vortex line flows from vox_neg -> vox_pos
            src_vox, dst_vox = (vox_neg, vox_pos) if sgn > 0 else (vox_pos, vox_neg)
            for _ in range(n_mult):
                pid = len(puncture_hkl)
                puncture_hkl.append(pt_h)
                next_voxel_of_puncture[pid] = dst_vox
                if src_vox is not None:
                    voxel_out.setdefault(src_vox, []).append(pid)
                else:
                    if dst_vox is not None:
                        is_boundary_entry.add(pid)
                if dst_vox is not None:
                    voxel_in.setdefault(dst_vox, []).append(pid)

    _register_punctures(q0, 0, z0_00, z0_10, z0_11, z0_01)
    _register_punctures(q1, 1, z1_00, z1_10, z1_11, z1_01)
    _register_punctures(q2, 2, z2_00, z2_10, z2_11, z2_01)

    if not puncture_hkl:
        return []

    # Pair each incoming puncture in a voxel with its unique (or nearest) outgoing puncture
    next_puncture: dict[int, int] = {}
    all_voxels = set(voxel_in.keys()) | set(voxel_out.keys())
    for vox in all_voxels:
        ins = list(voxel_in.get(vox, ()))
        outs = list(voxel_out.get(vox, ()))
        if len(ins) == 1 and len(outs) == 1:
            next_puncture[ins[0]] = outs[0]
        elif ins and outs:
            rem_outs = list(outs)
            for p_in in ins:
                if not rem_outs:
                    break
                pt_in = puncture_hkl[p_in]
                best_j = min(
                    range(len(rem_outs)),
                    key=lambda j: float(
                        np.sum((puncture_hkl[rem_outs[j]] - pt_in) ** 2)
                    ),
                )
                next_puncture[p_in] = rem_outs.pop(best_j)

    visited: set[int] = set()
    raw_chains: list[tuple[list[int], bool]] = []

    # 1. Open curves entering through grid boundary (or orphan starts) — O(N) predecessor lookup!
    has_predecessor = set(next_puncture.values())
    start_candidates = sorted(is_boundary_entry) + [
        pid for pid in range(len(puncture_hkl)) if pid not in has_predecessor
    ]
    seen_starts: set[int] = set()
    for sp in start_candidates:
        if sp in visited or sp in seen_starts:
            continue
        seen_starts.add(sp)
        chain = [sp]
        visited.add(sp)
        cur = sp
        while cur in next_puncture:
            nxt = next_puncture[cur]
            if nxt in visited:
                break
            visited.add(nxt)
            chain.append(nxt)
            cur = nxt
        if len(chain) >= 2:
            raw_chains.append((chain, False))

    # 2. Closed interior vortex loops
    for sp in range(len(puncture_hkl)):
        if sp in visited:
            continue
        chain = [sp]
        visited.add(sp)
        cur = sp
        is_loop = False
        while cur in next_puncture:
            nxt = next_puncture[cur]
            if nxt == sp:
                is_loop = True
                break
            if nxt in visited:
                break
            visited.add(nxt)
            chain.append(nxt)
            cur = nxt
        if len(chain) >= 3:
            raw_chains.append((chain, is_loop))

    ub = np.asarray(ub_matrix, dtype=np.float64)
    polylines: list[dict[str, Any]] = []

    for chain, is_loop in raw_chains:
        pts_h = np.asarray([puncture_hkl[p] for p in chain], dtype=np.float64)
        # Gentle 3-point smoothing in hkl space to suppress lattice staircasing while preserving topology
        if len(pts_h) >= 4:
            sm = pts_h.copy()
            if is_loop:
                sm = (
                    0.2 * np.roll(pts_h, 1, axis=0)
                    + 0.6 * pts_h
                    + 0.2 * np.roll(pts_h, -1, axis=0)
                )
            else:
                sm[1:-1] = 0.2 * pts_h[:-2] + 0.6 * pts_h[1:-1] + 0.2 * pts_h[2:]
            pts_h = sm

        pts_g = pts_h @ ub.T  # (M, 3) in sample reciprocal frame (A^-1)
        if is_loop:
            pts_g = np.vstack([pts_g, pts_g[0:1]])
            pts_h = np.vstack([pts_h, pts_h[0:1]])

        # Clip polyline into valid segments inside resolution sphere & optional ROI / slab mask
        g_norm = np.linalg.norm(pts_g, axis=1)
        valid_pt = g_norm > 1e-5
        if g_max is not None and g_max > 0.0:
            valid_pt &= g_norm <= float(g_max) * 1.02
        if roi_center_g is not None and roi_radius_g is not None and roi_radius_g > 0.0:
            dist_c = np.linalg.norm(pts_g - roi_center_g[None, :], axis=1)
            valid_pt &= dist_c <= float(roi_radius_g) * 1.04
        if slab_normal_g is not None and slab_half_thickness_g is not None:
            slab_d = np.abs(pts_g @ slab_normal_g - float(slab_offset_g))
            valid_pt &= slab_d <= float(slab_half_thickness_g) * 1.05

        # Split contiguous True runs
        idx_true = np.flatnonzero(valid_pt)
        if len(idx_true) < 2:
            continue
        splits = np.where(np.diff(idx_true) > 1)[0] + 1
        runs = np.split(idx_true, splits)
        for run in runs:
            if len(run) < 2:
                continue
            seg_g = pts_g[run]
            seg_h = pts_h[run]
            arc_len = float(np.sum(np.linalg.norm(np.diff(seg_g, axis=0), axis=1)))
            if arc_len <= 1e-6:
                continue
            closed_seg = bool(is_loop and len(run) == len(pts_g))
            polylines.append(
                {
                    "pts_g": np.round(seg_g, 5).tolist(),
                    "pts_hkl": np.round(seg_h, 3).tolist(),
                    "closed": closed_seg,
                    "length_inv_a": round(arc_len, 5),
                    "winding": 1,
                }
            )

    # Keep longest, most prominent vortex curves if capped
    polylines.sort(key=lambda c: c["length_inv_a"], reverse=True)
    return polylines[:max_polylines]


def _pack_f32_b64(arr: np.ndarray) -> str:
    return base64.b64encode(
        np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    ).decode("ascii")


def _pack_u32_b64(arr: np.ndarray) -> str:
    return base64.b64encode(
        np.ascontiguousarray(arr, dtype=np.uint32).tobytes()
    ).decode("ascii")


def _pack_i16_b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<i2").tobytes()).decode(
        "ascii"
    )


def _build_re_brick_payload(
    re_vol: np.ndarray,
    h0: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    *,
    max_dim: int = 44,
) -> dict[str, Any]:
    """Pack a compact 3D Re(W) scalar brick (quantized int16) for 60-fps client-side 3D Marching Cubes."""
    nx0, ny0, nz0 = re_vol.shape
    nx = min(int(nx0), int(max_dim))
    ny = min(int(ny0), int(max_dim))
    nz = min(int(nz0), int(max_dim))
    if (nx, ny, nz) != (nx0, ny0, nz0):
        ix = np.linspace(0.0, float(nx0 - 1), nx)
        iy = np.linspace(0.0, float(ny0 - 1), ny)
        iz = np.linspace(0.0, float(nz0 - 1), nz)
        gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
        pts_idx = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        sub_vol = _trilinear_sample_volume(re_vol, pts_idx).reshape((nx, ny, nz))
    else:
        sub_vol = np.asarray(re_vol, dtype=np.float64)

    max_abs = float(np.max(np.abs(sub_vol))) if sub_vol.size > 0 else 0.0
    scale = max_abs / 32767.0 if max_abs > 1e-12 else 1.0
    q_i16 = np.clip(np.round(sub_vol / scale), -32767, 32767).astype("<i2")
    return {
        "dims": [int(nx), int(ny), int(nz)],
        "h_min": [
            round(float(h0[0]), 6),
            round(float(h1[0]), 6),
            round(float(h2[0]), 6),
        ],
        "h_max": [
            round(float(h0[-1]), 6),
            round(float(h1[-1]), 6),
            round(float(h2[-1]), 6),
        ],
        "scale": float(f"{scale:.8g}"),
        "max_abs": round(max_abs, 6),
        "vals_i16_b64": _pack_i16_b64(q_i16),
    }


def _trilinear_sample_volume(vol: np.ndarray, pts_idx: np.ndarray) -> np.ndarray:
    """Vectorized trilinear interpolation of 3D array `vol` at fractional index coordinates `(N, 3)`."""
    if len(pts_idx) == 0:
        return np.zeros(0, dtype=np.float64)
    g0, g1, g2 = vol.shape
    fx = np.clip(pts_idx[:, 0], 0.0, max(0.0, g0 - 1.000001))
    fy = np.clip(pts_idx[:, 1], 0.0, max(0.0, g1 - 1.000001))
    fz = np.clip(pts_idx[:, 2], 0.0, max(0.0, g2 - 1.000001))
    i0 = np.floor(fx).astype(np.intp)
    j0 = np.floor(fy).astype(np.intp)
    k0 = np.floor(fz).astype(np.intp)
    i1 = np.minimum(i0 + 1, g0 - 1)
    j1 = np.minimum(j0 + 1, g1 - 1)
    k1 = np.minimum(k0 + 1, g2 - 1)
    tx = fx - i0
    ty = fy - j0
    tz = fz - k0
    c000 = vol[i0, j0, k0]
    c100 = vol[i1, j0, k0]
    c010 = vol[i0, j1, k0]
    c110 = vol[i1, j1, k0]
    c001 = vol[i0, j0, k1]
    c101 = vol[i1, j0, k1]
    c011 = vol[i0, j1, k1]
    c111 = vol[i1, j1, k1]
    c00 = c000 * (1.0 - tx) + c100 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx
    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    return np.asarray(c0 * (1.0 - tz) + c1 * tz, dtype=np.float64)


def _compute_quantile_tables(abs_vals: np.ndarray) -> dict[str, list[float]]:
    """Build full [0..1], tail [0.90..1], apex [0.99..1], and log-tail [1-10^-1..1-10^-6] quantile tables."""
    clean = np.asarray(abs_vals, dtype=np.float64)
    clean = clean[np.isfinite(clean) & (clean >= 0.0)]
    if clean.size == 0:
        return {
            "quantiles": [0.0] * 101,
            "tail_quantiles": [0.0] * 101,
            "apex_quantiles": [0.0] * 101,
            "log_tail_quantiles": [0.0] * 251,
        }
    top_abs = float(np.max(clean))
    q_full = [
        round(float(x), 5) for x in np.quantile(clean, np.linspace(0.0, 1.0, 101))
    ]
    q_full[-1] = round(max(q_full[-1], top_abs), 5)
    q_tail = [
        round(float(x), 5) for x in np.quantile(clean, np.linspace(0.90, 1.0, 101))
    ]
    q_tail[-1] = round(max(q_tail[-1], top_abs), 5)
    q_apex = [
        round(float(x), 5) for x in np.quantile(clean, np.linspace(0.99, 1.0, 101))
    ]
    q_apex[-1] = round(max(q_apex[-1], top_abs), 5)
    log_k = np.linspace(1.0, 6.0, 251)
    q_log_tail = [
        round(float(x), 5) for x in np.quantile(clean, 1.0 - np.power(10.0, -log_k))
    ]
    return {
        "quantiles": q_full,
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
    Bragg reflection by its signed Poisson-noise-normalized DNP signal Re(F_0*(h) * Delta F(h)) / |F_0(h)|
    (or Re(F_0*(h) * F(h)) / |F_0(h)| in "product" mode). Without F_0 ("single" mode), uses Re(F(h)).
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
        signed_grid = np.where(valid_occ, np.real(f_int), 0.0)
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
        abs_f0 = np.abs(f0_crop)
        if mode == "product":
            valid_occ = occ0_crop & occf_crop & (abs_f0 > 1e-8)
            signed_grid = np.where(
                valid_occ,
                np.real(np.conj(f0_crop) * f_crop) / np.maximum(abs_f0, 1e-8),
                0.0,
            )
            metric_label = "Re(F₀*·F)/|F₀|"
        elif mode == "diff":
            valid_occ = occ0_crop & occf_crop
            signed_grid = np.where(
                valid_occ,
                np.real(float(f_to_f0_scale) * f_crop - f0_crop),
                0.0,
            )
            metric_label = "Re(ΔF)"
        else:
            valid_occ = occ0_crop & occf_crop & (abs_f0 > 1e-8)
            df_crop = float(f_to_f0_scale) * f_crop - f0_crop
            signed_grid = np.where(
                valid_occ,
                np.real(np.conj(f0_crop) * df_crop) / np.maximum(abs_f0, 1e-8),
                0.0,
            )
            metric_label = "Re(F₀*·ΔF)/|F₀|"

    ub = np.asarray(ub_matrix, dtype=np.float64)
    ijk = np.argwhere(valid_occ)
    if len(ijk) == 0:
        empty_q = _compute_quantile_tables(np.zeros(0, dtype=np.float64))
        return {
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
            "bragg_antinodes_count": 0,
            "bragg_antinodes_b64": "",
            "bragg_antinodes_metric_label": metric_label,
            "bragg_antinode_quantiles": empty_q["quantiles"],
            "bragg_antinode_tail_quantiles": empty_q["tail_quantiles"],
            "bragg_antinode_apex_quantiles": empty_q["apex_quantiles"],
            "bragg_antinode_log_tail_quantiles": empty_q["log_tail_quantiles"],
        }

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
        "bragg_antinodes_count": int(n_pack),
        "bragg_antinodes_b64": b64,
        "bragg_antinodes_metric_label": metric_label,
        "bragg_antinode_quantiles": q_tbls["quantiles"],
        "bragg_antinode_tail_quantiles": q_tbls["tail_quantiles"],
        "bragg_antinode_apex_quantiles": q_tbls["apex_quantiles"],
        "bragg_antinode_log_tail_quantiles": q_tbls["log_tail_quantiles"],
    }


def _extract_single_isosurface_mesh(
    scalar_vol: np.ndarray,
    amp_ref: float,
    h0: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    ub_matrix: np.ndarray,
    ub_inv_t: np.ndarray,
    *,
    aux_scalar_vol: np.ndarray | None = None,
    g_max: float | None = None,
    roi_center_g: np.ndarray | None = None,
    roi_radius_g: float | None = None,
    slab_normal_g: np.ndarray | None = None,
    slab_offset_g: float = 0.0,
    slab_half_thickness_g: float | None = None,
) -> dict[str, Any]:
    """Run Marching Cubes at level=0 and transform vertices/normals into sample reciprocal space G (A^-1)."""
    from skimage.measure import marching_cubes

    empty_res: dict[str, Any] = {
        "n_verts": 0,
        "n_tris": 0,
        "verts_b64": "",
        "norms_b64": "",
        "faces_b64": "",
    }
    if aux_scalar_vol is not None:
        empty_res["re_vals_b64"] = ""

    vmin = float(np.min(scalar_vol))
    vmax = float(np.max(scalar_vol))
    tol = 1e-4 * max(amp_ref, 1e-12)
    if not (vmin < -tol and vmax > tol):
        return empty_res

    dh0 = float(h0[1] - h0[0]) if len(h0) > 1 else 1.0
    dh1 = float(h1[1] - h1[0]) if len(h1) > 1 else 1.0
    dh2 = float(h2[1] - h2[0]) if len(h2) > 1 else 1.0

    verts_idx, faces, norms_hkl, _ = marching_cubes(
        scalar_vol,
        level=0.0,
        spacing=(dh0, dh1, dh2),
        allow_degenerate=False,
    )
    if len(faces) == 0 or len(verts_idx) == 0:
        return empty_res

    origin_h = np.array([h0[0], h1[0], h2[0]], dtype=np.float64)
    verts_hkl = verts_idx + origin_h[None, :]
    verts_g = verts_hkl @ ub_matrix.T
    norms_g = norms_hkl @ ub_inv_t.T
    n_len = np.linalg.norm(norms_g, axis=1, keepdims=True)
    norms_g = norms_g / np.maximum(n_len, 1e-12)

    # Mask triangles by centroid inside resolution sphere and active ROI sphere / Laue slab
    tri_centroids = (
        verts_g[faces[:, 0]] + verts_g[faces[:, 1]] + verts_g[faces[:, 2]]
    ) / 3.0
    keep_tri = np.ones(len(faces), dtype=bool)
    if g_max is not None and g_max > 0.0:
        keep_tri &= np.linalg.norm(tri_centroids, axis=1) <= float(g_max)
    if roi_center_g is not None and roi_radius_g is not None and roi_radius_g > 0.0:
        keep_tri &= np.linalg.norm(
            tri_centroids - roi_center_g[None, :], axis=1
        ) <= float(roi_radius_g)
    if slab_normal_g is not None and slab_half_thickness_g is not None:
        keep_tri &= np.abs(
            tri_centroids @ slab_normal_g - float(slab_offset_g)
        ) <= float(slab_half_thickness_g)

    faces_kept = faces[keep_tri]
    if len(faces_kept) == 0:
        return empty_res

    # Compact vertex array to referenced vertices only
    used_v, remap = np.unique(faces_kept.ravel(), return_inverse=True)
    verts_compact = verts_g[used_v]
    norms_compact = norms_g[used_v]
    faces_compact = remap.reshape((-1, 3))

    res: dict[str, Any] = {
        "n_verts": len(verts_compact),
        "n_tris": len(faces_compact),
        "verts_b64": _pack_f32_b64(verts_compact),
        "norms_b64": _pack_f32_b64(norms_compact),
        "faces_b64": _pack_u32_b64(faces_compact),
    }
    if aux_scalar_vol is not None:
        pts_grid_idx = np.column_stack(
            [
                verts_idx[used_v, 0] / max(abs(dh0), 1e-12),
                verts_idx[used_v, 1] / max(abs(dh1), 1e-12),
                verts_idx[used_v, 2] / max(abs(dh2), 1e-12),
            ]
        )
        re_vals_compact = _trilinear_sample_volume(aux_scalar_vol, pts_grid_idx)
        res["re_vals_b64"] = _pack_f32_b64(re_vals_compact)
        res["abs_re_quantiles"] = [
            round(float(x), 5)
            for x in np.quantile(np.abs(re_vals_compact), np.linspace(0.0, 1.0, 101))
        ]
    return res


def compute_nodal_surfaces_payload(
    mtz_path: str | os.PathLike[str],
    ub_matrix: np.ndarray | list[list[float]],
    *,
    d_min: float = 1.5,
    space_group_override: str | None = None,
    ref_mtz_path: str | os.PathLike[str] | None = None,
    heterodyne_mode: str = "delta",
    roi_mode: str = "origin",
    roi_center_hkl: list[float] | tuple[float, float, float] | None = None,
    roi_center_g_override: list[float] | tuple[float, float, float] | None = None,
    roi_zone_uvw: list[int] | tuple[int, int, int] | None = None,
    roi_zone_order: int = 0,
    roi_radius_mult: float = 2.5,
    roi_grid_size: int = 58,
    vortex_shell_mult: float = 4.2,
    vortex_grid_size: int = 58,
    cache_radius_mult: float = 4.2,
) -> dict[str, Any]:
    """Compute cached 3D Re=0 & Im=0 nodal meshes and 1D phase-vortex curves in sample reciprocal space.

    To enable zero-latency client-side 3D ROI translation (Origin / Peak / Zone / Free Pan) and
    smooth 60-fps ROI radius slider clipping without server round-trips, the server evaluates and
    caches an uncropped spherical 3D brick (`brick_radius_g >= max(roi_radius, cache_radius_mult * a*)`)
    while also returning exact live ROI metadata (`roi`) for initial framing and unit tests.
    """
    ub = np.asarray(ub_matrix, dtype=np.float64)
    if ub.shape != (3, 3):
        raise ValueError("ub_matrix must be a 3x3 matrix.")
    ub_inv = np.linalg.inv(ub)
    ub_inv_t = ub_inv.T

    d_min_eff = max(0.5, float(d_min or 1.5))
    g_max = 1.0 / d_min_eff

    # Reciprocal basis lengths |a*|, |b*|, |c*| from columns of UB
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
                "showing single-field F(G)."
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
                    "showing single-MTZ nodal surfaces."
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

    # Resolve requested ROI center & geometry in sample reciprocal space (A^-1)
    r_mult = float(np.clip(roi_radius_mult, 0.8, 8.0))
    roi_radius_g = min(g_max, r_mult * mean_g_star)

    mode_roi = str(roi_mode or "origin").lower()
    center_hkl = np.zeros(3, dtype=np.float64)
    slab_normal_g: np.ndarray | None = None
    slab_offset_g = 0.0
    slab_half_thickness_g: float | None = None

    if mode_roi in ("peak", "pan"):
        if roi_center_g_override is not None and len(roi_center_g_override) == 3:
            center_hkl = ub_inv @ np.asarray(roi_center_g_override, dtype=np.float64)
            mode_roi = "peak"
        elif roi_center_hkl is not None and len(roi_center_hkl) == 3:
            center_hkl = np.asarray(roi_center_hkl, dtype=np.float64)
            mode_roi = "peak"
        else:
            mode_roi = "origin"
    else:
        mode_roi = "origin"

    roi_center_g = ub @ center_hkl

    # Choose cached uncropped 3D spherical brick covering at least cache_radius_mult * mean_g_star:
    # Keep brick anchored at origin (0,0,0) whenever the requested ROI fits inside the origin brick
    # so switching Origin <-> Zone <-> nearby Peaks or dragging the slider hits the exact same brick!
    brick_mult = max(float(cache_radius_mult), float(vortex_shell_mult), r_mult * 1.15)
    brick_radius_g = min(g_max, brick_mult * mean_g_star)
    dist_origin_g = float(np.linalg.norm(roi_center_g))
    if dist_origin_g + roi_radius_g <= brick_radius_g * 0.96:
        brick_center_hkl = np.zeros(3, dtype=np.float64)
    else:
        # Quantize off-origin brick center to integer Miller lattice so nearby pan/peak clicks share cache
        brick_center_hkl = np.round(center_hkl).astype(np.float64)
        # Ensure brick radius comfortably encloses (roi_center_g, roi_radius_g)
        brick_center_try_g = ub @ brick_center_hkl
        needed_r = (
            float(np.linalg.norm(roi_center_g - brick_center_try_g))
            + roi_radius_g * 1.08
        )
        brick_radius_g = max(brick_radius_g, min(g_max * 1.15, needed_r))

    brick_center_g = ub @ brick_center_hkl
    ub_inv_row_norms = np.linalg.norm(ub_inv, axis=1)
    half_span_hkl = np.maximum(brick_radius_g * ub_inv_row_norms * 1.04, 0.85)
    max_span_h = float(np.max(2.0 * half_span_hkl))
    n_grid_brick = int(
        np.clip(max(int(roi_grid_size), math.ceil(max_span_h / 0.24)), 30, 68)
    )

    brick_cache_key = (
        primary.get("path"),
        primary.get("q75_f"),
        ref_field.get("path") if ref_field is not None else None,
        ref_field.get("q75_f") if ref_field is not None else None,
        eff_het_mode,
        round(float(f_to_f0_scale), 8),
        round(float(g_max), 4),
        tuple(np.round(ub.ravel(), 5).tolist()),
        tuple(np.round(brick_center_hkl, 2).tolist()),
        round(float(brick_radius_g), 4),
        n_grid_brick,
    )

    cached_brick = _BRICK_PAYLOAD_CACHE.get(brick_cache_key)
    if cached_brick is not None:
        _BRICK_PAYLOAD_CACHE.move_to_end(brick_cache_key)
        is_real_only = cached_brick["is_real_only"]
        re_mesh = cached_brick["re_surface"]
        im_mesh = cached_brick["im_surface"]
        re_brick = cached_brick["re_brick"]
        brick_vortices = cached_brick["brick_vortices"]
        brick_q_tbls = cached_brick["brick_q_tbls"]
    else:
        h0_b = np.linspace(
            brick_center_hkl[0] - half_span_hkl[0],
            brick_center_hkl[0] + half_span_hkl[0],
            n_grid_brick,
        )
        h1_b = np.linspace(
            brick_center_hkl[1] - half_span_hkl[1],
            brick_center_hkl[1] + half_span_hkl[1],
            n_grid_brick,
        )
        h2_b = np.linspace(
            brick_center_hkl[2] - half_span_hkl[2],
            brick_center_hkl[2] + half_span_hkl[2],
            n_grid_brick,
        )

        Z_brick = evaluate_combined_complex_grid(
            primary,
            h0_b,
            h1_b,
            h2_b,
            ref_field=ref_field,
            heterodyne_mode=eff_het_mode,
            f_to_f0_scale=f_to_f0_scale,
        )
        amp_brick = (
            float(np.percentile(np.abs(Z_brick), 90.0)) if Z_brick.size > 0 else 0.0
        )
        is_real_only = bool(
            float(np.max(np.abs(Z_brick.imag))) <= 1e-4 * max(amp_brick, 1e-12)
        )

        # Extract uncropped spherical brick meshes (slab/ROI radius clipping happens live on client GPU!)
        re_mesh = _extract_single_isosurface_mesh(
            Z_brick.real,
            amp_brick,
            h0_b,
            h1_b,
            h2_b,
            ub,
            ub_inv_t,
            g_max=g_max,
            roi_center_g=brick_center_g,
            roi_radius_g=brick_radius_g,
        )
        im_mesh = _extract_single_isosurface_mesh(
            Z_brick.imag,
            amp_brick,
            h0_b,
            h1_b,
            h2_b,
            ub,
            ub_inv_t,
            aux_scalar_vol=Z_brick.real,
            g_max=g_max,
            roi_center_g=brick_center_g,
            roi_radius_g=brick_radius_g,
        )
        brick_vortices = extract_vortex_polylines(
            Z_brick,
            h0_b,
            h1_b,
            h2_b,
            ub,
            g_max=g_max,
            roi_center_g=brick_center_g,
            roi_radius_g=brick_radius_g,
            max_polylines=320,
        )
        re_brick = _build_re_brick_payload(
            Z_brick.real,
            h0_b,
            h1_b,
            h2_b,
            max_dim=44,
        )
        hh0, hh1, hh2 = np.meshgrid(h0_b, h1_b, h2_b, indexing="ij")
        pts_g_all = np.column_stack([hh0.ravel(), hh1.ravel(), hh2.ravel()]) @ ub.T
        gn_all = np.linalg.norm(pts_g_all, axis=1)
        dc_all = np.linalg.norm(pts_g_all - brick_center_g[None, :], axis=1)
        vmask = (gn_all > 1e-5) & (gn_all <= g_max) & (dc_all <= brick_radius_g)
        abs_re_valid = np.abs(Z_brick.real.ravel()[vmask])
        brick_q_tbls = _compute_quantile_tables(abs_re_valid)

        _BRICK_PAYLOAD_CACHE[brick_cache_key] = {
            "is_real_only": is_real_only,
            "re_surface": re_mesh,
            "im_surface": im_mesh,
            "re_brick": re_brick,
            "brick_vortices": brick_vortices,
            "brick_q_tbls": brick_q_tbls,
        }
        while len(_BRICK_PAYLOAD_CACHE) > _MAX_BRICK_CACHE_ENTRIES:
            _BRICK_PAYLOAD_CACHE.popitem(last=False)

    # Also ensure origin-shell vortices are available when viewing an off-origin peak brick
    shell_radius_g = min(
        g_max, max(brick_radius_g, float(vortex_shell_mult) * mean_g_star)
    )
    if float(np.linalg.norm(brick_center_hkl)) < 1e-6:
        global_vortices = brick_vortices
    else:
        v_cache_key = (
            primary.get("path"),
            ref_field.get("path") if ref_field is not None else None,
            eff_het_mode,
            round(float(shell_radius_g), 4),
            tuple(np.round(ub.ravel(), 5).tolist()),
        )
        cached_gv = _GLOBAL_VORTEX_CACHE.get(v_cache_key)
        if cached_gv is not None:
            _GLOBAL_VORTEX_CACHE.move_to_end(v_cache_key)
            global_vortices = cached_gv
        else:
            shell_half_hkl = np.maximum(shell_radius_g * ub_inv_row_norms * 1.02, 1.0)
            n_grid_v = int(
                np.clip(
                    max(
                        int(vortex_grid_size),
                        math.ceil(float(np.max(2.0 * shell_half_hkl)) / 0.30),
                    ),
                    34,
                    58,
                )
            )
            hv0 = np.linspace(-shell_half_hkl[0], shell_half_hkl[0], n_grid_v)
            hv1 = np.linspace(-shell_half_hkl[1], shell_half_hkl[1], n_grid_v)
            hv2 = np.linspace(-shell_half_hkl[2], shell_half_hkl[2], n_grid_v)
            Z_shell = evaluate_combined_complex_grid(
                primary,
                hv0,
                hv1,
                hv2,
                ref_field=ref_field,
                heterodyne_mode=eff_het_mode,
                f_to_f0_scale=f_to_f0_scale,
            )
            global_vortices = extract_vortex_polylines(
                Z_shell,
                hv0,
                hv1,
                hv2,
                ub,
                g_max=shell_radius_g,
                roi_center_g=np.zeros(3, dtype=np.float64),
                roi_radius_g=shell_radius_g,
                max_polylines=320,
            )
            _GLOBAL_VORTEX_CACHE[v_cache_key] = global_vortices
            while len(_GLOBAL_VORTEX_CACHE) > _MAX_FIELD_CACHE_ENTRIES:
                _GLOBAL_VORTEX_CACHE.popitem(last=False)

    # Full-sphere (d >= d_min) discrete Bragg reflection Poisson SNR / antinode rankings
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
        "is_real_only": is_real_only,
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
        "brick": {
            "center_hkl": [round(float(x), 3) for x in brick_center_hkl],
            "center_g": [round(float(x), 5) for x in brick_center_g],
            "radius_g": round(float(brick_radius_g), 5),
            "radius_mult": round(float(brick_radius_g / max(mean_g_star, 1e-6)), 2),
            "grid_size": n_grid_brick,
        },
        "roi": {
            "mode": mode_roi,
            "center_hkl": [round(float(x), 3) for x in center_hkl],
            "center_g": [round(float(x), 5) for x in roi_center_g],
            "radius_mult": round(r_mult, 2),
            "radius_g": round(float(roi_radius_g), 5),
            "zone_uvw": list(roi_zone_uvw) if roi_zone_uvw is not None else None,
            "zone_order": int(roi_zone_order),
            "slab_normal_g": (
                [round(float(x), 5) for x in slab_normal_g]
                if slab_normal_g is not None
                else None
            ),
            "slab_offset_g": round(float(slab_offset_g), 5),
            "slab_half_thickness_g": (
                round(float(slab_half_thickness_g), 5)
                if slab_half_thickness_g is not None
                else None
            ),
            "grid_size": n_grid_brick,
        },
        "re_surface": re_mesh,
        "im_surface": im_mesh,
        "re_brick": re_brick,
        "roi_vortices": brick_vortices,
        "vortices": global_vortices,
        "vortex_shell_radius_g": round(float(shell_radius_g), 5),
        "antinode_quantiles": list(brick_q_tbls["quantiles"]),
        "antinode_tail_quantiles": list(brick_q_tbls["tail_quantiles"]),
        "antinode_apex_quantiles": list(brick_q_tbls["apex_quantiles"]),
        "antinode_log_tail_quantiles": list(brick_q_tbls["log_tail_quantiles"]),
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
                "error": "Load a primary .mtz file first before loading Reference F₀ or computing nodal surfaces.",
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
                "error": "Active crystal orientation matrix UB is required to map nodal surfaces into reciprocal space.",
            },
            400,
            next_ref,
            next_het,
        )

    d_min_val = float(req_json.get("d_min") or cur_p.get("d_min") or 1.2)
    roi_mode = str(req_json.get("roi_mode") or "origin")
    roi_radius_mult = float(req_json.get("roi_radius_mult") or 2.5)
    roi_center_hkl = req_json.get("roi_center_hkl")
    roi_center_g = req_json.get("roi_center_g")
    roi_zone_uvw = req_json.get("roi_zone_uvw")
    roi_zone_order = int(req_json.get("roi_zone_order") or 0)

    nodal_data = compute_nodal_surfaces_payload(
        mtz_path=mtz_path,
        ub_matrix=ub_raw,
        d_min=d_min_val,
        ref_mtz_path=next_ref,
        heterodyne_mode=next_het,
        roi_mode=roi_mode,
        roi_center_hkl=roi_center_hkl,
        roi_center_g_override=roi_center_g,
        roi_zone_uvw=roi_zone_uvw,
        roi_zone_order=roi_zone_order,
        roi_radius_mult=roi_radius_mult,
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
    """Return self-contained JS defining `createNodalSurfacesController(deps)` for 3D & Vortex rendering.

    Note: Returned as plain JS (not an f-string) so braces require no escaping when interpolated into
    `rainbow_zones.py` via `{NODAL_SURFACES_JS}`.
    """
    return r"""
  function createNodalSurfacesController(deps) {
    let nodalData = deps.initialNodalData || null;
    let dataSeq = nodalData ? 1 : 0;
    let decodedCacheSig = "";
    let decodedMeshes = { re: null, im: null, reBrick: null, antiPos: null, antiNeg: null, vortex: null };
    let antiMeshCacheSig = "";
    let glCanvas = null;
    let gl = null;
    let glProg = null;
    let glVortexProg = null;
    let glBufs = { re: null, im: null, antiPos: null, antiNeg: null, vortex: null };
    let glUnavailable = false;
    let last3DRenderSig = "";
    let screenPeakHits3D = [];
    let screenAntinodeHitsDet = [];
    let screenRoiRing3D = {
      cx: 0.0,
      cy: 0.0,
      rPx: 0.0,
      pxPerG: 1.0,
      meanGStar: 0.1,
      mult: 2.5,
      radiusG: 0.25,
      visible: false,
    };
    let roiRingHovered = false;
    let roiResizeHoverArmed = false;
    let roiResizeSelected = false;
    let roiResizeDragging = false;
    const twoTriCursorCache = new Map();
    let activeBraggMapCacheSig = "";
    let activeBraggMapCache = new Map();
    let braggAntinodeMap = new Map();
    let braggAntinodeRecords = [];
    let braggAntinodeHkls = [];
    let topBraggAntinodeSet = new Set();
    let topBraggAntinodeHkls = [];
    let lastDetectorAntinodeSummary = null;
    let lastAntinode3DSummary = { total: 0, inView: 0, byKey: {}, tau: 0.0, metricLabel: "Re(F)" };
    let roiQuantileCacheSig = "";
    let roiMaxAbsRe = 0.0;
    let roiGridMaxAbsRe = 0.0;
    let fetchInFlight = 0;
    let roiDebounceTimer = null;
    let brickFetchInProgress = false;
    const brickCache = new Map();
    let lastSingleOriginData = (nodalData && nodalData.has_phases && !nodalData.ref_has_phases) ? nodalData : null;
    const initPanG = (deps.state && Array.isArray(deps.state.nodalPanCenterG) && deps.state.nodalPanCenterG.length === 3)
      ? deps.state.nodalPanCenterG.slice(0, 3)
      : ((nodalData && nodalData.roi && (nodalData.roi.mode === "peak" || nodalData.roi.mode === "pan") && Array.isArray(nodalData.roi.center_g) && nodalData.roi.center_g.length === 3)
          ? nodalData.roi.center_g.slice(0, 3)
          : [0.0, 0.0, 0.0]);
    let panCenterG = [
      Number(initPanG[0]) || 0.0,
      Number(initPanG[1]) || 0.0,
      Number(initPanG[2]) || 0.0,
    ];
    let hasCustomPanOffset = Boolean(
      deps.state && Array.isArray(deps.state.nodalPanCenterG) && deps.state.nodalPanCenterG.length === 3
    );
    let animCenterG = [panCenterG[0], panCenterG[1], panCenterG[2]];
    let glideAnimRafId = null;
    let lastGlideCanvas = null;

    function makeBrickKey(nd) {
      if (!nd || !nd.has_phases) return "";
      const bc = (nd.brick && Array.isArray(nd.brick.center_g))
        ? nd.brick.center_g
        : ((nd.roi && Array.isArray(nd.roi.center_g)) ? nd.roi.center_g : [0, 0, 0]);
      const cKey = bc.map(v => Number(v || 0).toFixed(4)).join(",");
      const refPart = nd.ref_has_phases ? (nd.ref_name || "ref") : "";
      return `${nd.primary_name || ""}|${refPart}|${nd.heterodyne_mode || "single"}|${cKey}`;
    }

    function storeBrickInCache(nd) {
      if (!nd || !nd.has_phases) return;
      const key = makeBrickKey(nd);
      if (key) {
        if (brickCache.has(key)) brickCache.delete(key);
        brickCache.set(key, nd);
        while (brickCache.size > 14) {
          const oldest = brickCache.keys().next().value;
          brickCache.delete(oldest);
        }
      }
      const bc = (nd.brick && Array.isArray(nd.brick.center_g)) ? nd.brick.center_g : [0, 0, 0];
      if (!nd.ref_has_phases && Math.hypot(bc[0] || 0, bc[1] || 0, bc[2] || 0) < 1e-4) {
        lastSingleOriginData = nd;
      }
    }

    if (nodalData && nodalData.has_phases) {
      storeBrickInCache(nodalData);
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

    function resolveLiveRoi() {
      const st = deps.state;
      const ub = deps.getActiveUbMatrix();
      const meanGStar = (nodalData && nodalData.brick && Number(nodalData.brick.mean_g_star) > 0)
        ? Number(nodalData.brick.mean_g_star)
        : ((nodalData && nodalData.roi && Number(nodalData.roi.mean_g_star) > 0)
            ? Number(nodalData.roi.mean_g_star)
            : computeMeanGStarFromUb(ub));
      const mult = Math.max(0.6, Math.min(8.0, Number(st.nodalRoiRadiusMult) || 2.5));
      const radiusG = Math.max(1e-4, mult * meanGStar);
      const rawMode = st.nodalRoiMode || "origin";
      const wantPeakMode = rawMode === "peak" || rawMode === "pan";
      let centerG = [0.0, 0.0, 0.0];

      if (wantPeakMode) {
        if (hasCustomPanOffset) {
          centerG = [panCenterG[0], panCenterG[1], panCenterG[2]];
        } else {
          const spG = computePeakCenterG(st.selectedPeakObj, ub);
          if (spG) {
            panCenterG = [spG[0], spG[1], spG[2]];
            centerG = [spG[0], spG[1], spG[2]];
          } else if (Math.hypot(panCenterG[0], panCenterG[1], panCenterG[2]) > 1e-8) {
            centerG = [panCenterG[0], panCenterG[1], panCenterG[2]];
          } else if (
            nodalData &&
            nodalData.roi &&
            (nodalData.roi.mode === "peak" || nodalData.roi.mode === "pan") &&
            Array.isArray(nodalData.roi.center_g)
          ) {
            centerG = nodalData.roi.center_g.slice(0, 3);
          }
        }
      }

      const mode = Math.hypot(centerG[0], centerG[1], centerG[2]) > 1e-6 ? "peak" : "origin";

      return {
        mode,
        centerG,
        radiusG,
        meanGStar,
        mult,
        slabActive: false,
        slabNormal: [0.0, 0.0, 1.0],
        slabOffset: 0.0,
        slabHalfThick: radiusG,
        zoneColor: "#38bdf8",
        zoneLabel: "",
      };
    }

    function pointInsideLiveRoi(pt, liveRoi) {
      if (!liveRoi) return true;
      const dx = pt[0] - liveRoi.centerG[0];
      const dy = pt[1] - liveRoi.centerG[1];
      const dz = pt[2] - liveRoi.centerG[2];
      if (dx * dx + dy * dy + dz * dz > liveRoi.radiusG * liveRoi.radiusG) return false;
      if (liveRoi.slabActive) {
        const d = pt[0] * liveRoi.slabNormal[0] + pt[1] * liveRoi.slabNormal[1] + pt[2] * liveRoi.slabNormal[2] - liveRoi.slabOffset;
        if (Math.abs(d) > liveRoi.slabHalfThick) return false;
      }
      return true;
    }

    function decodeBase64Float32(b64) {
      if (!b64 || typeof b64 !== "string") return new Float32Array(0);
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return new Float32Array(bytes.buffer);
    }

    function decodeBase64Uint32(b64) {
      if (!b64 || typeof b64 !== "string") return new Uint32Array(0);
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return new Uint32Array(bytes.buffer);
    }

    function decodeBase64Int16(b64) {
      if (!b64 || typeof b64 !== "string") return new Int16Array(0);
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return new Int16Array(bytes.buffer);
    }

    // Canonical Lorensen-Cline Marching Cubes LUT (256 x 16 Int8, Paul Bourke corner/edge convention)
    const MC_CLASSIC_B64 = [
      "/////////////////////wAIA/////////////////8AAQn/////////////////AQgDCQgB////",
      "/////////wECCv////////////////8ACAMBAgr/////////////CQIKAAIJ/////////////wII",
      "AwIKCAoJCP////////8DCwL/////////////////AAsCCAsA/////////////wEJAAIDC///////",
      "//////8BCwIBCQsJCAv/////////AwoBCwoD/////////////wAKAQAICggLCv////////8DCQAD",
      "CwkLCgn/////////CQgKCggL/////////////wQHCP////////////////8EAwAHAwT/////////",
      "////AAEJCAQH/////////////wQBCQQHAQcDAf////////8BAgoIBAf/////////////AwQHAwAE",
      "AQIK/////////wkCCgkAAggEB/////////8CCgkCCQcCBwMHCQT/////CAQHAwsC////////////",
      "/wsEBwsCBAIABP////////8JAAEIBAcCAwv/////////BAcLCQQLCQsCCQIB/////wMKAQMLCgcI",
      "BP////////8BCwoBBAsBAAQHCwT/////BAcICQALCQsKCwAD/////wQHCwQLCQkLCv////////8J",
      "BQT/////////////////CQUEAAgD/////////////wAFBAEFAP////////////8IBQQIAwUDAQX/",
      "////////AQIKCQUE/////////////wMACAECCgQJBf////////8FAgoFBAIEAAL/////////AgoF",
      "AwIFAwUEAwQI/////wkFBAIDC/////////////8ACwIACAsECQX/////////AAUEAAEFAgML////",
      "/////wIBBQIFCAIICwQIBf////8KAwsKAQMJBQT/////////BAkFAAgBCAoBCAsK/////wUEAAUA",
      "CwULCgsAA/////8FBAgFCAoKCAv/////////CQcIBQcJ/////////////wkDAAkFAwUHA///////",
      "//8ABwgAAQcBBQf/////////AQUDAwUH/////////////wkHCAkFBwoBAv////////8KAQIJBQAF",
      "AwAFBwP/////CAACCAIFCAUHCgUC/////wIKBQIFAwMFB/////////8HCQUHCAkDCwL/////////",
      "CQUHCQcCCQIAAgcL/////wIDCwABCAEHCAEFB/////8LAgELAQcHAQX/////////CQUICAUHCgED",
      "CgML/////wUHAAUACQcLAAEACgsKAP8LCgALAAMKBQAIAAcFBwD/CwoFBwsF/////////////woG",
      "Bf////////////////8ACAMFCgb/////////////CQABBQoG/////////////wEIAwEJCAUKBv//",
      "//////8BBgUCBgH/////////////AQYFAQIGAwAI/////////wkGBQkABgACBv////////8FCQgF",
      "CAIFAgYDAgj/////AgMLCgYF/////////////wsACAsCAAoGBf////////8AAQkCAwsFCgb/////",
      "////BQoGAQkCCQsCCQgL/////wYDCwYFAwUBA/////////8ACAsACwUABQEFCwb/////AwsGAAMG",
      "AAYFAAUJ/////wYFCQYJCwsJCP////////8FCgYEBwj/////////////BAMABAcDBgUK////////",
      "/wEJAAUKBggEB/////////8KBgUBCQcBBwMHCQT/////BgECBgUBBAcI/////////wECBQUCBgMA",
      "BAMEB/////8IBAcJAAUABgUAAgb/////BwMJBwkEAwIJBQkGAgYJ/wMLAgcIBAoGBf////////8F",
      "CgYEBwIEAgACBwv/////AAEJBAcIAgMLBQoG/////wkCAQkLAgkECwcLBAUKBv8IBAcDCwUDBQEF",
      "Cwb/////BQELBQsGAQALBwsEAAQL/wAFCQAGBQADBgsGAwgEB/8GBQkGCQsEBwkHCwn/////CgQJ",
      "BgQK/////////////wQKBgQJCgAIA/////////8KAAEKBgAGBAD/////////CAMBCAEGCAYEBgEK",
      "/////wEECQECBAIGBP////////8DAAgBAgkCBAkCBgT/////AAIEBAIG/////////////wgDAggC",
      "BAQCBv////////8KBAkKBgQLAgP/////////AAgCAggLBAkKBAoG/////wMLAgABBgAGBAYBCv//",
      "//8GBAEGAQoECAECAQsICwH/CQYECQMGCQEDCwYD/////wgLAQgBAAsGAQkBBAYEAf8DCwYDBgAA",
      "BgT/////////BgQICwYI/////////////wcKBgcICggJCv////////8ABwMACgcACQoGBwr/////",
      "CgYHAQoHAQcIAQgA/////woGBwoHAQEHA/////////8BAgYBBggBCAkIBgf/////AgYJAgkBBgcJ",
      "AAkDBwMJ/wcIAAcABgYAAv////////8HAwIGBwL/////////////AgMLCgYICggJCAYH/////wIA",
      "BwIHCwAJBwYHCgkKB/8BCAABBwgBCgcGBwoCAwv/CwIBCwEHCgYBBgcB/////wgJBggGBwkBBgsG",
      "AwEDBv8ACQELBgf/////////////BwgABwAGAwsACwYA/////wcLBv////////////////8HBgv/",
      "////////////////AwAICwcG/////////////wABCQsHBv////////////8IAQkIAwELBwb/////",
      "////CgECBgsH/////////////wECCgMACAYLB/////////8CCQACCgkGCwf/////////BgsHAgoD",
      "CggDCgkI/////wcCAwYCB/////////////8HAAgHBgAGAgD/////////AgcGAgMHAAEJ////////",
      "/wEGAgEIBgEJCAgHBv////8KBwYKAQcBAwf/////////CgcGAQcKAQgHAQAI/////wADBwAHCgAK",
      "CQYKB/////8HBgoHCggICgn/////////BggECwgG/////////////wMGCwMABgAEBv////////8I",
      "BgsIBAYJAAH/////////CQQGCQYDCQMBCwMG/////wYIBAYLCAIKAf////////8BAgoDAAsABgsA",
      "BAb/////BAsIBAYLAAIJAgoJ/////woJAwoDAgkEAwsDBgQGA/8IAgMIBAIEBgL/////////AAQC",
      "BAYC/////////////wEJAAIDBAIEBgQDCP////8BCQQBBAICBAb/////////CAEDCAYBCAQGBgoB",
      "/////woBAAoABgYABP////////8EBgMEAwgGCgMAAwkKCQP/CgkEBgoE/////////////wQJBQcG",
      "C/////////////8ACAMECQULBwb/////////BQABBQQABwYL/////////wsHBggDBAMFBAMBBf//",
      "//8JBQQKAQIHBgv/////////BgsHAQIKAAgDBAkF/////wcGCwUECgQCCgQAAv////8DBAgDBQQD",
      "AgUKBQILBwb/BwIDBwYCBQQJ/////////wkFBAAIBgAGAgYIB/////8DBgIDBwYBBQAFBAD/////",
      "BgIIBggHAgEIBAgFAQUI/wkFBAoBBgEHBgEDB/////8BBgoBBwYBAAcIBwAJBQT/BAAKBAoFAAMK",
      "BgoHAwcK/wcGCgcKCAUECgQICv////8GCQUGCwkLCAn/////////AwYLAAYDAAUGAAkF/////wAL",
      "CAAFCwABBQUGC/////8GCwMGAwUFAwH/////////AQIKCQULCQsICwUG/////wALAwAGCwAJBgUG",
      "CQECCv8LCAULBQYIAAUKBQIAAgX/BgsDBgMFAgoDCgUD/////wUICQUCCAUGAgMIAv////8JBQYJ",
      "BgAABgL/////////AQUIAQgABQYIAwgCBgII/wEFBgIBBv////////////8BAwYBBgoDCAYFBgkI",
      "CQb/CgEACgAGCQUABQYA/////wADCAUGCv////////////8KBQb/////////////////CwUKBwUL",
      "/////////////wsFCgsHBQgDAP////////8FCwcFCgsBCQD/////////CgcFCgsHCQgBCAMB////",
      "/wsBAgsHAQcFAf////////8ACAMBAgcBBwUHAgv/////CQcFCQIHCQACAgsH/////wcFAgcCCwUJ",
      "AgMCCAkIAv8CBQoCAwUDBwX/////////CAIACAUCCAcFCgIF/////wkAAQUKAwUDBwMKAv////8J",
      "CAIJAgEIBwIKAgUHBQL/AQMFAwcF/////////////wAIBwAHAQEHBf////////8JAAMJAwUFAwf/",
      "////////CQgHBQkH/////////////wUIBAUKCAoLCP////////8FAAQFCwAFCgsLAwD/////AAEJ",
      "CAQKCAoLCgQF/////woLBAoEBQsDBAkEAQMBBP8CBQECCAUCCwgEBQj/////AAQLAAsDBAULAgsB",
      "BQEL/wACBQAFCQILBQQFCAsIBf8JBAUCCwP/////////////AgUKAwUCAwQFAwgE/////wUKAgUC",
      "BAQCAP////////8DCgIDBQoDCAUEBQgAAQn/BQoCBQIEAQkCCQQC/////wgEBQgFAwMFAf//////",
      "//8ABAUBAAX/////////////CAQFCAUDCQAFAAMF/////wkEBf////////////////8ECwcECQsJ",
      "Cgv/////////AAgDBAkHCQsHCQoL/////wEKCwELBAEEAAcEC/////8DAQQDBAgBCgQHBAsKCwT/",
      "BAsHCQsECQILCQEC/////wkHBAkLBwkBCwILAQAIA/8LBwQLBAICBAD/////////CwcECwQCCAME",
      "AwIE/////wIJCgIHCQIDBwcECf////8JCgcJBwQKAgcIBwACAAf/AwcKAwoCBwQKAQoABAAK/wEK",
      "AggHBP////////////8ECQEEAQcHAQP/////////BAkBBAEHAAgBCAcB/////wQAAwcEA///////",
      "//////8ECAf/////////////////CQoICgsI/////////////wMACQMJCwsJCv////////8AAQoA",
      "CggICgv/////////AwEKCwMK/////////////wECCwELCQkLCP////////8DAAkDCQsBAgkCCwn/",
      "////AAILCAAL/////////////wMCC/////////////////8CAwgCCAoKCAn/////////CQoCAAkC",
      "/////////////wIDCAIICgABCAEKCP////8BCgL/////////////////AQMICQEI////////////",
      "/wAJAf////////////////8AAwj//////////////////////////////////////w==",
    ].join("");
    const MC_EDGE_A = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3];
    const MC_EDGE_B = [1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7];
    let mcTriTable = null;
    let mcEdgeMask = null;
    let mcVertCount = null;
    let mcTriCount = null;

    function ensureMcTables() {
      if (mcTriTable) return;
      const bin = atob(MC_CLASSIC_B64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      mcTriTable = new Int8Array(bytes.buffer);
      mcEdgeMask = new Int16Array(256);
      mcVertCount = new Uint8Array(256);
      mcTriCount = new Uint8Array(256);
      for (let m = 0; m < 256; m++) {
        let em = 0;
        let nt = 0;
        const base = m * 16;
        for (let k = 0; k < 15; k += 3) {
          const e0 = mcTriTable[base + k];
          if (e0 < 0) break;
          const e1 = mcTriTable[base + k + 1];
          const e2 = mcTriTable[base + k + 2];
          em |= (1 << e0) | (1 << e1) | (1 << e2);
          nt++;
        }
        mcEdgeMask[m] = em;
        let vc = 0;
        for (let e = 0; e < 12; e++) {
          if (em & (1 << e)) vc++;
        }
        mcVertCount[m] = vc;
        mcTriCount[m] = nt;
      }
    }

    function decodeReBrickVolume(nd) {
      const rb = nd && nd.re_brick;
      if (!rb || !Array.isArray(rb.dims) || rb.dims.length !== 3 || !rb.vals_i16_b64) {
        return null;
      }
      const nx = Number(rb.dims[0]) | 0;
      const ny = Number(rb.dims[1]) | 0;
      const nz = Number(rb.dims[2]) | 0;
      const nTot = nx * ny * nz;
      if (nx < 2 || ny < 2 || nz < 2 || nTot <= 0) return null;
      const q16 = decodeBase64Int16(rb.vals_i16_b64);
      if (q16.length < nTot) return null;

      const scale = Number(rb.scale) || 1.0;
      const vals = new Float32Array(nTot);
      let maxAbs = 0.0;
      for (let i = 0; i < nTot; i++) {
        const v = q16[i] * scale;
        vals[i] = v;
        const av = Math.abs(v);
        if (av > maxAbs) maxAbs = av;
      }

      const hMin = Array.isArray(rb.h_min) ? rb.h_min : [-1, -1, -1];
      const hMax = Array.isArray(rb.h_max) ? rb.h_max : [1, 1, 1];
      const dh0 = (Number(hMax[0]) - Number(hMin[0])) / Math.max(1, nx - 1);
      const dh1 = (Number(hMax[1]) - Number(hMin[1])) / Math.max(1, ny - 1);
      const dh2 = (Number(hMax[2]) - Number(hMin[2])) / Math.max(1, nz - 1);
      const invDh0 = 1.0 / (Math.abs(dh0) > 1e-12 ? dh0 : 1.0);
      const invDh1 = 1.0 / (Math.abs(dh1) > 1e-12 ? dh1 : 1.0);
      const invDh2 = 1.0 / (Math.abs(dh2) > 1e-12 ? dh2 : 1.0);

      const ub = deps.getActiveUbMatrix() || [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      const invUb = deps.mat3Inv(ub) || [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      const gMax = (Number(nd.g_max) > 0 ? Number(nd.g_max) : 10.0) * 1.015;
      const gMax2 = gMax * gMax;
      const bc = (nd.brick && Array.isArray(nd.brick.center_g)) ? nd.brick.center_g : [0, 0, 0];
      const bRad = (nd.brick && Number(nd.brick.radius_g) > 0 ? Number(nd.brick.radius_g) : gMax) * 1.015;
      const bRad2 = bRad * bRad;

      const posG = new Float32Array(nTot * 3);
      const gradG = new Float32Array(nTot * 3);
      const inSphere = new Uint8Array(nTot);
      const sY = nz;
      const sX = ny * nz;

      for (let i = 0; i < nx; i++) {
        const h0 = Number(hMin[0]) + i * dh0;
        const iPrev = i > 0 ? i - 1 : 0;
        const iNext = i + 1 < nx ? i + 1 : nx - 1;
        const w0 = invDh0 / Math.max(1, iNext - iPrev);
        for (let j = 0; j < ny; j++) {
          const h1 = Number(hMin[1]) + j * dh1;
          const jPrev = j > 0 ? j - 1 : 0;
          const jNext = j + 1 < ny ? j + 1 : ny - 1;
          const w1 = invDh1 / Math.max(1, jNext - jPrev);
          const ijBase = i * sX + j * sY;
          for (let k = 0; k < nz; k++) {
            const h2 = Number(hMin[2]) + k * dh2;
            const idx = ijBase + k;
            const o3 = idx * 3;
            const gx = ub[0][0] * h0 + ub[0][1] * h1 + ub[0][2] * h2;
            const gy = ub[1][0] * h0 + ub[1][1] * h1 + ub[1][2] * h2;
            const gz = ub[2][0] * h0 + ub[2][1] * h1 + ub[2][2] * h2;
            posG[o3] = gx;
            posG[o3 + 1] = gy;
            posG[o3 + 2] = gz;
            const gn2 = gx * gx + gy * gy + gz * gz;
            const dxB = gx - bc[0], dyB = gy - bc[1], dzB = gz - bc[2];
            if (gn2 > 1e-10 && gn2 <= gMax2 && (dxB * dxB + dyB * dyB + dzB * dzB) <= bRad2) {
              inSphere[idx] = 1;
            }

            const kPrev = k > 0 ? k - 1 : 0;
            const kNext = k + 1 < nz ? k + 1 : nz - 1;
            const w2 = invDh2 / Math.max(1, kNext - kPrev);
            const gh0 = (vals[iNext * sX + j * sY + k] - vals[iPrev * sX + j * sY + k]) * w0;
            const gh1 = (vals[i * sX + jNext * sY + k] - vals[i * sX + jPrev * sY + k]) * w1;
            const gh2 = (vals[ijBase + kNext] - vals[ijBase + kPrev]) * w2;
            const ggx = invUb[0][0] * gh0 + invUb[1][0] * gh1 + invUb[2][0] * gh2;
            const ggy = invUb[0][1] * gh0 + invUb[1][1] * gh1 + invUb[2][1] * gh2;
            const ggz = invUb[0][2] * gh0 + invUb[1][2] * gh1 + invUb[2][2] * gh2;
            const gLen = Math.hypot(ggx, ggy, ggz) || 1.0;
            gradG[o3] = ggx / gLen;
            gradG[o3 + 1] = ggy / gLen;
            gradG[o3 + 2] = ggz / gLen;
          }
        }
      }

      const maxCells = (nx - 1) * (ny - 1) * (nz - 1);
      const tmpCells = new Int32Array(maxCells);
      const tmpMin = new Float32Array(maxCells);
      const tmpMax = new Float32Array(maxCells);
      let nAct = 0;
      const cOff = [0, sX, sX + sY, sY, 1, sX + 1, sX + sY + 1, sY + 1];
      for (let i = 0; i < nx - 1; i++) {
        for (let j = 0; j < ny - 1; j++) {
          const ijBase = i * sX + j * sY;
          for (let k = 0; k < nz - 1; k++) {
            const base = ijBase + k;
            let anyIn = 0;
            let cMin = Infinity;
            let cMax = -Infinity;
            for (let c = 0; c < 8; c++) {
              const vi = base + cOff[c];
              if (inSphere[vi]) anyIn = 1;
              const vv = vals[vi];
              if (vv < cMin) cMin = vv;
              if (vv > cMax) cMax = vv;
            }
            if (anyIn) {
              tmpCells[nAct] = base;
              tmpMin[nAct] = cMin;
              tmpMax[nAct] = cMax;
              nAct++;
            }
          }
        }
      }

      return {
        nx, ny, nz, sX, sY, cOff,
        vals, posG, gradG, inSphere,
        activeCells: tmpCells.subarray(0, nAct),
        cellMin: tmpMin.subarray(0, nAct),
        cellMax: tmpMax.subarray(0, nAct),
        maxAbs: Math.max(maxAbs, Number(rb.max_abs) || 0.0),
      };
    }

    function extractAntinode3DMesh(rb, level, isPositive) {
      const emptyMesh = { nVerts: 0, nTris: 0, verts: new Float32Array(0), norms: new Float32Array(0), scalars: new Float32Array(0), faces: new Uint32Array(0) };
      if (!rb || !(level > 0.0)) return emptyMesh;
      ensureMcTables();
      const { vals, posG, gradG, activeCells, cellMin, cellMax, cOff } = rb;
      const nAct = activeCells.length;
      const iso = isPositive ? level : -level;

      let totalVerts = 0;
      let totalTris = 0;
      for (let ci = 0; ci < nAct; ci++) {
        if (isPositive) {
          if (cellMax[ci] < iso || cellMin[ci] >= iso) continue;
        } else {
          if (cellMin[ci] > iso || cellMax[ci] <= iso) continue;
        }
        const base = activeCells[ci];
        let mask = 0;
        if (isPositive) {
          for (let c = 0; c < 8; c++) {
            if (vals[base + cOff[c]] >= iso) mask |= (1 << c);
          }
        } else {
          for (let c = 0; c < 8; c++) {
            if (vals[base + cOff[c]] <= iso) mask |= (1 << c);
          }
        }
        if (mask === 0 || mask === 255) continue;
        totalVerts += mcVertCount[mask];
        totalTris += mcTriCount[mask];
      }
      if (totalTris === 0 || totalVerts === 0) return emptyMesh;

      const verts = new Float32Array(totalVerts * 3);
      const norms = new Float32Array(totalVerts * 3);
      const scalars = new Float32Array(totalVerts);
      const faces = new Uint32Array(totalTris * 3);
      const edgeVIdx = new Int32Array(12);
      const cIdx = new Int32Array(8);
      const cVal = new Float32Array(8);
      const outSign = isPositive ? -1.0 : 1.0;
      const scVal = isPositive ? level : -level;
      let vCursor = 0;
      let fCursor = 0;

      for (let ci = 0; ci < nAct; ci++) {
        if (isPositive) {
          if (cellMax[ci] < iso || cellMin[ci] >= iso) continue;
        } else {
          if (cellMin[ci] > iso || cellMax[ci] <= iso) continue;
        }
        const base = activeCells[ci];
        let mask = 0;
        for (let c = 0; c < 8; c++) {
          const vi = base + cOff[c];
          const vv = vals[vi];
          cIdx[c] = vi;
          cVal[c] = vv;
          if (isPositive ? (vv >= iso) : (vv <= iso)) mask |= (1 << c);
        }
        if (mask === 0 || mask === 255) continue;
        const em = mcEdgeMask[mask];
        for (let e = 0; e < 12; e++) {
          if ((em & (1 << e)) === 0) continue;
          const a = MC_EDGE_A[e];
          const b = MC_EDGE_B[e];
          const va = cVal[a];
          const vb = cVal[b];
          const denom = vb - va;
          const t = Math.abs(denom) > 1e-12 ? Math.max(0.0, Math.min(1.0, (iso - va) / denom)) : 0.5;
          const s = 1.0 - t;
          const oa = cIdx[a] * 3;
          const ob = cIdx[b] * 3;
          const o3 = vCursor * 3;
          verts[o3] = s * posG[oa] + t * posG[ob];
          verts[o3 + 1] = s * posG[oa + 1] + t * posG[ob + 1];
          verts[o3 + 2] = s * posG[oa + 2] + t * posG[ob + 2];
          let nx = outSign * (s * gradG[oa] + t * gradG[ob]);
          let ny = outSign * (s * gradG[oa + 1] + t * gradG[ob + 1]);
          let nz = outSign * (s * gradG[oa + 2] + t * gradG[ob + 2]);
          const nl = Math.hypot(nx, ny, nz) || 1.0;
          norms[o3] = nx / nl;
          norms[o3 + 1] = ny / nl;
          norms[o3 + 2] = nz / nl;
          scalars[vCursor] = scVal;
          edgeVIdx[e] = vCursor++;
        }
        const tBase = mask * 16;
        for (let k = 0; k < 15; k += 3) {
          const e0 = mcTriTable[tBase + k];
          if (e0 < 0) break;
          const i0 = edgeVIdx[e0];
          let i1 = edgeVIdx[mcTriTable[tBase + k + 1]];
          let i2 = edgeVIdx[mcTriTable[tBase + k + 2]];
          const p0 = i0 * 3, p1 = i1 * 3, p2 = i2 * 3;
          const ux = verts[p1] - verts[p0], uy = verts[p1 + 1] - verts[p0 + 1], uz = verts[p1 + 2] - verts[p0 + 2];
          const vx = verts[p2] - verts[p0], vy = verts[p2 + 1] - verts[p0 + 1], vz = verts[p2 + 2] - verts[p0 + 2];
          const cx = uy * vz - uz * vy;
          const cy = uz * vx - ux * vz;
          const cz = ux * vy - uy * vx;
          if (cx * norms[p0] + cy * norms[p0 + 1] + cz * norms[p0 + 2] < 0.0) {
            const tmp = i1; i1 = i2; i2 = tmp;
          }
          faces[fCursor++] = i0;
          faces[fCursor++] = i1;
          faces[fCursor++] = i2;
        }
      }
      return { nVerts: vCursor, nTris: fCursor / 3, verts, norms, scalars, faces };
    }

    function decodeSingleMesh(m) {
      if (!m || !m.n_tris || !m.verts_b64 || !m.faces_b64) {
        return { nVerts: 0, nTris: 0, verts: new Float32Array(0), norms: new Float32Array(0), scalars: null, faces: new Uint32Array(0) };
      }
      const verts = decodeBase64Float32(m.verts_b64);
      const norms = m.norms_b64 ? decodeBase64Float32(m.norms_b64) : new Float32Array(verts.length);
      const scalars = m.re_vals_b64 ? decodeBase64Float32(m.re_vals_b64) : null;
      const faces = decodeBase64Uint32(m.faces_b64);
      return {
        nVerts: Number(m.n_verts) || (verts.length / 3),
        nTris: Number(m.n_tris) || (faces.length / 3),
        verts,
        norms,
        scalars: (scalars && scalars.length >= (verts.length / 3)) ? scalars : null,
        faces,
      };
    }

    function decodeVortexRibbonGeometry(vList) {
      if (!Array.isArray(vList) || vList.length === 0) {
        return { nSegs: 0, pos0: new Float32Array(0), pos1: new Float32Array(0), side: new Float32Array(0), indices: new Uint32Array(0) };
      }
      let nSegs = 0;
      for (let vi = 0; vi < vList.length; vi++) {
        const pts = vList[vi] && vList[vi].pts_g;
        if (Array.isArray(pts) && pts.length >= 2) nSegs += (pts.length - 1);
      }
      if (nSegs === 0) {
        return { nSegs: 0, pos0: new Float32Array(0), pos1: new Float32Array(0), side: new Float32Array(0), indices: new Uint32Array(0) };
      }
      const pos0 = new Float32Array(nSegs * 4 * 3);
      const pos1 = new Float32Array(nSegs * 4 * 3);
      const side = new Float32Array(nSegs * 4 * 2);
      const indices = new Uint32Array(nSegs * 6);
      const sideTemplate = [0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0];
      let sIdx = 0;
      for (let vi = 0; vi < vList.length; vi++) {
        const pts = vList[vi] && vList[vi].pts_g;
        if (!Array.isArray(pts) || pts.length < 2) continue;
        for (let i = 0; i < pts.length - 1; i++) {
          const a = pts[i], b = pts[i + 1];
          const vBase = sIdx * 4;
          for (let k = 0; k < 4; k++) {
            const pOff = (vBase + k) * 3;
            pos0[pOff] = a[0]; pos0[pOff + 1] = a[1]; pos0[pOff + 2] = a[2];
            pos1[pOff] = b[0]; pos1[pOff + 1] = b[1]; pos1[pOff + 2] = b[2];
            const sOff = (vBase + k) * 2;
            side[sOff] = sideTemplate[2 * k];
            side[sOff + 1] = sideTemplate[2 * k + 1];
          }
          const iOff = sIdx * 6;
          indices[iOff] = vBase;
          indices[iOff + 1] = vBase + 1;
          indices[iOff + 2] = vBase + 2;
          indices[iOff + 3] = vBase;
          indices[iOff + 4] = vBase + 2;
          indices[iOff + 5] = vBase + 3;
          sIdx++;
        }
      }
      return { nSegs, pos0, pos1, side, indices };
    }

    function getActiveVortexList(nd) {
      if (!nd) return [];
      const roiV = Array.isArray(nd.roi_vortices) ? nd.roi_vortices : null;
      const globV = Array.isArray(nd.vortices) ? nd.vortices : null;
      if (!roiV) return globV || [];
      if (!globV || roiV === globV) return roiV;
      const br = nd.brick;
      const ch = br && Array.isArray(br.center_hkl) ? br.center_hkl : [0, 0, 0];
      const offOrigin = Math.hypot(Number(ch[0]) || 0, Number(ch[1]) || 0, Number(ch[2]) || 0) > 1e-4;
      if (!offOrigin) return roiV.length >= globV.length ? roiV : globV;
      // Off-origin brick: `roi_vortices` covers the active peak/pan brick while `vortices` covers the origin shell.
      // Merge `roi_vortices` with any origin-shell polylines outside the brick so live ROI clipping works everywhere.
      const bCg = br && Array.isArray(br.center_g) ? br.center_g : null;
      const bR2 = br && Number(br.radius_g) > 0 ? Math.pow(Number(br.radius_g) * 0.96, 2) : -1.0;
      if (!bCg || bR2 <= 0) return roiV.length ? roiV : globV;
      const merged = roiV.slice();
      for (let i = 0; i < globV.length; i++) {
        const pts = globV[i] && globV[i].pts_g;
        if (!Array.isArray(pts) || pts.length < 2) continue;
        const mid = pts[pts.length >> 1];
        const dx = mid[0] - bCg[0], dy = mid[1] - bCg[1], dz = mid[2] - bCg[2];
        if (dx * dx + dy * dy + dz * dz > bR2) merged.push(globV[i]);
      }
      return merged;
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

    function ensureDecodedMeshes() {
      if (!nodalData || !nodalData.has_phases) {
        decodedMeshes = { re: null, im: null, reBrick: null, antiPos: null, antiNeg: null, vortex: null };
        antiMeshCacheSig = "";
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
        roiQuantileCacheSig = "";
        roiMaxAbsRe = 0.0;
        roiGridMaxAbsRe = 0.0;
        return decodedMeshes;
      }
      const reM = nodalData.re_surface || {};
      const imM = nodalData.im_surface || {};
      const rbObj = nodalData.re_brick || {};
      const ubMat = deps.getActiveUbMatrix();
      const ubSig = ubMat ? ubMat.map(r => r.map(x => Number(x || 0).toFixed(5)).join(",")).join(";") : "";
      const vList = getActiveVortexList(nodalData);
      const sig = [
        makeBrickKey(nodalData),
        ubSig,
        reM.n_tris || 0,
        (reM.verts_b64 || "").slice(0, 24),
        imM.n_tris || 0,
        (imM.verts_b64 || "").slice(0, 24),
        (rbObj.vals_i16_b64 || "").slice(0, 24),
        (nodalData.roi_vortices || []).length,
        vList.length,
        nodalData.bragg_antinodes_count || 0,
        (nodalData.bragg_antinodes_b64 || "").slice(0, 24),
      ].join("|");
      if (sig === decodedCacheSig) return decodedMeshes;
      decodedCacheSig = sig;
      antiMeshCacheSig = "";
      roiQuantileCacheSig = "";
      decodedMeshes = {
        re: decodeSingleMesh(reM),
        im: decodeSingleMesh(imM),
        reBrick: decodeReBrickVolume(nodalData),
        antiPos: null,
        antiNeg: null,
        vortex: decodeVortexRibbonGeometry(vList),
      };
      buildBraggAntinodeIndex(nodalData);
      uploadGlMeshes();
      last3DRenderSig = "";
      return decodedMeshes;
    }

    function ensureAntinode3DMeshes(aStats) {
      const rb = decodedMeshes.reBrick;
      if (!rb) return;
      const pct = Number(aStats && aStats.pct) || 0.0;
      const floorLevel = Math.max(1e-6, (rb.maxAbs || 1.0) * 1e-3);
      let mcLevel = pct <= 0.0 ? floorLevel : Math.max(floorLevel, Number(aStats.tau) || 0.0);
      const gMax = Number(aStats && aStats.gridMaxAbs) || 0.0;
      if (pct > 0.0 && gMax > 0.0 && (Number(aStats && aStats.activeBraggInRoiCount) || 0) > 0 && mcLevel > gMax * 0.992) {
        mcLevel = gMax * 0.992;
      }
      const sig = `${decodedCacheSig}|${mcLevel.toPrecision(5)}`;
      if (sig === antiMeshCacheSig) return;
      antiMeshCacheSig = sig;
      decodedMeshes.antiPos = extractAntinode3DMesh(rb, mcLevel, true);
      decodedMeshes.antiNeg = extractAntinode3DMesh(rb, mcLevel, false);
      if (gl && glProg) {
        disposeGlMesh(glBufs.antiPos);
        disposeGlMesh(glBufs.antiNeg);
        glBufs.antiPos = decodedMeshes.antiPos.nTris > 0 ? uploadGlSingleMesh(decodedMeshes.antiPos) : null;
        glBufs.antiNeg = decodedMeshes.antiNeg.nTris > 0 ? uploadGlSingleMesh(decodedMeshes.antiNeg) : null;
      }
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

    function resolveBrickAntinodeTau(pct) {
      if (!nodalData || !nodalData.has_phases) {
        return { pct, tau: 0.0, globalMaxAbs: 1.0 };
      }
      const rbMax = decodedMeshes.reBrick ? (Number(decodedMeshes.reBrick.maxAbs) || 0.0) : 0.0;
      return resolveQuantileTableTau(
        pct,
        nodalData.antinode_quantiles,
        nodalData.antinode_tail_quantiles,
        nodalData.antinode_apex_quantiles,
        nodalData.antinode_log_tail_quantiles,
        rbMax,
        false
      );
    }

    function resolveBraggAntinodeThreshold() {
      ensureDecodedMeshes();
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
      ensureDecodedMeshes();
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
      ensureDecodedMeshes();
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
      ensureDecodedMeshes();
      return braggAntinodeMap.get(`${hkl[0]},${hkl[1]},${hkl[2]}`) || null;
    }

    function resolveAntinodeThreshold(liveRoi) {
      ensureDecodedMeshes();
      const rawPct = Number(deps.state && deps.state.antinodePercentile);
      const pct = Math.max(0.0, Math.min(1.0, Number.isFinite(rawPct) ? rawPct : 0.9995));
      if (!nodalData || !nodalData.has_phases) {
        return { pct, tau: 0.0, maxAbs: 1.0, gridMaxAbs: 1.0, activeBraggInRoiCount: 0 };
      }
      const gTh = resolveBrickAntinodeTau(pct);
      const tau = gTh.tau;
      const roiKey = [
        decodedCacheSig,
        liveRoi.mode,
        liveRoi.centerG[0].toFixed(4),
        liveRoi.centerG[1].toFixed(4),
        liveRoi.centerG[2].toFixed(4),
        liveRoi.radiusG.toFixed(4),
        liveRoi.slabActive ? `${liveRoi.slabNormal.map(x => x.toFixed(3)).join(",")}:${liveRoi.slabHalfThick.toFixed(4)}` : "0",
      ].join("|");
      if (roiKey !== roiQuantileCacheSig) {
        roiQuantileCacheSig = roiKey;
        const rb = decodedMeshes.reBrick;
        let gridMaxV = 0.0;
        if (rb && rb.vals && rb.vals.length > 0) {
          const vArr = rb.vals;
          const pG = rb.posG;
          const inSph = rb.inSphere;
          const nTot = vArr.length;
          for (let i = 0; i < nTot; i++) {
            if (!inSph[i]) continue;
            const o3 = i * 3;
            if (!pointInsideLiveRoi([pG[o3], pG[o3 + 1], pG[o3 + 2]], liveRoi)) continue;
            const av = Math.abs(vArr[i]);
            if (av > gridMaxV) gridMaxV = av;
          }
        }
        roiGridMaxAbsRe = Math.max(gridMaxV, 0.0);
        roiMaxAbsRe = gTh.globalMaxAbs;
      }

      let activeBraggInRoiCount = 0;
      const ub = deps.getActiveUbMatrix();
      if (ub && braggAntinodeRecords.length > 0) {
        const bTh = resolveBraggAntinodeThreshold();
        const cutoff = bTh.tau <= 0.0 ? 0.0 : bTh.tau * (1.0 - 2e-7);
        for (let i = 0; i < braggAntinodeRecords.length; i++) {
          const rec = braggAntinodeRecords[i];
          if (rec.absVal < cutoff) break;
          const hk = rec.hkl;
          const gp = [
            ub[0][0] * hk[0] + ub[0][1] * hk[1] + ub[0][2] * hk[2],
            ub[1][0] * hk[0] + ub[1][1] * hk[1] + ub[1][2] * hk[2],
            ub[2][0] * hk[0] + ub[2][1] * hk[1] + ub[2][2] * hk[2],
          ];
          if (pointInsideLiveRoi(gp, liveRoi)) activeBraggInRoiCount++;
        }
      }
      return { pct, tau, maxAbs: roiMaxAbsRe, gridMaxAbs: roiGridMaxAbsRe, activeBraggInRoiCount };
    }

    function initWebGLOverlay() {
      if (glUnavailable) return null;
      if (gl && glProg) return gl;
      try {
        if (typeof document === "undefined" || !document.createElement) {
          glUnavailable = true;
          return null;
        }
        glCanvas = document.createElement("canvas");
        gl = glCanvas.getContext("webgl2", { alpha: true, antialias: true, premultipliedAlpha: false })
          || glCanvas.getContext("webgl", { alpha: true, antialias: true, premultipliedAlpha: false });
        if (!gl) {
          glUnavailable = true;
          return null;
        }
        gl.getExtension("OES_element_index_uint");

        function compileShader(type, src) {
          const sh = gl.createShader(type);
          gl.shaderSource(sh, src);
          gl.compileShader(sh);
          if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
            gl.deleteShader(sh);
            return null;
          }
          return sh;
        }

        function linkProgram(vsSrc, fsSrc) {
          const vs = compileShader(gl.VERTEX_SHADER, vsSrc);
          const fs = compileShader(gl.FRAGMENT_SHADER, fsSrc);
          if (!vs || !fs) return null;
          const p = gl.createProgram();
          gl.attachShader(p, vs);
          gl.attachShader(p, fs);
          gl.linkProgram(p);
          if (!gl.getProgramParameter(p, gl.LINK_STATUS)) return null;
          return p;
        }

        const vsSrc = [
          "attribute vec3 aPos;",
          "attribute vec3 aNorm;",
          "attribute float aScalar;",
          "uniform mat3 uRot;",
          "uniform vec3 uCenter;",
          "uniform float uInvScale;",
          "uniform float uAspectX;",
          "uniform float uAspectY;",
          "uniform float uCamDist;",
          "uniform float uZScale;",
          "varying vec3 vNorm;",
          "varying vec3 vSamplePos;",
          "varying float vEyeDist;",
          "varying float vScalar;",
          "void main() {",
          "  vec3 p = uRot * ((aPos - uCenter) * uInvScale);",
          "  vec3 n = normalize(uRot * aNorm);",
          "  float eyeDist = uCamDist - p.z;",
          "  float dist = max(0.28, eyeDist);",
          "  float kD = sqrt(uCamDist * uCamDist - 1.0);",
          "  float persp = kD / dist;",
          "  float clipX = p.x * persp * uAspectX;",
          "  float clipY = p.y * persp * uAspectY;",
          "  float clipZ = clamp(-p.z * uZScale, -0.98, 0.98);",
          "  vNorm = n;",
          "  vSamplePos = aPos;",
          "  vEyeDist = eyeDist;",
          "  vScalar = aScalar;",
          "  gl_Position = vec4(clipX, clipY, clipZ, 1.0);",
          "}",
        ].join("\n");

        const fsSrc = [
          "precision mediump float;",
          "uniform vec4 uColor;",
          "uniform vec3 uClipCenter;",
          "uniform float uClipRadius;",
          "uniform float uSlabActive;",
          "uniform vec3 uSlabNormal;",
          "uniform float uSlabOffset;",
          "uniform float uSlabHalfThick;",
          "uniform float uAntinodeMode;",
          "uniform float uAntinodeTau;",
          "uniform float uAntinodeMax;",
          "varying vec3 vNorm;",
          "varying vec3 vSamplePos;",
          "varying float vEyeDist;",
          "varying float vScalar;",
          "void main() {",
          "  if (vEyeDist < 0.28) discard;",
          "  vec3 dRoi = vSamplePos - uClipCenter;",
          "  if (dot(dRoi, dRoi) > uClipRadius * uClipRadius) discard;",
          "  if (uSlabActive > 0.5) {",
          "    if (abs(dot(vSamplePos, uSlabNormal) - uSlabOffset) > uSlabHalfThick) discard;",
          "  }",
          "  float absS = abs(vScalar);",
          "  if (uAntinodeMode > 0.5 && uAntinodeMode < 2.5 && absS < uAntinodeTau) discard;",
          "  vec3 N = normalize(vNorm);",
          "  if (!gl_FrontFacing) N = -N;",
          "  vec3 L1 = normalize(vec3(-0.38, 0.52, 0.76));",
          "  vec3 L2 = normalize(vec3(0.45, -0.35, 0.65));",
          "  float diff = 0.34 + 0.50 * max(dot(N, L1), 0.0) + 0.20 * max(dot(N, L2), 0.0);",
          "  vec3 V = vec3(0.0, 0.0, 1.0);",
          "  vec3 H = normalize(L1 + V);",
          "  vec3 baseCol = uColor.rgb;",
          "  float outAlpha = uColor.a;",
          "  float specGain = 0.22;",
          "  float rimBoost = 0.0;",
          "  if (uAntinodeMode > 0.5 && uAntinodeMode < 1.5) {",
          "    float crest = clamp((absS - uAntinodeTau) / max(1e-6, uAntinodeMax - uAntinodeTau), 0.0, 1.0);",
          "    vec3 posCol = mix(vec3(0.98, 0.62, 0.11), vec3(1.00, 0.88, 0.42), crest * 0.65);",
          "    vec3 negCol = mix(vec3(0.76, 0.34, 0.98), vec3(0.92, 0.68, 1.00), crest * 0.65);",
          "    baseCol = vScalar >= 0.0 ? posCol : negCol;",
          "    rimBoost = 0.34 * (1.0 - smoothstep(0.0, 0.06, crest));",
          "    outAlpha = clamp(uColor.a * (1.12 + 0.22 * crest), 0.18, 0.94);",
          "    specGain = 0.30;",
          "  } else if (uAntinodeMode > 1.5 && uAntinodeMode < 2.5) {",
          "    float fresnel = pow(1.0 - abs(dot(N, V)), 1.75);",
          "    specGain = 0.50;",
          "    rimBoost = 0.22 * fresnel;",
          "    outAlpha = clamp(uColor.a * (0.60 + 0.40 * fresnel), 0.26, 0.96);",
          "  } else if (uAntinodeMode > 2.5) {",
          "    specGain = 0.34;",
          "    rimBoost = 0.18;",
          "  }",
          "  float spec = specGain * pow(max(dot(N, H), 0.0), 26.0);",
          "  float rim = 0.16 * pow(1.0 - abs(dot(N, V)), 2.0) + rimBoost;",
          "  vec3 rgb = clamp(baseCol * diff + vec3(spec + rim * 0.65), 0.0, 1.0);",
          "  gl_FragColor = vec4(rgb, outAlpha);",
          "}",
        ].join("\n");

        const prog = linkProgram(vsSrc, fsSrc);
        if (!prog) {
          glUnavailable = true;
          gl = null;
          return null;
        }
        glProg = {
          prog,
          aPos: gl.getAttribLocation(prog, "aPos"),
          aNorm: gl.getAttribLocation(prog, "aNorm"),
          aScalar: gl.getAttribLocation(prog, "aScalar"),
          uRot: gl.getUniformLocation(prog, "uRot"),
          uCenter: gl.getUniformLocation(prog, "uCenter"),
          uInvScale: gl.getUniformLocation(prog, "uInvScale"),
          uAspectX: gl.getUniformLocation(prog, "uAspectX"),
          uAspectY: gl.getUniformLocation(prog, "uAspectY"),
          uCamDist: gl.getUniformLocation(prog, "uCamDist"),
          uZScale: gl.getUniformLocation(prog, "uZScale"),
          uColor: gl.getUniformLocation(prog, "uColor"),
          uClipCenter: gl.getUniformLocation(prog, "uClipCenter"),
          uClipRadius: gl.getUniformLocation(prog, "uClipRadius"),
          uSlabActive: gl.getUniformLocation(prog, "uSlabActive"),
          uSlabNormal: gl.getUniformLocation(prog, "uSlabNormal"),
          uSlabOffset: gl.getUniformLocation(prog, "uSlabOffset"),
          uSlabHalfThick: gl.getUniformLocation(prog, "uSlabHalfThick"),
          uAntinodeMode: gl.getUniformLocation(prog, "uAntinodeMode"),
          uAntinodeTau: gl.getUniformLocation(prog, "uAntinodeTau"),
          uAntinodeMax: gl.getUniformLocation(prog, "uAntinodeMax"),
        };

        const vsVortexSrc = [
          "attribute vec3 aPos0;",
          "attribute vec3 aPos1;",
          "attribute vec2 aSide;",
          "uniform mat3 uRot;",
          "uniform vec3 uCenter;",
          "uniform float uInvScale;",
          "uniform float uAspectX;",
          "uniform float uAspectY;",
          "uniform float uCamDist;",
          "uniform float uZScale;",
          "uniform vec2 uViewportPx;",
          "uniform float uHalfWidthPx;",
          "varying vec3 vSamplePos;",
          "varying float vEdge;",
          "varying float vEyeDist;",
          "varying float vDepthZ;",
          "vec4 projPt(vec3 g, out float outPz) {",
          "  vec3 p = uRot * ((g - uCenter) * uInvScale);",
          "  outPz = p.z;",
          "  float eyeDist = uCamDist - p.z;",
          "  float dist = max(0.28, eyeDist);",
          "  float kD = sqrt(uCamDist * uCamDist - 1.0);",
          "  float persp = kD / dist;",
          "  return vec4(p.x * persp * uAspectX, p.y * persp * uAspectY, clamp(-p.z * uZScale - 0.002, -0.99, 0.99), eyeDist);",
          "}",
          "void main() {",
          "  float pz0, pz1;",
          "  vec4 c0 = projPt(aPos0, pz0);",
          "  vec4 c1 = projPt(aPos1, pz1);",
          "  vec2 dPx = (c1.xy - c0.xy) * 0.5 * uViewportPx;",
          "  float dLen = length(dPx);",
          "  vec2 dir = dLen > 1e-3 ? (dPx / dLen) : vec2(1.0, 0.0);",
          "  vec2 perp = vec2(-dir.y, dir.x);",
          "  vec4 baseC = mix(c0, c1, aSide.x);",
          "  vec2 offClip = (perp * (aSide.y * uHalfWidthPx) + dir * ((aSide.x - 0.5) * 1.2)) * (2.0 / uViewportPx);",
          "  vSamplePos = mix(aPos0, aPos1, aSide.x);",
          "  vEdge = aSide.y;",
          "  vEyeDist = baseC.w;",
          "  vDepthZ = mix(pz0, pz1, aSide.x);",
          "  gl_Position = vec4(baseC.xy + offClip, baseC.z, 1.0);",
          "}",
        ].join("\n");

        const fsVortexSrc = [
          "precision mediump float;",
          "uniform vec3 uClipCenter;",
          "uniform float uClipRadius;",
          "uniform float uSlabActive;",
          "uniform vec3 uSlabNormal;",
          "uniform float uSlabOffset;",
          "uniform float uSlabHalfThick;",
          "varying vec3 vSamplePos;",
          "varying float vEdge;",
          "varying float vEyeDist;",
          "varying float vDepthZ;",
          "void main() {",
          "  if (vEyeDist < 0.28) discard;",
          "  vec3 dRoi = vSamplePos - uClipCenter;",
          "  if (dot(dRoi, dRoi) > uClipRadius * uClipRadius) discard;",
          "  if (uSlabActive > 0.5) {",
          "    if (abs(dot(vSamplePos, uSlabNormal) - uSlabOffset) > uSlabHalfThick) discard;",
          "  }",
          "  float ae = abs(vEdge);",
          "  if (ae > 0.98) discard;",
          "  vec3 core = vec3(0.992, 0.878, 0.278);",
          "  vec3 halo = vec3(0.027, 0.035, 0.075);",
          "  float t = smoothstep(0.48, 0.72, ae);",
          "  vec3 rgb = mix(core, halo, t);",
          "  float depthCue = clamp(0.76 + 0.20 * vDepthZ, 0.50, 1.0);",
          "  float alpha = (1.0 - smoothstep(0.84, 0.98, ae)) * depthCue;",
          "  gl_FragColor = vec4(rgb, alpha);",
          "}",
        ].join("\n");

        const vProg = linkProgram(vsVortexSrc, fsVortexSrc);
        if (vProg) {
          glVortexProg = {
            prog: vProg,
            aPos0: gl.getAttribLocation(vProg, "aPos0"),
            aPos1: gl.getAttribLocation(vProg, "aPos1"),
            aSide: gl.getAttribLocation(vProg, "aSide"),
            uRot: gl.getUniformLocation(vProg, "uRot"),
            uCenter: gl.getUniformLocation(vProg, "uCenter"),
            uInvScale: gl.getUniformLocation(vProg, "uInvScale"),
            uAspectX: gl.getUniformLocation(vProg, "uAspectX"),
            uAspectY: gl.getUniformLocation(vProg, "uAspectY"),
            uCamDist: gl.getUniformLocation(vProg, "uCamDist"),
            uZScale: gl.getUniformLocation(vProg, "uZScale"),
            uViewportPx: gl.getUniformLocation(vProg, "uViewportPx"),
            uHalfWidthPx: gl.getUniformLocation(vProg, "uHalfWidthPx"),
            uClipCenter: gl.getUniformLocation(vProg, "uClipCenter"),
            uClipRadius: gl.getUniformLocation(vProg, "uClipRadius"),
            uSlabActive: gl.getUniformLocation(vProg, "uSlabActive"),
            uSlabNormal: gl.getUniformLocation(vProg, "uSlabNormal"),
            uSlabOffset: gl.getUniformLocation(vProg, "uSlabOffset"),
            uSlabHalfThick: gl.getUniformLocation(vProg, "uSlabHalfThick"),
          };
        }

        uploadGlMeshes();
        return gl;
      } catch (_err) {
        glUnavailable = true;
        gl = null;
        return null;
      }
    }

    function uploadGlSingleMesh(m) {
      if (!gl || !m || !m.nTris) return null;
      const vbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, m.verts, gl.STATIC_DRAW);
      const nbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, nbo);
      gl.bufferData(gl.ARRAY_BUFFER, m.norms, gl.STATIC_DRAW);
      let sbo = null;
      if (m.scalars && m.scalars.length >= m.nVerts) {
        sbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, sbo);
        gl.bufferData(gl.ARRAY_BUFFER, m.scalars, gl.STATIC_DRAW);
      }
      const ibo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.faces, gl.STATIC_DRAW);
      return { vbo, nbo, sbo, ibo, count: m.faces.length, indexType: gl.UNSIGNED_INT };
    }

    function uploadGlVortexRibbon(vr) {
      if (!gl || !glVortexProg || !vr || !vr.nSegs) return null;
      const b0 = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b0);
      gl.bufferData(gl.ARRAY_BUFFER, vr.pos0, gl.STATIC_DRAW);
      const b1 = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b1);
      gl.bufferData(gl.ARRAY_BUFFER, vr.pos1, gl.STATIC_DRAW);
      const bSide = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, bSide);
      gl.bufferData(gl.ARRAY_BUFFER, vr.side, gl.STATIC_DRAW);
      const ibo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, vr.indices, gl.STATIC_DRAW);
      return { b0, b1, bSide, ibo, count: vr.indices.length, indexType: gl.UNSIGNED_INT };
    }

    function disposeGlMesh(b) {
      if (!gl || !b) return;
      if (b.vbo) gl.deleteBuffer(b.vbo);
      if (b.nbo) gl.deleteBuffer(b.nbo);
      if (b.sbo) gl.deleteBuffer(b.sbo);
      if (b.b0) gl.deleteBuffer(b.b0);
      if (b.b1) gl.deleteBuffer(b.b1);
      if (b.bSide) gl.deleteBuffer(b.bSide);
      if (b.ibo) gl.deleteBuffer(b.ibo);
    }

    function uploadGlMeshes() {
      if (!gl || !glProg) return;
      disposeGlMesh(glBufs.re);
      disposeGlMesh(glBufs.im);
      disposeGlMesh(glBufs.antiPos);
      disposeGlMesh(glBufs.antiNeg);
      disposeGlMesh(glBufs.vortex);
      glBufs.re = decodedMeshes.re ? uploadGlSingleMesh(decodedMeshes.re) : null;
      glBufs.im = decodedMeshes.im ? uploadGlSingleMesh(decodedMeshes.im) : null;
      glBufs.antiPos = (decodedMeshes.antiPos && decodedMeshes.antiPos.nTris > 0) ? uploadGlSingleMesh(decodedMeshes.antiPos) : null;
      glBufs.antiNeg = (decodedMeshes.antiNeg && decodedMeshes.antiNeg.nTris > 0) ? uploadGlSingleMesh(decodedMeshes.antiNeg) : null;
      glBufs.vortex = decodedMeshes.vortex ? uploadGlVortexRibbon(decodedMeshes.vortex) : null;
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
      const Rtot = deps.mat3Mul(Rc, Rg);
      return Rtot;
    }

    function get3DZoom() {
      const z = Number(deps.state && deps.state.recip3dZoom);
      if (!Number.isFinite(z) || z <= 0.0) return 1.0;
      return Math.max(0.01, Math.min(16.0, z));
    }

    function get3DSceneBounds(liveRoi) {
      const st = deps.state;
      const invDmin = 1.0 / Math.max(0.4, Number(st.dMin) || 1.5);
      const roi = liveRoi || resolveLiveRoi();
      // Anchor scene radius to the crystal reciprocal lattice scale (~3.5× mean a⋆) independent
      // of liveRoi.radiusG so interactive ROI sphere resizing never rescales the 3D lattice underneath.
      const latticeScaleR = Math.min(invDmin, Math.max(0.015, roi.meanGStar * 3.5));
      const radius = nodalData && nodalData.has_phases ? latticeScaleR : invDmin;
      const cx = Number.isFinite(animCenterG[0]) ? animCenterG[0] : 0.0;
      const cy = Number.isFinite(animCenterG[1]) ? animCenterG[1] : 0.0;
      const cz = Number.isFinite(animCenterG[2]) ? animCenterG[2] : 0.0;
      return { center: [cx, cy, cz], radius: Math.max(0.008, radius), invDmin };
    }

    // Place camera outside the full 1/d_min resolution sphere (in sceneR-normalized units)
    // so NO valid (d >= d_min) reflection ever clips against the near plane or saturates the
    // WebGL z-buffer, while keeping the ROI screen fraction at p_z = 0 unchanged!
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

    function renderSurfacesAndVortices3D(ctx, w, h, dpr, Rtot, center, invScale, Rpx, zoom, liveRoi, isExp, antinodeStats) {
      const st = deps.state;
      if (!nodalData || !nodalData.has_phases) return;
      ensureDecodedMeshes();
      const aStats = antinodeStats || resolveAntinodeThreshold(liveRoi);
      const antinodeOn = Boolean(st.showAntinodes);
      const glCtx = initWebGLOverlay();
      if (antinodeOn && decodedMeshes.reBrick) {
        ensureAntinode3DMeshes(aStats);
      }
      const hasRe = st.showNodalSurfacesRe && decodedMeshes.re && decodedMeshes.re.nTris > 0;
      const hasIm = st.showNodalSurfacesIm && decodedMeshes.im && decodedMeshes.im.nTris > 0;
      const hasAnti3D = antinodeOn && Boolean(
        (decodedMeshes.antiPos && decodedMeshes.antiPos.nTris > 0) ||
        (decodedMeshes.antiNeg && decodedMeshes.antiNeg.nTris > 0)
      );
      const hasLegacyImAnti = antinodeOn && !decodedMeshes.reBrick && decodedMeshes.im && decodedMeshes.im.nTris > 0;
      const hasVor = st.showPhaseVortices && decodedMeshes.vortex && decodedMeshes.vortex.nSegs > 0;
      if (!hasRe && !hasIm && !hasAnti3D && !hasLegacyImAnti && !hasVor) return;

      const tau = aStats.tau;
      const maxAbs = aStats.maxAbs;
      const surfAlpha = Math.max(0.12, Math.min(0.92, Number(st.nodalSurfaceAlpha) || 0.56));
      const camP = compute3DCamParams(center, invScale);
      if (glCtx && glProg && (glBufs.re || glBufs.im || glBufs.antiPos || glBufs.antiNeg || glBufs.vortex)) {
        const tw = Math.max(1, Math.round(w * dpr));
        const th = Math.max(1, Math.round(h * dpr));
        if (glCanvas.width !== tw || glCanvas.height !== th) {
          glCanvas.width = tw;
          glCanvas.height = th;
        }
        glCtx.viewport(0, 0, tw, th);
        glCtx.clearColor(0.0, 0.0, 0.0, 0.0);
        glCtx.clear(glCtx.COLOR_BUFFER_BIT | glCtx.DEPTH_BUFFER_BIT);
        glCtx.enable(glCtx.DEPTH_TEST);
        glCtx.depthFunc(glCtx.LEQUAL);
        glCtx.enable(glCtx.BLEND);
        glCtx.blendFuncSeparate(
          glCtx.SRC_ALPHA, glCtx.ONE_MINUS_SRC_ALPHA,
          glCtx.ONE, glCtx.ONE_MINUS_SRC_ALPHA
        );

        const rotColMajor = new Float32Array([
          Rtot[0][0], Rtot[1][0], Rtot[2][0],
          Rtot[0][1], Rtot[1][1], Rtot[2][1],
          Rtot[0][2], Rtot[1][2], Rtot[2][2],
        ]);
        const scalePx = Rpx * zoom;
        const aspectX = scalePx / (0.5 * w);
        const aspectY = scalePx / (0.5 * h);

        function bindProgCommonUniforms() {
          glCtx.useProgram(glProg.prog);
          glCtx.uniformMatrix3fv(glProg.uRot, false, rotColMajor);
          glCtx.uniform3f(glProg.uCenter, center[0], center[1], center[2]);
          glCtx.uniform1f(glProg.uInvScale, invScale);
          glCtx.uniform1f(glProg.uAspectX, aspectX);
          glCtx.uniform1f(glProg.uAspectY, aspectY);
          glCtx.uniform1f(glProg.uCamDist, camP.camDist);
          glCtx.uniform1f(glProg.uZScale, camP.zScale);
          glCtx.uniform3f(glProg.uClipCenter, liveRoi.centerG[0], liveRoi.centerG[1], liveRoi.centerG[2]);
          glCtx.uniform1f(glProg.uClipRadius, liveRoi.radiusG);
          glCtx.uniform1f(glProg.uSlabActive, liveRoi.slabActive ? 1.0 : 0.0);
          glCtx.uniform3f(glProg.uSlabNormal, liveRoi.slabNormal[0], liveRoi.slabNormal[1], liveRoi.slabNormal[2]);
          glCtx.uniform1f(glProg.uSlabOffset, liveRoi.slabOffset);
          glCtx.uniform1f(glProg.uSlabHalfThick, liveRoi.slabHalfThick);
          glCtx.uniform1f(glProg.uAntinodeTau, tau);
          glCtx.uniform1f(glProg.uAntinodeMax, maxAbs);
        }

        function drawPass(buf, rgba, cullFaceMode, depthMask, antinodeMode) {
          if (!buf) return;
          glCtx.depthMask(depthMask);
          if (cullFaceMode) {
            glCtx.enable(glCtx.CULL_FACE);
            glCtx.cullFace(cullFaceMode);
          } else {
            glCtx.disable(glCtx.CULL_FACE);
          }
          glCtx.uniform1f(glProg.uAntinodeMode, antinodeMode || 0.0);
          glCtx.uniform4f(glProg.uColor, rgba[0], rgba[1], rgba[2], rgba[3]);
          glCtx.bindBuffer(glCtx.ARRAY_BUFFER, buf.vbo);
          glCtx.enableVertexAttribArray(glProg.aPos);
          glCtx.vertexAttribPointer(glProg.aPos, 3, glCtx.FLOAT, false, 0, 0);
          glCtx.bindBuffer(glCtx.ARRAY_BUFFER, buf.nbo);
          glCtx.enableVertexAttribArray(glProg.aNorm);
          glCtx.vertexAttribPointer(glProg.aNorm, 3, glCtx.FLOAT, false, 0, 0);
          if (glProg.aScalar >= 0) {
            if (buf.sbo) {
              glCtx.bindBuffer(glCtx.ARRAY_BUFFER, buf.sbo);
              glCtx.enableVertexAttribArray(glProg.aScalar);
              glCtx.vertexAttribPointer(glProg.aScalar, 1, glCtx.FLOAT, false, 0, 0);
            } else {
              glCtx.disableVertexAttribArray(glProg.aScalar);
              glCtx.vertexAttrib1f(glProg.aScalar, 0.0);
            }
          }
          glCtx.bindBuffer(glCtx.ELEMENT_ARRAY_BUFFER, buf.ibo);
          glCtx.drawElements(glCtx.TRIANGLES, buf.count, buf.indexType, 0);
        }

        if (
          (hasRe && glBufs.re) ||
          ((hasIm || hasLegacyImAnti) && glBufs.im) ||
          (hasAnti3D && (glBufs.antiPos || glBufs.antiNeg))
        ) {
          bindProgCommonUniforms();
          const colRe = [0.06, 0.78, 0.92, surfAlpha];
          const colIm = [0.96, 0.30, 0.48, surfAlpha];
          const antiAlpha = Math.max(0.22, Math.min(0.76, surfAlpha * 0.88));
          const colAntiPos = [0.98, 0.66, 0.12, antiAlpha];
          const colAntiNeg = [0.80, 0.36, 0.98, antiAlpha];
          const imMode = (hasLegacyImAnti && glBufs.im && glBufs.im.sbo) ? 1.0 : 0.0;
          if (hasRe && glBufs.re) drawPass(glBufs.re, [colRe[0], colRe[1], colRe[2], surfAlpha * 0.78], glCtx.FRONT, true, 0.0);
          if ((hasIm || hasLegacyImAnti) && glBufs.im) drawPass(glBufs.im, [colIm[0], colIm[1], colIm[2], surfAlpha * 0.78], glCtx.FRONT, true, imMode);
          if (hasAnti3D && glBufs.antiPos) drawPass(glBufs.antiPos, [colAntiPos[0], colAntiPos[1], colAntiPos[2], antiAlpha * 0.72], glCtx.FRONT, true, 3.0);
          if (hasAnti3D && glBufs.antiNeg) drawPass(glBufs.antiNeg, [colAntiNeg[0], colAntiNeg[1], colAntiNeg[2], antiAlpha * 0.72], glCtx.FRONT, true, 3.0);
          if (hasRe && glBufs.re) drawPass(glBufs.re, colRe, glCtx.BACK, false, 0.0);
          if ((hasIm || hasLegacyImAnti) && glBufs.im) drawPass(glBufs.im, colIm, glCtx.BACK, false, imMode);
          if (hasAnti3D && glBufs.antiPos) drawPass(glBufs.antiPos, colAntiPos, glCtx.BACK, false, 3.0);
          if (hasAnti3D && glBufs.antiNeg) drawPass(glBufs.antiNeg, colAntiNeg, glCtx.BACK, false, 3.0);
          glCtx.disableVertexAttribArray(glProg.aPos);
          glCtx.disableVertexAttribArray(glProg.aNorm);
          if (glProg.aScalar >= 0) glCtx.disableVertexAttribArray(glProg.aScalar);
        }

        // Clear surface depth buffer so translucent Re=0 / Im=0 sheets never occlude 1D vortices
        const needForegroundClear = hasVor && glVortexProg && glBufs.vortex;
        if (needForegroundClear) {
          glCtx.depthMask(true);
          glCtx.clear(glCtx.DEPTH_BUFFER_BIT);
        }

        if (hasVor && glVortexProg && glBufs.vortex) {
          glCtx.depthMask(true);
          glCtx.disable(glCtx.CULL_FACE);
          glCtx.useProgram(glVortexProg.prog);
          glCtx.uniformMatrix3fv(glVortexProg.uRot, false, rotColMajor);
          glCtx.uniform3f(glVortexProg.uCenter, center[0], center[1], center[2]);
          glCtx.uniform1f(glVortexProg.uInvScale, invScale);
          glCtx.uniform1f(glVortexProg.uAspectX, aspectX);
          glCtx.uniform1f(glVortexProg.uAspectY, aspectY);
          glCtx.uniform1f(glVortexProg.uCamDist, camP.camDist);
          glCtx.uniform1f(glVortexProg.uZScale, camP.zScale);
          glCtx.uniform2f(glVortexProg.uViewportPx, tw, th);
          glCtx.uniform1f(glVortexProg.uHalfWidthPx, (isExp ? 3.1 : 2.45) * dpr);
          glCtx.uniform3f(glVortexProg.uClipCenter, liveRoi.centerG[0], liveRoi.centerG[1], liveRoi.centerG[2]);
          glCtx.uniform1f(glVortexProg.uClipRadius, liveRoi.radiusG);
          glCtx.uniform1f(glVortexProg.uSlabActive, liveRoi.slabActive ? 1.0 : 0.0);
          glCtx.uniform3f(glVortexProg.uSlabNormal, liveRoi.slabNormal[0], liveRoi.slabNormal[1], liveRoi.slabNormal[2]);
          glCtx.uniform1f(glVortexProg.uSlabOffset, liveRoi.slabOffset);
          glCtx.uniform1f(glVortexProg.uSlabHalfThick, liveRoi.slabHalfThick);

          const vb = glBufs.vortex;
          glCtx.bindBuffer(glCtx.ARRAY_BUFFER, vb.b0);
          glCtx.enableVertexAttribArray(glVortexProg.aPos0);
          glCtx.vertexAttribPointer(glVortexProg.aPos0, 3, glCtx.FLOAT, false, 0, 0);
          glCtx.bindBuffer(glCtx.ARRAY_BUFFER, vb.b1);
          glCtx.enableVertexAttribArray(glVortexProg.aPos1);
          glCtx.vertexAttribPointer(glVortexProg.aPos1, 3, glCtx.FLOAT, false, 0, 0);
          glCtx.bindBuffer(glCtx.ARRAY_BUFFER, vb.bSide);
          glCtx.enableVertexAttribArray(glVortexProg.aSide);
          glCtx.vertexAttribPointer(glVortexProg.aSide, 2, glCtx.FLOAT, false, 0, 0);
          glCtx.bindBuffer(glCtx.ELEMENT_ARRAY_BUFFER, vb.ibo);
          glCtx.drawElements(glCtx.TRIANGLES, vb.count, vb.indexType, 0);
          glCtx.disableVertexAttribArray(glVortexProg.aPos0);
          glCtx.disableVertexAttribArray(glVortexProg.aPos1);
          glCtx.disableVertexAttribArray(glVortexProg.aSide);
        }

        glCtx.depthMask(true);
        glCtx.disable(glCtx.CULL_FACE);
        ctx.save();
        ctx.drawImage(glCanvas, 0, 0, w, h);
        ctx.restore();
        return;
      }

      // Software Canvas2D depth-sorted fallback (used in headless / non-WebGL environments)
      const items = [];
      const cx = w * 0.5, cy = h * 0.5;
      function collectSoftwareTris(mesh, baseRgb, useAntinodeFilter, alphaScale) {
        if (!mesh || !mesh.nTris) return;
        const target = mesh.nTris <= 680 ? mesh.nTris : Math.round(600 + 0.12 * mesh.nTris);
        const stepF = mesh.nTris / Math.max(1, target);
        const v = mesh.verts, n = mesh.norms, f = mesh.faces, sc = mesh.scalars;
        const aMult = Number.isFinite(alphaScale) ? alphaScale : 1.0;
        for (let k = 0; k < target; k++) {
          const t = Math.min(mesh.nTris - 1, Math.floor(k * stepF));
          const v0 = f[3 * t], v1 = f[3 * t + 1], v2 = f[3 * t + 2];
          let rgb = baseRgb;
          let triAlpha = Math.min(0.92, surfAlpha * aMult);
          if (useAntinodeFilter && sc) {
            const sMid = (sc[v0] + sc[v1] + sc[v2]) / 3.0;
            if (Math.abs(sMid) < tau) continue;
            rgb = sMid >= 0.0 ? [251, 174, 36] : [198, 98, 252];
            triAlpha = Math.min(0.92, surfAlpha * 1.18);
          }
          const i0 = v0 * 3, i1 = v1 * 3, i2 = v2 * 3;
          const mPt = [(v[i0] + v[i1] + v[i2]) / 3.0, (v[i0 + 1] + v[i1 + 1] + v[i2 + 1]) / 3.0, (v[i0 + 2] + v[i1 + 2] + v[i2 + 2]) / 3.0];
          if (!pointInsideLiveRoi(mPt, liveRoi)) continue;
          const p0 = projectPoint3D([v[i0], v[i0 + 1], v[i0 + 2]], Rtot, center, invScale, cx, cy, Rpx, zoom);
          const p1 = projectPoint3D([v[i1], v[i1 + 1], v[i1 + 2]], Rtot, center, invScale, cx, cy, Rpx, zoom);
          const p2 = projectPoint3D([v[i2], v[i2 + 1], v[i2 + 2]], Rtot, center, invScale, cx, cy, Rpx, zoom);
          const nx = Rtot[0][0] * n[i0] + Rtot[0][1] * n[i0 + 1] + Rtot[0][2] * n[i0 + 2];
          const ny = Rtot[1][0] * n[i0] + Rtot[1][1] * n[i0 + 1] + Rtot[1][2] * n[i0 + 2];
          const nz = Rtot[2][0] * n[i0] + Rtot[2][1] * n[i0 + 1] + Rtot[2][2] * n[i0 + 2];
          const shade = 0.42 + 0.52 * Math.abs(-0.35 * nx + 0.45 * ny + 0.82 * nz);
          items.push({
            kind: "tri",
            z: (p0[2] + p1[2] + p2[2]) / 3.0,
            p0, p1, p2,
            fill: `rgba(${Math.round(rgb[0] * shade)},${Math.round(rgb[1] * shade)},${Math.round(rgb[2] * shade)},${triAlpha.toFixed(2)})`,
          });
        }
      }
      if (hasRe) collectSoftwareTris(decodedMeshes.re, [16, 205, 238], false, 1.0);
      if (hasIm || hasLegacyImAnti) collectSoftwareTris(decodedMeshes.im, [246, 78, 125], hasLegacyImAnti, 1.0);
      if (hasAnti3D) {
        if (decodedMeshes.antiPos) collectSoftwareTris(decodedMeshes.antiPos, [251, 174, 36], false, 0.88);
        if (decodedMeshes.antiNeg) collectSoftwareTris(decodedMeshes.antiNeg, [198, 98, 252], false, 0.88);
      }
      const fgItems = [];
      if (hasVor) {
        const vList = getActiveVortexList(nodalData);
        for (let vi = 0; vi < vList.length; vi++) {
          const pts = vList[vi] && vList[vi].pts_g;
          if (!Array.isArray(pts) || pts.length < 2) continue;
          for (let pi = 0; pi < pts.length - 1; pi++) {
            const a = pts[pi], b = pts[pi + 1];
            const mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
            if (!pointInsideLiveRoi(mid, liveRoi)) continue;
            const p0 = projectPoint3D(a, Rtot, center, invScale, cx, cy, Rpx, zoom);
            const p1 = projectPoint3D(b, Rtot, center, invScale, cx, cy, Rpx, zoom);
            fgItems.push({ kind: "seg", z: 0.5 * (p0[2] + p1[2]), p0, p1 });
          }
        }
      }
      items.sort((a, b) => a.z - b.z);
      fgItems.sort((a, b) => a.z - b.z);
      ctx.save();
      ctx.lineCap = "round";
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        ctx.beginPath();
        ctx.moveTo(it.p0[0], it.p0[1]);
        ctx.lineTo(it.p1[0], it.p1[1]);
        ctx.lineTo(it.p2[0], it.p2[1]);
        ctx.closePath();
        ctx.fillStyle = it.fill;
        ctx.fill();
      }
      for (let i = 0; i < fgItems.length; i++) {
        const it = fgItems[i];
        ctx.beginPath();
        ctx.moveTo(it.p0[0], it.p0[1]);
        ctx.lineTo(it.p1[0], it.p1[1]);
        ctx.strokeStyle = "rgba(7, 9, 19, 0.88)";
        ctx.lineWidth = isExp ? 4.4 : 3.4;
        ctx.stroke();
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = isExp ? 2.4 : 1.8;
        ctx.stroke();
      }
      ctx.restore();
    }

    function countLiveVortices(liveRoi) {
      if (!nodalData || !nodalData.has_phases) return 0;
      const vList = getActiveVortexList(nodalData);
      let n = 0;
      for (let vi = 0; vi < vList.length; vi++) {
        const pts = vList[vi] && vList[vi].pts_g;
        if (!Array.isArray(pts) || pts.length < 2) continue;
        for (let pi = 0; pi < pts.length; pi++) {
          if (pointInsideLiveRoi(pts[pi], liveRoi)) {
            n++;
            break;
          }
        }
      }
      return n;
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
      if (!Number.isFinite(panCenterG[0]) || !Number.isFinite(panCenterG[1]) || !Number.isFinite(panCenterG[2])) {
        panCenterG = [0.0, 0.0, 0.0];
      }
      const liveRoi = resolveLiveRoi();
      if (!Number.isFinite(animCenterG[0]) || !Number.isFinite(animCenterG[1]) || !Number.isFinite(animCenterG[2])) {
        animCenterG = [liveRoi.centerG[0], liveRoi.centerG[1], liveRoi.centerG[2]];
      }
      const zoom3d = get3DZoom();

      // Smoothly glide camera center toward liveRoi.centerG when translating between Origin / Peak / Pan
      lastGlideCanvas = stereoCanvas;
      const tgt = liveRoi.centerG;
      const remDist = Math.hypot(tgt[0] - animCenterG[0], tgt[1] - animCenterG[1], tgt[2] - animCenterG[2]);
      let animStillGliding = false;
      if (remDist > 1e-6) {
        const snapEps = Math.max(1e-5, liveRoi.meanGStar * 0.008);
        if (remDist <= snapEps || typeof requestAnimationFrame !== "function") {
          animCenterG = [tgt[0], tgt[1], tgt[2]];
        } else {
          const alpha = 0.32;
          animCenterG = [
            animCenterG[0] + (tgt[0] - animCenterG[0]) * alpha,
            animCenterG[1] + (tgt[1] - animCenterG[1]) * alpha,
            animCenterG[2] + (tgt[2] - animCenterG[2]) * alpha,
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
        st.showNodalSurfacesRe ? 1 : 0,
        st.showNodalSurfacesIm ? 1 : 0,
        st.showPhaseVortices ? 1 : 0,
        st.showAntinodes ? 1 : 0,
        Number(st.antinodePercentile ?? 0.9995).toFixed(6),
        roiRingHovered ? 1 : 0,
        roiResizeHoverArmed ? 1 : 0,
        roiResizeSelected ? 1 : 0,
        roiResizeDragging ? 1 : 0,
        (st.nodalSurfaceAlpha || 0.56).toFixed(2),
        liveRoi.mode,
        liveRoi.radiusG.toFixed(5),
        liveRoi.centerG[0].toFixed(5), liveRoi.centerG[1].toFixed(5), liveRoi.centerG[2].toFixed(5),
        animCenterG[0].toFixed(5), animCenterG[1].toFixed(5), animCenterG[2].toFixed(5),
        brickFetchInProgress ? 1 : 0,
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
      const bounds = get3DSceneBounds(liveRoi);
      const center = bounds.center;
      const sceneR = bounds.radius;
      const invScale = 1.0 / sceneR;
      const ub = deps.getActiveUbMatrix();

      // 1. Clean ROI boundary indicator:
      //    - For Origin / Peak / Pan spheres: draw ONLY the outer view-plane silhouette ring (no internal great circles!)
      //    - For Zone Disk: draw the 2 parallel circular rims of the active Laue-zone slab
      function drawCircle3D(c3d, r3d, uVec, vVec, strokeCol, lineW, dashArr) {
        if (!(r3d > 1e-6)) return;
        ctx.save();
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = lineW || 1.1;
        if (dashArr) ctx.setLineDash(dashArr);
        ctx.beginPath();
        const nSeg = 64;
        for (let s = 0; s <= nSeg; s++) {
          const th = (2.0 * Math.PI * s) / nSeg;
          const ct = Math.cos(th), stt = Math.sin(th);
          const gp = [
            c3d[0] + r3d * (ct * uVec[0] + stt * vVec[0]),
            c3d[1] + r3d * (ct * uVec[1] + stt * vVec[1]),
            c3d[2] + r3d * (ct * uVec[2] + stt * vVec[2]),
          ];
          const pr = projectPoint3D(gp, Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
          if (s === 0) ctx.moveTo(pr[0], pr[1]);
          else ctx.lineTo(pr[0], pr[1]);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Camera right & up unit vectors in sample frame (rows 0 and 1 of orthogonal Rtot)
      const camRight = [Rtot[0][0], Rtot[0][1], Rtot[0][2]];
      const camUp = [Rtot[1][0], Rtot[1][1], Rtot[1][2]];
      const camParams = compute3DCamParams(center, invScale);
      const pRoiCenter = projectPoint3D(liveRoi.centerG, Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
      const roiPxPerG = invScale * Rpx * zoom * pRoiCenter[3];
      const roiScreenR = liveRoi.radiusG * roiPxPerG;
      const roiDrawR = Math.max(5.5, roiScreenR);
      screenRoiRing3D = {
        cx: pRoiCenter[0],
        cy: pRoiCenter[1],
        rPx: roiDrawR,
        rawRPx: roiScreenR,
        pxPerG: roiPxPerG,
        meanGStar: liveRoi.meanGStar,
        mult: liveRoi.mult,
        radiusG: liveRoi.radiusG,
        visible: Boolean(pRoiCenter[4] && roiScreenR >= 0.75),
      };
      const roiResizingNow = Boolean(roiResizeSelected || roiResizeHoverArmed || roiResizeDragging);
      if (nodalData && nodalData.has_phases) {
        if (bounds.invDmin > liveRoi.radiusG * 1.15) {
          drawCircle3D([0, 0, 0], bounds.invDmin, camRight, camUp, "rgba(148, 163, 184, 0.16)", 1.0, [2, 4]);
        }
      } else if (sceneR > liveRoi.radiusG * 1.12) {
        drawCircle3D([0, 0, 0], sceneR, camRight, camUp, "rgba(56, 189, 248, 0.18)", 1.0, [4, 4]);
      }
      // Constant screen-coordinate ROI boundary (dashed == not resizing, solid == resizing)
      if (screenRoiRing3D.visible) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(screenRoiRing3D.cx, screenRoiRing3D.cy, roiDrawR, 0, Math.PI * 2);
        ctx.setLineDash([]);
        ctx.strokeStyle = roiResizingNow ? "rgba(7, 9, 19, 0.94)" : "rgba(7, 9, 19, 0.80)";
        ctx.lineWidth = roiResizingNow ? 4.4 : 3.5;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(screenRoiRing3D.cx, screenRoiRing3D.cy, roiDrawR, 0, Math.PI * 2);
        if (roiResizingNow) {
          ctx.setLineDash([]);
          ctx.strokeStyle = "#fde047";
          ctx.lineWidth = 2.6;
        } else {
          ctx.setLineDash([6, 4]);
          ctx.strokeStyle = "rgba(56, 189, 248, 0.88)";
          ctx.lineWidth = 1.95;
        }
        ctx.stroke();
        ctx.setLineDash([]);

        if (roiResizingNow) {
          const hAngles = [0.0, Math.PI * 0.5, Math.PI, Math.PI * 1.5];
          for (let hi = 0; hi < hAngles.length; hi++) {
            const hx = screenRoiRing3D.cx + roiDrawR * Math.cos(hAngles[hi]);
            const hy = screenRoiRing3D.cy + roiDrawR * Math.sin(hAngles[hi]);
            ctx.beginPath();
            ctx.arc(hx, hy, 3.3, 0, Math.PI * 2);
            ctx.fillStyle = "#fde047";
            ctx.fill();
            ctx.lineWidth = 1.1;
            ctx.strokeStyle = "rgba(7, 9, 19, 0.92)";
            ctx.stroke();
          }
          const badgeTxt = `ROI ${liveRoi.mult.toFixed(2).replace(/0$/, "")}×a⋆ (${liveRoi.radiusG.toFixed(2)} Å⁻¹)`;
          ctx.font = isExp ? "bold 9.5px monospace" : "bold 8px monospace";
          const bw = ctx.measureText(badgeTxt).width + 10;
          const bx = Math.min(w - bw - 6, Math.max(6, screenRoiRing3D.cx + roiDrawR * 0.707 + 6));
          const by = Math.max(16, Math.min(h - 8, screenRoiRing3D.cy - roiDrawR * 0.707 - 4));
          ctx.fillStyle = "rgba(7, 9, 19, 0.92)";
          ctx.strokeStyle = "#fde047";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          if (typeof ctx.roundRect === "function") ctx.roundRect(bx, by - 10, bw, 14, 3);
          else ctx.rect(bx, by - 10, bw, 14);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#fde047";
          ctx.fillText(badgeTxt, bx + 5, by);
        }
        ctx.restore();
      }
      if (Math.hypot(liveRoi.centerG[0], liveRoi.centerG[1], liveRoi.centerG[2]) > 1e-5) {
        ctx.save();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.72)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(pRoiCenter[0] - 5, pRoiCenter[1]); ctx.lineTo(pRoiCenter[0] + 5, pRoiCenter[1]);
        ctx.moveTo(pRoiCenter[0], pRoiCenter[1] - 5); ctx.lineTo(pRoiCenter[0], pRoiCenter[1] + 5);
        ctx.stroke();
        ctx.restore();
      }

      // 1b. Stationary Lab-frame polychromatic Ewald "horns" (detector active scattering volume)
      // Since Rtot = Rc * Rg, transforming a Lab vector gLab by Rg^T gives Rtot*(Rg^T*gLab - center) = Rc*(gLab - Rg*center),
      // keeping the Ewald horns stationary in Lab/camera space as the crystal reciprocal lattice rotates through them!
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
          // Incident beam axis indicator at origin when unlocked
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
            // Translucent horn wall quads when unlocked on moderate bank counts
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
            // Radial corner ribs connecting inner (lambda_max) to outer (lambda_min / d_min) Ewald shells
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
            // Inner Ewald boundary (lambda_max)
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
            // Outer Ewald boundary (lambda_min / d_min)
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

      // 2. Active Laue Zone reciprocal planes (nodal planes G . t_uvw = 0) & zone-intersection lines
      const actZones = deps.getActiveZoneObjects();
      if (st.showZoneArcs && ub && Array.isArray(actZones) && actZones.length > 0) {
        const invUb = deps.mat3Inv(ub);
        if (invUb) {
          const planeR = (nodalData && nodalData.has_phases) ? liveRoi.radiusG : sceneR * 0.92;
          const planeCenter = liveRoi.centerG;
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

            const dOff = planeCenter[0] * nHat[0] + planeCenter[1] * nHat[1] + planeCenter[2] * nHat[2];
            if (Math.abs(dOff) < planeR * 0.96) {
              const discR = Math.sqrt(Math.max(0.0, planeR * planeR - dOff * dOff));
              const cx0 = planeCenter[0] - dOff * nHat[0];
              const cy0 = planeCenter[1] - dOff * nHat[1];
              const cz0 = planeCenter[2] - dOff * nHat[2];
              ctx.beginPath();
              const nSeg = 48;
              for (let s = 0; s <= nSeg; s++) {
                const th = (2.0 * Math.PI * s) / nSeg;
                const ct = Math.cos(th), stt = Math.sin(th);
                const gp = [
                  cx0 + discR * (ct * e1x + stt * e2x),
                  cy0 + discR * (ct * e1y + stt * e2y),
                  cz0 + discR * (ct * e1z + stt * e2z),
                ];
                const pr = projectPoint3D(gp, Rtot, center, invScale, cx, cy, Rpx, zoom);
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
          }

          // 1D nodal axes = pairwise intersections of active Laue planes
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
                const pA = projectPoint3D([planeCenter[0] - ux, planeCenter[1] - uy, planeCenter[2] - uz], Rtot, center, invScale, cx, cy, Rpx, zoom);
                const pB = projectPoint3D([planeCenter[0] + ux, planeCenter[1] + uy, planeCenter[2] + uz], Rtot, center, invScale, cx, cy, Rpx, zoom);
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

      // 3. Collect ALL valid (d >= d_min, lam_min <= lam <= lam_max) 3D Bragg reflections
      //    that project inside the window (no artificial ROI/z-slab cutoff or 2D Wulff cone thinning!).
      //    Reflections behind the ROI draw before the translucent WebGL surfaces; ROI & foreground
      //    reflections draw on top so depth occlusion feels natural throughout the resolution sphere.
      const antinodeStats = (nodalData && nodalData.has_phases)
        ? resolveAntinodeThreshold(liveRoi)
        : { pct: 0.9995, tau: 0.0, maxAbs: 1.0, braggTau: 0.0, braggMaxAbs: 1.0, metricLabel: "Re(F)", activeBraggCount: 0 };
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
        metricLabel: antiThresh3D ? antiThresh3D.metricLabel : (antinodeStats.metricLabel || "Re(F)"),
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
      const backSpotList = [];
      const frontSpotList = [];
      if (ub) {
        const showOrdinaryPeaks = st.showBraggPeaks !== false;
        const drawList = [];
        const emittedPeakSet = new Set();
        const emittedAntiKeys = new Set();
        const lookupFn = typeof deps.getPeakByHklKey === "function" ? deps.getPeakByHklKey : null;
        let fallbackByHkl = null;
        const getPeakForKey = (hk) => {
          if (lookupFn) return lookupFn(hk);
          if (!fallbackByHkl) {
            fallbackByHkl = new Map();
            const rawP = (typeof deps.getRecip3DPeakPool === "function") ? (deps.getRecip3DPeakPool() || []) : [];
            for (let i = 0; i < rawP.length; i++) {
              const p = rawP[i];
              if (p && Array.isArray(p.hkl) && p.hkl.length === 3) {
                fallbackByHkl.set(p._hklKey || `${p.hkl[0]},${p.hkl[1]},${p.hkl[2]}`, p);
              }
            }
          }
          return fallbackByHkl.get(hk) || null;
        };

        // Record active Bragg antinode summary over reflections valid in the active resolution/wavelength pool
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
        const hasRoi = Boolean(liveRoi);
        const roiCx = hasRoi ? liveRoi.centerG[0] : 0.0;
        const roiCy = hasRoi ? liveRoi.centerG[1] : 0.0;
        const roiCz = hasRoi ? liveRoi.centerG[2] : 0.0;
        const roiR2 = hasRoi ? (liveRoi.radiusG * liveRoi.radiusG) : 0.0;
        const roiSlab = Boolean(hasRoi && liveRoi.slabActive);
        const isInsideRoiFast = (gx, gy, gz) => {
          if (!hasRoi) return true;
          const dx = gx - roiCx, dy = gy - roiCy, dz = gz - roiCz;
          if (dx * dx + dy * dy + dz * dz > roiR2) return false;
          if (roiSlab) {
            const d = gx * liveRoi.slabNormal[0] + gy * liveRoi.slabNormal[1] + gz * liveRoi.slabNormal[2] - liveRoi.slabOffset;
            if (Math.abs(d) > liveRoi.slabHalfThick) return false;
          }
          return true;
        };
        // Screen-space pixel footprint Δq(z) = z tan(Δθ) relative to a* (coherence length L_coh(z) = 2π / Δq(z)):
        // Integer dyadic sublattice stride S(z) = 2^max(0, floor(log2(Δq(z) / a*))) renders only h ≡ k ≡ l ≡ 0 (mod S),
        // with a smooth log2 cross-fade over wFadeOctaves so foreground lattice planes glide continuously into view.
        const tauPx = isExp ? 62.0 : 47.0;
        const wFadeOctaves = 0.55;
        const fadeHiRatio = Math.pow(2.0, wFadeOctaves);
        const invWFadeOctaves = 1.0 / wFadeOctaves;
        let dqPerEyeDistOverAStar = tauPx / Math.max(
          1e-9,
          Math.max(1e-5, liveRoi ? liveRoi.meanGStar : computeMeanGStarFromUb(ub)) * invScale * projScale * camKD
        );
        const tryPushSpot = (p, gx, gy, gz, isFocus, isFriedel, inRoi, aHit, hkKey, shellStride = 0, mustKeep = true) => {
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
            inRoi,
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
            const inRoi = isInsideRoiFast(gx, gy, gz);
            let emittedDirect = false;
            if (tryPushSpot(p, gx, gy, gz, isFocus, false, inRoi, aHit, hk, shellStride, mustKeep)) {
              emittedDirect = true;
              if (aHit) emittedAntiKeys.add(hk);
            }

            if (st.showWulffFriedel) {
              // When (-h,-k,-l) is already an explicit reflection in peaks (e.g. All-Peaks / Planning),
              // let its own entry in the same dyadic sublattice shell evaluate its own true perspective depth z!
              const mIdx = hasLatticeLod && lodInfo.mateIdx ? lodInfo.mateIdx[idx] : -1;
              if (mIdx < 0) {
                const inRoiF = isInsideRoiFast(-gx, -gy, -gz);
                const fKey = p._friedelKey || `${-p.hkl[0]},${-p.hkl[1]},${-p.hkl[2]}`;
                const aHitF = hasActiveAnti3D ? (activeAntiMap3D.get(fKey) || null) : null;
                if (tryPushSpot(p, -gx, -gy, -gz, false, true, inRoiF, aHitF, fKey, shellStride, Boolean(aHitF))) {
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
                // O(1) whole-shell early exit when even the frontmost crystal plane has S(z_min) > shellStride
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
            // Ensure focused peaks are always included even when their sublattice shell is culled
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
                  tryPushSpot(matchP, gx, gy, gz, true, false, isInsideRoiFast(gx, gy, gz), aHit, hk, 0.0, true);
                }
              }
            }
          } else {
            for (let i = 0; i < peaks.length; i++) {
              emitPeakByIdx(i, 0.0);
            }
          }
        }

        // O(|activeAntinode|) inclusion for any active top-percentile Bragg antinode peaks not yet emitted
        // (covers both Peaks-OFF mode and high-rank antinode reflections when zoomed far out)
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
            tryPushSpot(p, gx, gy, gz, isFocus, isFriedel, isInsideRoiFast(gx, gy, gz), aHit, hk);
          });
        }

        drawList.sort((a, b) => a.z - b.z);
        const zoomDotScale = Math.max(0.48, Math.min(1.22, Math.pow(Math.max(0.25, zoom), 0.25)));
        for (let i = 0; i < drawList.length; i++) {
          const it = drawList[i];
          const fadeHit = it.lodFade ?? 1.0;
          if (!it.isFriedel && fadeHit >= 0.25) {
            const rBase = (isExp ? 3.5 : 2.7) * zoomDotScale * Math.max(0.58, Math.min(1.55, it.sc));
            const rad = it.isFocus ? rBase + 2.4 : rBase;
            screenPeakHits3D.push({ peak: it.p, x: it.x, y: it.y, r: Math.max(6.5, rad + 3.5), z: it.z });
          }
          if (it.z < -0.20 && !it.isFocus && !it.aHit && !it.inRoi) {
            backSpotList.push(it);
          } else {
            frontSpotList.push(it);
          }
        }
      }

      const drawOutlineOnNormalSpots = (backSpotList.length + frontSpotList.length) <= 3200;
      function renderSpotBatch(spotBatch) {
        if (spotBatch.length === 0) return;
        const zoomDotScale = Math.max(0.48, Math.min(1.22, Math.pow(Math.max(0.25, zoom), 0.25)));
        ctx.save();
        for (let i = 0; i < spotBatch.length; i++) {
          const it = spotBatch[i];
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
          // Top-percentile antinode Bragg reflections currently on detector panels highlight directly by color:
          // bright yellow (#fde047) for Re >= 0, bright purple (#e879f9) for Re < 0.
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
            : (it.inRoi ? 0.90 : (0.50 + 0.34 * depth01));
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

      // 3a. Background Bragg reflections behind the ROI
      renderSpotBatch(backSpotList);

      // 3b. Depth-buffered Two-color 2D Nodal Surfaces (Re=0 Cyan & Im=0 Coral / Antinodes) + 1D Vortices
      renderSurfacesAndVortices3D(ctx, w, h, dpr, Rtot, center, invScale, Rpx, zoom, liveRoi, isExp, antinodeStats);

      // 4. Reciprocal lattice basis axes {a*, b*, c*} through origin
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

      // 5. ROI & foreground 3D Bragg reflections (depth-sorted, interactive hover/click!)
      renderSpotBatch(frontSpotList);

      // 6. Legend & Status Pill Overlay in 3D View
      ctx.save();
      ctx.font = isExp ? "bold 9.5px monospace" : "bold 8px monospace";
      const pills = [];
      if (nodalData && nodalData.has_phases) {
        const fLbl = nodalData.formula_label || "F(G)";
        const nVor = countLiveVortices(liveRoi);
        const roiTag = `${liveRoi.mult.toFixed(1)}×a⋆`;
        const zoomTag = Math.abs(zoom - 1.0) > 0.03 ? ` • ${zoom.toFixed(2)}×` : "";
        if (st.showNodalSurfacesRe) pills.push({ txt: `Re[${fLbl}]=0 • ${roiTag}${zoomTag}`, col: "#22d3ee" });
        if (st.showNodalSurfacesIm) {
          pills.push({
            txt: nodalData.is_real_only ? `Im[${fLbl}]≡0 (centric)` : `Im[${fLbl}]=0`,
            col: "#fb7185",
          });
        }
        if (st.showAntinodes) {
          const pVal = antinodeStats.pct * 100;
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
          const mLbl = lastAntinode3DSummary.metricLabel || antinodeStats.metricLabel || `Re[${fLbl}]`;
          pills.push({
            txt: `Antinodes |${mLbl}|≥P${pctTxt}${inViewNote}`,
            col: lastAntinode3DSummary.inView > 0 ? "#fde047" : "#f59e0b",
          });
        }
        if (st.showPhaseVortices) pills.push({ txt: `1D Vortices (${nVor} in ROI)`, col: "#fde047" });
        if (brickFetchInProgress) pills.push({ txt: "Streaming 3D brick…", col: "#94a3b8" });
      } else {
        pills.push({ txt: "3D Reciprocal Lattice (load phased .mtz for Re/Im surfaces & vortices)", col: "#94a3b8" });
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
        if (d <= h.r && d < bestScore) {
          bestScore = d;
          best = h.peak;
        }
      }
      return best;
    }

    function fallbackCssResizeCursor(angDeg) {
      if (angDeg < 22.5 || angDeg >= 157.5) return "ew-resize";
      if (angDeg < 67.5) return "nwse-resize";
      if (angDeg < 112.5) return "ns-resize";
      return "nesw-resize";
    }

    // Custom two-triangle SVG resize cursor oriented along radial boundary normal (dx, dy)
    function twoTriangleResizeCursor(dx, dy) {
      const hasDir = (dx * dx + dy * dy) > 1e-4;
      const rawDeg = hasDir ? (((Math.atan2(dy, dx) * 180.0 / Math.PI) + 180.0) % 180.0) : 0.0;
      const quantDeg = (Math.round(rawDeg / 15.0) * 15) % 180;
      let cur = twoTriCursorCache.get(quantDeg);
      if (!cur) {
        const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"><g transform="rotate(${quantDeg} 12 12)"><polygon points="2,12 9.5,7 9.5,17" fill="#fde047" stroke="#070913" stroke-width="1.7" stroke-linejoin="round"/><polygon points="22,12 14.5,7 14.5,17" fill="#fde047" stroke="#070913" stroke-width="1.7" stroke-linejoin="round"/></g></svg>`;
        cur = `url("data:image/svg+xml,${encodeURIComponent(svg)}") 12 12, ${fallbackCssResizeCursor(quantDeg)}`;
        twoTriCursorCache.set(quantDeg, cur);
      }
      return cur;
    }

    function isRoiResizing() {
      return Boolean(roiResizeSelected || roiResizeHoverArmed || roiResizeDragging);
    }

    function hitTestRoiSphere3D(mx, my) {
      if (!screenRoiRing3D || !screenRoiRing3D.visible) return null;
      const cx = screenRoiRing3D.cx;
      const cy = screenRoiRing3D.cy;
      const rPx = screenRoiRing3D.rPx;
      const dx = mx - cx;
      const dy = my - cy;
      const dist = Math.hypot(dx, dy);
      const ringErr = Math.abs(dist - rPx);
      const handleDist = Math.min(
        Math.hypot(mx - (cx + rPx), my - cy),
        Math.hypot(mx - (cx - rPx), my - cy),
        Math.hypot(mx - cx, my - (cy + rPx)),
        Math.hypot(mx - cx, my - (cy - rPx))
      );
      const activeNow = isRoiResizing();
      const hitHandle = handleDist <= 8.5;
      const tol = activeNow ? 9.5 : 7.5;
      const hitRing = hitHandle || ringErr <= tol;
      const insideSphere = dist <= rPx + tol;
      return {
        hitRing,
        hitHandle,
        insideSphere,
        dist,
        ringErr,
        cursor: twoTriangleResizeCursor(dx, dy),
        cx,
        cy,
        rPx,
        selected: roiResizeSelected,
        resizing: activeNow,
      };
    }

    function updateRoiHover3D(mx, my, blockedByTarget) {
      const cand = hitTestRoiSphere3D(mx, my);
      let changed = false;
      if (!cand) {
        if (roiRingHovered) { roiRingHovered = false; changed = true; }
        if (!roiResizeDragging && roiResizeHoverArmed) { roiResizeHoverArmed = false; changed = true; }
        return { changed, hit: null, resizing: isRoiResizing() };
      }
      const nextRingHov = !blockedByTarget && cand.hitRing;
      if (roiRingHovered !== nextRingHov) {
        roiRingHovered = nextRingHov;
        changed = true;
      }
      if (nextRingHov) {
        if (!roiResizeHoverArmed) {
          roiResizeHoverArmed = true;
          changed = true;
        }
      } else if (!cand.insideSphere && !roiResizeDragging && roiResizeHoverArmed) {
        roiResizeHoverArmed = false;
        changed = true;
      }
      if (changed) last3DRenderSig = "";
      return { changed, hit: cand, resizing: isRoiResizing() };
    }

    function setRoiRingHovered(on) {
      const next = Boolean(on);
      let changed = false;
      if (roiRingHovered !== next) {
        roiRingHovered = next;
        changed = true;
      }
      if (!next && !roiResizeDragging && roiResizeHoverArmed) {
        roiResizeHoverArmed = false;
        changed = true;
      }
      if (changed) last3DRenderSig = "";
      return changed;
    }

    function setRoiResizeSelected(on) {
      const next = Boolean(on);
      let changed = false;
      if (roiResizeSelected !== next) {
        roiResizeSelected = next;
        changed = true;
      }
      if (!next && roiResizeHoverArmed && !roiResizeDragging) {
        roiResizeHoverArmed = false;
        changed = true;
      }
      if (changed) last3DRenderSig = "";
      return changed;
    }

    function setRoiResizeDragging(on) {
      const next = Boolean(on);
      let changed = false;
      if (next && !roiResizeHoverArmed) {
        roiResizeHoverArmed = true;
        changed = true;
      }
      if (roiResizeDragging !== next) {
        roiResizeDragging = next;
        changed = true;
      }
      if (changed) last3DRenderSig = "";
      return changed;
    }

    function updateRoiRadiusFromScreenPoint(mx, my) {
      if (!screenRoiRing3D || !screenRoiRing3D.visible) return Number(deps.state.nodalRoiRadiusMult) || 2.5;
      const distPx = Math.max(4.0, Math.hypot(mx - screenRoiRing3D.cx, my - screenRoiRing3D.cy));
      const denom = Math.max(1e-6, screenRoiRing3D.pxPerG * Math.max(1e-6, screenRoiRing3D.meanGStar));
      const rawMult = distPx / denom;
      const clamped = Math.max(0.6, Math.min(8.0, Math.round(rawMult * 20.0) / 20.0));
      if (Math.abs((Number(deps.state.nodalRoiRadiusMult) || 2.5) - clamped) > 1e-4) {
        deps.state.nodalRoiRadiusMult = clamped;
        last3DRenderSig = "";
        onLiveRoiChanged();
      }
      return clamped;
    }

    function stepRoiRadiusByFactor(factor) {
      const cur = Math.max(0.6, Math.min(8.0, Number(deps.state.nodalRoiRadiusMult) || 2.5));
      const next = Math.max(0.6, Math.min(8.0, Math.round(cur * factor * 20.0) / 20.0));
      if (Math.abs(next - cur) > 1e-4) {
        deps.state.nodalRoiRadiusMult = next;
        last3DRenderSig = "";
        onLiveRoiChanged();
      }
      return next;
    }

    function clearAllResizeModes() {
      const hadAny = Boolean(
        roiRingHovered || roiResizeHoverArmed || roiResizeSelected || roiResizeDragging
      );
      roiRingHovered = false;
      roiResizeHoverArmed = false;
      roiResizeSelected = false;
      roiResizeDragging = false;
      if (hadAny) last3DRenderSig = "";
      return hadAny;
    }

    // Project 1D phase vortices onto the Convex 3D Wulff Sphere (radial unit-vector projection G / |G|),
    // clipped live to the active 3D ROI sphere / Laue-zone disk!
    function renderWulffVortices(ctx, cx, cy, R, isExp) {
      const st = deps.state;
      if (!nodalData || !nodalData.has_phases || !st.showPhaseVortices) return;
      const vList = getActiveVortexList(nodalData);
      if (!Array.isArray(vList) || vList.length === 0) return;

      const liveRoi = resolveLiveRoi();
      const Rg = deps.getActiveGoniometerR();
      const ki = deps.getActiveIncidentBeam();
      const lMin = Number(st.lamMin) || 0.0;
      const lMax = Number(st.lamMax) || 99.0;
      const signs = st.showWulffFriedel ? [1.0, -1.0] : [1.0];

      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let si = 0; si < signs.length; si++) {
        const sgn = signs[si];
        const isMate = sgn < 0;
        for (let vi = 0; vi < vList.length; vi++) {
          const pts = vList[vi].pts_g;
          if (!Array.isArray(pts) || pts.length < 2) continue;

          for (let pass = 0; pass < 2; pass++) {
            const wantHemi = pass === 0 ? -1 : 1;
            ctx.beginPath();
            let penDown = false;
            for (let pi = 0; pi < pts.length; pi++) {
              const rawPt = pts[pi];
              if (!pointInsideLiveRoi(rawPt, liveRoi)) { penDown = false; continue; }
              const g = [sgn * rawPt[0], sgn * rawPt[1], sgn * rawPt[2]];
              const gn = Math.hypot(g[0], g[1], g[2]);
              if (!(gn > 1e-6)) { penDown = false; continue; }
              if (1.0 / gn < (Number(st.dMin) || 0.5) * 0.98) { penDown = false; continue; }
              if (st.wulffScope === "all_peaks") {
                if (lMin >= lMax || (2.0 / gn) <= lMin) { penDown = false; continue; }
              } else if (st.wulffScope !== "all_runs") {
                const gLab = deps.mat3Vec(Rg, g);
                const sinTh = -(ki[0] * gLab[0] + ki[1] * gLab[1] + ki[2] * gLab[2]) / gn;
                if (!(sinTh > 1e-4)) { penDown = false; continue; }
                const lam = (2.0 * sinTh) / gn;
                if (lam < lMin || lam > lMax) { penDown = false; continue; }
              }
              const pr = deps.projectToWulff(g, cx, cy, R);
              if (pr[2] !== wantHemi) { penDown = false; continue; }
              if (!penDown) {
                ctx.moveTo(pr[0], pr[1]);
                penDown = true;
              } else {
                ctx.lineTo(pr[0], pr[1]);
              }
            }
            if (wantHemi === -1) {
              ctx.setLineDash([2, 3]);
              ctx.strokeStyle = isMate ? "rgba(232, 121, 249, 0.25)" : "rgba(253, 224, 71, 0.28)";
              ctx.lineWidth = isExp ? 1.2 : 0.9;
              ctx.stroke();
              ctx.setLineDash([]);
            } else {
              ctx.strokeStyle = "rgba(7, 9, 19, 0.85)";
              ctx.lineWidth = isExp ? 3.8 : 2.8;
              ctx.stroke();
              ctx.strokeStyle = isMate ? "#e879f9" : "#fde047";
              ctx.lineWidth = isExp ? 2.0 : 1.45;
              ctx.stroke();
            }
          }
        }
      }
      ctx.restore();
    }

    // Project 1D phase vortices onto the 2D Detector Panels via exact Laue Bragg raycasting,
    // clipped live to the active 3D ROI sphere / Laue-zone disk!
    function renderDetectorVortices(ctx, w, h) {
      const st = deps.state;
      if (!nodalData || !nodalData.has_phases || !st.showPhaseVortices) return;
      const vList = getActiveVortexList(nodalData);
      if (!Array.isArray(vList) || vList.length === 0) return;

      const liveRoi = resolveLiveRoi();
      const Rg = deps.getActiveGoniometerR();
      const ki = deps.getActiveIncidentBeam();
      const sLab = deps.getActiveSampleOffsetLab();
      const fullPanels = deps.buildFullFaceDetectorRaycastPanels(sLab);
      const isSph = deps.isSphericalDetectorView();
      const lMin = Number(st.lamMin) || 0.0;
      const lMax = Number(st.lamMax) || 99.0;
      const dMinCut = (Number(st.dMin) || 0.5) * 0.98;
      const azShifts = [-360.0, 0.0, 360.0];

      const signs = [1.0, -1.0];
      const projectedSegs = [];

      for (let si = 0; si < signs.length; si++) {
        const sgn = signs[si];
        for (let vi = 0; vi < vList.length; vi++) {
          const pts = vList[vi].pts_g;
          if (!Array.isArray(pts) || pts.length < 2) continue;
          let curSeg = [];
          let prevAz = null;
          let prevBank = null;
          for (let pi = 0; pi < pts.length; pi++) {
            const rawPt = pts[pi];
            if (!pointInsideLiveRoi(rawPt, liveRoi)) {
              if (curSeg.length >= 2) projectedSegs.push({ pts: curSeg, isMate: sgn < 0 });
              curSeg = []; prevAz = null; prevBank = null;
              continue;
            }
            const gx = sgn * rawPt[0], gy = sgn * rawPt[1], gz = sgn * rawPt[2];
            const gn = Math.hypot(gx, gy, gz);
            if (!(gn > 1e-6) || (1.0 / gn) < dMinCut) {
              if (curSeg.length >= 2) projectedSegs.push({ pts: curSeg, isMate: sgn < 0 });
              curSeg = []; prevAz = null; prevBank = null;
              continue;
            }
            const gLab = deps.mat3Vec(Rg, [gx, gy, gz]);
            const sinTh = -(ki[0] * gLab[0] + ki[1] * gLab[1] + ki[2] * gLab[2]) / gn;
            if (!(sinTh > 1e-4 && sinTh < 0.9999)) {
              if (curSeg.length >= 2) projectedSegs.push({ pts: curSeg, isMate: sgn < 0 });
              curSeg = []; prevAz = null; prevBank = null;
              continue;
            }
            const lam = (2.0 * sinTh) / gn;
            if (lam < lMin || lam > lMax) {
              if (curSeg.length >= 2) projectedSegs.push({ pts: curSeg, isMate: sgn < 0 });
              curSeg = []; prevAz = null; prevBank = null;
              continue;
            }
            const invGn = 1.0 / gn;
            const kfx = ki[0] + 2.0 * sinTh * gLab[0] * invGn;
            const kfy = ki[1] + 2.0 * sinTh * gLab[1] * invGn;
            const kfz = ki[2] + 2.0 * sinTh * gLab[2] * invGn;
            const kfn = Math.hypot(kfx, kfy, kfz) || 1.0;
            const kf = [kfx / kfn, kfy / kfn, kfz / kfn];
            if (ki[0] * kf[0] + ki[1] * kf[1] + ki[2] * kf[2] > 0.9995) {
              if (curSeg.length >= 2) projectedSegs.push({ pts: curSeg, isMate: sgn < 0 });
              curSeg = []; prevAz = null; prevBank = null;
              continue;
            }
            const proj = deps.projectRayToDetectorWithGap(kf, sLab, fullPanels);
            if (!proj || !proj.onPanel) {
              if (curSeg.length >= 2) projectedSegs.push({ pts: curSeg, isMate: sgn < 0 });
              curSeg = []; prevAz = null; prevBank = null;
              continue;
            }
            const az = proj.det_x;
            const vert = isSph ? proj.det_el : proj.det_y;
            if (prevAz !== null && (Math.abs(az - prevAz) > 25.0 || (prevBank !== null && proj.bank !== prevBank))) {
              if (curSeg.length >= 2) projectedSegs.push({ pts: curSeg, isMate: sgn < 0 });
              curSeg = [];
            }
            curSeg.push([az, vert]);
            prevAz = az;
            prevBank = proj.bank;
          }
          if (curSeg.length >= 2) projectedSegs.push({ pts: curSeg, isMate: sgn < 0 });
        }
      }

      if (projectedSegs.length === 0) return;

      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (let si = 0; si < projectedSegs.length; si++) {
        const seg = projectedSegs[si];
        for (let sh = 0; sh < azShifts.length; sh++) {
          const shiftAz = azShifts[sh];
          ctx.beginPath();
          let anyInBounds = false;
          for (let i = 0; i < seg.pts.length; i++) {
            const sc = deps.detToScreen(seg.pts[i][0] + shiftAz, seg.pts[i][1], w, h, 0.35);
            if (sc[0] >= -40 && sc[0] <= w + 40 && sc[1] >= -40 && sc[1] <= h + 40) anyInBounds = true;
            if (i === 0) ctx.moveTo(sc[0], sc[1]);
            else ctx.lineTo(sc[0], sc[1]);
          }
          if (!anyInBounds) continue;
          ctx.strokeStyle = "rgba(7, 9, 19, 0.88)";
          ctx.lineWidth = 3.8;
          ctx.stroke();
          ctx.strokeStyle = seg.isMate ? "#e879f9" : "#fde047";
          ctx.lineWidth = 2.0;
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Highlight top-percentile DNP-sensitive Bragg reflections directly on the 2D Detector
    // with signed rings (+Re bright yellow #fde047, -Re bright purple #e879f9).
    function renderDetectorAntinodePeaks(ctx, w, h, detOpts) {
      screenAntinodeHitsDet = [];
      lastDetectorAntinodeSummary = null;
      const st = deps.state;
      if (!nodalData || !nodalData.has_phases || !st.showAntinodes) return 0;
      ensureDecodedMeshes();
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

          // Soft signed halo around the peak
          ctx.beginPath();
          ctx.arc(xPk, yPk, ringR + 2.2, 0, Math.PI * 2);
          ctx.globalAlpha = isHov ? 0.28 : 0.17;
          ctx.fillStyle = glowCol;
          ctx.fill();

          // When ordinary Bragg peaks are toggled OFF, draw the peak core dot in signed highlight color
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

          // High-contrast dark under-ring + signed bright ring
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

    function brickCoversRoi(nd, liveRoi) {
      if (!nd || !nd.has_phases) return false;
      const bc = (nd.brick && Array.isArray(nd.brick.center_g))
        ? nd.brick.center_g
        : ((nd.roi && Array.isArray(nd.roi.center_g)) ? nd.roi.center_g : [0, 0, 0]);
      const br = (nd.brick && Number(nd.brick.radius_g) > 0)
        ? Number(nd.brick.radius_g)
        : ((nd.roi && Number(nd.roi.radius_g) > 0) ? Number(nd.roi.radius_g) : 0.0);
      const d = Math.hypot(liveRoi.centerG[0] - bc[0], liveRoi.centerG[1] - bc[1], liveRoi.centerG[2] - bc[2]);
      return (d + liveRoi.radiusG) <= br * 1.03;
    }

    function findCachedBrickCovering(liveRoi, wantRefName, wantHetMode) {
      if (!nodalData || !nodalData.has_phases) return null;
      const pName = nodalData.primary_name || "";
      for (const cand of brickCache.values()) {
        if (!cand || !cand.has_phases || (cand.primary_name || "") !== pName) continue;
        const candRef = cand.ref_has_phases ? (cand.ref_name || "") : "";
        if (candRef !== (wantRefName || "")) continue;
        if ((cand.heterodyne_mode || "single") !== (wantHetMode || "single")) continue;
        if (brickCoversRoi(cand, liveRoi)) return cand;
      }
      return null;
    }

    async function requestNodalUpdate(extraBody) {
      const st = deps.state;
      const reqSeq = ++fetchInFlight;
      brickFetchInProgress = true;
      last3DRenderSig = "";
      const selPeak = st.selectedPeakObj;
      const liveRoiReq = resolveLiveRoi();
      const body = Object.assign({
        heterodyne_mode: st.heterodyneMode || "delta",
        roi_mode: liveRoiReq.mode,
        roi_center_hkl: (selPeak && Array.isArray(selPeak.hkl)) ? selPeak.hkl : null,
        roi_center_g: liveRoiReq.mode === "peak" ? liveRoiReq.centerG.slice() : null,
        roi_radius_mult: Number(st.nodalRoiRadiusMult) || 2.5,
      }, extraBody || {});
      try {
        const r = await fetch("api/nodal_surfaces", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const doc = await r.json().catch(() => null);
        if (reqSeq !== fetchInFlight) return doc;
        brickFetchInProgress = false;
        if (r.ok && doc) {
          if (doc.nodal_data !== undefined) {
            setNodalData(doc.nodal_data);
          } else {
            last3DRenderSig = "";
          }
          deps.onUpdated(doc.nodal_data !== undefined ? doc.nodal_data : nodalData, doc);
        } else if (doc && doc.error && typeof deps.setStatusLine === "function") {
          deps.setStatusLine("[NODAL SURFACES]", `<span style="color:#f87171;">${doc.error}</span>`);
        }
        return doc;
      } catch (_err) {
        if (reqSeq === fetchInFlight) brickFetchInProgress = false;
        return null;
      }
    }

    // Swap immediately to a cached heterodyne brick if available before/during server sync
    function applyCachedHeterodyneMode(wantMode) {
      if (!nodalData || !nodalData.has_phases) return null;
      const curRef = nodalData.ref_has_phases ? (nodalData.ref_name || "") : "";
      const liveRoi = resolveLiveRoi();
      const hit = findCachedBrickCovering(liveRoi, curRef, wantMode);
      if (hit) {
        setNodalData(hit);
        deps.onUpdated(hit);
        return hit;
      }
      return null;
    }
    // and only fetches a new 3D brick in the background if the user moves beyond cached bounds!
    function onLiveRoiChanged() {
      last3DRenderSig = "";
      if (!nodalData || !nodalData.has_phases) return;
      const liveRoi = resolveLiveRoi();
      if (brickCoversRoi(nodalData, liveRoi)) {
        if (roiDebounceTimer) {
          clearTimeout(roiDebounceTimer);
          roiDebounceTimer = null;
        }
        return;
      }
      const curRef = nodalData.ref_has_phases ? (nodalData.ref_name || "") : "";
      const curHet = nodalData.heterodyne_mode || "single";
      const hit = findCachedBrickCovering(liveRoi, curRef, curHet);
      if (hit) {
        if (roiDebounceTimer) {
          clearTimeout(roiDebounceTimer);
          roiDebounceTimer = null;
        }
        setNodalData(hit);
        deps.onUpdated(hit);
        return;
      }
      scheduleRoiRefresh(90);
    }

    function scheduleRoiRefresh(delayMs) {
      if (!nodalData || !nodalData.has_phases) return;
      if (roiDebounceTimer) clearTimeout(roiDebounceTimer);
      roiDebounceTimer = setTimeout(() => {
        roiDebounceTimer = null;
        requestNodalUpdate();
      }, typeof delayMs === "number" ? delayMs : 110);
    }

    function focusOnPeak(peakObj) {
      const pg = computePeakCenterG(peakObj);
      if (!pg) return false;
      panCenterG = [pg[0], pg[1], pg[2]];
      hasCustomPanOffset = false;
      deps.state.nodalRoiMode = "peak";
      onLiveRoiChanged();
      return true;
    }

    function clearCustomPanOffset() {
      hasCustomPanOffset = false;
      const pg = computePeakCenterG(deps.state.selectedPeakObj);
      if (pg) {
        panCenterG = [pg[0], pg[1], pg[2]];
      }
    }

    // Translate 3D reciprocal-space ROI smoothly via Shift+drag / right-drag on the 3D canvas
    function panByScreenDelta(dxPx, dyPx, canvasW, canvasH) {
      const dx = Math.max(-80.0, Math.min(80.0, Number(dxPx) || 0.0));
      const dy = Math.max(-80.0, Math.min(80.0, Number(dyPx) || 0.0));
      if (dx === 0.0 && dy === 0.0) return;
      const cw = (Number.isFinite(canvasW) && canvasW > 20.0) ? canvasW : 360.0;
      const ch = (Number.isFinite(canvasH) && canvasH > 20.0) ? canvasH : 360.0;
      const st = deps.state;
      if (!Number.isFinite(panCenterG[0]) || !Number.isFinite(panCenterG[1]) || !Number.isFinite(panCenterG[2])) {
        panCenterG = [0.0, 0.0, 0.0];
      }
      const curRoi = resolveLiveRoi();
      if (st.nodalRoiMode !== "peak" && st.nodalRoiMode !== "pan") {
        panCenterG = [
          Number.isFinite(curRoi.centerG[0]) ? curRoi.centerG[0] : 0.0,
          Number.isFinite(curRoi.centerG[1]) ? curRoi.centerG[1] : 0.0,
          Number.isFinite(curRoi.centerG[2]) ? curRoi.centerG[2] : 0.0,
        ];
      } else if (!hasCustomPanOffset) {
        panCenterG = [
          Number.isFinite(curRoi.centerG[0]) ? curRoi.centerG[0] : 0.0,
          Number.isFinite(curRoi.centerG[1]) ? curRoi.centerG[1] : 0.0,
          Number.isFinite(curRoi.centerG[2]) ? curRoi.centerG[2] : 0.0,
        ];
      }
      st.nodalRoiMode = "peak";
      hasCustomPanOffset = true;
      if (glideAnimRafId !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(glideAnimRafId);
        glideAnimRafId = null;
      }
      const Rg = deps.getActiveGoniometerR();
      const Rtot = buildCameraTransform(Rg);
      const bounds = get3DSceneBounds(curRoi);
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
      onLiveRoiChanged();
    }

    function resetPanToOrigin() {
      if (glideAnimRafId !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(glideAnimRafId);
        glideAnimRafId = null;
      }
      panCenterG = [0.0, 0.0, 0.0];
      animCenterG = [0.0, 0.0, 0.0];
      hasCustomPanOffset = false;
      clearAllResizeModes();
      deps.state.nodalRoiMode = "origin";
      last3DRenderSig = "";
      onLiveRoiChanged();
    }

    function resetView3D() {
      if (glideAnimRafId !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(glideAnimRafId);
        glideAnimRafId = null;
      }
      panCenterG = [0.0, 0.0, 0.0];
      animCenterG = [0.0, 0.0, 0.0];
      hasCustomPanOffset = false;
      clearAllResizeModes();
      deps.state.recip3dZoom = 1.0;
      deps.state.nodalRoiMode = "origin";
      last3DRenderSig = "";
      onLiveRoiChanged();
    }

    // Keep the Lab-space camera look-at point C_lab = Rg * center fixed when rotating the virtual goniometer,
    // so stationary Lab Ewald horns never drift even when zoomed/panned away from (0,0,0)!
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
      panCenterG = rebindVec(panCenterG);
      animCenterG = rebindVec(animCenterG);
      last3DRenderSig = "";
    }

    // Instant client-side clear of Ref F₀ + server sync
    async function clearRefMtz() {
      const st = deps.state;
      if (roiDebounceTimer) {
        clearTimeout(roiDebounceTimer);
        roiDebounceTimer = null;
      }
      st.heterodyneMode = "single";
      const clearedMeta = {
        clear_ref_mtz: true,
        ref_mtz_overlay_name: null,
        ref_mtz_i_asu_lookup: null,
        ref_mtz_i_exact_lookup: null,
      };
      // Immediately swap back to cached single-field brick in 0 ms if available!
      if (lastSingleOriginData && nodalData && lastSingleOriginData.primary_name === nodalData.primary_name) {
        setNodalData(lastSingleOriginData);
        deps.onUpdated(lastSingleOriginData, clearedMeta);
      } else if (nodalData) {
        const clearedLocal = Object.assign({}, nodalData, {
          ref_name: null,
          ref_has_phases: false,
          ref_f_column: null,
          ref_phi_column: null,
          ref_warning: null,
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
              `Loaded <strong>${nd.ref_name}</strong> (${nd.ref_f_column}, ${nd.ref_phi_column}) • Interference: <strong>${nd.formula_label}</strong> (Spot Color: <strong>ΔI (F−F₀)</strong> also available)`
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
        storeBrickInCache(nodalData);
      }
      dataSeq += 1;
      decodedCacheSig = "";
      activeBraggMapCacheSig = "";
      last3DRenderSig = "";
      ensureDecodedMeshes();
    }

    return {
      getNodalData: () => nodalData,
      getDataSeq: () => dataSeq,
      setNodalData,
      hasPhases: () => Boolean(nodalData && nodalData.has_phases),
      invalidate3D: () => { last3DRenderSig = ""; },
      get3DSceneBounds,
      resolveLiveRoi,
      focusOnPeak,
      clearCustomPanOffset,
      applyCachedHeterodyneMode,
      onLiveRoiChanged,
      panByScreenDelta,
      resetPanToOrigin,
      resetView3D,
      rebindLabFixedCenter,
      clearRefMtz,
      render3DReciprocalView,
      findNearestPeak3D,
      twoTriangleResizeCursor,
      hitTestRoiSphere3D,
      updateRoiHover3D,
      setRoiRingHovered,
      isRoiResizing,
      isRoiResizeSelected: () => roiResizeSelected,
      setRoiResizeSelected,
      setRoiResizeDragging,
      updateRoiRadiusFromScreenPoint,
      stepRoiRadiusByFactor,
      clearAllResizeModes,
      hasAnyBraggAntinode: (hkKey) => {
        ensureDecodedMeshes();
        return braggAntinodeMap.has(hkKey);
      },
      hasTopBraggAntinode: (hkKey) => {
        ensureDecodedMeshes();
        return topBraggAntinodeSet.has(hkKey);
      },
      resolveAntinodeThreshold,
      resolveBraggAntinodeThreshold,
      getActiveBraggAntinodeMap,
      getPeakBraggAntinode,
      getPeakRawBraggAntinode,
      getAllBraggAntinodeHkls: () => {
        ensureDecodedMeshes();
        return braggAntinodeHkls;
      },
      getTopBraggAntinodeHkls: () => {
        ensureDecodedMeshes();
        return topBraggAntinodeHkls;
      },
      getLastDetectorAntinodeSummary: () => lastDetectorAntinodeSummary,
      getLastAntinode3DSummary: () => lastAntinode3DSummary,
      renderWulffVortices,
      renderDetectorVortices,
      renderDetectorAntinodePeaks,
      findNearestDetectorAntinodePeak,
      requestNodalUpdate,
      scheduleRoiRefresh,
      uploadAndSetRefMtz,
    };
  }
"""
