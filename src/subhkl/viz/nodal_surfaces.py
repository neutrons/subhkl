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
_GLOBAL_MORSE_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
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


_NEIGHBOR_INT_OFFSETS_5 = np.stack(
    np.meshgrid(
        np.arange(-2, 3, dtype=np.float64),
        np.arange(-2, 3, dtype=np.float64),
        np.arange(-2, 3, dtype=np.float64),
        indexing="ij",
    ),
    axis=-1,
).reshape(-1, 3)


def extract_morse_maxima_3d(
    Z: np.ndarray,
    h0: np.ndarray,
    h1: np.ndarray,
    h2: np.ndarray,
    ub_matrix: np.ndarray,
    *,
    mean_g_star: float = 0.05,
    g_max: float | None = None,
    roi_center_g: np.ndarray | None = None,
    roi_radius_g: float | None = None,
    max_extrema: int = 240,
    bragg_mahal_cap: float | None = None,
) -> list[dict[str, Any]]:
    """Extract sub-voxel 3D Morse maxima of `|Re(W)|` (`∇Re W = 0` with definite Hessian) and 3D capsule geometry.

    Positive antinodal maxima (`Re W > 0`) require a strictly negative-definite 3x3 Hessian (Morse index 3),
    while negative antinodal extrema (`Re W < 0`, local maxima of `-Re W`) require a strictly positive-definite
    Hessian (Morse index 0 of `Re W`), rejecting all saddle points. Principal curvatures of the reciprocal-space
    Hessian `H_G = UB^{-T} H_h UB^{-1}` orient each 3D capsule along the softest-decay ridge eigenvector and
    yield the exact dimensionless Miller-space Mahalanobis precision tensor `P_h = -∇_h^2 Re(W) / Re(W)`
    (satisfying `(h - h*)^T P_h (h - h*) == (G - G*)^T Σ_G^{-1} (G - G*)`).
    """
    u = np.asarray(Z.real, dtype=np.float64)
    v_im = np.asarray(Z.imag, dtype=np.float64)
    if u.ndim != 3 or min(u.shape) < 3:
        return []
    g0, g1, g2 = u.shape
    u_abs_max = float(np.max(np.abs(u)))
    if not np.isfinite(u_abs_max) or u_abs_max <= 1e-12:
        return []

    u_c = u[1:-1, 1:-1, 1:-1]
    max_nb = np.full_like(u_c, -np.inf)
    min_nb = np.full_like(u_c, np.inf)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                nb = u[
                    1 + di : g0 - 1 + di,
                    1 + dj : g1 - 1 + dj,
                    1 + dk : g2 - 1 + dk,
                ]
                np.maximum(max_nb, nb, out=max_nb)
                np.minimum(min_nb, nb, out=min_nb)

    floor_val = 1e-5 * u_abs_max
    cand_mask = ((u_c > floor_val) & (u_c >= max_nb)) | (
        (u_c < -floor_val) & (u_c <= min_nb)
    )
    cand_ijk = np.argwhere(cand_mask) + 1
    if len(cand_ijk) == 0:
        return []

    dh0 = float(h0[1] - h0[0]) if len(h0) > 1 else 1.0
    dh1 = float(h1[1] - h1[0]) if len(h1) > 1 else 1.0
    dh2 = float(h2[1] - h2[0]) if len(h2) > 1 else 1.0
    inv_dh = np.array(
        [
            1.0 / max(abs(dh0), 1e-12),
            1.0 / max(abs(dh1), 1e-12),
            1.0 / max(abs(dh2), 1e-12),
        ],
        dtype=np.float64,
    )

    ub = np.asarray(ub_matrix, dtype=np.float64)
    ub_inv = np.linalg.inv(ub)
    ub_inv_t = ub_inv.T
    g_scale = max(float(mean_g_star), 1e-5)
    vox_step_g = float(
        np.linalg.norm(ub @ np.array([abs(dh0), abs(dh1), abs(dh2)], dtype=np.float64))
    )

    ii = cand_ijk[:, 0]
    jj = cand_ijk[:, 1]
    kk = cand_ijk[:, 2]
    h_coarse = np.column_stack([h0[ii], h1[jj], h2[kk]])
    g_coarse = h_coarse @ ub.T
    keep_pre = np.ones(len(cand_ijk), dtype=bool)
    if g_max is not None and g_max > 0.0:
        keep_pre &= np.linalg.norm(g_coarse, axis=1) <= float(g_max) * 1.03 + vox_step_g
    if roi_center_g is not None and roi_radius_g is not None and roi_radius_g > 0.0:
        keep_pre &= (
            np.linalg.norm(g_coarse - np.asarray(roi_center_g)[None, :], axis=1)
            <= float(roi_radius_g) * 1.03 + vox_step_g
        )
    if not np.any(keep_pre):
        return []
    ii = ii[keep_pre]
    jj = jj[keep_pre]
    kk = kk[keep_pre]

    u0 = u[ii, jj, kk]
    sgn = np.where(u0 > 0.0, 1.0, -1.0)

    gx2 = 0.5 * (u[ii + 1, jj, kk] - u[ii - 1, jj, kk])
    gy2 = 0.5 * (u[ii, jj + 1, kk] - u[ii, jj - 1, kk])
    gz2 = 0.5 * (u[ii, jj, kk + 1] - u[ii, jj, kk - 1])
    hxx2 = u[ii + 1, jj, kk] - 2.0 * u0 + u[ii - 1, jj, kk]
    hyy2 = u[ii, jj + 1, kk] - 2.0 * u0 + u[ii, jj - 1, kk]
    hzz2 = u[ii, jj, kk + 1] - 2.0 * u0 + u[ii, jj, kk - 1]

    in4_x = (ii >= 2) & (ii <= g0 - 3)
    in4_y = (jj >= 2) & (jj <= g1 - 3)
    in4_z = (kk >= 2) & (kk <= g2 - 3)
    if np.any(in4_x):
        ix = ii[in4_x]
        jx = jj[in4_x]
        kx = kk[in4_x]
        gx2[in4_x] = (
            -u[ix + 2, jx, kx]
            + 8.0 * u[ix + 1, jx, kx]
            - 8.0 * u[ix - 1, jx, kx]
            + u[ix - 2, jx, kx]
        ) / 12.0
        hxx2[in4_x] = (
            -u[ix + 2, jx, kx]
            + 16.0 * u[ix + 1, jx, kx]
            - 30.0 * u[ix, jx, kx]
            + 16.0 * u[ix - 1, jx, kx]
            - u[ix - 2, jx, kx]
        ) / 12.0
    if np.any(in4_y):
        iy = ii[in4_y]
        jy = jj[in4_y]
        ky = kk[in4_y]
        gy2[in4_y] = (
            -u[iy, jy + 2, ky]
            + 8.0 * u[iy, jy + 1, ky]
            - 8.0 * u[iy, jy - 1, ky]
            + u[iy, jy - 2, ky]
        ) / 12.0
        hyy2[in4_y] = (
            -u[iy, jy + 2, ky]
            + 16.0 * u[iy, jy + 1, ky]
            - 30.0 * u[iy, jy, ky]
            + 16.0 * u[iy, jy - 1, ky]
            - u[iy, jy - 2, ky]
        ) / 12.0
    if np.any(in4_z):
        iz = ii[in4_z]
        jz = jj[in4_z]
        kz = kk[in4_z]
        gz2[in4_z] = (
            -u[iz, jz, kz + 2]
            + 8.0 * u[iz, jz, kz + 1]
            - 8.0 * u[iz, jz, kz - 1]
            + u[iz, jz, kz - 2]
        ) / 12.0
        hzz2[in4_z] = (
            -u[iz, jz, kz + 2]
            + 16.0 * u[iz, jz, kz + 1]
            - 30.0 * u[iz, jz, kz]
            + 16.0 * u[iz, jz, kz - 1]
            - u[iz, jz, kz - 2]
        ) / 12.0

    hxy = 0.25 * (
        u[ii + 1, jj + 1, kk]
        - u[ii + 1, jj - 1, kk]
        - u[ii - 1, jj + 1, kk]
        + u[ii - 1, jj - 1, kk]
    )
    hxz = 0.25 * (
        u[ii + 1, jj, kk + 1]
        - u[ii + 1, jj, kk - 1]
        - u[ii - 1, jj, kk + 1]
        + u[ii - 1, jj, kk - 1]
    )
    hyz = 0.25 * (
        u[ii, jj + 1, kk + 1]
        - u[ii, jj + 1, kk - 1]
        - u[ii, jj - 1, kk + 1]
        + u[ii, jj - 1, kk - 1]
    )

    g_xi = np.column_stack([gx2, gy2, gz2])
    n_c = len(ii)
    h_xi = np.empty((n_c, 3, 3), dtype=np.float64)
    h_xi[:, 0, 0] = hxx2
    h_xi[:, 1, 1] = hyy2
    h_xi[:, 2, 2] = hzz2
    h_xi[:, 0, 1] = h_xi[:, 1, 0] = hxy
    h_xi[:, 0, 2] = h_xi[:, 2, 0] = hxz
    h_xi[:, 1, 2] = h_xi[:, 2, 1] = hyz

    eig_tol = 1e-8 * u_abs_max
    m_xi = -sgn[:, None, None] * h_xi
    evals_xi = np.linalg.eigvalsh(m_xi)
    def_mask = evals_xi[:, 0] > eig_tol
    if not np.any(def_mask):
        return []

    ii = ii[def_mask]
    jj = jj[def_mask]
    kk = kk[def_mask]
    u0 = u0[def_mask]
    sgn = sgn[def_mask]
    g_xi = g_xi[def_mask]
    h_xi = h_xi[def_mask]
    m_xi = m_xi[def_mask]

    d_xi = -np.linalg.solve(h_xi, g_xi[..., None])[..., 0]
    u_star = u0 + 0.5 * np.sum(g_xi * d_xi, axis=1)
    step_ok = (np.max(np.abs(d_xi), axis=1) <= 0.85) & (sgn * u_star > floor_val)
    if not np.any(step_ok):
        return []

    ii = ii[step_ok]
    jj = jj[step_ok]
    kk = kk[step_ok]
    sgn = sgn[step_ok]
    d_xi = d_xi[step_ok]
    u_star = u_star[step_ok]
    m_xi = m_xi[step_ok]

    vox_pos = np.column_stack([ii + d_xi[:, 0], jj + d_xi[:, 1], kk + d_xi[:, 2]])
    h_star = np.column_stack(
        [
            h0[ii] + d_xi[:, 0] * dh0,
            h1[jj] + d_xi[:, 1] * dh1,
            h2[kk] + d_xi[:, 2] * dh2,
        ]
    )
    g_star = h_star @ ub.T
    g_norm = np.linalg.norm(g_star, axis=1)

    geom_ok = g_norm > 1e-6
    if g_max is not None and g_max > 0.0:
        geom_ok &= g_norm <= float(g_max) * 1.02
    if roi_center_g is not None and roi_radius_g is not None and roi_radius_g > 0.0:
        geom_ok &= (
            np.linalg.norm(g_star - np.asarray(roi_center_g)[None, :], axis=1)
            <= float(roi_radius_g) * 1.02
        )
    if not np.any(geom_ok):
        return []

    ii = ii[geom_ok]
    jj = jj[geom_ok]
    kk = kk[geom_ok]
    sgn = sgn[geom_ok]
    d_xi = d_xi[geom_ok]
    u_star = u_star[geom_ok]
    m_xi = m_xi[geom_ok]
    vox_pos = vox_pos[geom_ok]
    h_star = h_star[geom_ok]
    g_star = g_star[geom_ok]

    abs_u = np.abs(u_star)
    m_h = m_xi * (inv_dh[None, :, None] * inv_dh[None, None, :])
    m_h = 0.5 * (m_h + np.swapaxes(m_h, -1, -2))
    prec_h = m_h / np.maximum(abs_u, 1e-12)[:, None, None]

    base_hkl = np.round(h_star)
    cand_hkl = base_hkl[:, None, :] + _NEIGHBOR_INT_OFFSETS_5[None, :, :]
    delta_h = cand_hkl - h_star[:, None, :]
    d2_all = np.einsum("nki,nij,nkj->nk", delta_h, prec_h, delta_h)
    best_k = np.argmin(d2_all, axis=1)
    min_d2 = np.maximum(0.0, d2_all[np.arange(len(h_star)), best_k])
    min_mahal = np.sqrt(min_d2)
    nearest_hkl_arr = np.round(cand_hkl[np.arange(len(h_star)), best_k]).astype(
        np.int32
    )

    if bragg_mahal_cap is not None and bragg_mahal_cap > 0.0:
        m_ok = min_mahal <= float(bragg_mahal_cap)
        if not np.any(m_ok):
            return []
        ii = ii[m_ok]
        jj = jj[m_ok]
        kk = kk[m_ok]
        sgn = sgn[m_ok]
        d_xi = d_xi[m_ok]
        u_star = u_star[m_ok]
        abs_u = abs_u[m_ok]
        m_h = m_h[m_ok]
        prec_h = prec_h[m_ok]
        vox_pos = vox_pos[m_ok]
        h_star = h_star[m_ok]
        g_star = g_star[m_ok]
        min_mahal = min_mahal[m_ok]
        nearest_hkl_arr = nearest_hkl_arr[m_ok]

    im_grad = np.column_stack(
        [
            0.5 * (v_im[ii + 1, jj, kk] - v_im[ii - 1, jj, kk]),
            0.5 * (v_im[ii, jj + 1, kk] - v_im[ii, jj - 1, kk]),
            0.5 * (v_im[ii, jj, kk + 1] - v_im[ii, jj, kk - 1]),
        ]
    )
    im_star = v_im[ii, jj, kk] + np.sum(im_grad * d_xi, axis=1)

    m_g = np.einsum("ai,nij,bj->nab", ub_inv_t, m_h, ub_inv)
    m_g = 0.5 * (m_g + np.swapaxes(m_g, -1, -2))
    kap, vecs = np.linalg.eigh(m_g)

    # Exact 1σ principal semi-axes s_m = sqrt(|u_*| / kap_m) in sample reciprocal space (Å^-1),
    # ordered s0 >= s1 >= s2 along eigenvectors vecs[:, :, 0..2], with gentle near-saddle bounds.
    s2_raw = np.sqrt(abs_u / np.maximum(kap[:, 2], 1e-12))
    s1_raw = np.sqrt(abs_u / np.maximum(kap[:, 1], 1e-12))
    s0_raw = np.sqrt(abs_u / np.maximum(kap[:, 0], 1e-12))
    s2_all = np.clip(s2_raw, 0.035 * g_scale, 0.95 * g_scale)
    s1_all = np.clip(s1_raw, s2_all, np.minimum(1.10 * g_scale, 3.8 * s2_all))
    s0_all = np.clip(s0_raw, s1_all, np.minimum(1.25 * g_scale, 4.2 * s2_all))

    r_perp_all = np.sqrt(s1_all * s2_all)
    aspect_all = np.clip(s0_all / np.maximum(r_perp_all, 1e-9), 1.0, 4.2)
    r_cap_all = r_perp_all
    half_len_all = np.maximum(0.0, s0_all - r_perp_all)
    dhkl_all = np.linalg.norm(
        h_star - nearest_hkl_arr.astype(np.float64),
        axis=1,
    )

    def _canonical_sign(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        for comp in out:
            if abs(float(comp)) > 1e-6:
                if comp < 0.0:
                    out = -out
                break
        return out

    order = np.argsort(-abs_u)
    kept: list[dict[str, Any]] = []
    vox_buckets: dict[tuple[int, int, int], list[np.ndarray]] = {}
    for idx in order:
        vp = vox_pos[idx]
        bk = (math.floor(vp[0]), math.floor(vp[1]), math.floor(vp[2]))
        dup = False
        for b0 in (bk[0] - 1, bk[0], bk[0] + 1):
            for b1 in (bk[1] - 1, bk[1], bk[1] + 1):
                for b2 in (bk[2] - 1, bk[2], bk[2] + 1):
                    lst = vox_buckets.get((b0, b1, b2))
                    if lst is not None and any(
                        float(np.linalg.norm(vp - prev)) < 0.48 for prev in lst
                    ):
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if dup:
            continue
        vox_buckets.setdefault(bk, []).append(vp)

        v0 = vecs[idx, :, 0].copy()
        n0 = float(np.linalg.norm(v0))
        v0 = v0 / n0 if n0 > 1e-12 else np.array([1.0, 0.0, 0.0])
        v0 = _canonical_sign(v0)

        v1 = vecs[idx, :, 1].copy()
        v1 = v1 - float(np.dot(v1, v0)) * v0
        n1 = float(np.linalg.norm(v1))
        if n1 > 1e-12:
            v1 = v1 / n1
        else:
            ref = (
                np.array([0.0, 1.0, 0.0])
                if abs(float(v0[1])) < 0.85
                else np.array([1.0, 0.0, 0.0])
            )
            v1 = ref - float(np.dot(ref, v0)) * v0
            v1 = v1 / max(float(np.linalg.norm(v1)), 1e-12)
        v1 = _canonical_sign(v1)
        v2 = np.cross(v0, v1)
        n2 = float(np.linalg.norm(v2))
        v2 = v2 / n2 if n2 > 1e-12 else np.array([0.0, 0.0, 1.0])

        ph = prec_h[idx]
        kept.append(
            {
                "pos_g": [round(float(x), 5) for x in g_star[idx]],
                "hkl_cont": [round(float(x), 4) for x in h_star[idx]],
                "nearest_hkl": [int(x) for x in nearest_hkl_arr[idx]],
                "dhkl": round(float(dhkl_all[idx]), 3),
                "min_mahal": round(float(min_mahal[idx]), 3),
                "re_val": round(float(u_star[idx]), 5),
                "im_val": round(float(im_star[idx]), 5),
                "abs_val": round(float(abs_u[idx]), 5),
                "sign": 1 if sgn[idx] > 0 else -1,
                "prec_h": [
                    float(f"{ph[0, 0]:.6g}"),
                    float(f"{ph[1, 1]:.6g}"),
                    float(f"{ph[2, 2]:.6g}"),
                    float(f"{ph[0, 1]:.6g}"),
                    float(f"{ph[0, 2]:.6g}"),
                    float(f"{ph[1, 2]:.6g}"),
                ],
                "axis_g": [round(float(x), 5) for x in v0],
                "axes_g": [
                    [round(float(x), 5) for x in v0],
                    [round(float(x), 5) for x in v1],
                    [round(float(x), 5) for x in v2],
                ],
                "semi_1sigma_g": [
                    round(float(s0_all[idx]), 5),
                    round(float(s1_all[idx]), 5),
                    round(float(s2_all[idx]), 5),
                ],
                "radius_g": round(float(r_cap_all[idx]), 5),
                "half_len_g": round(float(half_len_all[idx]), 5),
                "aspect": round(float(aspect_all[idx]), 3),
            }
        )
        if len(kept) >= max_extrema:
            break
    return kept


def _upsample_field_zero_padded_fft(
    field: dict[str, Any],
    oversample: int,
) -> tuple[np.ndarray, list[int]]:
    """Evaluate exact Whittaker-Shannon interpolated F(q / K) across [-hmax, +hmax] via zero-padded 3D FFT."""
    rho = field["rho"]
    dims = tuple(int(x) for x in field["dims"])
    hmax = [int(x) for x in field["hmax"]]
    k_up = max(2, int(oversample))
    m_shape = (k_up * dims[0], k_up * dims[1], k_up * dims[2])
    pad = np.zeros(m_shape, dtype=np.complex128)
    s0 = np.arange(-hmax[0], dims[0] - hmax[0]) % m_shape[0]
    s1 = np.arange(-hmax[1], dims[1] - hmax[1]) % m_shape[1]
    s2 = np.arange(-hmax[2], dims[2] - hmax[2]) % m_shape[2]
    pad[np.ix_(s0, s1, s2)] = rho
    f_shifted = np.fft.fftshift(np.fft.ifftn(pad) * float(np.prod(m_shape)))
    centers = [m_shape[0] // 2, m_shape[1] // 2, m_shape[2] // 2]
    return f_shifted, centers


def _pack_detector_morse_b64(records: list[dict[str, Any]]) -> tuple[int, str]:
    """Pack Morse extrema into a compact base64 Float32Array (15 floats/row) for fast full-detector matching."""
    n = len(records)
    if n == 0:
        return 0, ""
    buf = np.empty((n, 15), dtype="<f4")
    for idx, r in enumerate(records):
        hc = r["hkl_cont"]
        ph = r["prec_h"]
        ax = r["axis_g"]
        buf[idx, 0] = hc[0]
        buf[idx, 1] = hc[1]
        buf[idx, 2] = hc[2]
        buf[idx, 3] = r["re_val"]
        buf[idx, 4] = r["im_val"]
        buf[idx, 5] = ph[0]
        buf[idx, 6] = ph[1]
        buf[idx, 7] = ph[2]
        buf[idx, 8] = ph[3]
        buf[idx, 9] = ph[4]
        buf[idx, 10] = ph[5]
        buf[idx, 11] = ax[0]
        buf[idx, 12] = ax[1]
        buf[idx, 13] = ax[2]
        buf[idx, 14] = r["aspect"]
    return n, base64.b64encode(buf.tobytes()).decode("ascii")


def _compute_full_sphere_detector_morse(
    primary_field: dict[str, Any],
    ref_field: dict[str, Any] | None,
    *,
    heterodyne_mode: str,
    f_to_f0_scale: float,
    ub_matrix: np.ndarray,
    mean_g_star: float,
    g_max: float,
) -> dict[str, Any]:
    """Extract Bragg-proximal 3D Morse extrema and Im=0 |Re W| quantiles across the entire d >= d_min sphere."""
    max_dim = max(int(x) for x in primary_field["dims"])
    use_het = (
        ref_field is not None
        and bool(ref_field.get("has_phases"))
        and heterodyne_mode != "single"
    )
    if use_het and ref_field is not None:
        max_dim = max(max_dim, *(int(x) for x in ref_field["dims"]))

    k_up = 4 if max_dim <= 25 else (3 if max_dim <= 47 else 2)
    f_sub, c_f = _upsample_field_zero_padded_fft(primary_field, k_up)
    if not use_het or ref_field is None:
        z_full = f_sub
        c_z = c_f
    else:
        f0_sub, c_0 = _upsample_field_zero_padded_fft(ref_field, k_up)
        q_lo = [min(c_f[d], c_0[d]) for d in range(3)]
        q_hi = [
            min(f_sub.shape[d] - c_f[d], f0_sub.shape[d] - c_0[d]) for d in range(3)
        ]
        f_crop = f_sub[
            c_f[0] - q_lo[0] : c_f[0] + q_hi[0],
            c_f[1] - q_lo[1] : c_f[1] + q_hi[1],
            c_f[2] - q_lo[2] : c_f[2] + q_hi[2],
        ]
        f0_crop = f0_sub[
            c_0[0] - q_lo[0] : c_0[0] + q_hi[0],
            c_0[1] - q_lo[1] : c_0[1] + q_hi[1],
            c_0[2] - q_lo[2] : c_0[2] + q_hi[2],
        ]
        mode = str(heterodyne_mode or "delta").lower()
        if mode == "product":
            z_full = np.conj(f0_crop) * f_crop
        elif mode == "diff":
            z_full = float(f_to_f0_scale) * f_crop - f0_crop
        else:
            z_full = np.conj(f0_crop) * (float(f_to_f0_scale) * f_crop - f0_crop)
        c_z = q_lo

    hg0 = (np.arange(z_full.shape[0], dtype=np.float64) - float(c_z[0])) / float(k_up)
    hg1 = (np.arange(z_full.shape[1], dtype=np.float64) - float(c_z[1])) / float(k_up)
    hg2 = (np.arange(z_full.shape[2], dtype=np.float64) - float(c_z[2])) / float(k_up)

    all_sphere_morse = extract_morse_maxima_3d(
        z_full,
        hg0,
        hg1,
        hg2,
        ub_matrix,
        mean_g_star=mean_g_star,
        g_max=g_max,
        max_extrema=20000,
        bragg_mahal_cap=None,
    )
    records = [r for r in all_sphere_morse if float(r["min_mahal"]) <= 3.5][:12000]
    n_det, det_b64 = _pack_detector_morse_b64(records)

    re_v = z_full.real
    ub = np.asarray(ub_matrix, dtype=np.float64)
    step_3d = max(1, round((float(re_v.size) / 500000.0) ** (1.0 / 3.0)))
    h0_s = hg0[::step_3d]
    h1_s = hg1[::step_3d]
    h2_s = hg2[::step_3d]
    re_s = re_v[::step_3d, ::step_3d, ::step_3d]
    hs0, hs1, hs2 = np.meshgrid(h0_s, h1_s, h2_s, indexing="ij")
    gn_s = np.linalg.norm(
        np.column_stack([hs0.ravel(), hs1.ravel(), hs2.ravel()]) @ ub.T,
        axis=1,
    )
    in_sph_s = (gn_s > 1e-5) & (gn_s <= g_max)
    abs_3d_sph = np.abs(re_s.ravel()[in_sph_s])

    max_morse_abs = max((float(r["abs_val"]) for r in all_sphere_morse), default=0.0)
    if abs_3d_sph.size > 0:
        q_pool = abs_3d_sph
    elif all_sphere_morse:
        q_pool = np.array(
            [float(r["abs_val"]) for r in all_sphere_morse], dtype=np.float64
        )
    else:
        q_pool = np.zeros(1, dtype=np.float64)

    top_3d_abs = max(float(np.max(q_pool)), max_morse_abs)
    det_quantiles = [
        round(float(x), 5) for x in np.quantile(q_pool, np.linspace(0.0, 1.0, 101))
    ]
    det_quantiles[-1] = round(max(det_quantiles[-1], top_3d_abs), 5)
    det_tail_quantiles = [
        round(float(x), 5) for x in np.quantile(q_pool, np.linspace(0.90, 1.0, 101))
    ]
    det_tail_quantiles[-1] = round(max(det_tail_quantiles[-1], top_3d_abs), 5)
    det_apex_quantiles = [
        round(float(x), 5) for x in np.quantile(q_pool, np.linspace(0.99, 1.0, 101))
    ]
    det_apex_quantiles[-1] = round(max(det_apex_quantiles[-1], top_3d_abs), 5)
    # Log-spaced tail quantiles q = 10^-k for k in [1.0, 6.0] (p = 90% .. 99.9999%, 50 pts/decade)
    log_k = np.linspace(1.0, 6.0, 251)
    det_log_tail_quantiles = [
        round(float(x), 5) for x in np.quantile(q_pool, 1.0 - np.power(10.0, -log_k))
    ]
    return {
        "all_sphere_morse": all_sphere_morse,
        "detector_morse_count": n_det,
        "detector_morse_b64": det_b64,
        "detector_antinode_quantiles": det_quantiles,
        "detector_antinode_tail_quantiles": det_tail_quantiles,
        "detector_antinode_apex_quantiles": det_apex_quantiles,
        "detector_antinode_log_tail_quantiles": det_log_tail_quantiles,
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
        morse_maxima = cached_brick["morse_maxima"]
        antinode_quantiles = cached_brick["antinode_quantiles"]
        antinode_tail_quantiles = cached_brick["antinode_tail_quantiles"]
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
        morse_maxima = extract_morse_maxima_3d(
            Z_brick,
            h0_b,
            h1_b,
            h2_b,
            ub,
            mean_g_star=mean_g_star,
            g_max=g_max,
            roi_center_g=brick_center_g,
            roi_radius_g=brick_radius_g,
            max_extrema=240,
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
        max_morse_brick = max(
            (abs(float(m["re_val"])) for m in morse_maxima),
            default=0.0,
        )
        if abs_re_valid.size > 0:
            top_brick_abs = max(float(np.max(abs_re_valid)), max_morse_brick)
            antinode_quantiles = [
                round(float(x), 5)
                for x in np.quantile(abs_re_valid, np.linspace(0.0, 1.0, 101))
            ]
            antinode_quantiles[-1] = round(
                max(antinode_quantiles[-1], top_brick_abs), 5
            )
            antinode_tail_quantiles = [
                round(float(x), 5)
                for x in np.quantile(abs_re_valid, np.linspace(0.90, 1.0, 101))
            ]
            antinode_tail_quantiles[-1] = round(
                max(antinode_tail_quantiles[-1], top_brick_abs), 5
            )
        else:
            antinode_quantiles = [0.0] * 101
            antinode_tail_quantiles = [0.0] * 101

        _BRICK_PAYLOAD_CACHE[brick_cache_key] = {
            "is_real_only": is_real_only,
            "re_surface": re_mesh,
            "im_surface": im_mesh,
            "re_brick": re_brick,
            "brick_vortices": brick_vortices,
            "morse_maxima": morse_maxima,
            "antinode_quantiles": antinode_quantiles,
            "antinode_tail_quantiles": antinode_tail_quantiles,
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

    # Full-sphere (d >= d_min) Bragg-proximal Morse extrema for 2D detector Mahalanobis mapping
    m_cache_key = (
        primary.get("path"),
        primary.get("q75_f"),
        ref_field.get("path") if ref_field is not None else None,
        ref_field.get("q75_f") if ref_field is not None else None,
        eff_het_mode,
        round(float(f_to_f0_scale), 8),
        round(float(g_max), 4),
        tuple(np.round(ub.ravel(), 5).tolist()),
    )
    cached_gm = _GLOBAL_MORSE_CACHE.get(m_cache_key)
    if cached_gm is not None:
        _GLOBAL_MORSE_CACHE.move_to_end(m_cache_key)
        det_morse_info = cached_gm
    else:
        det_morse_info = _compute_full_sphere_detector_morse(
            primary,
            ref_field,
            heterodyne_mode=eff_het_mode,
            f_to_f0_scale=f_to_f0_scale,
            ub_matrix=ub,
            mean_g_star=mean_g_star,
            g_max=g_max,
        )
        _GLOBAL_MORSE_CACHE[m_cache_key] = det_morse_info
        while len(_GLOBAL_MORSE_CACHE) > _MAX_FIELD_CACHE_ENTRIES:
            _GLOBAL_MORSE_CACHE.popitem(last=False)

    if eff_het_mode == "delta":
        formula_label = "F₀*·(F − F₀)"
    elif eff_het_mode == "diff":
        formula_label = "ΔF = F − F₀"
    elif eff_het_mode == "product":
        formula_label = "F₀*·F"
    else:
        formula_label = "F(G)"

    # Unify both 3D ROI and 2D Detector Morse extrema & thresholds onto the exact same
    # global full-sphere zero-padded Fourier grid so 3D capsules and 2D detector pills
    # share identical |Re(W)| values and global percentiles across all ROI modes.
    all_sphere_morse = det_morse_info.get("all_sphere_morse") or []
    if all_sphere_morse:
        rad_lim = float(brick_radius_g) * 1.02
        cx, cy, cz = (
            float(brick_center_g[0]),
            float(brick_center_g[1]),
            float(brick_center_g[2]),
        )
        r2_lim = rad_lim * rad_lim
        morse_from_sphere = []
        for m in all_sphere_morse:
            pg = m["pos_g"]
            dx = float(pg[0]) - cx
            dy = float(pg[1]) - cy
            dz = float(pg[2]) - cz
            if dx * dx + dy * dy + dz * dz <= r2_lim:
                morse_from_sphere.append(m)
                if len(morse_from_sphere) >= 240:
                    break
        if morse_from_sphere:
            morse_maxima = morse_from_sphere

    global_q = list(det_morse_info["detector_antinode_quantiles"])
    global_tail_q = list(det_morse_info["detector_antinode_tail_quantiles"])
    global_apex_q = list(det_morse_info["detector_antinode_apex_quantiles"])
    global_log_tail_q = list(det_morse_info["detector_antinode_log_tail_quantiles"])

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
        "morse_maxima": morse_maxima,
        "antinode_quantiles": global_q,
        "antinode_tail_quantiles": global_tail_q,
        "antinode_apex_quantiles": global_apex_q,
        "antinode_log_tail_quantiles": global_log_tail_q,
        "detector_morse_count": det_morse_info["detector_morse_count"],
        "detector_morse_b64": det_morse_info["detector_morse_b64"],
        "detector_antinode_quantiles": global_q,
        "detector_antinode_tail_quantiles": global_tail_q,
        "detector_antinode_apex_quantiles": global_apex_q,
        "detector_antinode_log_tail_quantiles": global_log_tail_q,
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
    let decodedMeshes = { re: null, im: null, reBrick: null, antiPos: null, antiNeg: null, vortex: null, morsePos: null, morseNeg: null, morseList: [] };
    let antiMeshCacheSig = "";
    let morseMeshCacheSig = "";
    let glCanvas = null;
    let gl = null;
    let glProg = null;
    let glVortexProg = null;
    let glBufs = { re: null, im: null, antiPos: null, antiNeg: null, vortex: null, morsePos: null, morseNeg: null };
    let glUnavailable = false;
    let last3DRenderSig = "";
    let screenPeakHits3D = [];
    let screenMorseHits3D = [];
    let screenMorseHitsDet = [];
    let screenMorseEllipsesDet = [];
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
    let morseRingHovered = false;
    let morseResizeHoverArmed = false;
    let morseResizeSelected = false;
    let morseResizeDragging = false;
    let morseDragAnchor = null;
    const twoTriCursorCache = new Map();
    let activeMorseMapCacheSig = "";
    let activeMorseMapCache = new Map();
    let detectorMorseMap = new Map();
    let detectorMorseRecords = [];
    let detectorMorseHkls = [];
    let lastDetectorMorseSummary = null;
    let lastMorse3DSummary = { total: 0, inView: 0, byKey: {} };
    let hoveredMorseObj = null;
    let roiQuantileCacheSig = "";
    let roiSortedAbsRe = new Float32Array(0);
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

    function traceEllipsePath(ctx, cx, cy, rMaj, rMin, theta) {
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(cx, cy, rMaj, rMin, theta, 0.0, Math.PI * 2.0);
        return;
      }
      const cTh = Math.cos(theta);
      const sTh = Math.sin(theta);
      const nPts = 24;
      for (let i = 0; i <= nPts; i++) {
        const a = (2.0 * Math.PI * i) / nPts;
        const ex = rMaj * Math.cos(a);
        const ey = rMin * Math.sin(a);
        const px = cx + ex * cTh - ey * sTh;
        const py = cy + ex * sTh + ey * cTh;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    }

    // Invert symmetric 3x3 precision tensor P_h = [phh, pkk, pll, phk, phl, pkl] and transform
    // to 1σ sample-reciprocal covariance Σ_G = UB * P_h^-1 * UB^T (Å^-2).
    function computeSigmaGFromPrecH(ph, ub) {
      if (!Array.isArray(ph) || ph.length < 6 || !Array.isArray(ub) || ub.length !== 3) return null;
      const phh = Number(ph[0]) || 0.0;
      const pkk = Number(ph[1]) || 0.0;
      const pll = Number(ph[2]) || 0.0;
      const phk = Number(ph[3]) || 0.0;
      const phl = Number(ph[4]) || 0.0;
      const pkl = Number(ph[5]) || 0.0;
      if (!(phh > 1e-9 && pkk > 1e-9 && pll > 1e-9)) return null;
      const c00 = pkk * pll - pkl * pkl;
      const c11 = phh * pll - phl * phl;
      const c22 = phh * pkk - phk * phk;
      const c01 = phl * pkl - phk * pll;
      const c02 = phk * pkl - pkk * phl;
      const c12 = phk * phl - phh * pkl;
      const det = phh * c00 + phk * c01 + phl * c02;
      if (!(det > 1e-12 && c00 > 0.0 && c11 > 0.0 && c22 > 0.0)) return null;
      const invDet = 1.0 / det;
      const sh00 = c00 * invDet, sh11 = c11 * invDet, sh22 = c22 * invDet;
      const sh01 = c01 * invDet, sh02 = c02 * invDet, sh12 = c12 * invDet;
      const sh = [
        [sh00, sh01, sh02],
        [sh01, sh11, sh12],
        [sh02, sh12, sh22],
      ];
      // tmp = UB * sh, sg = tmp * UB^T
      const sg = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (let i = 0; i < 3; i++) {
        const t0 = ub[i][0] * sh[0][0] + ub[i][1] * sh[1][0] + ub[i][2] * sh[2][0];
        const t1 = ub[i][0] * sh[0][1] + ub[i][1] * sh[1][1] + ub[i][2] * sh[2][1];
        const t2 = ub[i][0] * sh[0][2] + ub[i][1] * sh[1][2] + ub[i][2] * sh[2][2];
        for (let j = 0; j < 3; j++) {
          sg[i][j] = t0 * ub[j][0] + t1 * ub[j][1] + t2 * ub[j][2];
        }
      }
      return sg;
    }

    function resolveMorseTriaxialG(c) {
      if (
        c &&
        Array.isArray(c.axes_g) && c.axes_g.length === 3 &&
        Array.isArray(c.semi_1sigma_g) && c.semi_1sigma_g.length === 3
      ) {
        const a0 = c.axes_g[0], a1 = c.axes_g[1], a2 = c.axes_g[2];
        const n0 = Math.hypot(a0[0], a0[1], a0[2]) || 1.0;
        const v0 = [a0[0] / n0, a0[1] / n0, a0[2] / n0];
        const n1 = Math.hypot(a1[0], a1[1], a1[2]) || 1.0;
        const v1 = [a1[0] / n1, a1[1] / n1, a1[2] / n1];
        // Enforce right-handed det([v0, v1, v2]) = +1 so v1 x v2 = v0 and v2 x v0 = v1
        let v2x = v0[1] * v1[2] - v0[2] * v1[1];
        let v2y = v0[2] * v1[0] - v0[0] * v1[2];
        let v2z = v0[0] * v1[1] - v0[1] * v1[0];
        const n2 = Math.hypot(v2x, v2y, v2z) || 1.0;
        const v2 = [v2x / n2, v2y / n2, v2z / n2];
        const s0 = Math.max(1e-5, Number(c.semi_1sigma_g[0]) || 0.006);
        const s1 = Math.max(1e-5, Number(c.semi_1sigma_g[1]) || s0);
        const s2 = Math.max(1e-5, Number(c.semi_1sigma_g[2]) || s1);
        return { v0, v1, v2, s0, s1, s2 };
      }
      const rawAx = (c && c.axis_g) || [0, 0, 1];
      const axNorm = Math.hypot(rawAx[0], rawAx[1], rawAx[2]) || 1.0;
      const ax = rawAx[0] / axNorm, ay = rawAx[1] / axNorm, az = rawAx[2] / axNorm;
      const refX = Math.abs(ax) < 0.85 ? 1.0 : 0.0;
      const refY = Math.abs(ax) < 0.85 ? 0.0 : 1.0;
      let ux = ay * 0.0 - az * refY;
      let uy = az * refX - ax * 0.0;
      let uz = ax * refY - ay * refX;
      const un = Math.hypot(ux, uy, uz) || 1.0;
      ux /= un; uy /= un; uz /= un;
      const vx = ay * uz - az * uy;
      const vy = az * ux - ax * uz;
      const vz = ax * uy - ay * ux;
      const r = Math.max(1e-5, Number(c && c.radius_g) || 0.004);
      const L = Math.max(0.0, Number(c && c.half_len_g) || 0.0);
      return {
        v0: [ax, ay, az],
        v1: [ux, uy, uz],
        v2: [vx, vy, vz],
        s0: r + L,
        s1: r,
        s2: r,
      };
    }

    function buildMorseEllipsoidMesh(caps, sigmaVal) {
      if (!Array.isArray(caps) || caps.length === 0) {
        return {
          nVerts: 0, nTris: 0,
          centers: new Float32Array(0), offsets1Sigma: new Float32Array(0),
          verts: new Float32Array(0), norms: new Float32Array(0),
          scalars: new Float32Array(0), faces: new Uint32Array(0),
          appliedSigma: 1.0,
        };
      }
      const sig = Math.max(0.15, Math.min(3.5, Number(sigmaVal) || 1.0));
      const nAz = 16;
      const nLat = 8; // 9 latitude rings (-pi/2 .. +pi/2)
      const nRings = nLat + 1;
      const totalVerts = caps.length * nRings * nAz;
      const totalTris = caps.length * nLat * nAz * 2;
      const centers = new Float32Array(totalVerts * 3);
      const offsets1Sigma = new Float32Array(totalVerts * 3);
      const verts = new Float32Array(totalVerts * 3);
      const norms = new Float32Array(totalVerts * 3);
      const scalars = new Float32Array(totalVerts);
      const faces = new Uint32Array(totalTris * 3);

      const cosPhi = new Float32Array(nAz);
      const sinPhi = new Float32Array(nAz);
      for (let a = 0; a < nAz; a++) {
        const phi = (2.0 * Math.PI * a) / nAz;
        cosPhi[a] = Math.cos(phi);
        sinPhi[a] = Math.sin(phi);
      }
      const sinLat = new Float32Array(nRings);
      const cosLat = new Float32Array(nRings);
      for (let ri = 0; ri < nRings; ri++) {
        const th = -0.5 * Math.PI + (Math.PI * ri) / nLat;
        sinLat[ri] = Math.sin(th);
        cosLat[ri] = Math.cos(th);
      }

      let vCursor = 0;
      let fCursor = 0;
      for (let ci = 0; ci < caps.length; ci++) {
        const c = caps[ci];
        const pos = c.pos_g || c.g_vec || [0, 0, 0];
        const tri = resolveMorseTriaxialG(c);
        const v0 = tri.v0, v1 = tri.v1, v2 = tri.v2;
        const s0 = tri.s0, s1 = tri.s1, s2 = tri.s2;
        const invS0 = 1.0 / s0, invS1 = 1.0 / s1, invS2 = 1.0 / s2;
        const reVal = Number(c.re_val) || 0.0;
        const baseV = vCursor;

        for (let ri = 0; ri < nRings; ri++) {
          const u0 = sinLat[ri];
          const cTh = cosLat[ri];
          for (let a = 0; a < nAz; a++) {
            const u1 = cTh * cosPhi[a];
            const u2 = cTh * sinPhi[a];
            const ox = s0 * u0 * v0[0] + s1 * u1 * v1[0] + s2 * u2 * v2[0];
            const oy = s0 * u0 * v0[1] + s1 * u1 * v1[1] + s2 * u2 * v2[1];
            const oz = s0 * u0 * v0[2] + s1 * u1 * v1[2] + s2 * u2 * v2[2];

            // Exact outward gradient normal of triaxial ellipsoid (u0/s0, u1/s1, u2/s2) — invariant to uniform σ!
            let nx = (u0 * invS0) * v0[0] + (u1 * invS1) * v1[0] + (u2 * invS2) * v2[0];
            let ny = (u0 * invS0) * v0[1] + (u1 * invS1) * v1[1] + (u2 * invS2) * v2[1];
            let nz = (u0 * invS0) * v0[2] + (u1 * invS1) * v1[2] + (u2 * invS2) * v2[2];
            const nn = Math.hypot(nx, ny, nz) || 1.0;
            nx /= nn; ny /= nn; nz /= nn;

            const o3 = vCursor * 3;
            centers[o3] = pos[0];
            centers[o3 + 1] = pos[1];
            centers[o3 + 2] = pos[2];
            offsets1Sigma[o3] = ox;
            offsets1Sigma[o3 + 1] = oy;
            offsets1Sigma[o3 + 2] = oz;
            verts[o3] = pos[0] + sig * ox;
            verts[o3 + 1] = pos[1] + sig * oy;
            verts[o3 + 2] = pos[2] + sig * oz;
            norms[o3] = nx;
            norms[o3 + 1] = ny;
            norms[o3 + 2] = nz;
            scalars[vCursor] = reVal;
            vCursor++;
          }
        }
        for (let ri = 0; ri < nRings - 1; ri++) {
          const r0 = baseV + ri * nAz;
          const r1 = baseV + (ri + 1) * nAz;
          for (let a = 0; a < nAz; a++) {
            const aNext = (a + 1) % nAz;
            const v00 = r0 + a, v10 = r0 + aNext, v11 = r1 + aNext, v01 = r1 + a;
            faces[fCursor++] = v00; faces[fCursor++] = v10; faces[fCursor++] = v11;
            faces[fCursor++] = v00; faces[fCursor++] = v11; faces[fCursor++] = v01;
          }
        }
      }
      return { nVerts: totalVerts, nTris: totalTris, centers, offsets1Sigma, verts, norms, scalars, faces, appliedSigma: sig };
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

    function buildDetectorMorseIndex(nd, roiMorseList) {
      const hklMap = new Map();
      const allHkls = [];
      const allRecords = [];
      if (!nd || !nd.has_phases) {
        detectorMorseMap = hklMap;
        detectorMorseRecords = allRecords;
        detectorMorseHkls = allHkls;
        return;
      }
      const voxBuckets = new Map();
      function addRecordIfUnique(rec) {
        const hc = rec.hkl_cont;
        if (!Array.isArray(hc) || hc.length !== 3) return;
        const bx = Math.floor(hc[0] * 2.0);
        const by = Math.floor(hc[1] * 2.0);
        const bz = Math.floor(hc[2] * 2.0);
        for (let dx = -1; dx <= 1; dx++) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dz = -1; dz <= 1; dz++) {
              const bucket = voxBuckets.get(`${bx + dx},${by + dy},${bz + dz}`);
              if (bucket) {
                for (let k = 0; k < bucket.length; k++) {
                  const prev = bucket[k].hkl_cont;
                  if (Math.hypot(hc[0] - prev[0], hc[1] - prev[1], hc[2] - prev[2]) < 0.44) {
                    return;
                  }
                }
              }
            }
          }
        }
        const key = `${bx},${by},${bz}`;
        let lst = voxBuckets.get(key);
        if (!lst) {
          lst = [];
          voxBuckets.set(key, lst);
        }
        lst.push(rec);
        allRecords.push(rec);
      }

      // Always prefer canonical full-sphere Whittaker-Shannon FFT records when present so
      // 2D detector Morse rankings and d_M values are 100% invariant to 3D ROI center/mode.
      let loadedCanonicalFullSphere = false;
      if (nd.detector_morse_b64) {
        const raw = decodeBase64Float32(nd.detector_morse_b64);
        const nRows = Math.floor(raw.length / 15);
        if (nRows > 0) loadedCanonicalFullSphere = true;
        for (let i = 0; i < nRows; i++) {
          const o = i * 15;
          addRecordIfUnique({
            hkl_cont: [raw[o], raw[o + 1], raw[o + 2]],
            re_val: raw[o + 3],
            im_val: raw[o + 4],
            prec_h: [raw[o + 5], raw[o + 6], raw[o + 7], raw[o + 8], raw[o + 9], raw[o + 10]],
            axis_g: [raw[o + 11], raw[o + 12], raw[o + 13]],
            aspect: Math.max(1.0, raw[o + 14] || 1.0),
          });
        }
      }

      if (!loadedCanonicalFullSphere && Array.isArray(roiMorseList)) {
        for (let i = 0; i < roiMorseList.length; i++) {
          const m = roiMorseList[i];
          if (!m || !Array.isArray(m.hkl_cont) || m.hkl_cont.length !== 3) continue;
          const ph = Array.isArray(m.prec_h) && m.prec_h.length === 6
            ? m.prec_h
            : [6.0, 6.0, 6.0, 0.0, 0.0, 0.0];
          addRecordIfUnique({
            hkl_cont: [Number(m.hkl_cont[0]) || 0, Number(m.hkl_cont[1]) || 0, Number(m.hkl_cont[2]) || 0],
            re_val: Number(m.re_val) || 0.0,
            im_val: Number(m.im_val) || 0.0,
            prec_h: ph,
            axis_g: Array.isArray(m.axis_g) && m.axis_g.length === 3 ? m.axis_g : [0.0, 0.0, 1.0],
            aspect: Math.max(1.0, Number(m.aspect) || 1.0),
          });
        }
      }

      const maxCap = 3.60;
      const maxCap2 = maxCap * maxCap;
      for (let idx = 0; idx < allRecords.length; idx++) {
        const rec = allRecords[idx];
        const hc0 = rec.hkl_cont[0], hc1 = rec.hkl_cont[1], hc2 = rec.hkl_cont[2];
        const ph = rec.prec_h;
        const phh = Number(ph[0]) || 0.0;
        const pkk = Number(ph[1]) || 0.0;
        const pll = Number(ph[2]) || 0.0;
        const phk = Number(ph[3]) || 0.0;
        const phl = Number(ph[4]) || 0.0;
        const pkl = Number(ph[5]) || 0.0;
        if (!(phh > 1e-9 && pkk > 1e-9 && pll > 1e-9)) continue;

        const c00 = pkk * pll - pkl * pkl;
        const c11 = phh * pll - phl * phl;
        const c22 = phh * pkk - phk * phk;
        const det = phh * c00 - phk * (phk * pll - pkl * phl) + phl * (phk * pkl - pkk * phl);
        let rh = 2, rk = 2, rl = 2;
        if (det > 1e-12 && c00 > 0.0 && c11 > 0.0 && c22 > 0.0) {
          rh = Math.max(1, Math.min(5, Math.ceil(maxCap * Math.sqrt(c00 / det))));
          rk = Math.max(1, Math.min(5, Math.ceil(maxCap * Math.sqrt(c11 / det))));
          rl = Math.max(1, Math.min(5, Math.ceil(maxCap * Math.sqrt(c22 / det))));
        }
        const hRound = Math.round(hc0);
        const kRound = Math.round(hc1);
        const lRound = Math.round(hc2);
        for (let ih = hRound - rh; ih <= hRound + rh; ih++) {
          const dh = ih - hc0;
          for (let ik = kRound - rk; ik <= kRound + rk; ik++) {
            const dk = ik - hc1;
            for (let il = lRound - rl; il <= lRound + rl; il++) {
              const dl = il - hc2;
              const d2 = (
                phh * dh * dh +
                pkk * dk * dk +
                pll * dl * dl +
                2.0 * (phk * dh * dk + phl * dh * dl + pkl * dk * dl)
              );
              if (d2 >= -1e-7 && d2 <= maxCap2) {
                const dMahal = Math.sqrt(Math.max(0.0, d2));
                const hklKey = `${ih},${ik},${il}`;
                let arr = hklMap.get(hklKey);
                if (!arr) {
                  arr = [];
                  hklMap.set(hklKey, arr);
                  allHkls.push([ih, ik, il]);
                }
                arr.push({
                  morse: rec,
                  dMahal,
                  hkl: [ih, ik, il],
                  friedelKey: `${-ih},${-ik},${-il}`,
                });
              }
            }
          }
        }
      }
      for (const arr of hklMap.values()) {
        if (arr.length > 1) {
          arr.sort((a, b) => (a.dMahal - b.dMahal) || (Math.abs(b.morse.re_val) - Math.abs(a.morse.re_val)));
        }
      }
      detectorMorseMap = hklMap;
      detectorMorseRecords = allRecords;
      detectorMorseHkls = allHkls;
    }

    function ensureDecodedMeshes() {
      if (!nodalData || !nodalData.has_phases) {
        decodedMeshes = { re: null, im: null, reBrick: null, antiPos: null, antiNeg: null, vortex: null, morsePos: null, morseNeg: null, morseList: [] };
        antiMeshCacheSig = "";
        morseMeshCacheSig = "";
        detectorMorseMap = new Map();
        detectorMorseRecords = [];
        detectorMorseHkls = [];
        screenMorseHitsDet = [];
        lastDetectorMorseSummary = null;
        decodedCacheSig = "";
        roiQuantileCacheSig = "";
        roiSortedAbsRe = new Float32Array(0);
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
      const mList = Array.isArray(nodalData.morse_maxima) ? nodalData.morse_maxima : [];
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
        mList.length,
        nodalData.detector_morse_count || 0,
        (nodalData.detector_morse_b64 || "").slice(0, 24),
      ].join("|");
      if (sig === decodedCacheSig) return decodedMeshes;
      decodedCacheSig = sig;
      antiMeshCacheSig = "";
      roiQuantileCacheSig = "";
      const initSigma = Math.max(0.10, Math.min(3.0, Number(deps.state && deps.state.morseMahalSigma) || 1.0));
      morseMeshCacheSig = `${decodedCacheSig}|${initSigma.toFixed(4)}`;
      const posCaps = [];
      const negCaps = [];
      for (let i = 0; i < mList.length; i++) {
        if ((Number(mList[i].re_val) || 0.0) >= 0.0) posCaps.push(mList[i]);
        else negCaps.push(mList[i]);
      }
      decodedMeshes = {
        re: decodeSingleMesh(reM),
        im: decodeSingleMesh(imM),
        reBrick: decodeReBrickVolume(nodalData),
        antiPos: null,
        antiNeg: null,
        vortex: decodeVortexRibbonGeometry(vList),
        morsePos: buildMorseEllipsoidMesh(posCaps, initSigma),
        morseNeg: buildMorseEllipsoidMesh(negCaps, initSigma),
        morseList: mList,
      };
      buildDetectorMorseIndex(nodalData, mList);
      uploadGlMeshes();
      last3DRenderSig = "";
      return decodedMeshes;
    }

    function ensureMorseEllipsoidSigma(sigmaVal) {
      const sig = Math.max(0.15, Math.min(3.5, Number(sigmaVal) || 1.0));
      const key = `${decodedCacheSig}|${sig.toFixed(4)}`;
      if (key === morseMeshCacheSig) return;
      morseMeshCacheSig = key;
      const pairs = [
        [decodedMeshes.morsePos, "morsePos"],
        [decodedMeshes.morseNeg, "morseNeg"],
      ];
      for (let p = 0; p < 2; p++) {
        const mesh = pairs[p][0];
        const bufKey = pairs[p][1];
        if (!mesh || !mesh.nVerts || !mesh.centers || !mesh.offsets1Sigma) continue;
        const cArr = mesh.centers;
        const oArr = mesh.offsets1Sigma;
        const vArr = mesh.verts;
        const n3 = vArr.length;
        for (let i = 0; i < n3; i++) {
          vArr[i] = cArr[i] + sig * oArr[i];
        }
        mesh.appliedSigma = sig;
        if (gl && glProg && glBufs[bufKey] && glBufs[bufKey].vbo) {
          gl.bindBuffer(gl.ARRAY_BUFFER, glBufs[bufKey].vbo);
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, vArr);
        }
      }
    }

    function ensureAntinode3DMeshes(aStats) {
      const rb = decodedMeshes.reBrick;
      if (!rb) return;
      const pct = Number(aStats && aStats.pct) || 0.0;
      const floorLevel = Math.max(1e-6, (rb.maxAbs || 1.0) * 1e-3);
      let mcLevel = pct <= 0.0 ? floorLevel : Math.max(floorLevel, Number(aStats.tau) || 0.0);
      const gMax = Number(aStats && aStats.gridMaxAbs) || 0.0;
      if (pct > 0.0 && gMax > 0.0 && (Number(aStats && aStats.activeMorseCount) || 0) > 0 && mcLevel > gMax * 0.992) {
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

    function resolveGlobalAntinodeTau(pct) {
      if (!nodalData || !nodalData.has_phases) {
        return { pct, tau: 0.0, globalMaxAbs: 1.0 };
      }
      const qArr = (Array.isArray(nodalData.detector_antinode_quantiles) && nodalData.detector_antinode_quantiles.length > 1)
        ? nodalData.detector_antinode_quantiles
        : (Array.isArray(nodalData.antinode_quantiles) ? nodalData.antinode_quantiles : []);
      const qTail = (Array.isArray(nodalData.detector_antinode_tail_quantiles) && nodalData.detector_antinode_tail_quantiles.length > 1)
        ? nodalData.detector_antinode_tail_quantiles
        : ((Array.isArray(nodalData.antinode_tail_quantiles) && nodalData.antinode_tail_quantiles.length > 1)
            ? nodalData.antinode_tail_quantiles
            : null);
      const qApex = (Array.isArray(nodalData.detector_antinode_apex_quantiles) && nodalData.detector_antinode_apex_quantiles.length > 1)
        ? nodalData.detector_antinode_apex_quantiles
        : ((Array.isArray(nodalData.antinode_apex_quantiles) && nodalData.antinode_apex_quantiles.length > 1)
            ? nodalData.antinode_apex_quantiles
            : null);
      const qLogTail = (Array.isArray(nodalData.detector_antinode_log_tail_quantiles) && nodalData.detector_antinode_log_tail_quantiles.length > 1)
        ? nodalData.detector_antinode_log_tail_quantiles
        : ((Array.isArray(nodalData.antinode_log_tail_quantiles) && nodalData.antinode_log_tail_quantiles.length > 1)
            ? nodalData.antinode_log_tail_quantiles
            : null);

      let globalMax = qArr.length > 0 ? Math.max(0.0, Number(qArr[qArr.length - 1]) || 0.0) : 0.0;
      if (qTail) globalMax = Math.max(globalMax, Number(qTail[qTail.length - 1]) || 0.0);
      if (qApex) globalMax = Math.max(globalMax, Number(qApex[qApex.length - 1]) || 0.0);
      if (qLogTail) globalMax = Math.max(globalMax, Number(qLogTail[qLogTail.length - 1]) || 0.0);
      for (let i = 0; i < detectorMorseRecords.length; i++) {
        const av = Math.abs(Number(detectorMorseRecords[i].re_val) || 0.0);
        if (av > globalMax) globalMax = av;
      }
      const mList = decodedMeshes.morseList || [];
      for (let i = 0; i < mList.length; i++) {
        const av = Math.abs(Number(mList[i].re_val) || 0.0);
        if (av > globalMax) globalMax = av;
      }

      function interpTable(tbl, u01, capAtGlobalMax) {
        const fIdx = Math.max(0.0, Math.min(1.0, u01)) * (tbl.length - 1);
        const i0 = Math.floor(fIdx);
        const i1 = Math.min(tbl.length - 1, i0 + 1);
        const frac = fIdx - i0;
        const v0 = Math.max(0.0, Number(tbl[i0]) || 0.0);
        const v1 = (capAtGlobalMax && i1 === tbl.length - 1) ? globalMax : Math.max(0.0, Number(tbl[i1]) || 0.0);
        return Math.min(globalMax * 0.9995, v0 * (1.0 - frac) + v1 * frac);
      }

      let tau = 0.0;
      if (pct > 0.0) {
        const tailQ = Math.max(0.0, 1.0 - pct);
        if (tailQ <= 1e-7 && globalMax > 0.0) {
          tau = globalMax * 0.9995;
        } else if (pct >= 0.90 && qLogTail && qLogTail.length > 1) {
          const kMax = qLogTail.length >= 250 ? 6.0 : 5.0;
          const qMinTbl = Math.pow(10.0, -kMax);
          if (tailQ >= qMinTbl) {
            const kDecade = -Math.log10(tailQ); // [1.0, kMax]
            tau = interpTable(qLogTail, (kDecade - 1.0) / (kMax - 1.0), false);
          } else {
            const vMin = Math.min(globalMax * 0.9995, Math.max(0.0, Number(qLogTail[qLogTail.length - 1]) || 0.0));
            const alpha = tailQ / qMinTbl;
            tau = vMin * alpha + (globalMax * 0.9995) * (1.0 - alpha);
          }
        } else if (pct >= 0.99995 && globalMax > 0.0) {
          tau = globalMax * 0.9995;
        } else if (pct >= 0.99 && qApex && qApex.length > 1) {
          tau = interpTable(qApex, (pct - 0.99) / 0.01, true);
        } else if (pct >= 0.90 && qTail && qTail.length > 1) {
          tau = interpTable(qTail, (pct - 0.90) / 0.10, true);
        } else if (qArr.length > 1) {
          tau = interpTable(qArr, pct, true);
        } else if (globalMax > 0.0) {
          tau = globalMax * Math.min(0.9995, pct);
        }
      }
      return { pct, tau, globalMaxAbs: Math.max(globalMax, 1e-6) };
    }

    function resolveDetectorMorseThreshold() {
      ensureDecodedMeshes();
      const rawPct = Number(deps.state && deps.state.antinodePercentile);
      const pct = Math.max(0.0, Math.min(1.0, Number.isFinite(rawPct) ? rawPct : 0.9995));
      const rawSig = Number(deps.state && deps.state.morseMahalSigma);
      const maxMahal = Math.max(0.15, Math.min(3.5, Number.isFinite(rawSig) ? rawSig : 1.0));
      const gTh = resolveGlobalAntinodeTau(pct);
      return { pct, tau: gTh.tau, maxMahal };
    }

    function getActiveMorseMatchMap(preThresh) {
      if (!nodalData || !nodalData.has_phases) return new Map();
      ensureDecodedMeshes();
      const th = preThresh || resolveDetectorMorseThreshold();
      const sig = `${dataSeq}|${th.tau.toFixed(6)}|${th.maxMahal.toFixed(4)}`;
      if (sig === activeMorseMapCacheSig) return activeMorseMapCache;
      const mp = new Map();
      detectorMorseMap.forEach((arr, hk) => {
        for (let i = 0; i < arr.length; i++) {
          const cand = arr[i];
          if (cand.dMahal <= th.maxMahal + 1e-7 && Math.abs(cand.morse.re_val) >= th.tau - 1e-7) {
            mp.set(hk, cand);
            break;
          }
        }
      });
      activeMorseMapCacheSig = sig;
      activeMorseMapCache = mp;
      return mp;
    }

    function getPeakMorseMatch(hkl, preThresh) {
      if (!nodalData || !nodalData.has_phases || !Array.isArray(hkl) || hkl.length !== 3) {
        return null;
      }
      ensureDecodedMeshes();
      const arr = detectorMorseMap.get(`${hkl[0]},${hkl[1]},${hkl[2]}`);
      if (!arr || arr.length === 0) return null;
      const th = preThresh || resolveDetectorMorseThreshold();
      for (let i = 0; i < arr.length; i++) {
        const cand = arr[i];
        if (cand.dMahal <= th.maxMahal + 1e-7 && Math.abs(cand.morse.re_val) >= th.tau - 1e-7) {
          return cand;
        }
      }
      return null;
    }

    function resolveAntinodeThreshold(liveRoi) {
      ensureDecodedMeshes();
      const rawPct = Number(deps.state && deps.state.antinodePercentile);
      const pct = Math.max(0.0, Math.min(1.0, Number.isFinite(rawPct) ? rawPct : 0.999));
      if (!nodalData || !nodalData.has_phases) {
        return { pct, tau: 0.0, maxAbs: 1.0, gridMaxAbs: 1.0, activeMorseCount: 0 };
      }
      const gTh = resolveGlobalAntinodeTau(pct);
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

      let activeMorseCount = 0;
      const mList = decodedMeshes.morseList || [];
      for (let i = 0; i < mList.length; i++) {
        const mp = mList[i].pos_g || mList[i].g_vec;
        if (!mp || !pointInsideLiveRoi(mp, liveRoi)) continue;
        if (Math.abs(Number(mList[i].re_val) || 0.0) >= tau - 1e-7) activeMorseCount++;
      }
      return { pct, tau, maxAbs: roiMaxAbsRe, gridMaxAbs: roiGridMaxAbsRe, activeMorseCount };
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
      disposeGlMesh(glBufs.morsePos);
      disposeGlMesh(glBufs.morseNeg);
      glBufs.re = decodedMeshes.re ? uploadGlSingleMesh(decodedMeshes.re) : null;
      glBufs.im = decodedMeshes.im ? uploadGlSingleMesh(decodedMeshes.im) : null;
      glBufs.antiPos = (decodedMeshes.antiPos && decodedMeshes.antiPos.nTris > 0) ? uploadGlSingleMesh(decodedMeshes.antiPos) : null;
      glBufs.antiNeg = (decodedMeshes.antiNeg && decodedMeshes.antiNeg.nTris > 0) ? uploadGlSingleMesh(decodedMeshes.antiNeg) : null;
      glBufs.vortex = decodedMeshes.vortex ? uploadGlVortexRibbon(decodedMeshes.vortex) : null;
      glBufs.morsePos = decodedMeshes.morsePos ? uploadGlSingleMesh(decodedMeshes.morsePos) : null;
      glBufs.morseNeg = decodedMeshes.morseNeg ? uploadGlSingleMesh(decodedMeshes.morseNeg) : null;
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
      const morseOn = Boolean(st.showMorseCapsules);
      const curSigma = Math.max(0.15, Math.min(3.5, Number(st.morseMahalSigma ?? 1.0) || 1.0));
      const glCtx = initWebGLOverlay();
      if (antinodeOn && decodedMeshes.reBrick) {
        ensureAntinode3DMeshes(aStats);
      }
      if (morseOn) {
        ensureMorseEllipsoidSigma(curSigma);
      }
      const hasRe = st.showNodalSurfacesRe && decodedMeshes.re && decodedMeshes.re.nTris > 0;
      const hasIm = st.showNodalSurfacesIm && decodedMeshes.im && decodedMeshes.im.nTris > 0;
      const hasAnti3D = antinodeOn && Boolean(
        (decodedMeshes.antiPos && decodedMeshes.antiPos.nTris > 0) ||
        (decodedMeshes.antiNeg && decodedMeshes.antiNeg.nTris > 0)
      );
      const hasLegacyImAnti = antinodeOn && !decodedMeshes.reBrick && decodedMeshes.im && decodedMeshes.im.nTris > 0;
      const hasVor = st.showPhaseVortices && decodedMeshes.vortex && decodedMeshes.vortex.nSegs > 0;
      const hasMorse = morseOn && (
        (decodedMeshes.morsePos && decodedMeshes.morsePos.nTris > 0) ||
        (decodedMeshes.morseNeg && decodedMeshes.morseNeg.nTris > 0)
      );
      if (!hasRe && !hasIm && !hasAnti3D && !hasLegacyImAnti && !hasVor && !hasMorse) return;

      const tau = aStats.tau;
      const maxAbs = aStats.maxAbs;
      const surfAlpha = Math.max(0.12, Math.min(0.92, Number(st.nodalSurfaceAlpha) || 0.56));
      const camP = compute3DCamParams(center, invScale);
      if (glCtx && glProg && (glBufs.re || glBufs.im || glBufs.antiPos || glBufs.antiNeg || glBufs.vortex || glBufs.morsePos || glBufs.morseNeg)) {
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

        // Clear surface depth buffer so translucent Re=0 / Im=0 sheets never occlude 1D vortices or 3D Morse capsules,
        // while keeping hardware depth testing active between vortex filaments and 3D Morse capsules!
        const needForegroundClear = (hasVor && glVortexProg && glBufs.vortex) || (hasMorse && (glBufs.morsePos || glBufs.morseNeg));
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

        if (hasMorse && (glBufs.morsePos || glBufs.morseNeg)) {
          bindProgCommonUniforms();
          if (glBufs.morsePos) drawPass(glBufs.morsePos, [1.00, 0.76, 0.16, 0.62], glCtx.FRONT, false, 2.0);
          if (glBufs.morseNeg) drawPass(glBufs.morseNeg, [0.85, 0.42, 1.00, 0.62], glCtx.FRONT, false, 2.0);
          if (glBufs.morsePos) drawPass(glBufs.morsePos, [1.00, 0.76, 0.16, 0.90], glCtx.BACK, true, 2.0);
          if (glBufs.morseNeg) drawPass(glBufs.morseNeg, [0.85, 0.42, 1.00, 0.90], glCtx.BACK, true, 2.0);
          glCtx.disableVertexAttribArray(glProg.aPos);
          glCtx.disableVertexAttribArray(glProg.aNorm);
          if (glProg.aScalar >= 0) glCtx.disableVertexAttribArray(glProg.aScalar);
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
      if (hasMorse) {
        const mList = decodedMeshes.morseList || [];
        for (let mi = 0; mi < mList.length; mi++) {
          const mc = mList[mi];
          const reVal = Number(mc.re_val) || 0.0;
          if (Math.abs(reVal) < tau) continue;
          const pos = mc.pos_g || mc.g_vec;
          if (!pos || !pointInsideLiveRoi(pos, liveRoi)) continue;
          const pM = projectPoint3D(pos, Rtot, center, invScale, cx, cy, Rpx, zoom);
          if (!pM[4]) continue;
          const tri = resolveMorseTriaxialG(mc);
          const axes3 = [
            [curSigma * tri.s0 * tri.v0[0], curSigma * tri.s0 * tri.v0[1], curSigma * tri.s0 * tri.v0[2]],
            [curSigma * tri.s1 * tri.v1[0], curSigma * tri.s1 * tri.v1[1], curSigma * tri.s1 * tri.v1[2]],
            [curSigma * tri.s2 * tri.v2[0], curSigma * tri.s2 * tri.v2[1], curSigma * tri.s2 * tri.v2[2]],
          ];
          let sxx = 0.0, sxy = 0.0, syy = 0.0;
          for (let k = 0; k < 3; k++) {
            const ak = axes3[k];
            const pK = projectPoint3D([pos[0] + ak[0], pos[1] + ak[1], pos[2] + ak[2]], Rtot, center, invScale, cx, cy, Rpx, zoom);
            const jx = pK[0] - pM[0];
            const jy = pK[1] - pM[1];
            sxx += jx * jx;
            sxy += jx * jy;
            syy += jy * jy;
          }
          const halfTr = 0.5 * (sxx + syy);
          const disc = Math.hypot(0.5 * (sxx - syy), sxy);
          const rMaj = Math.max(3.0, Math.min(48.0, Math.sqrt(Math.max(0.0, halfTr + disc))));
          const rMin = Math.max(2.4, Math.min(rMaj, Math.sqrt(Math.max(0.0, halfTr - disc))));
          const theta = 0.5 * Math.atan2(2.0 * sxy, sxx - syy);
          fgItems.push({ kind: "ellipsoid", z: pM[2], cx: pM[0], cy: pM[1], rMaj, rMin, theta, isPos: reVal >= 0.0 });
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
        if (it.kind === "seg") {
          ctx.beginPath();
          ctx.moveTo(it.p0[0], it.p0[1]);
          ctx.lineTo(it.p1[0], it.p1[1]);
          ctx.strokeStyle = "rgba(7, 9, 19, 0.88)";
          ctx.lineWidth = isExp ? 4.4 : 3.4;
          ctx.stroke();
          ctx.strokeStyle = "#fde047";
          ctx.lineWidth = isExp ? 2.4 : 1.8;
          ctx.stroke();
        } else {
          ctx.beginPath();
          traceEllipsePath(ctx, it.cx, it.cy, it.rMaj, it.rMin, it.theta);
          ctx.closePath();
          ctx.fillStyle = it.isPos ? "rgba(245, 158, 11, 0.28)" : "rgba(192, 132, 252, 0.28)";
          ctx.fill();
        }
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
      const hovMorsePos = hoveredMorseObj ? (hoveredMorseObj.pos_g || hoveredMorseObj.g_vec) : null;
      const hovMorseKey = Array.isArray(hovMorsePos) ? hovMorsePos.join(",") : "";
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
        st.showMorseCapsules ? 1 : 0,
        Number(st.antinodePercentile ?? 0.999).toFixed(6),
        Number(st.morseMahalSigma ?? 1.0).toFixed(3),
        hovMorseKey,
        roiRingHovered ? 1 : 0,
        roiResizeHoverArmed ? 1 : 0,
        roiResizeSelected ? 1 : 0,
        roiResizeDragging ? 1 : 0,
        morseRingHovered ? 1 : 0,
        morseResizeHoverArmed ? 1 : 0,
        morseResizeSelected ? 1 : 0,
        morseResizeDragging ? 1 : 0,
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
        : { pct: 0.9625, tau: 0.0, maxAbs: 1.0, activeMorseCount: 0 };
      const morseThresh3D = (nodalData && nodalData.has_phases && st.showMorseCapsules)
        ? resolveDetectorMorseThreshold()
        : null;
      const activeMorseMap3D = morseThresh3D ? getActiveMorseMatchMap(morseThresh3D) : null;
      const hasActiveMorse3D = Boolean(activeMorseMap3D && activeMorseMap3D.size > 0);

      lastMorse3DSummary = { total: 0, inView: 0, byKey: {} };
      const morseInViewByLookupKey = new Map();
      const isInViewFn = typeof deps.isMorsePeakInView3D === "function" ? deps.isMorsePeakInView3D : null;
      const evalMorseInView = (gx, gy, gz, hkKey, isFriedel) => {
        const lk = `${isFriedel ? "-" : "+"}:${hkKey}`;
        const cached = morseInViewByLookupKey.get(lk);
        if (cached !== undefined) return cached;
        const inV = Boolean(isInViewFn ? isInViewFn([gx, gy, gz], hkKey, isFriedel) : false);
        morseInViewByLookupKey.set(lk, inV);
        return inV;
      };

      screenPeakHits3D = [];
      const backSpotList = [];
      const frontSpotList = [];
      if (ub) {
        const showOrdinaryPeaks = st.showBraggPeaks !== false;
        const drawList = [];
        const emittedPeakSet = new Set();
        const emittedMorseKeys = new Set();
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

        // Record active Morse summary over reflections valid in the active resolution/wavelength pool
        if (hasActiveMorse3D) {
          activeMorseMap3D.forEach((mHit, hk) => {
            let p = getPeakForKey(hk);
            let isFr = false;
            if (!p && st.showWulffFriedel && mHit.friedelKey) {
              p = getPeakForKey(mHit.friedelKey);
              isFr = Boolean(p);
            }
            if (!p || !Array.isArray(p.hkl) || p.hkl.length !== 3) return;
            const sgn = isFr ? -1.0 : 1.0;
            const gx = sgn * (ub[0][0] * p.hkl[0] + ub[0][1] * p.hkl[1] + ub[0][2] * p.hkl[2]);
            const gy = sgn * (ub[1][0] * p.hkl[0] + ub[1][1] * p.hkl[1] + ub[1][2] * p.hkl[2]);
            const gz = sgn * (ub[2][0] * p.hkl[0] + ub[2][1] * p.hkl[1] + ub[2][2] * p.hkl[2]);
            const inV = evalMorseInView(gx, gy, gz, hk, isFr);
            lastMorse3DSummary.total += 1;
            if (inV) lastMorse3DSummary.inView += 1;
            lastMorse3DSummary.byKey[hk] = inV;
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
        const sLoLod = (isExp ? 0.0148 : 0.029) * Math.max(260.0, Math.min(w, h));
        const sHiLod = sLoLod * 1.55;
        const invSpanLod = 1.0 / (sHiLod - sLoLod);
        const tryPushSpot = (p, gx, gy, gz, isFocus, isFriedel, inRoi, mHit, hkKey, shellScalePx = 0.0, mustKeep = true) => {
          const dx = (gx - c0) * invScale;
          const dy = (gy - c1) * invScale;
          const dz = (gz - c2) * invScale;
          const pz = r20 * dx + r21 * dy + r22 * dz;
          const eyeDist = camD - pz;
          if (eyeDist < 0.28) return false;
          const px = r00 * dx + r01 * dy + r02 * dz;
          const py = r10 * dx + r11 * dy + r12 * dz;
          let lodFade = 1.0;
          if (!mustKeep && shellScalePx > 0.0) {
            const rEye = Math.hypot(px, py, eyeDist);
            const roiBoost = (hasRoi && inRoi) ? 1.28 : 1.0;
            const d2dPx = shellScalePx * (camKD / Math.max(0.28, rEye)) * roiBoost;
            if (d2dPx <= sLoLod) return false;
            if (d2dPx < sHiLod) {
              const t01 = (d2dPx - sLoLod) * invSpanLod;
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
          const morseInView = mHit ? evalMorseInView(gx, gy, gz, hkKey, isFriedel) : false;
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
            mHit,
            morseInView,
          });
          return true;
        };

        if (showOrdinaryPeaks) {
          const peaks = (typeof deps.getRecip3DPeakPool === "function")
            ? (deps.getRecip3DPeakPool() || [])
            : ((deps.getWulffVisiblePool(w, h) || {}).visiblePeaks || []);
          const lodInfo = (typeof deps.getRecip3DLodInfo === "function") ? deps.getRecip3DLodInfo() : null;
          const hasLatticeLod = Boolean(lodInfo && lodInfo.order && lodInfo.order.length === peaks.length);
          const gMaxPool = (hasLatticeLod && lodInfo.maxGMag > 1e-6)
            ? lodInfo.maxGMag
            : (1.0 / Math.max(0.25, Number(st.dMin) || 1.5));
          // Perspective-guided smooth Bravais sublattice LOD:
          // - Base crystal skeleton (coarsest ~180–260 reflections) stays at lodFade = 1 across 100% of the sphere.
          // - Each finer Bravais sublattice shell evaluates its local perspective 2D projected spacing
          //   d2dPx = (sqrt(pi) * sphereRadPx0 / sqrt(N_shell)) * (camKD / rEye), so foreground (near-camera)
          //   lattice planes smoothly fade in first and sweep continuously to the far side as you zoom in!
          const sphereRadPx0 = Rpx * zoom * (gMaxPool * invScale);
          const pairedRatio = hasLatticeLod ? (lodInfo.pairedRatio || 0.0) : 0.0;
          const friedelMult = st.showWulffFriedel ? Math.max(1.0, 2.0 - pairedRatio) : 1.0;
          const baseMinCount = Math.round((isExp ? 220 : 160) / friedelMult);
          const cMag = Math.hypot(c0, c1, c2);
          const minEyeDist = Math.max(0.28, camD - (gMaxPool + cMag) * invScale);
          const maxPerspEye = (camKD / minEyeDist) * (hasRoi ? 1.28 : 1.0);
          const sqrtPiOverFr = Math.sqrt(Math.PI / friedelMult);

          const emitPeakByIdx = (idx, shellScalePx) => {
            const p = peaks[idx];
            if (!p || emittedPeakSet.has(p) || !Array.isArray(p.hkl) || p.hkl.length !== 3) return;
            const hk = p._hklKey || `${p.hkl[0]},${p.hkl[1]},${p.hkl[2]}`;
            const mHit = hasActiveMorse3D ? (activeMorseMap3D.get(hk) || null) : null;
            const isFocus = deps.isSameReflection(p, st.selectedPeakObj) || deps.isSameReflection(p, st.hoveredPeakObj);
            const inHornPriority = p._inEwaldHorn === true && st.goniometerLocked === false;
            const mustKeep = Boolean(mHit || isFocus || inHornPriority);

            const gx = hasLatticeLod ? lodInfo.gx[idx] : (ub[0][0] * p.hkl[0] + ub[0][1] * p.hkl[1] + ub[0][2] * p.hkl[2]);
            const gy = hasLatticeLod ? lodInfo.gy[idx] : (ub[1][0] * p.hkl[0] + ub[1][1] * p.hkl[1] + ub[1][2] * p.hkl[2]);
            const gz = hasLatticeLod ? lodInfo.gz[idx] : (ub[2][0] * p.hkl[0] + ub[2][1] * p.hkl[1] + ub[2][2] * p.hkl[2]);
            const inRoi = isInsideRoiFast(gx, gy, gz);
            let emittedDirect = false;
            if (tryPushSpot(p, gx, gy, gz, isFocus, false, inRoi, mHit, hk, shellScalePx, mustKeep)) {
              emittedDirect = true;
              if (mHit) emittedMorseKeys.add(hk);
            }

            if (st.showWulffFriedel) {
              // When (-h,-k,-l) is already an explicit reflection in peaks (e.g. All-Peaks / Planning),
              // let its own entry in the same Bravais shell evaluate its own true perspective depth!
              const mIdx = hasLatticeLod && lodInfo.mateIdx ? lodInfo.mateIdx[idx] : -1;
              if (mIdx < 0) {
                const inRoiF = isInsideRoiFast(-gx, -gy, -gz);
                const fKey = p._friedelKey || `${-p.hkl[0]},${-p.hkl[1]},${-p.hkl[2]}`;
                const mHitF = hasActiveMorse3D ? (activeMorseMap3D.get(fKey) || null) : null;
                if (tryPushSpot(p, -gx, -gy, -gz, false, true, inRoiF, mHitF, fKey, shellScalePx, Boolean(mHitF))) {
                  if (mHitF) emittedMorseKeys.add(fKey);
                }
              }
            }
            if (emittedDirect) emittedPeakSet.add(p);
          };

          if (hasLatticeLod && lodInfo.levelEnds && lodInfo.levelEnds.length > 0) {
            const ord = lodInfo.order;
            const ends = lodInfo.levelEnds;
            const invSqrtArr = lodInfo.levelInvSqrtN;
            let baseSkeletonLvl = 0;
            while (baseSkeletonLvl + 1 < ends.length && ends[baseSkeletonLvl] < baseMinCount) {
              baseSkeletonLvl++;
            }
            let stoppedBeforeFull = false;
            let startRank = 0;
            for (let sh = 0; sh < ends.length; sh++) {
              const endRank = ends[sh];
              let shellScalePx = 0.0;
              if (peaks.length > 600 && sh > baseSkeletonLvl) {
                const invSq = invSqrtArr ? invSqrtArr[sh] : (1.0 / Math.sqrt(Math.max(1, endRank)));
                shellScalePx = sqrtPiOverFr * sphereRadPx0 * invSq;
                // O(1) whole-shell culling when even the frontmost crystal nose cannot cross sLoLod
                if (shellScalePx * maxPerspEye <= sLoLod) {
                  stoppedBeforeFull = true;
                  break;
                }
                if (shellScalePx * (camKD / Math.max(0.28, camD + (gMaxPool + cMag) * invScale)) < sHiLod) {
                  stoppedBeforeFull = true;
                }
              }
              for (let r = startRank; r < endRank; r++) {
                emitPeakByIdx(ord[r], shellScalePx);
              }
              startRank = endRank;
            }
            // Ensure active Ewald-horn peaks (during virtual goniometer planning) and focused peaks are always included
            if (stoppedBeforeFull) {
              if (st.goniometerLocked === false) {
                for (let i = 0; i < peaks.length; i++) {
                  const p = peaks[i];
                  if (!p || p._inEwaldHorn !== true) break;
                  emitPeakByIdx(i, 0.0);
                }
              }
              const focusCandidates = [st.selectedPeakObj, st.hoveredPeakObj];
              for (let fc = 0; fc < focusCandidates.length; fc++) {
                const fp = focusCandidates[fc];
                if (!fp || !Array.isArray(fp.hkl) || fp.hkl.length !== 3) continue;
                const matchP = getPeakForKey(`${fp.hkl[0]},${fp.hkl[1]},${fp.hkl[2]}`);
                if (matchP && !emittedPeakSet.has(matchP)) {
                  emittedPeakSet.add(matchP);
                  const hk = matchP._hklKey || `${matchP.hkl[0]},${matchP.hkl[1]},${matchP.hkl[2]}`;
                  const mHit = hasActiveMorse3D ? (activeMorseMap3D.get(hk) || null) : null;
                  if (mHit) emittedMorseKeys.add(hk);
                  const gx = ub[0][0] * matchP.hkl[0] + ub[0][1] * matchP.hkl[1] + ub[0][2] * matchP.hkl[2];
                  const gy = ub[1][0] * matchP.hkl[0] + ub[1][1] * matchP.hkl[1] + ub[1][2] * matchP.hkl[2];
                  const gz = ub[2][0] * matchP.hkl[0] + ub[2][1] * matchP.hkl[1] + ub[2][2] * matchP.hkl[2];
                  tryPushSpot(matchP, gx, gy, gz, true, false, isInsideRoiFast(gx, gy, gz), mHit, hk, 0.0, true);
                }
              }
            }
          } else {
            for (let i = 0; i < peaks.length; i++) {
              emitPeakByIdx(i, 0.0);
            }
          }
        }

        // O(|activeMorse|) inclusion for any active Morse peaks in the valid pool not yet emitted
        // (covers both Peaks-OFF mode and high-rank Morse peaks when zoomed far out)
        if (hasActiveMorse3D) {
          activeMorseMap3D.forEach((mHit, hk) => {
            if (emittedMorseKeys.has(hk)) return;
            let p = getPeakForKey(hk);
            let isFriedel = false;
            if (!p && st.showWulffFriedel && mHit.friedelKey) {
              p = getPeakForKey(mHit.friedelKey);
              isFriedel = Boolean(p);
            }
            if (!p || !Array.isArray(p.hkl) || p.hkl.length !== 3) return;
            emittedMorseKeys.add(hk);
            const sgn = isFriedel ? -1.0 : 1.0;
            const gx = sgn * (ub[0][0] * p.hkl[0] + ub[0][1] * p.hkl[1] + ub[0][2] * p.hkl[2]);
            const gy = sgn * (ub[1][0] * p.hkl[0] + ub[1][1] * p.hkl[1] + ub[1][2] * p.hkl[2]);
            const gz = sgn * (ub[2][0] * p.hkl[0] + ub[2][1] * p.hkl[1] + ub[2][2] * p.hkl[2]);
            const isFocus = !isFriedel && (deps.isSameReflection(p, st.selectedPeakObj) || deps.isSameReflection(p, st.hoveredPeakObj));
            tryPushSpot(p, gx, gy, gz, isFocus, isFriedel, isInsideRoiFast(gx, gy, gz), mHit, hk);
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
          if (it.z < -0.20 && !it.isFocus && !it.mHit && !it.inRoi) {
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
          const mHit = it.mHit;
          const mInView = Boolean(mHit && it.morseInView);
          const outOfHorn = it.p && it.p._inEwaldHorn === false && !mHit;
          const fade = (it.isFocus || mHit) ? 1.0 : (it.lodFade ?? 1.0);
          const rBase = (isExp ? 3.5 : 2.7) * zoomDotScale * Math.max(0.58, Math.min(1.55, it.sc));
          const rawRad = it.isFocus
            ? rBase + 2.4
            : (mInView
                ? rBase * 1.32
                : (mHit ? rBase * 1.06 : (it.isFriedel ? rBase * 0.78 : (outOfHorn ? rBase * 0.76 : rBase))));
          const rad = fade < 0.999 ? rawRad * (0.42 + 0.58 * fade) : rawRad;
          const isPosRe = mHit ? (mHit.morse.re_val >= 0.0) : true;
          // Morse peaks currently on detector panels highlight directly by color:
          // bright yellow (#fde047) for Re >= 0, bright purple (#e879f9) for Re < 0 (no 45° square, no green circle).
          const col = mInView
            ? (isPosRe ? "#fde047" : "#e879f9")
            : deps.getWulffPeakColor(it.p);
          if (mHit) {
            const ringCol = mInView
              ? (isPosRe ? "#fef08a" : "#f0abfc")
              : (isPosRe ? "#b45309" : "#7c3aed");
            // 3D tether from true Morse extremum G* to matched Bragg reflection G_hkl
            if (Array.isArray(mHit.morse.hkl_cont) && mHit.morse.hkl_cont.length === 3) {
              const hc = mHit.morse.hkl_cont;
              const gsx = ub[0][0] * hc[0] + ub[0][1] * hc[1] + ub[0][2] * hc[2];
              const gsy = ub[1][0] * hc[0] + ub[1][1] * hc[1] + ub[1][2] * hc[2];
              const gsz = ub[2][0] * hc[0] + ub[2][1] * hc[1] + ub[2][2] * hc[2];
              const prStar = projectPoint3D([gsx, gsy, gsz], Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
              if (prStar[4] && Math.hypot(prStar[0] - it.x, prStar[1] - it.y) >= 1.5) {
                ctx.beginPath();
                ctx.moveTo(prStar[0], prStar[1]);
                ctx.lineTo(it.x, it.y);
                ctx.globalAlpha = mInView ? 0.96 : 0.78;
                ctx.strokeStyle = "rgba(7, 9, 19, 0.88)";
                ctx.lineWidth = isExp ? 2.6 : 2.1;
                ctx.stroke();
                ctx.strokeStyle = mInView ? col : "#00e5ff";
                ctx.lineWidth = isExp ? 1.35 : 1.05;
                ctx.stroke();
              }
            }

            ctx.beginPath();
            ctx.arc(it.x, it.y, rad + (mInView ? 1.8 : 1.9), 0, Math.PI * 2);
            ctx.strokeStyle = ringCol;
            ctx.globalAlpha = mInView ? 0.98 : 0.76;
            ctx.lineWidth = isExp ? (mInView ? 1.8 : 1.35) : (mInView ? 1.45 : 1.1);
            ctx.stroke();
          }
          const depth01 = Math.max(0.0, Math.min(1.0, 0.5 + 0.5 * (it.z / camParams.zSpan)));
          const baseAlpha = mHit
            ? (mInView ? 1.0 : 0.84)
            : (it.inRoi ? 0.90 : (0.50 + 0.34 * depth01));
          const normalAlpha = outOfHorn ? baseAlpha * 0.28 : baseAlpha;
          ctx.beginPath();
          ctx.arc(it.x, it.y, rad, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.globalAlpha = (it.isFocus ? 1.0 : (it.isFriedel ? 0.36 * normalAlpha : normalAlpha)) * fade;
          ctx.fill();
          if (it.isFocus || mHit || (!outOfHorn && st.goniometerLocked === false) || drawOutlineOnNormalSpots) {
            ctx.lineWidth = it.isFocus ? 1.8 : (mInView ? 1.1 : (outOfHorn ? 0.55 : 0.75));
            ctx.strokeStyle = it.isFocus
              ? "#ffffff"
              : (!outOfHorn && st.goniometerLocked === false && !mHit ? "rgba(254, 240, 138, 0.85)" : "rgba(7, 9, 19, 0.85)");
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

      // 3b. Depth-buffered Two-color 2D Nodal Surfaces (Re=0 Cyan & Im=0 Coral / Antinodes) + 1D Vortices + 3D Morse Ellipsoids
      renderSurfacesAndVortices3D(ctx, w, h, dpr, Rtot, center, invScale, Rpx, zoom, liveRoi, isExp, antinodeStats);

      // Record screen-space 3D Morse ellipsoid silhouettes, draw constant-thickness dashed/solid boundary, & hover callout
      screenMorseHits3D = [];
      const morseResizingNow3D = Boolean(morseResizeSelected || morseResizeHoverArmed || morseResizeDragging);
      if (nodalData && nodalData.has_phases && st.showMorseCapsules && decodedMeshes.morseList) {
        const mList = decodedMeshes.morseList;
        const hitSig = Math.max(0.15, Math.min(3.5, Number(st.morseMahalSigma ?? 1.0) || 1.0));
        for (let mi = 0; mi < mList.length; mi++) {
          const mc = mList[mi];
          const reVal = Number(mc.re_val) || 0.0;
          if (Math.abs(reVal) < antinodeStats.tau - 1e-7) continue;
          const pos = mc.pos_g || mc.g_vec;
          if (!pos || !pointInsideLiveRoi(pos, liveRoi)) continue;
          const prM = projectPoint3D(pos, Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
          if (!prM[4]) continue;
          const tri = resolveMorseTriaxialG(mc);
          let sxx = 0.0, sxy = 0.0, syy = 0.0;
          const axes3 = [
            [hitSig * tri.s0 * tri.v0[0], hitSig * tri.s0 * tri.v0[1], hitSig * tri.s0 * tri.v0[2]],
            [hitSig * tri.s1 * tri.v1[0], hitSig * tri.s1 * tri.v1[1], hitSig * tri.s1 * tri.v1[2]],
            [hitSig * tri.s2 * tri.v2[0], hitSig * tri.s2 * tri.v2[1], hitSig * tri.s2 * tri.v2[2]],
          ];
          for (let k = 0; k < 3; k++) {
            const ak = axes3[k];
            const pK = projectPoint3D([pos[0] + ak[0], pos[1] + ak[1], pos[2] + ak[2]], Rtot, center, invScale, cx, cy, Rpx, zoom, camParams.camDist);
            const jx = pK[0] - prM[0];
            const jy = pK[1] - prM[1];
            sxx += jx * jx;
            sxy += jx * jy;
            syy += jy * jy;
          }
          const halfTr = 0.5 * (sxx + syy);
          const disc = Math.hypot(0.5 * (sxx - syy), sxy);
          const rawMaj = Math.sqrt(Math.max(0.0, halfTr + disc));
          const rawMin = Math.sqrt(Math.max(0.0, halfTr - disc));
          const rMaj1 = Math.max(4.5, rawMaj / hitSig);
          const rMin1 = Math.max(3.6, Math.min(rMaj1, rawMin / hitSig));
          const rMaj = Math.max(2.2, Math.min(96.0, rMaj1 * hitSig));
          const rMin = Math.max(1.8, Math.min(rMaj, rMin1 * hitSig));
          const theta = 0.5 * Math.atan2(2.0 * sxy, sxx - syy);
          screenMorseHits3D.push({
            morse: mc,
            x: prM[0],
            y: prM[1],
            cx: prM[0],
            cy: prM[1],
            rMaj,
            rMin,
            theta,
            cTh: Math.cos(theta),
            sTh: Math.sin(theta),
            r: Math.max(10.0, rMaj + 6.5),
            z: prM[2],
            isPos: reVal >= 0.0,
          });
        }
        screenMorseHits3D.sort((a, b) => a.z - b.z);
        if (screenMorseHits3D.length > 0) {
          ctx.save();
          for (let mi = 0; mi < screenMorseHits3D.length; mi++) {
            const mh = screenMorseHits3D[mi];
            ctx.beginPath();
            traceEllipsePath(ctx, mh.cx, mh.cy, mh.rMaj, mh.rMin, mh.theta);
            ctx.closePath();
            ctx.setLineDash([]);
            ctx.strokeStyle = morseResizingNow3D ? "rgba(7, 9, 19, 0.94)" : "rgba(7, 9, 19, 0.80)";
            ctx.lineWidth = morseResizingNow3D ? 4.2 : 3.0;
            ctx.stroke();

            ctx.beginPath();
            traceEllipsePath(ctx, mh.cx, mh.cy, mh.rMaj, mh.rMin, mh.theta);
            ctx.closePath();
            if (morseResizingNow3D) {
              ctx.setLineDash([]);
              ctx.strokeStyle = mh.isPos ? "#fde047" : "#f0abfc";
              ctx.lineWidth = 2.5;
            } else {
              ctx.setLineDash([5, 3.5]);
              ctx.strokeStyle = mh.isPos ? "rgba(245, 158, 11, 0.92)" : "rgba(192, 132, 252, 0.92)";
              ctx.lineWidth = 1.75;
            }
            ctx.stroke();
          }
          ctx.setLineDash([]);
          if (morseResizingNow3D) {
            const topM = screenMorseHits3D[screenMorseHits3D.length - 1];
            const sigLbl = `Morse dM ≤ ${hitSig.toFixed(2).replace(/0$/, "")}σ`;
            ctx.font = isExp ? "bold 9.5px monospace" : "bold 8px monospace";
            const bw = ctx.measureText(sigLbl).width + 10;
            const bx = Math.min(w - bw - 6, Math.max(6, topM.cx + topM.rMaj + 6));
            const by = Math.max(16, Math.min(h - 8, topM.cy - 4));
            ctx.fillStyle = "rgba(7, 9, 19, 0.92)";
            ctx.strokeStyle = "#fde047";
            ctx.lineWidth = 1.1;
            ctx.beginPath();
            if (typeof ctx.roundRect === "function") ctx.roundRect(bx, by - 10, bw, 14, 3);
            else ctx.rect(bx, by - 10, bw, 14);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = "#fde047";
            ctx.fillText(sigLbl, bx + 5, by);
          }
          ctx.restore();
        }
      }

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
          pills.push({
            txt: `3D Antinodes |Re[${fLbl}]|≥P${pctTxt}`,
            col: "#f59e0b",
          });
        }
        if (st.showPhaseVortices) pills.push({ txt: `1D Vortices (${nVor} in ROI)`, col: "#fde047" });
        if (st.showMorseCapsules) {
          const mahalTxt = Number(st.morseMahalSigma ?? 1.0).toFixed(2).replace(/0$/, "");
          const inViewNote = lastMorse3DSummary.total > 0
            ? ` • ${lastMorse3DSummary.inView}/${lastMorse3DSummary.total} in view`
            : "";
          pills.push({
            txt: `Morse ∇Re=0 (${antinodeStats.activeMorseCount} ellipsoids • dM≤${mahalTxt}σ${inViewNote})`,
            col: lastMorse3DSummary.inView > 0 ? "#fde047" : "#e879f9",
          });
        }
        if (brickFetchInProgress) pills.push({ txt: "Streaming 3D brick…", col: "#94a3b8" });
      } else {
        pills.push({ txt: "3D Reciprocal Lattice (load phased .mtz for Re/Im surfaces & vortices)", col: "#94a3b8" });
      }

      const hovPos3D = hoveredMorseObj ? (hoveredMorseObj.pos_g || hoveredMorseObj.g_vec) : null;
      if (hoveredMorseObj && st.showMorseCapsules && Array.isArray(hovPos3D)) {
        const prH = projectPoint3D(hovPos3D, Rtot, center, invScale, cx, cy, Rpx, zoom);
        if (prH[4]) {
          const reV = Number(hoveredMorseObj.re_val) || 0.0;
          const nh = hoveredMorseObj.nearest_hkl || [0, 0, 0];
          const sgnStr = reV >= 0 ? "+" : "";
          const callout = `∇Re=0 (${sgnStr}${reV.toPrecision(3)}) • near (${nh.join(",")})`;
          ctx.save();
          ctx.beginPath();
          ctx.arc(prH[0], prH[1], isExp ? 9.5 : 7.5, 0, Math.PI * 2);
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.8;
          ctx.stroke();
          ctx.font = isExp ? "bold 10px monospace" : "bold 8.5px monospace";
          const cw = ctx.measureText(callout).width + 10;
          const lx = Math.min(w - cw - 6, Math.max(6, prH[0] + 10));
          const ly = Math.max(18, prH[1] - 8);
          ctx.fillStyle = "rgba(7, 9, 19, 0.90)";
          ctx.strokeStyle = reV >= 0 ? "#f59e0b" : "#c084fc";
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          if (typeof ctx.roundRect === "function") ctx.roundRect(lx, ly - 11, cw, 15, 3);
          else ctx.rect(lx, ly - 11, cw, 15);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = reV >= 0 ? "#fde68a" : "#f5d0fe";
          ctx.fillText(callout, lx + 5, ly);
          ctx.restore();
        }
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

    function findNearestMorse3D(mx, my) {
      let best = null;
      let bestScore = 16.0;
      for (let i = screenMorseHits3D.length - 1; i >= 0; i--) {
        const h = screenMorseHits3D[i];
        const dx = mx - h.cx;
        const dy = my - h.cy;
        const u = dx * h.cTh + dy * h.sTh;
        const v = -dx * h.sTh + dy * h.cTh;
        const normEll = Math.hypot(u / Math.max(1e-4, h.rMaj), v / Math.max(1e-4, h.rMin));
        const dCenter = Math.hypot(dx, dy);
        // Only treat the interior/center inside the boundary band as a click-to-select Morse hit;
        // the boundary rim itself initiates σ-cutoff resizing.
        const effBoundaryR = normEll > 1e-5 ? (dCenter / normEll) : h.rMin;
        const ringErrPx = Math.abs(dCenter - effBoundaryR);
        const onBoundary = dCenter > 2.5 && ringErrPx <= 5.5;
        if (!onBoundary && (normEll <= 0.86 || dCenter <= 4.0) && dCenter < bestScore) {
          bestScore = dCenter;
          best = h.morse;
        }
      }
      return best;
    }

    function setHoveredMorse(mObj) {
      const next = mObj || null;
      if (hoveredMorseObj !== next) {
        hoveredMorseObj = next;
        last3DRenderSig = "";
        return true;
      }
      return false;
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

    function isMorseResizing() {
      return Boolean(morseResizeSelected || morseResizeHoverArmed || morseResizeDragging);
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
        if (morseResizeHoverArmed || morseResizeSelected) {
          morseResizeHoverArmed = false;
          morseResizeSelected = false;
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
      if (next && (morseResizeSelected || morseResizeHoverArmed)) {
        morseResizeSelected = false;
        morseResizeHoverArmed = false;
        changed = true;
      }
      if (changed) last3DRenderSig = "";
      return changed;
    }

    function setRoiResizeDragging(on) {
      const next = Boolean(on);
      let changed = false;
      if (next) {
        if (!roiResizeHoverArmed) { roiResizeHoverArmed = true; changed = true; }
        if (morseResizeSelected || morseResizeHoverArmed) {
          morseResizeSelected = false;
          morseResizeHoverArmed = false;
          changed = true;
        }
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

    function _hitTestEllipseList(list, mx, my) {
      if (!Array.isArray(list) || list.length === 0) return null;
      const activeNow = isMorseResizing();
      const tol = activeNow ? 8.5 : 6.5;
      let bestRing = null;
      let bestRingErr = 1e9;
      let anyInside = null;
      for (let i = list.length - 1; i >= 0; i--) {
        const h = list[i];
        const dx = mx - h.cx;
        const dy = my - h.cy;
        const dCenter = Math.hypot(dx, dy);
        const rMaj = Math.max(3.5, h.rMaj);
        const rMin = Math.max(3.0, h.rMin);
        const u = dx * h.cTh + dy * h.sTh;
        const v = -dx * h.sTh + dy * h.cTh;
        const normEll = Math.hypot(u / rMaj, v / rMin);
        const effBoundaryR = normEll > 1e-5 ? (dCenter / normEll) : rMin;
        const ringErr = Math.abs(dCenter - effBoundaryR);
        const insideShape = dCenter <= effBoundaryR + tol;
        if (insideShape && !anyInside) {
          anyInside = {
            hitRing: false,
            insideShape: true,
            ringErr,
            cx: h.cx,
            cy: h.cy,
            rMaj,
            rMin,
            cTh: h.cTh,
            sTh: h.sTh,
            morse: h.morse,
            cursor: twoTriangleResizeCursor(dx, dy),
          };
        }
        if (dCenter > 2.5 && ringErr <= tol && ringErr < bestRingErr) {
          bestRingErr = ringErr;
          bestRing = {
            hitRing: true,
            insideShape: true,
            ringErr,
            cx: h.cx,
            cy: h.cy,
            rMaj,
            rMin,
            cTh: h.cTh,
            sTh: h.sTh,
            morse: h.morse,
            cursor: twoTriangleResizeCursor(dx, dy),
          };
        }
      }
      return bestRing || anyInside;
    }

    function hitTestMorse3D(mx, my) {
      if (!deps.state || !deps.state.showMorseCapsules) return null;
      return _hitTestEllipseList(screenMorseHits3D, mx, my);
    }

    function hitTestDetectorMorse(mx, my) {
      if (!deps.state || !deps.state.showMorseCapsules) return null;
      return _hitTestEllipseList(screenMorseEllipsesDet, mx, my);
    }

    function updateMorseHover(cand, blockedByTarget) {
      let changed = false;
      if (!cand) {
        if (morseRingHovered) { morseRingHovered = false; changed = true; }
        if (!morseResizeDragging && morseResizeHoverArmed) { morseResizeHoverArmed = false; changed = true; }
        if (changed) last3DRenderSig = "";
        return { changed, hit: null, resizing: isMorseResizing() };
      }
      const nextRingHov = !blockedByTarget && Boolean(cand.hitRing);
      if (morseRingHovered !== nextRingHov) {
        morseRingHovered = nextRingHov;
        changed = true;
      }
      if (nextRingHov) {
        if (!morseResizeHoverArmed) {
          morseResizeHoverArmed = true;
          changed = true;
        }
        if (roiResizeHoverArmed || roiResizeSelected) {
          roiResizeHoverArmed = false;
          roiResizeSelected = false;
          changed = true;
        }
      } else if (!cand.insideShape && !morseResizeDragging && morseResizeHoverArmed) {
        morseResizeHoverArmed = false;
        changed = true;
      }
      if (changed) last3DRenderSig = "";
      return { changed, hit: cand, resizing: isMorseResizing() };
    }

    function setMorseResizeSelected(on) {
      const next = Boolean(on);
      let changed = false;
      if (morseResizeSelected !== next) {
        morseResizeSelected = next;
        changed = true;
      }
      if (!next && morseResizeHoverArmed && !morseResizeDragging) {
        morseResizeHoverArmed = false;
        changed = true;
      }
      if (next && (roiResizeSelected || roiResizeHoverArmed)) {
        roiResizeSelected = false;
        roiResizeHoverArmed = false;
        changed = true;
      }
      if (changed) last3DRenderSig = "";
      return changed;
    }

    function startMorseResizeDrag(cand, mx, my) {
      if (!cand) return false;
      const rMaj = Math.max(3.5, Number(cand.rMaj) || 8.0);
      const rMin = Math.max(3.0, Number(cand.rMin) || 6.0);
      const aspect = rMaj / rMin;
      const dx = mx - cand.cx;
      const dy = my - cand.cy;
      const u = dx * cand.cTh + dy * cand.sTh;
      const v = -dx * cand.sTh + dy * cand.cTh;
      const startEqMin = Math.max(2.5, Math.hypot(u / aspect, v));
      morseDragAnchor = {
        cx: cand.cx,
        cy: cand.cy,
        cTh: cand.cTh,
        sTh: cand.sTh,
        aspect,
        startEqMin,
        startSigma: Math.max(0.15, Math.min(3.5, Number(deps.state.morseMahalSigma ?? 1.0) || 1.0)),
      };
      morseResizeHoverArmed = true;
      morseResizeDragging = true;
      roiResizeSelected = false;
      roiResizeHoverArmed = false;
      last3DRenderSig = "";
      return true;
    }

    function setMorseResizeDragging(on) {
      const next = Boolean(on);
      let changed = false;
      if (!next) {
        morseDragAnchor = null;
      }
      if (morseResizeDragging !== next) {
        morseResizeDragging = next;
        changed = true;
      }
      if (changed) last3DRenderSig = "";
      return changed;
    }

    function updateMorseSigmaFromScreenPoint(mx, my) {
      const cur = Math.max(0.15, Math.min(3.5, Number(deps.state.morseMahalSigma ?? 1.0) || 1.0));
      if (!morseDragAnchor) return cur;
      const dx = mx - morseDragAnchor.cx;
      const dy = my - morseDragAnchor.cy;
      const u = dx * morseDragAnchor.cTh + dy * morseDragAnchor.sTh;
      const v = -dx * morseDragAnchor.sTh + dy * morseDragAnchor.cTh;
      const curEqMin = Math.max(1.0, Math.hypot(u / morseDragAnchor.aspect, v));
      const rawSig = morseDragAnchor.startSigma * (curEqMin / morseDragAnchor.startEqMin);
      const next = Math.max(0.15, Math.min(3.5, Math.round(rawSig * 50.0) / 50.0));
      if (Math.abs(next - cur) > 1e-4) {
        deps.state.morseMahalSigma = next;
        last3DRenderSig = "";
      }
      return next;
    }

    function stepMorseSigmaByFactor(factor) {
      const cur = Math.max(0.15, Math.min(3.5, Number(deps.state.morseMahalSigma ?? 1.0) || 1.0));
      const next = Math.max(0.15, Math.min(3.5, Math.round(cur * factor * 50.0) / 50.0));
      if (Math.abs(next - cur) > 1e-4) {
        deps.state.morseMahalSigma = next;
        last3DRenderSig = "";
      }
      return next;
    }

    function clearAllResizeModes() {
      const hadAny = Boolean(
        roiRingHovered || roiResizeHoverArmed || roiResizeSelected || roiResizeDragging ||
        morseRingHovered || morseResizeHoverArmed || morseResizeSelected || morseResizeDragging
      );
      roiRingHovered = false;
      roiResizeHoverArmed = false;
      roiResizeSelected = false;
      roiResizeDragging = false;
      morseRingHovered = false;
      morseResizeHoverArmed = false;
      morseResizeSelected = false;
      morseResizeDragging = false;
      morseDragAnchor = null;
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

    function projectCrystalGToDetector(gVec, Rg, ki, sLab, fullPanels, isSph, allowGap) {
      const gn = Math.hypot(gVec[0], gVec[1], gVec[2]);
      if (!(gn > 1e-7)) return null;
      const gLab = deps.mat3Vec(Rg, gVec);
      const sinTh = -(ki[0] * gLab[0] + ki[1] * gLab[1] + ki[2] * gLab[2]) / gn;
      if (!(sinTh > 1e-4 && sinTh < 0.9999)) return null;
      const invGn = 1.0 / gn;
      const kfx = ki[0] + 2.0 * sinTh * gLab[0] * invGn;
      const kfy = ki[1] + 2.0 * sinTh * gLab[1] * invGn;
      const kfz = ki[2] + 2.0 * sinTh * gLab[2] * invGn;
      const kfn = Math.hypot(kfx, kfy, kfz) || 1.0;
      const kf = [kfx / kfn, kfy / kfn, kfz / kfn];
      if (ki[0] * kf[0] + ki[1] * kf[1] + ki[2] * kf[2] > 0.9995) return null;
      const proj = deps.projectRayToDetectorWithGap(kf, sLab, fullPanels);
      if (!proj) return null;
      if (!allowGap && !proj.onPanel) return null;
      if (allowGap && !proj.onPanel && !proj.visible) return null;
      return {
        detX: proj.det_x,
        detV: isSph ? proj.det_el : proj.det_y,
        bank: proj.bank,
        onPanel: Boolean(proj.onPanel),
      };
    }

    // Map full-sphere 3D Morse extrema (∇Re W = 0) onto the 2D Detector whenever a Bragg peak
    // falls within triaxial Mahalanobis distance d_M(h_hkl, h_*) <= state.morseMahalSigma
    // and |Re W(h_*)| >= τ(p). Because 3D d_M matching already eliminates radial Laue harmonic
    // ambiguity, each 2D ellipse is centered at its true Laue-projected G* position with exact
    // projected triaxial covariance J * Σ_G * J^T (scaled by σ) and tethered to its matched
    // Bragg peak centroid(s) via a cyan/blue handle.
    function renderDetectorMorseExtrema(ctx, w, h, detOpts) {
      screenMorseHitsDet = [];
      screenMorseEllipsesDet = [];
      lastDetectorMorseSummary = null;
      const st = deps.state;
      if (!nodalData || !nodalData.has_phases || !st.showMorseCapsules) return 0;
      ensureDecodedMeshes();
      if (detectorMorseMap.size === 0) return 0;

      const peaks = (detOpts && Array.isArray(detOpts.peaks)) ? detOpts.peaks : [];
      const thresh = resolveDetectorMorseThreshold();
      if (peaks.length === 0) {
        lastDetectorMorseSummary = {
          totalMatched: 0,
          onScreenMatched: 0,
          bestPeak: null,
          bestMatch: null,
          maxMahal: thresh.maxMahal,
          pct: thresh.pct,
        };
        return 0;
      }

      const ub = deps.getActiveUbMatrix();
      const Rg = deps.getActiveGoniometerR();
      const ki = deps.getActiveIncidentBeam();
      const sLab = deps.getActiveSampleOffsetLab();
      const fullPanels = deps.buildFullFaceDetectorRaycastPanels(sLab);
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

      // Group matched Bragg peaks by their 3D Morse extremum so each extremum renders one true
      // G*-centered 2D ellipse with cyan/blue tether handles to all captured peak centroids.
      const extremumGroups = new Map();
      for (let pIdx = 0; pIdx < peaks.length; pIdx++) {
        const p = peaks[pIdx];
        if (!p || !Array.isArray(p.hkl) || p.hkl.length !== 3) continue;
        const match = getPeakMorseMatch(p.hkl, thresh);
        if (!match) continue;

        totalMatched++;
        if (
          !bestMatch ||
          match.dMahal < bestMatch.dMahal - 1e-6 ||
          (Math.abs(match.dMahal - bestMatch.dMahal) <= 1e-6 &&
           Math.abs(match.morse.re_val) > Math.abs(bestMatch.morse.re_val))
        ) {
          bestMatch = match;
          bestPeak = p;
        }

        const m = match.morse;
        let grp = extremumGroups.get(m);
        if (!grp) {
          grp = { morse: m, tethers: [] };
          extremumGroups.set(m, grp);
        }
        grp.tethers.push({
          peak: p,
          dMahal: match.dMahal,
          py: getVert(p),
          isHov: Boolean(isHoveredFn(p)),
          onScreen: false,
        });
      }

      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      const sigmaCut = Math.max(0.15, thresh.maxMahal);
      const sigma2 = sigmaCut * sigmaCut;

      for (const grp of extremumGroups.values()) {
        const m = grp.morse;
        const tethers = grp.tethers;
        if (tethers.length > 1) {
          tethers.sort((a, b) => a.dMahal - b.dMahal);
        }
        const primaryTether = tethers[0];
        const p0 = primaryTether.peak;
        const isPos = m.re_val >= 0.0;
        let anyHov = false;
        for (let ti = 0; ti < tethers.length; ti++) {
          if (tethers[ti].isHov) { anyHov = true; break; }
        }

        // 1. Resolve true Laue-projected detector center (starDetX, starDetV) of G* = UB * hkl_cont
        let starDetX = p0.det_x;
        let starDetV = primaryTether.py;
        let gStarVec = null;
        if (ub && Array.isArray(m.hkl_cont) && m.hkl_cont.length === 3) {
          const gsx = ub[0][0] * m.hkl_cont[0] + ub[0][1] * m.hkl_cont[1] + ub[0][2] * m.hkl_cont[2];
          const gsy = ub[1][0] * m.hkl_cont[0] + ub[1][1] * m.hkl_cont[1] + ub[1][2] * m.hkl_cont[2];
          const gsz = ub[2][0] * m.hkl_cont[0] + ub[2][1] * m.hkl_cont[1] + ub[2][2] * m.hkl_cont[2];
          if (Math.hypot(gsx, gsy, gsz) > 1e-6) {
            gStarVec = [gsx, gsy, gsz];
            if (fullPanels && fullPanels.length > 0) {
              const starProj = projectCrystalGToDetector(gStarVec, Rg, ki, sLab, fullPanels, isSph, true);
              if (starProj) {
                let dAzStar = starProj.detX - p0.det_x;
                while (dAzStar > 180.0) dAzStar -= 360.0;
                while (dAzStar < -180.0) dAzStar += 360.0;
                starDetX = p0.det_x + dAzStar;
                starDetV = starProj.detV;
              }
            }
          }
        }

        // 2. Project exact 3D triaxial covariance Σ_G = UB * P_h^-1 * UB^T onto 2D screen pixels via Laue Jacobian J
        let rMaj = Math.max(2.4, Math.max(5.5, baseR + (anyHov ? 5.0 : 3.8)) * 1.42 * sigmaCut);
        let rMin = Math.max(2.0, Math.max(4.0, baseR + (anyHov ? 3.2 : 2.2)) * sigmaCut);
        let thetaEll = 0.0;
        const sigmaG = (ub && Array.isArray(m.prec_h)) ? computeSigmaGFromPrecH(m.prec_h, ub) : null;

        if (gStarVec && sigmaG && fullPanels && fullPanels.length > 0) {
          const gn = Math.hypot(gStarVec[0], gStarVec[1], gStarVec[2]);
          const gHat = [gStarVec[0] / gn, gStarVec[1] / gn, gStarVec[2] / gn];
          const ref = Math.abs(gHat[0]) < 0.85 ? [1.0, 0.0, 0.0] : [0.0, 1.0, 0.0];
          let t1x = gHat[1] * ref[2] - gHat[2] * ref[1];
          let t1y = gHat[2] * ref[0] - gHat[0] * ref[2];
          let t1z = gHat[0] * ref[1] - gHat[1] * ref[0];
          const t1n = Math.hypot(t1x, t1y, t1z) || 1.0;
          t1x /= t1n; t1y /= t1n; t1z /= t1n;
          const t2x = gHat[1] * t1z - gHat[2] * t1y;
          const t2y = gHat[2] * t1x - gHat[0] * t1z;
          const t2z = gHat[0] * t1y - gHat[1] * t1x;
          const t1 = [t1x, t1y, t1z];
          const t2 = [t2x, t2y, t2z];

          const epsG = 0.004 * gn;
          const p1p = projectCrystalGToDetector([gStarVec[0] + epsG * t1x, gStarVec[1] + epsG * t1y, gStarVec[2] + epsG * t1z], Rg, ki, sLab, fullPanels, isSph, true);
          const p1m = projectCrystalGToDetector([gStarVec[0] - epsG * t1x, gStarVec[1] - epsG * t1y, gStarVec[2] - epsG * t1z], Rg, ki, sLab, fullPanels, isSph, true);
          const p2p = projectCrystalGToDetector([gStarVec[0] + epsG * t2x, gStarVec[1] + epsG * t2y, gStarVec[2] + epsG * t2z], Rg, ki, sLab, fullPanels, isSph, true);
          const p2m = projectCrystalGToDetector([gStarVec[0] - epsG * t2x, gStarVec[1] - epsG * t2y, gStarVec[2] - epsG * t2z], Rg, ki, sLab, fullPanels, isSph, true);

          if (p1p && p1m && p2p && p2m) {
            let dAz1 = p1p.detX - p1m.detX;
            while (dAz1 > 180.0) dAz1 -= 360.0;
            while (dAz1 < -180.0) dAz1 += 360.0;
            let dAz2 = p2p.detX - p2m.detX;
            while (dAz2 > 180.0) dAz2 -= 360.0;
            while (dAz2 < -180.0) dAz2 += 360.0;
            if (Math.abs(dAz1) < 35.0 && Math.abs(dAz2) < 35.0) {
              const inv2Eps = 1.0 / (2.0 * epsG);
              const dV1 = p1p.detV - p1m.detV;
              const dV2 = p2p.detV - p2m.detV;
              let j1x, j1y, j2x, j2y;
              if (hasAffine) {
                j1x = affScaleX * dAz1 * inv2Eps;
                j1y = affScaleY * dV1 * inv2Eps;
                j2x = affScaleX * dAz2 * inv2Eps;
                j2y = affScaleY * dV2 * inv2Eps;
              } else {
                const s0 = toScreenXY(starDetX, starDetV);
                const s1 = toScreenXY(starDetX + 0.5 * dAz1, starDetV + 0.5 * dV1);
                const s2 = toScreenXY(starDetX + 0.5 * dAz2, starDetV + 0.5 * dV2);
                j1x = (s1[0] - s0[0]) / epsG;
                j1y = (s1[1] - s0[1]) / epsG;
                j2x = (s2[0] - s0[0]) / epsG;
                j2y = (s2[1] - s0[1]) / epsG;
              }

              // C_ab = t_a^T * Σ_G * t_b (2x2 tangent-plane covariance)
              const qForm = (u, v) => (
                u[0] * (sigmaG[0][0] * v[0] + sigmaG[0][1] * v[1] + sigmaG[0][2] * v[2]) +
                u[1] * (sigmaG[1][0] * v[0] + sigmaG[1][1] * v[1] + sigmaG[1][2] * v[2]) +
                u[2] * (sigmaG[2][0] * v[0] + sigmaG[2][1] * v[1] + sigmaG[2][2] * v[2])
              );
              const c11 = qForm(t1, t1);
              const c12 = qForm(t1, t2);
              const c22 = qForm(t2, t2);

              // S_px = σ^2 * J_px * C * J_px^T
              const jc00 = j1x * c11 + j2x * c12;
              const jc01 = j1x * c12 + j2x * c22;
              const jc10 = j1y * c11 + j2y * c12;
              const jc11 = j1y * c12 + j2y * c22;
              const sxx = sigma2 * (jc00 * j1x + jc01 * j2x);
              const sxy = sigma2 * (jc00 * j1y + jc01 * j2y);
              const syy = sigma2 * (jc10 * j1y + jc11 * j2y);

              const halfTr = 0.5 * (sxx + syy);
              const disc = Math.hypot(0.5 * (sxx - syy), sxy);
              const rawMaj = Math.sqrt(Math.max(0.0, halfTr + disc));
              const rawMin = Math.sqrt(Math.max(0.0, halfTr - disc));
              if (rawMaj > 1e-4 && rawMin > 1e-4) {
                thetaEll = 0.5 * Math.atan2(2.0 * sxy, sxx - syy);
                const trueAspect = Math.min(4.2, Math.max(1.0, rawMaj / rawMin));
                const min1Floor = anyHov ? 4.4 : 3.4;
                const maxCap = Math.max(96.0, 0.45 * Math.min(w, h));
                const base1Min = Math.max(min1Floor, rawMin / sigmaCut);
                rMin = Math.max(1.8, Math.min(maxCap / trueAspect, base1Min * sigmaCut));
                rMaj = Math.min(maxCap, rMin * trueAspect);
              }
            }
          }
        }

        const proxFrac = Math.max(0.0, Math.min(1.0, primaryTether.dMahal / sigmaCut));
        const rimAlpha = anyHov ? 1.0 : (0.96 - 0.22 * proxFrac);
        const cTh = Math.cos(thetaEll);
        const sTh = Math.sin(thetaEll);

        for (let sIdx = 0; sIdx < 3; sIdx++) {
          const shiftAz = shiftList[sIdx];
          const scEll = toScreenXY(starDetX + shiftAz, starDetV);
          const xEll = scEll[0];
          const yEll = scEll[1];

          const padVis = Math.max(72.0, rMaj + 16.0);
          const tetherPts = [];
          let anyInViewport = (xEll >= -padVis && xEll <= w + padVis && yEll >= -padVis && yEll <= h + padVis);
          for (let ti = 0; ti < tethers.length; ti++) {
            const t = tethers[ti];
            let pkDetX = t.peak.det_x;
            while (pkDetX - starDetX > 180.0) pkDetX -= 360.0;
            while (pkDetX - starDetX < -180.0) pkDetX += 360.0;
            const scPk = toScreenXY(pkDetX + shiftAz, t.py);
            const xPk = scPk[0], yPk = scPk[1];
            const pkVis = (xPk >= -48 && xPk <= w + 48 && yPk >= -48 && yPk <= h + 48);
            if (pkVis) {
              t.onScreen = true;
              anyInViewport = true;
            }
            tetherPts.push({ t, xPk, yPk, pkVis });
          }
          if (!anyInViewport) continue;

          // 3a. True-centered Gold (+Re W) / Violet (−Re W) 2D triaxial-projected ellipse at G*
          //     (dashed == not resizing, solid == resizing)
          const detMorseResizing = isMorseResizing();
          ctx.beginPath();
          traceEllipsePath(ctx, xEll, yEll, rMaj, rMin, thetaEll);
          ctx.closePath();
          ctx.globalAlpha = (anyHov || detMorseResizing) ? 0.24 : 0.14;
          ctx.fillStyle = isPos ? "#f59e0b" : "#c084fc";
          ctx.fill();

          ctx.globalAlpha = detMorseResizing ? 1.0 : rimAlpha;
          ctx.setLineDash([]);
          ctx.strokeStyle = "rgba(7, 9, 19, 0.90)";
          ctx.lineWidth = (anyHov || detMorseResizing) ? 4.4 : 3.4;
          ctx.stroke();

          if (detMorseResizing) {
            ctx.setLineDash([]);
            ctx.strokeStyle = isPos ? "#fde047" : "#f0abfc";
            ctx.lineWidth = 2.6;
            ctx.stroke();
          } else {
            ctx.setLineDash([5, 3.5]);
            ctx.strokeStyle = isPos ? "#f59e0b" : "#c084fc";
            ctx.lineWidth = anyHov ? 2.3 : 1.95;
            ctx.stroke();
            ctx.setLineDash([]);
          }

          // Subtle apex center pip at G*
          ctx.beginPath();
          ctx.arc(xEll, yEll, 2.2, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(7, 9, 19, 0.90)";
          ctx.fill();
          ctx.beginPath();
          ctx.arc(xEll, yEll, 1.35, 0, Math.PI * 2);
          ctx.fillStyle = isPos ? "#fef08a" : "#f5d0fe";
          ctx.fill();

          // 3b. Cyan/Blue tether line + handle anchoring the G* ellipse to each matched Bragg peak centroid
          for (let ti = 0; ti < tetherPts.length; ti++) {
            const tp = tetherPts[ti];
            const t = tp.t;
            const xPk = tp.xPk, yPk = tp.yPk;
            const dTetherPx = Math.hypot(xPk - xEll, yPk - yEll);
            const hAlpha = t.isHov ? 1.0 : Math.max(0.76, rimAlpha);

            if (dTetherPx >= 1.2 && dTetherPx <= Math.max(240.0, rMaj * 1.75)) {
              ctx.globalAlpha = hAlpha;
              ctx.beginPath();
              ctx.moveTo(xEll, yEll);
              ctx.lineTo(xPk, yPk);
              ctx.strokeStyle = "rgba(7, 9, 19, 0.90)";
              ctx.lineWidth = t.isHov ? 3.5 : 2.6;
              ctx.stroke();

              ctx.beginPath();
              ctx.moveTo(xEll, yEll);
              ctx.lineTo(xPk, yPk);
              ctx.strokeStyle = t.isHov ? "#38bdf8" : "#00e5ff";
              ctx.lineWidth = t.isHov ? 1.9 : 1.35;
              ctx.stroke();
            }

            // Blue handle grip at the matched Bragg peak centroid
            const rHandle = t.isHov ? 3.3 : 2.5;
            ctx.globalAlpha = hAlpha;
            ctx.beginPath();
            ctx.arc(xPk, yPk, rHandle + 1.1, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(7, 9, 19, 0.92)";
            ctx.fill();
            ctx.beginPath();
            ctx.arc(xPk, yPk, rHandle, 0, Math.PI * 2);
            ctx.strokeStyle = t.isHov ? "#bae6fd" : "#00e5ff";
            ctx.lineWidth = t.isHov ? 1.6 : 1.25;
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(xPk, yPk, 1.15, 0, Math.PI * 2);
            ctx.fillStyle = "#38bdf8";
            ctx.fill();

            // Register peak centroid hit target
            screenMorseHitsDet.push({
              peak: t.peak,
              morse: m,
              dMahal: t.dMahal,
              x: xPk,
              y: yPk,
              r: Math.max(7.5, baseR + 4.0),
            });
          }

          // Register rotated 2D ellipse hit target (interior selects closest-d_M tethered peak; boundary resizes σ)
          screenMorseEllipsesDet.push({
            peak: p0,
            morse: m,
            dMahal: primaryTether.dMahal,
            cx: xEll,
            cy: yEll,
            rMaj,
            rMin,
            theta: thetaEll,
            cTh,
            sTh,
          });
          screenMorseHitsDet.push({
            peak: p0,
            morse: m,
            dMahal: primaryTether.dMahal,
            x: xEll,
            y: yEll,
            r: rMaj + 3.5,
            rMaj: rMaj + 3.0,
            rMin: rMin + 3.0,
            cTh,
            sTh,
          });
        }

        for (let ti = 0; ti < tethers.length; ti++) {
          if (tethers[ti].onScreen) drawnCount++;
        }
      }

      if (isMorseResizing() && screenMorseEllipsesDet.length > 0) {
        const refEll = screenMorseEllipsesDet[0];
        const sigLbl = `Morse dM ≤ ${sigmaCut.toFixed(2).replace(/0$/, "")}σ`;
        ctx.globalAlpha = 1.0;
        ctx.font = "bold 10px monospace";
        const bw = ctx.measureText(sigLbl).width + 12;
        const bx = Math.min(w - bw - 8, Math.max(8, refEll.cx + refEll.rMaj + 6));
        const by = Math.max(18, Math.min(h - 10, refEll.cy - 4));
        ctx.fillStyle = "rgba(7, 9, 19, 0.92)";
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 1.2;
        ctx.setLineDash([]);
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") ctx.roundRect(bx, by - 11, bw, 15, 3);
        else ctx.rect(bx, by - 11, bw, 15);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#fde047";
        ctx.fillText(sigLbl, bx + 6, by);
      }

      lastDetectorMorseSummary = {
        totalMatched,
        onScreenMatched: drawnCount,
        bestPeak,
        bestMatch,
        maxMahal: thresh.maxMahal,
        pct: thresh.pct,
      };
      ctx.globalAlpha = 1.0;
      ctx.restore();
      return drawnCount;
    }

    function findNearestDetectorMorsePeak(mx, my) {
      if (!deps.state || !deps.state.showMorseCapsules || screenMorseHitsDet.length === 0) {
        return null;
      }
      const boundaryHit = hitTestDetectorMorse(mx, my);
      const onBoundary = Boolean(boundaryHit && boundaryHit.hitRing);
      let best = null;
      let bestScore = 1e9;
      for (let i = 0; i < screenMorseHitsDet.length; i++) {
        const h = screenMorseHitsDet[i];
        const dx = mx - h.x;
        const dy = my - h.y;
        if (h.rMaj && h.rMin) {
          if (onBoundary) continue;
          const u = dx * h.cTh + dy * h.sTh;
          const v = -dx * h.sTh + dy * h.cTh;
          const normEll = Math.hypot(u / h.rMaj, v / h.rMin);
          if (normEll <= 1.0) {
            const eqDist = normEll * Math.min(h.rMaj, h.rMin);
            if (eqDist < bestScore) {
              bestScore = eqDist;
              best = h.peak;
            }
          }
        } else {
          const d = Math.hypot(dx, dy);
          if (d <= h.r && d < bestScore) {
            bestScore = d;
            best = h.peak;
          }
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
      activeMorseMapCacheSig = "";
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
      findNearestMorse3D,
      setHoveredMorse,
      getHoveredMorse: () => hoveredMorseObj,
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
      hitTestMorse3D,
      hitTestDetectorMorse,
      updateMorseHover,
      isMorseResizing,
      isMorseResizeSelected: () => morseResizeSelected,
      setMorseResizeSelected,
      startMorseResizeDrag,
      setMorseResizeDragging,
      updateMorseSigmaFromScreenPoint,
      stepMorseSigmaByFactor,
      clearAllResizeModes,
      hasAnyMorseCandidate: (hkKey) => {
        ensureDecodedMeshes();
        return detectorMorseMap.has(hkKey);
      },
      resolveAntinodeThreshold,
      resolveDetectorMorseThreshold,
      getActiveMorseMatchMap,
      getPeakMorseMatch,
      getAllDetectorMorseHkls: () => {
        ensureDecodedMeshes();
        return detectorMorseHkls;
      },
      getLastDetectorMorseSummary: () => lastDetectorMorseSummary,
      getLastMorse3DSummary: () => lastMorse3DSummary,
      renderWulffVortices,
      renderDetectorVortices,
      renderDetectorMorseExtrema,
      findNearestDetectorMorsePeak,
      requestNodalUpdate,
      scheduleRoiRefresh,
      uploadAndSetRefMtz,
    };
  }
"""
