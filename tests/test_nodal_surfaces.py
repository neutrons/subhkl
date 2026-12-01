"""Tests for 3D complex structure-factor nodal surfaces and 1D phase vortices."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import gemmi
import numpy as np
import pytest

from subhkl.viz.nodal_surfaces import (
    compute_nodal_surfaces_payload,
    detect_mtz_f_and_phase_columns,
    evaluate_field_on_hkl_grid,
    extract_morse_maxima_3d,
    get_nodal_surfaces_js,
    load_phased_structure_factor_field,
    process_nodal_surfaces_api_request,
)
from subhkl.viz.rainbow_zones import (
    apply_mtz_to_payload,
    build_frame_only_response,
    build_rainbow_zone_payload,
    merge_frame_only_payload,
    render_rainbow_html,
)


def _write_synthetic_phased_mtz(
    path: Path,
    *,
    spacegroup_name: str,
    cell_params: tuple[float, float, float, float, float, float],
    atoms_frac_and_b: list[tuple[tuple[float, float, float], float]],
    d_min: float = 2.0,
    include_phases: bool = True,
) -> tuple[np.ndarray, dict[tuple[int, int, int], complex]]:
    """Write a crystallographic MTZ from exact atomic structure factors across the ASU."""
    sg = gemmi.SpaceGroup(spacegroup_name)
    uc = gemmi.UnitCell(*cell_params)
    ops = list(sg.operations())

    # Expand asymmetric-unit atoms by space-group operations into full unit cell
    unit_cell_atoms: list[tuple[np.ndarray, float]] = []
    for xyz, b_val in atoms_frac_and_b:
        pos = np.asarray(xyz, dtype=np.float64)
        for op in ops:
            rot = np.asarray(op.rot, dtype=np.float64) / float(op.DEN)
            tran = np.asarray(op.tran, dtype=np.float64) / float(op.DEN)
            sym_pos = np.mod(rot @ pos + tran, 1.0)
            unit_cell_atoms.append((sym_pos, float(b_val)))

    # Enumerate reflections inside d >= d_min and reduce to reciprocal ASU
    h_lim = int(np.floor(cell_params[0] / d_min)) + 1
    k_lim = int(np.floor(cell_params[1] / d_min)) + 1
    l_lim = int(np.floor(cell_params[2] / d_min)) + 1

    asu = gemmi.ReciprocalAsu(sg)
    full_f_calc: dict[tuple[int, int, int], complex] = {}
    asu_rows: dict[tuple[int, int, int], tuple[float, float]] = {}

    for h in range(-h_lim, h_lim + 1):
        for k in range(-k_lim, k_lim + 1):
            for l_idx in range(-l_lim, l_lim + 1):
                if h == 0 and k == 0 and l_idx == 0:
                    continue
                d_val = uc.calculate_d([h, k, l_idx])
                if d_val < d_min:
                    continue
                hvec = np.array([h, k, l_idx], dtype=np.float64)
                f_val = 0.0j
                for sym_pos, b_val in unit_cell_atoms:
                    f_val += b_val * np.exp(2j * np.pi * float(np.dot(hvec, sym_pos)))
                if sg.operations().is_systematically_absent([h, k, l_idx]):
                    assert abs(f_val) < 1e-9
                    continue
                full_f_calc[(h, k, l_idx)] = f_val
                if asu.is_in([h, k, l_idx]):
                    amp = float(abs(f_val))
                    phi_deg = float(np.rad2deg(np.angle(f_val)) % 360.0)
                    asu_rows[(h, k, l_idx)] = (amp, phi_deg)

    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = sg
    mtz.set_cell_for_all(uc)
    mtz.add_column("F_calc", "F")
    if include_phases:
        mtz.add_column("PHIF_calc", "P")

    rows = []
    for (h, k, l_idx), (amp, phi_deg) in sorted(asu_rows.items()):
        if include_phases:
            rows.append([h, k, l_idx, amp, phi_deg])
        else:
            rows.append([h, k, l_idx, amp])
    mtz.set_data(np.asarray(rows, dtype=np.float32))
    mtz.write_to_file(str(path))

    ub = np.diag([1.0 / cell_params[0], 1.0 / cell_params[1], 1.0 / cell_params[2]])
    return ub, full_f_calc


def test_screw_axis_phase_expansion_and_friedel_hermiticity(tmp_path: Path):
    """4_1 screw-axis ASU phase expansion must match exact structure factors and satisfy F(-h) = conj(F(h))."""
    mtz_path = tmp_path / "chiral_p41.mtz"
    _, full_f = _write_synthetic_phased_mtz(
        mtz_path,
        spacegroup_name="P 41",
        cell_params=(10.0, 10.0, 12.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[
            ((0.17, 0.31, 0.09), 6.6),
            ((0.41, 0.12, 0.28), -3.74),
        ],
        d_min=2.4,
    )

    f_col, phi_col = detect_mtz_f_and_phase_columns(gemmi.read_mtz_file(str(mtz_path)))
    assert f_col is not None and f_col.label == "F_calc"
    assert phi_col is not None and phi_col.label == "PHIF_calc"

    field = load_phased_structure_factor_field(str(mtz_path))
    assert field["has_phases"] is True
    q75 = float(field["q75_f"])
    assert q75 > 0.0

    # Check non-ASU screw-related reflections at integer lattice nodes
    hv = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    Z_int = evaluate_field_on_hkl_grid(field, hv, hv, hv)
    checked = 0
    for i, h in enumerate(hv.astype(int)):
        for j, k in enumerate(hv.astype(int)):
            for m, l_idx in enumerate(hv.astype(int)):
                if (h, k, l_idx) in full_f:
                    expected = full_f[(h, k, l_idx)] / q75
                    # Float32 MTZ storage gives ~1e-6 precision
                    assert np.isclose(Z_int[i, j, m], expected, atol=2e-4, rtol=2e-4)
                    checked += 1
    assert checked >= 20

    # Check continuous Friedel Hermiticity Z(-h) == conj(Z(h)) at arbitrary fractional coordinates
    frac = np.linspace(-1.7, 1.7, 9)
    Z_frac = evaluate_field_on_hkl_grid(field, frac, frac, frac)
    assert np.allclose(Z_frac, np.conj(Z_frac[::-1, ::-1, ::-1]), atol=1e-10)


def test_re_im_nodal_surfaces_and_centric_guard(tmp_path: Path):
    """Acentric crystals yield Re=0 and Im=0 meshes; centric crystals flag is_real_only with empty Im mesh."""
    acentric_mtz = tmp_path / "acentric_p212121.mtz"
    ub, _ = _write_synthetic_phased_mtz(
        acentric_mtz,
        spacegroup_name="P 21 21 21",
        cell_params=(9.0, 10.5, 11.5, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[
            ((0.13, 0.27, 0.19), 5.8),
            ((0.36, 0.09, 0.43), -3.74),
        ],
        d_min=2.3,
    )

    nodal = compute_nodal_surfaces_payload(
        mtz_path=str(acentric_mtz),
        ub_matrix=ub,
        d_min=2.3,
        roi_mode="origin",
        roi_radius_mult=2.6,
        roi_grid_size=28,
        vortex_grid_size=28,
    )
    assert nodal["has_phases"] is True
    assert nodal["is_real_only"] is False
    assert nodal["re_surface"]["n_tris"] > 20
    assert nodal["im_surface"]["n_tris"] > 20

    # Verify decoded normal vectors are unit-length
    nrm_bytes = base64.b64decode(nodal["re_surface"]["norms_b64"])
    nrms = np.frombuffer(nrm_bytes, dtype=np.float32).reshape(-1, 3)
    norms = np.linalg.norm(nrms, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    # Centric P -1 crystal has phases strictly in {0, 180} deg -> Im(F) == 0 everywhere
    centric_mtz = tmp_path / "centric_pbar1.mtz"
    ub_c, _ = _write_synthetic_phased_mtz(
        centric_mtz,
        spacegroup_name="P -1",
        cell_params=(9.0, 10.0, 11.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[
            ((0.21, 0.34, 0.15), 6.0),
            ((0.42, 0.11, 0.37), -3.74),
        ],
        d_min=2.4,
    )
    nodal_c = compute_nodal_surfaces_payload(
        mtz_path=str(centric_mtz),
        ub_matrix=ub_c,
        d_min=2.4,
        roi_grid_size=24,
        vortex_grid_size=24,
    )
    assert nodal_c["has_phases"] is True
    assert nodal_c["is_real_only"] is True
    assert nodal_c["re_surface"]["n_tris"] > 10
    assert nodal_c["im_surface"]["n_tris"] == 0
    assert len(nodal_c["vortices"]) == 0


def test_phase_vortices_lie_on_simultaneous_zero_locus_and_roi_modes(tmp_path: Path):
    """Extracted 1D phase vortices must satisfy |Z(G)| << 1 along their polylines and support Peak/Zone ROIs."""
    mtz_path = tmp_path / "vortex_p1.mtz"
    ub, _ = _write_synthetic_phased_mtz(
        mtz_path,
        spacegroup_name="P 1",
        cell_params=(10.0, 10.0, 10.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[
            ((0.0, 0.0, 0.0), 1.0),
            ((0.37, 0.19, 0.05), 0.95),
            ((0.11, 0.43, 0.29), 0.90),
        ],
        d_min=2.5,
    )
    field = load_phased_structure_factor_field(str(mtz_path))
    nodal = compute_nodal_surfaces_payload(
        mtz_path=str(mtz_path),
        ub_matrix=ub,
        d_min=2.5,
        roi_mode="origin",
        roi_radius_mult=2.8,
        roi_grid_size=30,
        vortex_grid_size=32,
    )
    vortices = nodal["vortices"]
    assert len(vortices) >= 2

    inv_ub = np.linalg.inv(ub)
    # Sample interior points along extracted vortices and evaluate exact continuous |Z(h)|
    mags = []
    for v in vortices[:8]:
        pts_g = np.asarray(v["pts_g"], dtype=np.float64)
        for g_pt in pts_g[1:-1:2]:
            h_pt = inv_ub @ g_pt
            z_pt = evaluate_field_on_hkl_grid(
                field,
                np.array([h_pt[0]]),
                np.array([h_pt[1]]),
                np.array([h_pt[2]]),
            )[0, 0, 0]
            mags.append(float(abs(z_pt)))
    assert len(mags) > 0
    assert float(np.median(mags)) < 0.03

    # Verify Peak-centered and Zone-slab ROI scoping
    nodal_peak = compute_nodal_surfaces_payload(
        mtz_path=str(mtz_path),
        ub_matrix=ub,
        d_min=2.5,
        roi_mode="peak",
        roi_center_hkl=[1, 1, 0],
        roi_radius_mult=2.0,
        roi_grid_size=22,
        vortex_grid_size=24,
    )
    assert nodal_peak["roi"]["mode"] == "peak"
    assert np.allclose(
        nodal_peak["roi"]["center_g"], ub @ np.array([1.0, 1.0, 0.0]), atol=1e-4
    )


def test_heterodyne_reference_mtz_protonation_interference(tmp_path: Path):
    """Heterodyne F0* * (s*F - F0) isolates single-site protonation shift and switches cleanly via API helper."""
    f0_mtz = tmp_path / "host_f0.mtz"
    f_dnp_mtz = tmp_path / "protonated_f.mtz"

    # Reference host F0 at origin -> F0(h) is positive real everywhere!
    # Adding a proton site at r_H = (0.25, 0.0, 0.0) gives Delta F(h) = b_H * exp(2pi i * 0.25 * h),
    # so Re(F0* * Delta F) = 0 occurs on planes cos(0.5 * pi * h) = 0 -> h = +/-1, +/-3!
    host_atoms = [((0.0, 0.0, 0.0), 10.0), ((0.12, 0.31, 0.19), 2.5)]
    prot_atoms = [*host_atoms, ((0.25, 0.0, 0.0), 3.5)]

    ub, _ = _write_synthetic_phased_mtz(
        f0_mtz,
        spacegroup_name="P 1",
        cell_params=(10.0, 10.0, 10.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=host_atoms,
        d_min=2.5,
    )
    _write_synthetic_phased_mtz(
        f_dnp_mtz,
        spacegroup_name="P 1",
        cell_params=(10.0, 10.0, 10.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=prot_atoms,
        d_min=2.5,
    )

    payload = {"ub_matrix": ub.tolist(), "d_min": 2.5}
    res_doc, status, next_ref, next_het = process_nodal_surfaces_api_request(
        {
            "ref_mtz_path": str(f0_mtz),
            "heterodyne_mode": "delta",
            "roi_radius_mult": 2.4,
        },
        mtz_path=str(f_dnp_mtz),
        ref_mtz_path=None,
        heterodyne_mode="delta",
        payload=payload,
    )
    assert status == 200
    assert res_doc["ok"] is True
    assert next_ref == str(f0_mtz)
    assert next_het == "delta"
    nd = res_doc["nodal_data"]
    assert nd["heterodyne_active"] is True
    assert nd["formula_label"] == "F₀*·(F − F₀)"
    assert nd["re_surface"]["n_tris"] > 10

    # Switch to F0* * F product mode
    res_prod, status_p, _, next_het_p = process_nodal_surfaces_api_request(
        {"heterodyne_mode": "product"},
        mtz_path=str(f_dnp_mtz),
        ref_mtz_path=next_ref,
        heterodyne_mode=next_het,
        payload=payload,
    )
    assert status_p == 200
    assert next_het_p == "product"
    assert res_prod["nodal_data"]["formula_label"] == "F₀*·F"

    # Clear reference F0 back to single-field F(G)
    res_clr, status_c, cleared_ref, _ = process_nodal_surfaces_api_request(
        {"clear_ref_mtz": True, "heterodyne_mode": "single"},
        mtz_path=str(f_dnp_mtz),
        ref_mtz_path=next_ref,
        heterodyne_mode=next_het_p,
        payload=payload,
    )
    assert status_c == 200
    assert cleared_ref is None
    assert res_clr["nodal_data"]["heterodyne_active"] is False
    assert res_clr["nodal_data"]["formula_label"] == "F(G)"


def test_apply_mtz_frame_preservation_and_js_controller_projections(tmp_path: Path):
    """apply_mtz_to_payload attaches nodal_data, preserves it across frame switches, and renders in JS."""
    mtz_path = tmp_path / "sim_phased.mtz"
    ub, _ = _write_synthetic_phased_mtz(
        mtz_path,
        spacegroup_name="P 21 21 21",
        cell_params=(10.0, 12.0, 15.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[
            ((0.15, 0.25, 0.11), 6.2),
            ((0.38, 0.14, 0.33), -3.74),
        ],
        d_min=2.6,
    )

    base_payload = build_rainbow_zone_payload()
    base_payload["ub_matrix"] = ub.tolist()
    base_payload["u_matrix"] = np.eye(3).tolist()
    base_payload["b_matrix"] = ub.tolist()
    base_payload["cell"] = [10.0, 12.0, 15.0, 90.0, 90.0, 90.0]
    base_payload["space_group"] = "P 21 21 21"
    base_payload["d_min"] = 2.6
    enriched = apply_mtz_to_payload(
        base_payload, str(mtz_path), {"name": "sim_phased.mtz"}
    )
    assert enriched["mtz_has_phases"] is True
    assert enriched["mtz_phi_column"] == "PHIF_calc"
    assert isinstance(enriched.get("nodal_data"), dict)
    assert enriched["nodal_data"]["has_phases"] is True

    # Frame-only response omits heavy nodal_data on wire while merge_frame_only_payload preserves it
    slim = build_frame_only_response(enriched)
    assert "nodal_data" not in slim
    merged = merge_frame_only_payload(enriched, slim)
    assert merged.get("nodal_data") is enriched["nodal_data"]
    assert merged.get("mtz_has_phases") is True

    html = render_rainbow_html(enriched)
    assert 'id="btn-view-recip3d"' in html
    assert 'id="stereo-nodal-bar"' in html
    assert 'id="mtz-status-badge"' in html
    assert "Unit Cell..." in html
    assert 'id="sel-nodal-roi"' not in html
    assert 'id="slider-nodal-roi"' not in html
    assert 'id="btn-nodal-peaks"' in html
    assert 'id="btn-nodal-reset"' in html
    assert 'class="nodal-reset-icon-btn"' in html
    assert ">Reset 3D<" not in html
    assert "createNodalSurfacesController" in html

    if shutil.which("node") is None:
        pytest.skip("node not installed")

    from subhkl.viz.nodal_surfaces import get_nodal_surfaces_js

    nd_json = json.dumps(enriched["nodal_data"])
    ub_json = json.dumps(enriched["ub_matrix"])
    js_driver = f"""
    {get_nodal_surfaces_js()}
    global.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
    let fetchCount = 0;
    global.fetch = async () => {{
      fetchCount++;
      return {{
        ok: true,
        json: async () => ({{ ok: true, nodal_data: {nd_json} }}),
      }};
    }};
    let strokeCalls = 0;
    let fillCalls = 0;
    const mockCtx = {{
      setTransform() {{}}, clearRect() {{}}, save() {{}}, restore() {{}},
      beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, arc() {{}},
      fillRect() {{}}, strokeRect() {{}}, roundRect() {{}}, clip() {{}}, setLineDash() {{}},
      fillText() {{}}, drawImage() {{}},
      measureText: (txt) => ({{ width: String(txt).length * 6 }}),
      stroke() {{ strokeCalls++; }},
      fill() {{ fillCalls++; }},
      createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    }};
    const mockCanvas = {{
      width: 400, height: 400,
      getBoundingClientRect: () => ({{ width: 400, height: 400 }}),
      getContext: () => mockCtx,
    }};
    const state = {{
      showStereo: true,
      stereoViewMode: "recip3d",
      wulffYawDeg: 20, wulffPitchDeg: -15, wulffZoom: 1.0, wulffExpanded: true,
      wulffScope: "1_frame", wulffColorMode: "mtz_fcalc",
      showWulffFriedel: true, showNodalPoints: true, showZoneArcs: true,
      showNodalSurfacesRe: true, showNodalSurfacesIm: true, showPhaseVortices: true,
      nodalSurfaceAlpha: 0.56, nodalRoiMode: "origin", nodalRoiRadiusMult: 2.5,
      selectedPeakObj: {{ id: 1, hkl: [1, 0, 0] }},
      selectedZoneId: 0,
      dMin: 1.5, lamMin: 0.8, lamMax: 8.0, activeZones: new Set([0]),
    }};
    const ctrl = createNodalSurfacesController({{
      initialNodalData: {nd_json},
      state,
      mat3Mul: (A, B) => A.map((r, i) => [0,1,2].map(j => r[0]*B[0][j] + r[1]*B[1][j] + r[2]*B[2][j])),
      mat3Inv: () => [[10,0,0],[0,12,0],[0,0,15]],
      mat3Vec: (M, v) => [M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2], M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2], M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2]],
      getActiveGoniometerR: () => [[1,0,0],[0,1,0],[0,0,1]],
      getActiveUbMatrix: () => {ub_json},
      getActiveIncidentBeam: () => [0, 0, 1],
      getActiveSampleOffsetLab: () => [0, 0, 0],
      buildFullFaceDetectorRaycastPanels: () => [{{ bank: 1 }}],
      projectRayToDetectorWithGap: (kf) => ({{ onPanel: true, det_x: Math.atan2(kf[0], kf[2]) * 57.2958, det_y: kf[1], det_el: Math.asin(kf[1]) * 57.2958, bank: 1 }}),
      isSphericalDetectorView: () => false,
      detToScreen: (az, y) => [200 + az, 200 - y * 100],
      projectToWulff: (g, cx, cy, R) => {{
        const n = Math.hypot(g[0], g[1], g[2]) || 1;
        return [cx + R * (g[0]/n), cy - R * (g[1]/n), g[2] >= 0 ? 1 : -1, g[2]/n, 1.0];
      }},
      getColorCrossover: () => 0.5,
      getActiveZoneObjects: () => [{{ zone_id: 0, uvw: [1, 0, 0], label: "[100]", rainbow_color: "#38bdf8" }}],
      getWulffVisiblePool: () => ({{ visiblePeaks: [{{ id: 1, hkl: [1, 1, 1], d_spacing: 5.0 }}] }}),
      getWulffPeakColor: () => "#22d3ee",
      isSameReflection: (a, b) => a === b,
      setStatusLine: () => {{}},
      onUpdated: () => {{}},
    }});
    (async () => {{
      ctrl.render3DReciprocalView(mockCanvas, true);
      const strokesAfter3D = strokeCalls;
      const fillsAfter3D = fillCalls;
      ctrl.renderWulffVortices(mockCtx, 200, 200, 160, true);
      const strokesAfterWulff = strokeCalls;
      ctrl.renderDetectorVortices(mockCtx, 800, 500);
      const strokesAfterDet = strokeCalls;

      // Live slider & Peak/Pan switches inside cached brick must NOT hit fetch()!
      state.nodalRoiRadiusMult = 1.6;
      ctrl.onLiveRoiChanged();
      state.nodalRoiMode = "peak";
      ctrl.onLiveRoiChanged();
      ctrl.panByScreenDelta(18, -12);
      const panCenter2Arg = ctrl.resolveLiveRoi().centerG.slice();
      ctrl.panByScreenDelta(24, 15, 400, 400);
      const panCenter4Arg = ctrl.resolveLiveRoi().centerG.slice();
      const panFinite = panCenter2Arg.every(Number.isFinite) && panCenter4Arg.every(Number.isFinite);
      const modeAfterPan = state.nodalRoiMode;
      state.recip3dZoom = 3.4;
      ctrl.resetView3D();
      const modeAfterReset = state.nodalRoiMode;
      const zoomAfterReset = state.recip3dZoom;
      const fetchesDuringCachedRoi = fetchCount;

      // Simulate heterodyne active state and instant clearRefMtz() restoration
      const hetClone = JSON.parse(JSON.stringify({nd_json}));
      hetClone.heterodyne_active = true;
      hetClone.heterodyne_mode = "delta";
      hetClone.ref_name = "heavy_ref.mtz";
      hetClone.ref_has_phases = true;
      hetClone.formula_label = "F₀*·(F − F₀)";
      ctrl.setNodalData(hetClone);
      const cleared = await ctrl.clearRefMtz();
      console.log(JSON.stringify({{
        strokesAfter3D,
        fillsAfter3D,
        strokesAfterWulff,
        strokesAfterDet,
        fetchesDuringCachedRoi,
        panFinite,
        modeAfterPan,
        modeAfterReset,
        zoomAfterReset,
        clearedActive: Boolean(cleared && cleared.heterodyne_active),
        clearedFormula: cleared ? cleared.formula_label : "",
      }}));
    }})();
    """
    js_file = tmp_path / "run_ctrl.js"
    js_file.write_text(js_driver, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_file)], capture_output=True, text=True, check=True
    )
    counts = json.loads(proc.stdout.strip())
    assert counts["fillsAfter3D"] > 20
    assert counts["strokesAfterWulff"] > counts["strokesAfter3D"]
    assert counts["strokesAfterDet"] > counts["strokesAfterWulff"]
    assert counts["fetchesDuringCachedRoi"] == 0
    assert counts["panFinite"] is True
    assert counts["modeAfterPan"] == "peak"
    assert counts["modeAfterReset"] == "origin"
    assert counts["zoomAfterReset"] == 1.0
    assert counts["clearedActive"] is False
    assert counts["clearedFormula"] == "F(G)"


def test_heterodyne_physical_scale_cancellation_and_onlyh_auto_mode(tmp_path: Path):
    """Physical scale preservation cancels F_heavy exactly when q75_all != q75_heavy, and *onlyH* defaults to product."""
    from subhkl.viz.nodal_surfaces import infer_default_heterodyne_mode

    assert infer_default_heterodyne_mode("5VNQ_onlyH_2.18.mtz") == "product"
    assert infer_default_heterodyne_mode("5vnq_all.mtz") == "delta"

    heavy_mtz = tmp_path / "5vnq_heavy.mtz"
    all_mtz = tmp_path / "5vnq_all.mtz"
    onlyh_mtz = tmp_path / "5VNQ_onlyH_2.18.mtz"

    # Multi-atom heavy substructure + large protonation perturbation so q75(F_all) != q75(F_heavy)
    heavy_atoms = [
        ((0.0, 0.0, 0.0), 14.0),
        ((0.19, 0.37, 0.11), 9.0),
        ((0.41, 0.13, 0.29), 8.5),
    ]
    h_site = [((0.25, 0.0, 0.0), -18.0)]
    ub, _ = _write_synthetic_phased_mtz(
        heavy_mtz,
        spacegroup_name="P 1",
        cell_params=(10.0, 10.0, 10.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=heavy_atoms,
        d_min=2.5,
    )
    _write_synthetic_phased_mtz(
        all_mtz,
        spacegroup_name="P 1",
        cell_params=(10.0, 10.0, 10.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[*heavy_atoms, *h_site],
        d_min=2.5,
    )
    _write_synthetic_phased_mtz(
        onlyh_mtz,
        spacegroup_name="P 1",
        cell_params=(10.0, 10.0, 10.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[((0.25, 0.0, 0.0), 3.8)],
        d_min=2.5,
    )

    f_heavy = load_phased_structure_factor_field(str(heavy_mtz))
    f_all = load_phased_structure_factor_field(str(all_mtz))
    assert not np.isclose(f_heavy["q75_f"], f_all["q75_f"], rtol=0.05)

    # F_heavy* * (F_all - F_heavy) has exact opposite sign to F_heavy* * F_onlyH, so identical zero locus!
    nd_delta = compute_nodal_surfaces_payload(
        mtz_path=str(all_mtz),
        ub_matrix=ub,
        d_min=2.5,
        ref_mtz_path=str(heavy_mtz),
        heterodyne_mode="auto",
        roi_grid_size=24,
        vortex_grid_size=24,
    )
    nd_prod = compute_nodal_surfaces_payload(
        mtz_path=str(onlyh_mtz),
        ub_matrix=ub,
        d_min=2.5,
        ref_mtz_path=str(heavy_mtz),
        heterodyne_mode="auto",
        roi_grid_size=24,
        vortex_grid_size=24,
    )
    assert nd_delta["heterodyne_mode"] == "delta"
    assert nd_prod["heterodyne_mode"] == "product"
    assert nd_delta["re_surface"]["n_tris"] == nd_prod["re_surface"]["n_tris"]
    assert nd_delta["im_surface"]["n_tris"] == nd_prod["im_surface"]["n_tris"]
    assert "brick" in nd_delta and nd_delta["brick"]["radius_mult"] >= 4.0

    # Same-file guard falls back cleanly instead of producing a degenerate 0 field
    nd_same = compute_nodal_surfaces_payload(
        mtz_path=str(heavy_mtz),
        ub_matrix=ub,
        d_min=2.5,
        ref_mtz_path=str(heavy_mtz),
        heterodyne_mode="delta",
    )
    assert nd_same["heterodyne_active"] is False
    assert nd_same["re_surface"]["n_tris"] > 10


def test_single_proton_his31_delta_auto_mode_and_pure_diff_mode(tmp_path: Path):
    """'HIS31_delta' residue filenames must default to 'delta' (not 'product'), and 'diff' isolates pure F - F0."""
    from subhkl.viz.nodal_surfaces import infer_default_heterodyne_mode

    assert infer_default_heterodyne_mode("5vnq_no_HIS31_delta.mtz") == "delta"
    assert infer_default_heterodyne_mode("5vnq_no_HIS31_epsilon.mtz") == "delta"

    full_mtz = tmp_path / "5vnq.mtz"
    no_his_delta_mtz = tmp_path / "5vnq_no_HIS31_delta.mtz"

    # Large multi-atom macromolecular host + tiny single-proton perturbation (~1.2% of |F0|)
    host_atoms = [
        ((0.11, 0.23, 0.07), 95.0),
        ((0.42, 0.17, 0.31), 88.0),
        ((0.29, 0.61, 0.44), 76.0),
        ((0.67, 0.38, 0.19), 82.0),
    ]
    his_proton = [((0.25, 0.0, 0.0), -3.74)]
    ub, _ = _write_synthetic_phased_mtz(
        full_mtz,
        spacegroup_name="P 1",
        cell_params=(12.0, 12.0, 12.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[*host_atoms, *his_proton],
        d_min=2.5,
    )
    _write_synthetic_phased_mtz(
        no_his_delta_mtz,
        spacegroup_name="P 1",
        cell_params=(12.0, 12.0, 12.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=host_atoms,
        d_min=2.5,
    )

    payload = {"ub_matrix": ub.tolist(), "d_min": 2.5}
    res_auto, code_a, next_ref, next_het = process_nodal_surfaces_api_request(
        {"ref_mtz_path": str(full_mtz), "heterodyne_mode": "auto"},
        mtz_path=str(no_his_delta_mtz),
        ref_mtz_path=None,
        heterodyne_mode="delta",
        payload=payload,
    )
    assert code_a == 200
    assert next_het == "delta"
    nd_auto = res_auto["nodal_data"]
    assert nd_auto["heterodyne_mode"] == "delta"
    assert nd_auto["formula_label"] == "F₀*·(F − F₀)"
    assert nd_auto["re_surface"]["n_tris"] > 20

    # Switch to pure complex difference mode ΔF = F - F0 (strips out F0* phase winding)
    res_diff, code_d, _, next_het_d = process_nodal_surfaces_api_request(
        {"heterodyne_mode": "diff"},
        mtz_path=str(no_his_delta_mtz),
        ref_mtz_path=next_ref,
        heterodyne_mode=next_het,
        payload=payload,
    )
    assert code_d == 200
    assert next_het_d == "diff"
    nd_diff = res_diff["nodal_data"]
    assert nd_diff["heterodyne_mode"] == "diff"
    assert nd_diff["formula_label"] == "ΔF = F − F₀"
    assert nd_diff["re_surface"]["n_tris"] > 10

    # Verify rendered UI includes ΔF = F−F₀ option and syncNodalUI does not clobber state.heterodyneMode
    base_payload = build_rainbow_zone_payload()
    base_payload["nodal_data"] = nd_auto
    html = render_rainbow_html(base_payload)
    assert '<option value="diff">ΔF = F−F₀</option>' in html
    assert "const chosenMode = selHetMode.value ||" in html
    assert "nodalCtrl.applyCachedHeterodyneMode(chosenMode)" in html


def test_off_origin_roi_vortices_rendered_and_multirun_sample_peaks_preserved(
    tmp_path: Path,
):
    """Off-origin pan/peak bricks must render roi_vortices (not drop them for origin vortices), and frame-only switches must keep all runs in sample_peaks."""
    if shutil.which("node") is None:
        pytest.skip("node not installed")

    f_a = tmp_path / "no_delta.mtz"
    f_b = tmp_path / "no_eps.mtz"
    # Three-site difference so ΔF = F_a - F_b produces genuine 1D phase vortices off-origin around hkl=(3,0,-2)
    base_atoms = [((0.10, 0.20, 0.30), 25.0)]
    ub, _ = _write_synthetic_phased_mtz(
        f_a,
        spacegroup_name="P 1",
        cell_params=(14.0, 14.0, 18.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[
            *base_atoms,
            ((0.21, 0.14, 0.08), -3.74),
            ((0.44, 0.33, 0.19), 2.1),
        ],
        d_min=2.0,
    )
    _write_synthetic_phased_mtz(
        f_b,
        spacegroup_name="P 1",
        cell_params=(14.0, 14.0, 18.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[
            *base_atoms,
            ((0.37, 0.51, 0.27), -3.74),
        ],
        d_min=2.0,
    )

    nd_pan = compute_nodal_surfaces_payload(
        mtz_path=str(f_a),
        ub_matrix=ub,
        d_min=2.0,
        ref_mtz_path=str(f_b),
        heterodyne_mode="diff",
        roi_mode="pan",
        roi_center_hkl=[3.0, 0.0, -2.0],
        roi_radius_mult=3.0,
        roi_grid_size=32,
        vortex_grid_size=28,
    )
    assert len(nd_pan["roi_vortices"]) > 0

    from subhkl.viz.nodal_surfaces import get_nodal_surfaces_js

    nd_json = json.dumps(nd_pan)
    ub_json = json.dumps(ub.tolist())
    pan_center_g = (ub @ np.array([3.0, 0.0, -2.0])).tolist()
    js_driver = f"""
    {get_nodal_surfaces_js()}
    global.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
    let strokeCalls = 0;
    const mockCtx = {{
      setTransform() {{}}, clearRect() {{}}, save() {{}}, restore() {{}},
      beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, arc() {{}},
      fillRect() {{}}, strokeRect() {{}}, roundRect() {{}}, clip() {{}}, setLineDash() {{}},
      fillText() {{}}, drawImage() {{}},
      measureText: (txt) => ({{ width: String(txt).length * 6 }}),
      stroke() {{ strokeCalls++; }},
      fill() {{}},
      createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    }};
    const mockCanvas = {{
      width: 400, height: 400,
      getBoundingClientRect: () => ({{ width: 400, height: 400 }}),
      getContext: () => mockCtx,
    }};
    const state = {{
      showStereo: true, stereoViewMode: "recip3d",
      wulffYawDeg: 10, wulffPitchDeg: -10, wulffZoom: 1.0, wulffExpanded: true,
      wulffScope: "all_runs", wulffColorMode: "mtz_fcalc",
      showWulffFriedel: true, showNodalPoints: false, showZoneArcs: false,
      showNodalSurfacesRe: false, showNodalSurfacesIm: false, showPhaseVortices: true,
      nodalSurfaceAlpha: 0.5, nodalRoiMode: "pan", nodalRoiRadiusMult: 3.0,
      nodalPanCenterG: {json.dumps(pan_center_g)},
      dMin: 2.0, lamMin: 0.8, lamMax: 8.0, activeZones: new Set(),
    }};
    const ctrl = createNodalSurfacesController({{
      initialNodalData: {nd_json},
      state,
      mat3Mul: (A, B) => A.map((r, i) => [0,1,2].map(j => r[0]*B[0][j] + r[1]*B[1][j] + r[2]*B[2][j])),
      mat3Inv: () => [[14,0,0],[0,14,0],[0,0,18]],
      mat3Vec: (M, v) => [M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2], M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2], M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2]],
      getActiveGoniometerR: () => [[1,0,0],[0,1,0],[0,0,1]],
      getActiveUbMatrix: () => {ub_json},
      getActiveIncidentBeam: () => [0, 0, 1],
      getActiveSampleOffsetLab: () => [0, 0, 0],
      buildFullFaceDetectorRaycastPanels: () => [{{ bank: 1 }}],
      projectRayToDetectorWithGap: (kf) => ({{ onPanel: true, det_x: kf[0]*40, det_y: kf[1], det_el: kf[1]*40, bank: 1 }}),
      isSphericalDetectorView: () => false,
      detToScreen: (az, y) => [200 + az, 200 - y * 100],
      projectToWulff: (g, cx, cy, R) => {{
        const n = Math.hypot(g[0], g[1], g[2]) || 1;
        return [cx + R * (g[0]/n), cy - R * (g[1]/n), g[2] >= 0 ? 1 : -1, g[2]/n, 1.0];
      }},
      getColorCrossover: () => 0.5,
      getActiveZoneObjects: () => [],
      getWulffVisiblePool: () => ({{ visiblePeaks: [] }}),
      getWulffPeakColor: () => "#22d3ee",
      isSameReflection: (a, b) => a === b,
      setStatusLine: () => {{}},
      onUpdated: () => {{}},
    }});
    strokeCalls = 0;
    ctrl.renderWulffVortices(mockCtx, 200, 200, 160, true);
    const wulffVortexStrokes = strokeCalls;
    strokeCalls = 0;
    ctrl.render3DReciprocalView(mockCanvas, true);
    const recip3DVortexStrokes = strokeCalls;
    console.log(JSON.stringify({{ wulffVortexStrokes, recip3DVortexStrokes }}));
    """
    js_file = tmp_path / "run_off_origin_vor.js"
    js_file.write_text(js_driver, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_file)], capture_output=True, text=True, check=True
    )
    out_counts = json.loads(proc.stdout.strip())
    assert out_counts["wulffVortexStrokes"] > 0
    assert out_counts["recip3DVortexStrokes"] > 0

    # Verify merge_frame_only_payload -> apply_mtz_to_payload(..., update_sample_peaks=False) preserves multi-run sample_peaks
    pk_r0 = {
        "id": 1,
        "hkl": [2, 0, 2],
        "run_index": 0,
        "bank": 94,
        "wavelength": 3.5,
        "d_spacing": 3.1,
    }
    pk_r3 = {
        "id": 2,
        "hkl": [2, 0, -2],
        "run_index": 3,
        "bank": 87,
        "wavelength": 3.6,
        "d_spacing": 3.1,
    }
    prev_pl = build_rainbow_zone_payload()
    prev_pl.update(
        {
            "ub_matrix": ub.tolist(),
            "u_matrix": np.eye(3).tolist(),
            "b_matrix": ub.tolist(),
            "cell": [14.0, 14.0, 18.0, 90.0, 90.0, 90.0],
            "space_group": "P 1",
            "d_min": 2.0,
            "predicted_peaks": [pk_r0],
            "predicted_sample_peaks": [pk_r0, pk_r3],
            "sample_peaks": [pk_r0, pk_r3],
        }
    )
    prev_pl = apply_mtz_to_payload(prev_pl, str(f_a), compute_nodal=False)
    frame3_pl = build_rainbow_zone_payload()
    frame3_pl.update(
        {
            "ub_matrix": ub.tolist(),
            "u_matrix": np.eye(3).tolist(),
            "b_matrix": ub.tolist(),
            "cell": [14.0, 14.0, 18.0, 90.0, 90.0, 90.0],
            "space_group": "P 1",
            "d_min": 2.0,
            "frame_index": 3,
            "predicted_peaks": [pk_r3],
            "predicted_sample_peaks": [],
            "sample_peaks": [],
        }
    )
    merged_pl = merge_frame_only_payload(prev_pl, frame3_pl)
    updated_pl = apply_mtz_to_payload(
        merged_pl,
        str(f_a),
        select_mtz_color=False,
        compute_nodal=False,
        update_sample_peaks=False,
    )
    runs_present = {int(p["run_index"]) for p in updated_pl["sample_peaks"]}
    assert runs_present == {0, 3}


def test_signed_dnp_intensity_ref_contrast_and_fullrange_3d_refresh(tmp_path: Path):
    """Signed DNP intensity .mtz files support Ref F0 ΔI(F−F0) contrast, decouple from Careless |F_obs|^2, and trigger 3D redraws."""
    import gemmi

    dnp_a = tmp_path / "dnp_delta.mtz"
    dnp_b = tmp_path / "dnp_epsilon.mtz"

    hkls = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]],
        dtype=np.int32,
    )
    # Signed spin-contrast intensities: huge shared background + localized difference on (1, 1, 0)
    i_a = np.array([450.0, -520.0, 180.0, 960.0, -880.0, 60.0], dtype=np.float32)
    i_b = np.array([450.0, -520.0, 180.0, 810.0, -880.0, 60.0], dtype=np.float32)
    sig_i = np.full_like(i_a, 10.0)

    for path, ivals in ((dnp_a, i_a), (dnp_b, i_b)):
        mtz = gemmi.Mtz(with_base=True)
        mtz.spacegroup = gemmi.find_spacegroup_by_name("P 1")
        mtz.set_cell_for_all(gemmi.UnitCell(10.0, 10.0, 10.0, 90.0, 90.0, 90.0))
        mtz.add_column("I", "J")
        mtz.add_column("SIGI", "Q")
        data = np.column_stack([hkls.astype(np.float32), ivals, sig_i])
        mtz.set_data(data)
        mtz.write_to_file(str(path))

    ub = np.diag([0.1, 0.1, 0.1])
    base_payload = build_rainbow_zone_payload()
    base_payload["ub_matrix"] = ub.tolist()
    base_payload["u_matrix"] = np.eye(3).tolist()
    base_payload["b_matrix"] = ub.tolist()
    base_payload["cell"] = [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]
    base_payload["space_group"] = "P 1"
    base_payload["d_min"] = 2.0
    # Inject positive Careless merged_i to ensure signed DNP .mtz does NOT lock to positive |F_obs|^2
    for pk in base_payload.get("predicted_peaks", [])[:6]:
        pk["merged_i"] = 12.5

    enriched = apply_mtz_to_payload(base_payload, str(dnp_a), {"name": "dnp_delta.mtz"})
    assert enriched["mtz_has_phases"] is False
    assert enriched["mtz_is_signed_i"] is True
    assert enriched["mtz_scale_basis"] == "unit_wilson_rms"

    # Load dnp_epsilon.mtz as Ref F0 on intensity-only primary MTZ via API
    res_doc, status, next_ref, next_het = process_nodal_surfaces_api_request(
        {"ref_mtz_path": str(dnp_b)},
        mtz_path=str(dnp_a),
        ref_mtz_path=None,
        heterodyne_mode="delta",
        payload=enriched,
    )
    assert status == 200 and res_doc["ok"] is True
    assert res_doc["nodal_data"] is None or res_doc["nodal_data"]["has_phases"] is False
    assert res_doc["ref_mtz_overlay_name"] == "dnp_epsilon.mtz"
    ref_lu = res_doc["ref_mtz_i_asu_lookup"]
    f_lu = enriched["mtz_f_asu_lookup"]
    s_i = float(enriched["mtz_global_i_scale"])
    # Unchanged background reflection (1,0,0) cancels identically; responsive (1,1,0) preserves exact ΔI/S
    assert abs(f_lu["1,0,0"][3] - ref_lu["1,0,0"][1]) == 0.0
    assert np.isclose(
        f_lu["1,1,0"][3] - ref_lu["1,1,0"][1], (960.0 - 810.0) / s_i, atol=2e-4
    )

    # Frame-only roundtrip preserves signed flag & Ref F0 lookup
    slim = build_frame_only_response(enriched)
    assert "ref_mtz_i_asu_lookup" not in slim
    merged = merge_frame_only_payload(enriched, slim)
    assert merged["mtz_is_signed_i"] is True
    assert merged["ref_mtz_i_asu_lookup"] == ref_lu

    # Clear Ref F0 cleanly on intensity-only MTZ
    res_clr, status_clr, clr_ref, _ = process_nodal_surfaces_api_request(
        {"clear_ref_mtz": True},
        mtz_path=str(dnp_a),
        ref_mtz_path=next_ref,
        heterodyne_mode=next_het,
        payload=enriched,
    )
    assert status_clr == 200 and res_clr["ok"] is True and clr_ref is None
    assert enriched["ref_mtz_i_asu_lookup"] is None

    html = render_rainbow_html(enriched)
    assert '<option value="mtz_delta_i">Color: ΔI (F−F₀)</option>' in html
    assert 'id="btn-colorscale-fullrange"' not in html
    assert "has-out-wings" not in html
    assert "badge-colorscale-oor" not in html
    assert "repeating-linear-gradient(-45deg" not in html
    assert (
        'id="slider-color-emphasis" min="0.00" max="1.00" step="0.01" value="0.50"'
        in html
    )

    if shutil.which("node") is None:
        return

    import re

    from subhkl.viz.nodal_surfaces import get_nodal_surfaces_js

    inline_js = re.findall(r"<script>([\s\S]*?)</script>", html)[-1]
    fn_names = [
        "getColorCrossover",
        "applyCrossoverCurve",
        "isQuantileSnrColorMode",
        "computeQuantileScaleBounds",
        "isigiToColor",
        "buildColorscaleGradientSpec",
    ]
    extracted_fns = []
    for fn_name in fn_names:
        m = re.search(rf"\bfunction\s+{fn_name}\s*\(", inline_js)
        assert m is not None, f"Missing JS function {fn_name}"
        start = m.start()
        depth = 0
        in_str = None
        esc = False
        idx = m.end() - 1
        while idx < len(inline_js):
            ch = inline_js[idx]
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif in_str:
                if ch == in_str:
                    in_str = None
            elif ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    extracted_fns.append(inline_js[start : idx + 1])
                    break
            idx += 1

    js_driver = f"""
    const DEFAULT_COLOR_CROSSOVER = 0.38;
    const DEFAULT_COLOR_PERCENTILE = 0.50;
    const ORBIT_PALETTE = ["#ff38b4", "#00e5ff"];
    {get_nodal_surfaces_js()}
    let fillCalls = 0;
    const mockCtx = {{
      setTransform() {{}}, clearRect() {{}}, save() {{}}, restore() {{}},
      beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, arc() {{}},
      fillRect() {{}}, strokeRect() {{}}, roundRect() {{}}, clip() {{}}, setLineDash() {{}},
      fillText() {{}}, drawImage() {{}},
      measureText: (txt) => ({{ width: String(txt).length * 6 }}),
      stroke() {{}},
      fill() {{ fillCalls++; }},
      createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    }};
    const mockCanvas = {{
      width: 320, height: 320,
      getBoundingClientRect: () => ({{ width: 320, height: 320 }}),
      getContext: () => mockCtx,
    }};
    let overlaySig = "dnp_delta.mtz||6|1";
    const state = {{
      showStereo: true, stereoViewMode: "recip3d",
      wulffYawDeg: 0, wulffPitchDeg: 0, wulffZoom: 1.0, wulffExpanded: false,
      wulffScope: "all_runs", wulffColorMode: "mtz_delta_i",
      colorPercentile: 0.50, colorCrossover: 0.38,
      showWulffFriedel: true, showNodalPoints: false, showZoneArcs: false,
      showNodalSurfacesRe: false, showNodalSurfacesIm: false, showPhaseVortices: false,
      dMin: 2.0, lamMin: 0.8, lamMax: 8.0, activeZones: new Set(),
    }};
    // Synthetic signed DNP distribution: 201 distinct bulk reflections in [-0.24, +0.24],
    // high-percentile responsive peaks +0.85, +1.18, extreme +746000.0, and negative -0.92, -1.45
    const dist = [];
    for (let k = 0; k <= 200; k++) dist.push((k - 100) * 0.0024);
    dist.push(0.85, 1.18, 746000.0, -0.92, -1.45);
    let b = null;
    function getPeakDataAvailability() {{
      return {{ isSignedMtz: true, mtzDeltaIBounds: b }};
    }}
    function residualToColor() {{ return "rgba(0,0,0,1)"; }}
    function scaleToColor() {{ return "rgba(0,0,0,1)"; }}
    function hexToRgba() {{ return "rgba(0,0,0,1)"; }}
    function wavelengthToColor() {{ return "rgba(0,0,0,1)"; }}
    {"\n".join(extracted_fns)}
    b = computeQuantileScaleBounds(dist, -1, 0, 1);

    const ctrl = createNodalSurfacesController({{
      initialNodalData: null,
      state,
      mat3Mul: (A, B) => A,
      mat3Inv: () => [[10,0,0],[0,10,0],[0,0,10]],
      mat3Vec: (M, v) => [M[0][0]*v[0], M[1][1]*v[1], M[2][2]*v[2]],
      getActiveGoniometerR: () => [[1,0,0],[0,1,0],[0,0,1]],
      getActiveUbMatrix: () => [[0.1,0,0],[0,0.1,0],[0,0,0.1]],
      getActiveIncidentBeam: () => [0, 0, 1],
      getActiveSampleOffsetLab: () => [0, 0, 0],
      buildFullFaceDetectorRaycastPanels: () => [],
      projectRayToDetectorWithGap: () => ({{ onPanel: false }}),
      isSphericalDetectorView: () => false,
      detToScreen: () => [0, 0],
      projectToWulff: () => [0, 0, 1, 1, 1],
      getColorCrossover,
      getMtzOverlaySig: () => overlaySig,
      getActiveZoneObjects: () => [],
      getWulffVisiblePool: () => ({{ visiblePeaks: [{{ id: 1, hkl: [1, 1, 0], d_spacing: 7.0 }}] }}),
      getWulffPeakColor: () => "#ff5500",
      isSameReflection: (a, b) => a === b,
      setStatusLine: () => {{}},
      onUpdated: () => {{}},
    }});
    ctrl.render3DReciprocalView(mockCanvas, false);
    const f1 = fillCalls;
    ctrl.render3DReciprocalView(mockCanvas, false);
    const fCached = fillCalls;
    overlaySig = "dnp_epsilon.mtz||6|1";
    ctrl.render3DReciprocalView(mockCanvas, false);
    const fAfterMtzSwap = fillCalls;

    // At 50th percentile (0.50), median maps to Champagne-Gold and +746000 outlier does not crush bulk
    state.colorPercentile = 0.50;
    const spec50 = buildColorscaleGradientSpec("mtz_delta_i", 0.50);
    const colBulkPos50 = isigiToColor(0.18, 1.0, b);
    const colMed50 = isigiToColor(b.median, 1.0, b);

    // Drag slider to 99th percentile (0.99): bulk cools down while top 1% (+0.85, +1.18, +746000) separate cleanly
    state.colorPercentile = 0.99;
    ctrl.render3DReciprocalView(mockCanvas, false);
    const fAfterPct99 = fillCalls;
    const spec99 = buildColorscaleGradientSpec("mtz_delta_i", 0.99);
    const colBulkPos99 = isigiToColor(0.18, 1.0, b);
    const colPosA99 = isigiToColor(0.85, 1.0, b);
    const colPosB99 = isigiToColor(1.18, 1.0, b);
    const colPosMax99 = isigiToColor(746000.0, 1.0, b);

    // Drag slider to 1st percentile (0.01): negative tail (-0.92, -1.45) separates cleanly
    state.colorPercentile = 0.01;
    ctrl.render3DReciprocalView(mockCanvas, false);
    const fAfterPct01 = fillCalls;
    const spec01 = buildColorscaleGradientSpec("mtz_delta_i", 0.01);
    const colNegA01 = isigiToColor(-0.92, 1.0, b);
    const colNegB01 = isigiToColor(-1.45, 1.0, b);

    console.log(JSON.stringify({{
      f1, fCached, fAfterMtzSwap, fAfterPct99, fAfterPct01,
      min: b.min, max: b.max,
      spec50Label: spec50.label, spec99Label: spec99.label, spec01Label: spec01.label,
      colBulkPos50, colBulkPos99, colMed50,
      colPosA99, colPosB99, colPosMax99,
      colNegA01, colNegB01,
    }}));
    """
    js_file = tmp_path / "run_dnp_refresh.js"
    js_file.write_text(js_driver, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_file)], capture_output=True, text=True, check=True
    )
    res = json.loads(proc.stdout.strip())
    assert res["f1"] > 0
    assert res["fCached"] == res["f1"]
    assert res["fAfterMtzSwap"] > res["fCached"]
    assert res["fAfterPct99"] > res["fAfterMtzSwap"]
    assert res["fAfterPct01"] > res["fAfterPct99"]
    assert np.isclose(res["min"], -1.45, atol=1e-6)
    assert np.isclose(res["max"], 746000.0, atol=1e-6)
    assert "(P50%)" in res["spec50Label"]
    assert "(P99%)" in res["spec99Label"]
    assert "(P1%)" in res["spec01Label"]
    assert res["colMed50"] == "rgba(254, 232, 170, 1.000)"
    assert res["colBulkPos50"] != res["colBulkPos99"]
    assert len({res["colPosA99"], res["colPosB99"], res["colPosMax99"]}) == 3
    assert res["colNegA01"] != res["colNegB01"]


def test_antinodal_im0_manifold_and_3d_morse_capsules(tmp_path: Path):
    """Antinodal regions on Im(W)=0 carry Re(W) scalars, 3D Morse maxima reject saddles & orient capsules along softest curvature, and slider filters live."""
    # 1. Exact synthetic 3D test: anisotropic positive maximum + isotropic negative minimum + saddle point (must be rejected!)
    ub_id = np.diag([0.1, 0.1, 0.1])
    grid = np.linspace(-3.0, 3.0, 41)
    hh, kk, ll = np.meshgrid(grid, grid, grid, indexing="ij")
    # Positive triaxial ridge maximum at hkl = (1.18, -0.72, 0.44), distinct curvatures along h (1.0), k (3.0), l (7.0)
    pos_peak = 120.0 * np.exp(
        -(0.5 * (hh - 1.18) ** 2 + 1.5 * (kk + 0.72) ** 2 + 3.5 * (ll - 0.44) ** 2)
    )
    # Negative isotropic antinode (maximum of -Re W) at hkl = (-1.35, 0.88, -0.55)
    neg_peak = -95.0 * np.exp(
        -2.5 * ((hh + 1.35) ** 2 + (kk - 0.88) ** 2 + (ll + 0.55) ** 2)
    )
    # Pure index-2 saddle bump around (0.0, 1.8, 0.0): concave in h,k but convex in l -> NOT a Morse maximum!
    saddle_env = np.exp(-1.5 * (hh**2 + (kk - 1.8) ** 2 + ll**2))
    saddle_term = (
        55.0 * (1.0 - 2.0 * hh**2 - 2.0 * (kk - 1.8) ** 2 + 3.5 * ll**2) * saddle_env
    )
    Z_syn = (pos_peak + neg_peak + saddle_term) + 1j * (0.4 * hh)

    extrema = extract_morse_maxima_3d(
        Z_syn,
        grid,
        grid,
        grid,
        ub_id,
        mean_g_star=0.1,
        g_max=0.6,
    )
    pos_ext = [e for e in extrema if e["sign"] > 0 and e["abs_val"] > 80.0]
    neg_ext = [e for e in extrema if e["sign"] < 0 and e["abs_val"] > 70.0]
    assert len(pos_ext) == 1
    assert len(neg_ext) == 1
    # Sub-voxel refinement recovers true critical coordinates accurately
    assert np.allclose(pos_ext[0]["hkl_cont"], [1.18, -0.72, 0.44], atol=0.05)
    assert np.allclose(neg_ext[0]["hkl_cont"], [-1.35, 0.88, -0.55], atol=0.05)
    # Triaxial positive extremum provides right-handed orthonormal axes_g and ordered 1σ semi-axes s0 > s1 > s2
    axes_pos = np.asarray(pos_ext[0]["axes_g"], dtype=np.float64)
    semi_pos = np.asarray(pos_ext[0]["semi_1sigma_g"], dtype=np.float64)
    assert axes_pos.shape == (3, 3)
    assert np.allclose(axes_pos @ axes_pos.T, np.eye(3), atol=1e-5)
    assert np.isclose(np.linalg.det(axes_pos), 1.0, atol=1e-5)
    assert semi_pos[0] > semi_pos[1] * 1.25 > semi_pos[2] * 1.25 > 0.0
    assert abs(pos_ext[0]["axis_g"][0]) > 0.96
    assert pos_ext[0]["aspect"] > 1.8
    assert pos_ext[0]["half_len_g"] > 0.0
    # Isotropic negative antinode has all three 1σ semi-axes nearly equal (s0 ≈ s1 ≈ s2)
    semi_neg = np.asarray(neg_ext[0]["semi_1sigma_g"], dtype=np.float64)
    assert semi_neg[0] / semi_neg[2] < 1.08
    assert neg_ext[0]["aspect"] < 1.08
    assert neg_ext[0]["half_len_g"] / neg_ext[0]["radius_g"] < 0.08
    # Saddle around (0, 1.8, 0) must be rejected by strict Hessian definiteness
    for e in extrema:
        assert (
            np.linalg.norm(np.array(e["hkl_cont"]) - np.array([0.0, 1.8, 0.0])) > 0.45
        )

    # 2. End-to-end heterodyne tautomer payload + UI + NodeJS live percentile slider & capsule hit-testing
    f_delta = tmp_path / "his_delta.mtz"
    f_ref = tmp_path / "his_deprot.mtz"
    heavy = [((0.12, 0.24, 0.31), 22.0), ((0.43, 0.11, 0.62), 16.0)]
    ub, _ = _write_synthetic_phased_mtz(
        f_delta,
        spacegroup_name="P 1",
        cell_params=(12.0, 12.0, 15.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[*heavy, ((0.28, 0.51, 0.19), -3.74)],
        d_min=2.0,
    )
    _write_synthetic_phased_mtz(
        f_ref,
        spacegroup_name="P 1",
        cell_params=(12.0, 12.0, 15.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=heavy,
        d_min=2.0,
    )
    nd = compute_nodal_surfaces_payload(
        mtz_path=str(f_delta),
        ub_matrix=ub,
        d_min=2.0,
        ref_mtz_path=str(f_ref),
        heterodyne_mode="delta",
        roi_radius_mult=6.5,
        roi_grid_size=36,
        vortex_grid_size=30,
    )
    assert nd["im_surface"]["n_tris"] > 20
    assert len(nd["im_surface"]["re_vals_b64"]) > 0
    assert "re_brick" in nd and len(nd["re_brick"]["dims"]) == 3
    assert nd["re_brick"]["scale"] > 0.0
    assert len(nd["re_brick"]["vals_i16_b64"]) > 0
    assert len(nd["antinode_quantiles"]) == 101
    assert len(nd["antinode_tail_quantiles"]) == 101
    assert len(nd["antinode_apex_quantiles"]) == 101
    assert len(nd["antinode_log_tail_quantiles"]) == 251
    assert len(nd["detector_antinode_tail_quantiles"]) == 101
    assert len(nd["detector_antinode_apex_quantiles"]) == 101
    assert len(nd["detector_antinode_log_tail_quantiles"]) == 251
    assert nd["antinode_quantiles"] == nd["detector_antinode_quantiles"]
    assert nd["antinode_tail_quantiles"] == nd["detector_antinode_tail_quantiles"]
    assert nd["antinode_apex_quantiles"] == nd["detector_antinode_apex_quantiles"]
    assert (
        nd["antinode_log_tail_quantiles"] == nd["detector_antinode_log_tail_quantiles"]
    )
    assert len(nd["morse_maxima"]) >= 4
    max_morse_brick = max(abs(float(m["re_val"])) for m in nd["morse_maxima"])
    assert nd["antinode_quantiles"][-1] >= max_morse_brick - 1e-5

    pl = build_rainbow_zone_payload()
    pl["nodal_data"] = nd
    html = render_rainbow_html(pl)
    assert 'id="btn-nodal-antinodes"' in html
    assert 'id="btn-nodal-morse"' in html
    assert 'id="antinode-slider-shell"' in html
    assert 'id="slider-antinode-pct" min="0" max="1000"' in html
    assert (
        '<input type="text" id="lbl-antinode-pct" class="nodal-pct-readout" value="99.95%"'
        in html
    )
    assert ".antinode-slider-shell.out-of-range::before" in html

    if shutil.which("node") is None:
        return

    js_driver = f"""
    {get_nodal_surfaces_js()}
    global.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
    let strokeCalls = 0;
    let fillCalls = 0;
    const textsDrawn = [];
    const mockCtx = {{
      setTransform() {{}}, clearRect() {{}}, save() {{}}, restore() {{}},
      beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, arc() {{}},
      fillRect() {{}}, strokeRect() {{}}, roundRect() {{}}, clip() {{}}, setLineDash() {{}},
      fillText(txt) {{ textsDrawn.push(String(txt)); }},
      drawImage() {{}},
      measureText: (txt) => ({{ width: String(txt).length * 6 }}),
      stroke() {{ strokeCalls++; }},
      fill() {{ fillCalls++; }},
      createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    }};
    const mockCanvas = {{
      width: 420, height: 420,
      getBoundingClientRect: () => ({{ width: 420, height: 420 }}),
      getContext: () => mockCtx,
    }};
    const state = {{
      showStereo: true, stereoViewMode: "recip3d",
      wulffYawDeg: 15, wulffPitchDeg: -18, wulffZoom: 1.0, recip3dZoom: 1.0, wulffExpanded: true,
      wulffScope: "all_runs", wulffColorMode: "mtz_fcalc",
      colorPercentile: 0.50, colorCrossover: 0.38,
      showWulffFriedel: false, showNodalPoints: false, showZoneArcs: false,
      showNodalSurfacesRe: false, showNodalSurfacesIm: true, showPhaseVortices: false,
      showAntinodes: true, showMorseCapsules: true, antinodePercentile: 0.0,
      nodalSurfaceAlpha: 0.56, nodalRoiMode: "origin", nodalRoiRadiusMult: 6.5,
      dMin: 2.0, lamMin: 0.8, lamMax: 8.0, activeZones: new Set(),
    }};
    const ctrl = createNodalSurfacesController({{
      initialNodalData: {json.dumps(nd)},
      state,
      mat3Mul: (A, B) => A.map((r) => [0,1,2].map(j => r[0]*B[0][j] + r[1]*B[1][j] + r[2]*B[2][j])),
      mat3Inv: () => [[12,0,0],[0,12,0],[0,0,15]],
      mat3Vec: (M, v) => [M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2], M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2], M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2]],
      getActiveGoniometerR: () => [[1,0,0],[0,1,0],[0,0,1]],
      getActiveUbMatrix: () => {json.dumps(ub.tolist())},
      getActiveIncidentBeam: () => [0, 0, 1],
      getActiveSampleOffsetLab: () => [0, 0, 0],
      buildFullFaceDetectorRaycastPanels: () => [],
      projectRayToDetectorWithGap: () => ({{ onPanel: false }}),
      isSphericalDetectorView: () => false,
      detToScreen: () => [0, 0],
      projectToWulff: () => [0, 0, 1, 1, 1],
      getColorCrossover: () => 0.38,
      getActiveZoneObjects: () => [],
      getWulffVisiblePool: () => ({{ visiblePeaks: [] }}),
      getWulffPeakColor: () => "#22d3ee",
      isSameReflection: (a, b) => a === b,
      setStatusLine: () => {{}},
      onUpdated: () => {{}},
    }});
    const roi = ctrl.resolveLiveRoi();
    const subPeakRoi = {{
      mode: "peak",
      centerG: [0.16, 0.0, 0.0],
      radiusG: 0.14,
      slabActive: false,
      slabNormal: [0, 0, 1],
      slabCenterDot: 0,
      slabHalfThick: 1,
    }};
    state.antinodePercentile = 0.0;
    const st0 = ctrl.resolveAntinodeThreshold(roi);
    ctrl.render3DReciprocalView(mockCanvas, true);
    const fills0 = fillCalls;

    fillCalls = 0; strokeCalls = 0; textsDrawn.length = 0;
    state.antinodePercentile = 0.80;
    const st80 = ctrl.resolveAntinodeThreshold(roi);
    const st80Sub = ctrl.resolveAntinodeThreshold(subPeakRoi);
    const detTh80 = ctrl.resolveDetectorMorseThreshold();
    ctrl.render3DReciprocalView(mockCanvas, true);
    const fills80 = fillCalls;

    state.antinodePercentile = 0.9625;
    const st9625 = ctrl.resolveAntinodeThreshold(roi);
    const st9625Sub = ctrl.resolveAntinodeThreshold(subPeakRoi);
    const detTh9625 = ctrl.resolveDetectorMorseThreshold();

    state.antinodePercentile = 0.9995;
    const st9995 = ctrl.resolveAntinodeThreshold(roi);
    const detTh9995 = ctrl.resolveDetectorMorseThreshold();

    state.antinodePercentile = 1.00;
    const st100 = ctrl.resolveAntinodeThreshold(roi);
    const st100Sub = ctrl.resolveAntinodeThreshold(subPeakRoi);
    ctrl.render3DReciprocalView(mockCanvas, true);
    const detTh100 = ctrl.resolveDetectorMorseThreshold();

    // Verify 3D antinode pockets render independently when Im=0 & Morse capsules are OFF
    state.showNodalSurfacesIm = false;
    state.showMorseCapsules = false;
    state.showAntinodes = true;

    fillCalls = 0; textsDrawn.length = 0;
    state.antinodePercentile = 0.0;
    ctrl.render3DReciprocalView(mockCanvas, true);
    const fillsImOff0 = fillCalls;

    fillCalls = 0; textsDrawn.length = 0;
    state.antinodePercentile = 0.80;
    ctrl.render3DReciprocalView(mockCanvas, true);
    const fillsImOff80 = fillCalls;
    const textsImOff80 = textsDrawn.slice();

    fillCalls = 0;
    state.antinodePercentile = 1.00;
    ctrl.render3DReciprocalView(mockCanvas, true);
    const fillsImOff100 = fillCalls;

    // Verify Morse ellipsoid hover callout + HUD pill ("ellipsoids • dM≤...σ") render cleanly
    state.showMorseCapsules = true;
    state.morseMahalSigma = 1.65;
    const topM = {json.dumps(nd["morse_maxima"][0])};
    ctrl.setHoveredMorse(topM);
    textsDrawn.length = 0;
    ctrl.render3DReciprocalView(mockCanvas, true);

    console.log(JSON.stringify({{
      st0, st80, st80Sub, detTh80,
      st9625, st9625Sub, detTh9625,
      st9995, detTh9995,
      st100, st100Sub, detTh100,
      fills0, fills80,
      fillsImOff0, fillsImOff80, fillsImOff100,
      textsImOff80,
      strokesAt80: strokeCalls,
      textsAfterHover: textsDrawn,
    }}));
    """
    js_file = tmp_path / "run_antinode_morse.js"
    js_file.write_text(js_driver, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_file)], capture_output=True, text=True, check=True
    )
    out = json.loads(proc.stdout.strip())
    assert out["st0"]["tau"] == 0.0
    assert (
        0.0
        < out["st80"]["tau"]
        < out["st9625"]["tau"]
        < out["st9995"]["tau"]
        < out["st100"]["tau"]
    )
    # Unified global sample quantile: 3D ROI threshold === sub-ROI threshold === 2D detector threshold
    assert abs(out["st80"]["tau"] - out["st80Sub"]["tau"]) < 1e-9
    assert abs(out["st80"]["tau"] - out["detTh80"]["tau"]) < 1e-9
    assert abs(out["st9625"]["tau"] - out["st9625Sub"]["tau"]) < 1e-9
    assert abs(out["st9625"]["tau"] - out["detTh9625"]["tau"]) < 1e-9
    assert abs(out["st9995"]["tau"] - out["detTh9995"]["tau"]) < 1e-9
    assert abs(out["st100"]["tau"] - out["st100Sub"]["tau"]) < 1e-9
    assert abs(out["st100"]["tau"] - out["detTh100"]["tau"]) < 1e-9
    assert (
        out["st0"]["activeMorseCount"]
        >= out["st80"]["activeMorseCount"]
        >= out["st9625"]["activeMorseCount"]
        >= out["st9995"]["activeMorseCount"]
        >= out["st100"]["activeMorseCount"]
        >= 1
    )
    assert out["st0"]["activeMorseCount"] > out["st9995"]["activeMorseCount"]
    # At 100%, only the global top Morse extremum (and its exact Friedel mate) survives
    assert out["st100"]["activeMorseCount"] <= 2
    assert out["fills0"] > out["fills80"] > 0
    # 3D antinode pockets render independently of Im=0 and shrink monotonically 0% -> 80% -> 100%
    assert out["fillsImOff0"] > out["fillsImOff80"] > out["fillsImOff100"] > 0
    assert any("3D Antinodes" in t for t in out["textsImOff80"])
    assert not any("Im[" in t for t in out["textsImOff80"])
    assert out["strokesAt80"] > 0
    assert any("∇Re=0" in t for t in out["textsAfterHover"])
    assert any("ellipsoids • dM≤1.65σ" in t for t in out["textsAfterHover"])


def test_focused_antinode_slider_overdrag_and_manual_entry(tmp_path: Path):
    """Verify non-linear log-tail [1e-3 -> 1e-5 -> 100%] (0.999–1.0) slider, default 99.95% (5e-4), hatched overdrag to 0%, and percentile/q manual entry."""
    if shutil.which("node") is None:
        return

    html = render_rainbow_html(build_rainbow_zone_payload())
    helpers_start = html.index("const ANTI_DEFAULT_PCT01 = 0.9995;")
    helpers_end = html.index("function syncNodalUI()", helpers_start)
    helpers_js = html[helpers_start:helpers_end]

    sync_start = html.index(
        "const pct01Cur = Math.max(0.0, Math.min(1.0, Number(state.antinodePercentile"
    )
    sync_end = html.index("const mahalSigma =", sync_start)
    sync_js_block = html[sync_start:sync_end]

    start_idx = html.index("function applyAntinodePercentile(pct01, announce)")
    end_idx = html.index("const btnLoadRefMtz =", start_idx)
    slider_js_block = html[start_idx:end_idx]

    js_test = f"""
    function makeEl(initVal = "") {{
      const listeners = {{}};
      const classes = new Set();
      const styles = {{}};
      return {{
        value: initVal,
        disabled: false,
        title: "",
        listeners,
        classList: {{
          toggle(c, on) {{ if (on) classes.add(c); else classes.delete(c); }},
          contains(c) {{ return classes.has(c); }},
        }},
        style: {{
          setProperty(k, v) {{ styles[k] = v; }},
          getProperty(k) {{ return styles[k]; }},
        }},
        addEventListener(ev, fn) {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
        dispatch(ev, payload = {{}}) {{
          const evObj = Object.assign({{ preventDefault() {{}} }}, payload);
          (listeners[ev] || []).forEach(fn => fn(evObj));
        }},
        focus() {{ document.activeElement = this; this.dispatch("focus"); }},
        blur() {{ if (document.activeElement === this) document.activeElement = null; this.dispatch("blur"); }},
        select() {{}},
        setPointerCapture() {{}},
        releasePointerCapture() {{}},
        getBoundingClientRect: () => ({{ left: 200, width: 68 }}),
      }};
    }}

    const shAntiPct = makeEl();
    const slAntiPct = makeEl("138");
    const lblAntiPct = makeEl("99.95%");
    const dom = {{
      "antinode-slider-shell": shAntiPct,
      "slider-antinode-pct": slAntiPct,
      "lbl-antinode-pct": lblAntiPct,
    }};
    const document = {{
      activeElement: null,
      getElementById: (id) => dom[id] || null,
    }};
    const window = makeEl();
    const hasPhasedMtz = true;
    const state = {{
      showAntinodes: true,
      showMorseCapsules: true,
      stereoViewMode: "recip3d",
      antinodePercentile: 0.9995,
    }};
    let _lastDetRenderSig = "x";
    let _lastWulffRenderSig = "x";
    function renderStereoInset() {{}}
    function renderDetector() {{}}
    function announceDetectorMorseSummary() {{}}
    {helpers_js}
    function syncNodalUI() {{
      {sync_js_block}
    }}
    {slider_js_block}

    syncNodalUI();
    const initSnap = {{
      pct: state.antinodePercentile,
      knob: slAntiPct.value,
      lbl: lblAntiPct.value,
      hatched: shAntiPct.classList.contains("out-of-range"),
    }};

    // 1. Log-tail landmarks along usableW=58 (trackLeft = 205), default [0.999, 1.0] range:
    // u=0 (x=205) -> 99.9% (q=1e-3); u=0.46 -> 99.99% (q=1e-4); u=0.92 -> 99.999% (q=1e-5); u=1.0 (x=263) -> 100%
    slAntiPct.dispatch("pointerdown", {{ button: 0, pointerId: 1, clientX: 205 }});
    const leftStopSnap = {{ pct: state.antinodePercentile, knob: slAntiPct.value, lbl: lblAntiPct.value, hatched: shAntiPct.classList.contains("out-of-range") }};

    slAntiPct.dispatch("pointermove", {{ pointerId: 1, clientX: 205 + 0.46 * 58 }});
    const q1e4Snap = {{ pct: state.antinodePercentile, knob: slAntiPct.value, lbl: lblAntiPct.value, hatched: shAntiPct.classList.contains("out-of-range") }};

    slAntiPct.dispatch("pointermove", {{ pointerId: 1, clientX: 205 + 0.92 * 58 }});
    const q1e5Snap = {{ pct: state.antinodePercentile, knob: slAntiPct.value, lbl: lblAntiPct.value, hatched: shAntiPct.classList.contains("out-of-range") }};

    slAntiPct.dispatch("pointermove", {{ pointerId: 1, clientX: 263 }});
    const top100Snap = {{ pct: state.antinodePercentile, knob: slAntiPct.value, lbl: lblAntiPct.value, hatched: shAntiPct.classList.contains("out-of-range") }};

    // 2. Overdrag 70px past left stop (x = 205 - 70 = 135 => 90%): knob stays pinned at 0, bar hatched!
    slAntiPct.dispatch("pointermove", {{ pointerId: 1, clientX: 135 }});
    slAntiPct.dispatch("pointerup", {{ pointerId: 1 }});
    const overSnap1 = {{
      pct: state.antinodePercentile,
      knob: slAntiPct.value,
      lbl: lblAntiPct.value,
      hatched: shAntiPct.classList.contains("out-of-range"),
    }};

    // 3. Grab pinned left knob again (clientX = 205) -> NO jump, then drag another 100px left -> clamps to 0%!
    slAntiPct.dispatch("pointerdown", {{ button: 0, pointerId: 2, clientX: 205 }});
    const regrabNoJump = state.antinodePercentile;
    slAntiPct.dispatch("pointermove", {{ pointerId: 2, clientX: 105 }});
    slAntiPct.dispatch("pointerup", {{ pointerId: 2 }});
    const zeroSnap = {{
      pct: state.antinodePercentile,
      knob: slAntiPct.value,
      lbl: lblAntiPct.value,
      hatched: shAntiPct.classList.contains("out-of-range"),
    }};

    // 4. Manual entry: percentile ("82.5%"), log-tail ("2e-4" => 99.98%, "10^-3" => 99.9%, "q=0.01" => 99% hatched)
    const enterText = (txt) => {{
      lblAntiPct.focus();
      lblAntiPct.value = txt;
      lblAntiPct.dispatch("keydown", {{ key: "Enter" }});
      return {{
        pct: state.antinodePercentile,
        knob: slAntiPct.value,
        lbl: lblAntiPct.value,
        hatched: shAntiPct.classList.contains("out-of-range"),
      }};
    }};
    const manualLow = enterText("82.5%");
    const manual2e4 = enterText("2e-4");
    const manualPow = enterText("10^-3");
    const manualQ = enterText("q=0.01");

    // 5. Unpressed mouse cursor movement (buttons: 0) NEVER mutates tau percentile even if pointerup was missed!
    slAntiPct.dispatch("pointerdown", {{ button: 0, buttons: 1, pointerId: 9, clientX: 205 }});
    const pctBeforeUnpressedHover = state.antinodePercentile;
    slAntiPct.dispatch("pointermove", {{ pointerId: 9, buttons: 0, clientX: 263 }});
    const pctAfterUnpressedHover = state.antinodePercentile;
    slAntiPct.dispatch("pointermove", {{ pointerId: 9, buttons: 1, clientX: 263 }});
    const pctAfterCancelledMove = state.antinodePercentile;

    console.log(JSON.stringify({{
      initSnap, leftStopSnap, q1e4Snap, q1e5Snap, top100Snap,
      overSnap1, regrabNoJump, zeroSnap,
      manualLow, manual2e4, manualPow, manualQ,
      pctBeforeUnpressedHover, pctAfterUnpressedHover, pctAfterCancelledMove,
    }}));
    """
    f_js = tmp_path / "slider_overdrag_test.js"
    f_js.write_text(js_test, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(f_js)], capture_output=True, text=True, check=True
    )
    res = json.loads(proc.stdout.strip())
    # Default is 99.95% (q = 5e-4), inside [0.999, 1.0] track (knob = 138), un-hatched
    assert abs(res["initSnap"]["pct"] - 0.9995) < 1e-7
    assert res["initSnap"]["knob"] == "138"
    assert res["initSnap"]["lbl"] == "99.95%"
    assert res["initSnap"]["hatched"] is False

    # Log-tail track landmarks: 99.9% (u=0) -> 99.99% (u=0.46) -> 99.999% (u=0.92) -> 100% (u=1.0)
    assert abs(res["leftStopSnap"]["pct"] - 0.999) < 1e-7
    assert res["leftStopSnap"]["knob"] == "0"
    assert res["leftStopSnap"]["lbl"] == "99.9%"
    assert res["leftStopSnap"]["hatched"] is False
    assert abs(res["q1e4Snap"]["pct"] - 0.9999) < 1e-7
    assert res["q1e4Snap"]["knob"] == "460"
    assert res["q1e4Snap"]["lbl"] == "99.99%"
    assert abs(res["q1e5Snap"]["pct"] - 0.99999) < 1e-8
    assert res["q1e5Snap"]["knob"] == "920"
    assert res["q1e5Snap"]["lbl"] == "99.999%"
    assert res["top100Snap"]["pct"] == 1.0
    assert res["top100Snap"]["knob"] == "1000"
    assert res["top100Snap"]["lbl"] == "100%"

    # Left overdrag keeps knob pinned at 0 while updating percentile & hatching the slider bar
    assert abs(res["overSnap1"]["pct"] - 0.90) < 1e-6
    assert res["overSnap1"]["knob"] == "0"
    assert res["overSnap1"]["lbl"] == "90%"
    assert res["overSnap1"]["hatched"] is True

    # Re-grabbing the pinned left knob preserves current <99.9% value without jumping, and reaches 0%
    assert abs(res["regrabNoJump"] - 0.90) < 1e-6
    assert res["zeroSnap"]["pct"] == 0.0
    assert res["zeroSnap"]["knob"] == "0"
    assert res["zeroSnap"]["lbl"] == "0%"
    assert res["zeroSnap"]["hatched"] is True

    # Manual entry accepts both percentiles and log-tail q notation
    assert abs(res["manualLow"]["pct"] - 0.825) < 1e-6
    assert res["manualLow"]["knob"] == "0"
    assert res["manualLow"]["hatched"] is True
    assert abs(res["manual2e4"]["pct"] - 0.9998) < 1e-7
    assert res["manual2e4"]["lbl"] == "99.98%"
    assert res["manual2e4"]["hatched"] is False
    assert abs(res["manualPow"]["pct"] - 0.999) < 1e-7
    assert res["manualPow"]["lbl"] == "99.9%"
    assert res["manualPow"]["hatched"] is False
    assert abs(res["manualQ"]["pct"] - 0.99) < 1e-7
    assert res["manualQ"]["lbl"] == "99%"
    assert res["manualQ"]["hatched"] is True

    # Unpressed cursor movement (buttons: 0) cancels dangling drag without changing tau (anti-jump re-grab keeps 0.99)!
    assert abs(res["pctBeforeUnpressedHover"] - 0.99) < 1e-7
    assert abs(res["pctAfterUnpressedHover"] - 0.99) < 1e-7
    assert abs(res["pctAfterCancelledMove"] - 0.99) < 1e-7


def test_detector_morse_mahalanobis_full_sphere_mapping(tmp_path):
    """Verify anisotropic Mahalanobis precision tensor, full-sphere high-hkl Morse packing, and 2D detector UI."""
    # 1. Exact anisotropic Mahalanobis distance along soft ridge vs stiff transverse axis
    n = 41
    h_ax = np.linspace(-3.0, 3.0, n)
    H0, H1, H2 = np.meshgrid(h_ax, h_ax, h_ax, indexing="ij")
    ub_iso = np.diag([0.1, 0.1, 0.1])

    # Uniaxial ridge centered at (0.55, 0.0, 0.0):
    # u(h) = 100 * exp(-0.5 * [1.0*(h - 0.55)^2 + 12.0*k^2 + 12.0*l^2])
    # Exact P_h = -∇_h^2 u(h*) / u(h*) = diag(1.0, 12.0, 12.0):
    #   - Peak (1, 0, 0) has Δh = (0.45, 0, 0) -> d_M = sqrt(1.0 * 0.45^2) = 0.45σ (INSIDE 1.0σ!)
    #   - Peak (0, 1, 0) has Δh = (-0.55, 1.0, 0) -> d_M = sqrt(0.3025 + 12.0) = 3.51σ (OUTSIDE!)
    re_ridge = 100.0 * np.exp(
        -0.5 * (1.0 * (H0 - 0.55) ** 2 + 12.0 * H1**2 + 12.0 * H2**2)
    )
    im_ridge = 15.0 * H2
    ext = extract_morse_maxima_3d(
        re_ridge + 1j * im_ridge,
        h_ax,
        h_ax,
        h_ax,
        ub_iso,
        mean_g_star=0.1,
        g_max=0.6,
    )
    assert len(ext) == 1
    ph = ext[0]["prec_h"]
    assert np.isclose(ph[0], 1.0, rtol=0.06)
    assert np.isclose(ph[1], 12.0, rtol=0.08)
    assert np.isclose(ph[2], 12.0, rtol=0.08)
    assert np.isclose(ext[0]["min_mahal"], 0.45, atol=0.04)
    assert ext[0]["nearest_hkl"] == [1, 0, 0]

    # 2. Full-sphere heterodyne Morse extraction reaches high-index reflections outside Origin 2.0×a* ROI
    f_delta = tmp_path / "full_sphere_delta.mtz"
    f_ref = tmp_path / "full_sphere_ref.mtz"
    heavy = [((0.14, 0.27, 0.33), 24.0), ((0.46, 0.13, 0.61), 18.0)]
    ub, _ = _write_synthetic_phased_mtz(
        f_delta,
        spacegroup_name="P 1",
        cell_params=(16.0, 16.0, 20.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=[*heavy, ((0.31, 0.52, 0.21), -3.74)],
        d_min=1.8,
    )
    _write_synthetic_phased_mtz(
        f_ref,
        spacegroup_name="P 1",
        cell_params=(16.0, 16.0, 20.0, 90.0, 90.0, 90.0),
        atoms_frac_and_b=heavy,
        d_min=1.8,
    )
    nd = compute_nodal_surfaces_payload(
        mtz_path=str(f_delta),
        ub_matrix=ub,
        d_min=1.8,
        ref_mtz_path=str(f_ref),
        heterodyne_mode="delta",
        roi_radius_mult=2.0,
        roi_grid_size=34,
        vortex_grid_size=28,
    )
    assert nd["detector_morse_count"] > len(nd["morse_maxima"])
    assert len(nd["detector_morse_b64"]) > 0
    assert len(nd["detector_antinode_quantiles"]) == 101

    raw_f32 = np.frombuffer(
        base64.b64decode(nd["detector_morse_b64"]), dtype="<f4"
    ).reshape(-1, 15)
    assert raw_f32.shape[0] == nd["detector_morse_count"]
    roi_r = float(nd["roi"]["radius_g"])
    g_ext = raw_f32[:, 0:3] @ ub.T
    outside_roi_idx = np.nonzero(np.linalg.norm(g_ext, axis=1) > roi_r * 1.4)[0]
    assert len(outside_roi_idx) >= 3

    # Build candidate Bragg peak list spanning high-index reflections outside the Origin 3D ROI
    hi_peaks = []
    seen_hkl: set[tuple[int, int, int]] = set()
    for row_i in outside_roi_idx[:40]:
        hc = raw_f32[row_i, 0:3]
        hk = (round(float(hc[0])), round(float(hc[1])), round(float(hc[2])))
        if hk == (0, 0, 0) or hk in seen_hkl:
            continue
        seen_hkl.add(hk)
        hi_peaks.append(
            {
                "id": len(hi_peaks) + 1,
                "hkl": [hk[0], hk[1], hk[2]],
                "det_x": -120.0 + 11.0 * len(hi_peaks),
                "det_y": -0.15 + 0.02 * (len(hi_peaks) % 9),
                "det_el": 8.0,
                "wavelength": 2.4,
                "d_spacing": 2.1,
            }
        )
    assert len(hi_peaks) >= 3

    pl = build_rainbow_zone_payload()
    pl["nodal_data"] = nd
    html = render_rainbow_html(pl)
    assert 'id="slider-morse-mahal"' not in html
    assert 'id="lbl-morse-mahal"' not in html

    if shutil.which("node") is None:
        return

    js_driver = f"""
    {get_nodal_surfaces_js()}
    global.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
    let strokeCalls = 0;
    const mockCtx = {{
      setTransform() {{}}, clearRect() {{}}, save() {{}}, restore() {{}},
      beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, arc() {{}},
      translate() {{}}, rotate() {{}}, setLineDash() {{}},
      fillRect() {{}}, strokeRect() {{}}, roundRect() {{}}, clip() {{}},
      fillText() {{}}, drawImage() {{}},
      measureText: (txt) => ({{ width: String(txt).length * 6 }}),
      stroke() {{ strokeCalls++; }},
      fill() {{}},
      createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    }};
    const state = {{
      showStereo: true, stereoViewMode: "recip3d",
      showAntinodes: true, showMorseCapsules: true,
      antinodePercentile: 0.0, morseMahalSigma: 2.40,
      nodalRoiMode: "origin", nodalRoiRadiusMult: 2.0,
      dMin: 1.8, lamMin: 0.8, lamMax: 8.0, activeZones: new Set(),
    }};
    const ctrl = createNodalSurfacesController({{
      initialNodalData: {json.dumps(nd)},
      state,
      mat3Mul: (A, B) => A.map((r) => [0,1,2].map(j => r[0]*B[0][j] + r[1]*B[1][j] + r[2]*B[2][j])),
      mat3Inv: () => [[16,0,0],[0,16,0],[0,0,20]],
      mat3Vec: (M, v) => [M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2], M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2], M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2]],
      getActiveGoniometerR: () => [[1,0,0],[0,1,0],[0,0,1]],
      getActiveUbMatrix: () => {json.dumps(ub.tolist())},
      getActiveIncidentBeam: () => [0, 0, 1],
      getActiveSampleOffsetLab: () => [0, 0, 0],
      buildFullFaceDetectorRaycastPanels: () => [],
      projectRayToDetectorWithGap: () => ({{ onPanel: false }}),
      isSphericalDetectorView: () => false,
      detToScreen: (az, y) => [400 + az * 2.0, 250 - y * 300.0],
      projectToWulff: () => [0, 0, 1, 1, 1],
      getColorCrossover: () => 0.38,
      getActiveZoneObjects: () => [],
      getWulffVisiblePool: () => ({{ visiblePeaks: [] }}),
      getWulffPeakColor: () => "#22d3ee",
      isSameReflection: (a, b) => a === b,
      setStatusLine: () => {{}},
      onUpdated: () => {{}},
    }});

    const peaks = {json.dumps(hi_peaks)};
    const detOpts = {{
      peaks,
      affScaleX: 2.0,
      affOffsetX: 400.0,
      affScaleY: -300.0,
      affOffsetY: 250.0,
      baseR: 4.0,
      getPeakVert: (p) => p.det_y,
      isPeakHighlighted: () => false,
    }};

    state.antinodePercentile = 0.0;
    state.morseMahalSigma = 2.40;
    const n24 = ctrl.renderDetectorMorseExtrema(mockCtx, 800, 500, detOpts);

    // Verify screen hit-testing resolves one of the matched high-index peaks outside the Origin 3D ROI
    let matchedPeak = null;
    for (const p of peaks) {{
      const m = ctrl.getPeakMorseMatch(p.hkl);
      if (m) {{ matchedPeak = p; break; }}
    }}
    const hitX = matchedPeak ? (2.0 * matchedPeak.det_x + 400.0) : -999;
    const hitY = matchedPeak ? (-300.0 * matchedPeak.det_y + 250.0) : -999;
    const hitPeak = ctrl.findNearestDetectorMorsePeak(hitX, hitY);

    state.morseMahalSigma = 1.00;
    const n10 = ctrl.renderDetectorMorseExtrema(mockCtx, 800, 500, detOpts);

    state.morseMahalSigma = 0.20;
    const n02 = ctrl.renderDetectorMorseExtrema(mockCtx, 800, 500, detOpts);

    state.morseMahalSigma = 2.40;
    state.antinodePercentile = 0.90;
    const nPct90 = ctrl.renderDetectorMorseExtrema(mockCtx, 800, 500, detOpts);

    // Verify getAllDetectorMorseHkls() and off-screen bank summary (totalMatched vs onScreenMatched)
    const allHkls = ctrl.getAllDetectorMorseHkls();
    state.antinodePercentile = 0.0;
    state.morseMahalSigma = 2.40;
    const zoomedOffscreenOpts = Object.assign({{}}, detOpts, {{ affOffsetX: 50000.0 }});
    const nOffscreen = ctrl.renderDetectorMorseExtrema(mockCtx, 800, 500, zoomedOffscreenOpts);
    const sumOffscreen = ctrl.getLastDetectorMorseSummary();

    // Verify ROI invariance: perturbing local morse_maxima cannot alter canonical detector d_M / re_val
    const beforeMatch = matchedPeak ? ctrl.getPeakMorseMatch(matchedPeak.hkl) : null;
    if (matchedPeak) {{
      const perturbed = Object.assign({{}}, {json.dumps(nd)}, {{
        morse_maxima: [{{
          hkl_cont: matchedPeak.hkl.slice(),
          re_val: 1e-9,
          im_val: 0.0,
          prec_h: [999.0, 999.0, 999.0, 0.0, 0.0, 0.0],
          axis_g: [0.0, 0.0, 1.0],
          aspect: 1.0,
        }}],
      }});
      ctrl.setNodalData(perturbed);
    }}
    const afterMatch = matchedPeak ? ctrl.getPeakMorseMatch(matchedPeak.hkl) : null;
    const roiInvariant = Boolean(
      beforeMatch &&
      afterMatch &&
      Math.abs(beforeMatch.dMahal - afterMatch.dMahal) < 1e-9 &&
      Math.abs(beforeMatch.morse.re_val - afterMatch.morse.re_val) < 1e-9
    );

    console.log(JSON.stringify({{
      n24, n10, n02, nPct90, nOffscreen,
      totalMatchedOffscreen: sumOffscreen ? sumOffscreen.totalMatched : -1,
      onScreenMatchedOffscreen: sumOffscreen ? sumOffscreen.onScreenMatched : -1,
      hasBestPeak: Boolean(sumOffscreen && sumOffscreen.bestPeak),
      allHklsCount: Array.isArray(allHkls) ? allHkls.length : 0,
      roiInvariant,
      strokeCalls,
      hitMatches: Boolean(matchedPeak && hitPeak && hitPeak.id === matchedPeak.id),
    }}));
    """
    js_file = tmp_path / "run_det_morse.js"
    js_file.write_text(js_driver, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_file)], capture_output=True, text=True, check=True
    )
    out = json.loads(proc.stdout.strip())
    assert out["n24"] >= 1
    assert out["n24"] >= out["n10"] >= out["n02"]
    assert out["n24"] >= out["nPct90"]
    assert out["nOffscreen"] == 0
    assert out["totalMatchedOffscreen"] == out["n24"]
    assert out["onScreenMatchedOffscreen"] == 0
    assert out["hasBestPeak"] is True
    assert out["allHklsCount"] > 0
    assert out["roiInvariant"] is True
    assert out["strokeCalls"] > 0
    assert out["hitMatches"] is True

    # 3. Verify true G*-centered 2D triaxial covariance ellipse + cyan/blue (#00e5ff) tether handle
    #    under an active cylindrical Laue detector raycast (non-empty panels, off-peak G* != G_hkl).
    js_tether = f"""
    {get_nodal_surfaces_js()}
    global.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
    const strokes = [];
    const ellipses = [];
    let curPath = [];
    const mockCtx = {{
      strokeStyle: "",
      fillStyle: "",
      lineWidth: 1,
      globalAlpha: 1,
      setTransform() {{}}, clearRect() {{}}, save() {{}}, restore() {{}},
      beginPath() {{ curPath = []; }},
      closePath() {{}},
      moveTo(x, y) {{ curPath.push(["M", x, y]); }},
      lineTo(x, y) {{ curPath.push(["L", x, y]); }},
      arc(x, y, r) {{ curPath.push(["A", x, y, r]); }},
      ellipse(cx, cy, rMaj, rMin, theta) {{
        ellipses.push({{ cx, cy, rMaj, rMin, theta }});
        curPath.push(["E", cx, cy, rMaj, rMin, theta]);
      }},
      setLineDash() {{}},
      stroke() {{ strokes.push({{ color: String(this.strokeStyle), width: this.lineWidth, path: curPath.slice() }}); }},
      fill() {{}},
    }};
    const ubMat = [[0.08, 0.0, 0.0], [0.0, 0.08, 0.0], [0.0, 0.0, 0.06]];
    function projectG(hkl) {{
      const gx = ubMat[0][0] * hkl[0], gy = ubMat[1][1] * hkl[1], gz = ubMat[2][2] * hkl[2];
      const gn = Math.hypot(gx, gy, gz);
      const sinTh = -gz / gn;
      const kfx = 2 * sinTh * gx / gn;
      const kfy = 2 * sinTh * gy / gn;
      const kfz = 1 + 2 * sinTh * gz / gn;
      const kfn = Math.hypot(kfx, kfy, kfz);
      return {{
        det_x: Math.atan2(kfx / kfn, kfz / kfn) * (180 / Math.PI),
        det_y: kfy / kfn,
      }};
    }}
    // Continuous Morse extremum G* displaced transversely from Bragg peak (4, 2, -5) by (+0.26, -0.18, 0.0)
    const hPeak = [4, 2, -5];
    const hStar = [4.26, 1.82, -5.00];
    const pkDet = projectG(hPeak);
    const starDet = projectG(hStar);

    // Build 1-row 15-float detector_morse_b64 record with genuinely triaxial precision P_h = diag(5.5, 13.0, 26.0)
    const row = new Float32Array([
      hStar[0], hStar[1], hStar[2],
      42.0, 0.0,
      5.5, 13.0, 26.0, 0.0, 0.0, 0.0,
      1.0, 0.0, 0.0,
      2.6,
    ]);
    const b64 = Buffer.from(row.buffer).toString("base64");
    const synNd = {{
      has_phases: true,
      d_min: 1.6,
      antinode_quantiles: Array.from({{ length: 101 }}, (_, i) => i * 0.42),
      detector_antinode_quantiles: Array.from({{ length: 101 }}, (_, i) => i * 0.42),
      morse_maxima: [],
      detector_morse_count: 1,
      detector_morse_b64: b64,
    }};
    const state = {{
      showStereo: true, stereoViewMode: "recip3d",
      showAntinodes: true, showMorseCapsules: true,
      antinodePercentile: 0.50, morseMahalSigma: 1.00,
      dMin: 1.6, lamMin: 0.5, lamMax: 10.0, activeZones: new Set(),
    }};
    const ctrl = createNodalSurfacesController({{
      initialNodalData: synNd,
      state,
      mat3Mul: (A, B) => A.map((r) => [0,1,2].map(j => r[0]*B[0][j] + r[1]*B[1][j] + r[2]*B[2][j])),
      mat3Inv: () => [[12.5,0,0],[0,12.5,0],[0,0,16.6667]],
      mat3Vec: (M, v) => [M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2], M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2], M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2]],
      getActiveGoniometerR: () => [[1,0,0],[0,1,0],[0,0,1]],
      getActiveUbMatrix: () => ubMat,
      getActiveIncidentBeam: () => [0, 0, 1],
      getActiveSampleOffsetLab: () => [0, 0, 0],
      buildFullFaceDetectorRaycastPanels: () => [{{ bank: 0 }}],
      projectRayToDetectorWithGap: (kf) => ({{
        onPanel: true,
        visible: true,
        bank: 0,
        det_x: Math.atan2(kf[0], kf[2]) * (180 / Math.PI),
        det_y: kf[1],
        det_el: Math.asin(Math.max(-1, Math.min(1, kf[1]))) * (180 / Math.PI),
      }}),
      isSphericalDetectorView: () => false,
      detToScreen: (az, y) => [-550 + az * 12.0, 380 - y * 600.0],
      projectToWulff: () => [0, 0, 1, 1, 1],
      getColorCrossover: () => 0.38,
      getActiveZoneObjects: () => [],
      getWulffVisiblePool: () => ({{ visiblePeaks: [] }}),
      getWulffPeakColor: () => "#22d3ee",
      isSameReflection: (a, b) => a === b,
      setStatusLine: () => {{}},
      onUpdated: () => {{}},
    }});

    const peakObj = {{ id: 77, hkl: hPeak, det_x: pkDet.det_x, det_y: pkDet.det_y, det_el: 0.0 }};
    const opts = {{
      peaks: [peakObj],
      affScaleX: 12.0,
      affOffsetX: -550.0,
      affScaleY: -600.0,
      affOffsetY: 380.0,
      baseR: 3.5,
      getPeakVert: (p) => p.det_y,
      isPeakHighlighted: () => false,
    }};

    state.morseMahalSigma = 1.00;
    ellipses.length = 0; strokes.length = 0;
    const nAt1 = ctrl.renderDetectorMorseExtrema(mockCtx, 800, 500, opts);
    const ell1 = ellipses[0];
    const cyanTethers = strokes.filter((s) => s.color === "#00e5ff" && s.path.length === 2 && s.path[0][0] === "M" && s.path[1][0] === "L");

    const xStarExp = 12.0 * starDet.det_x - 550.0;
    const yStarExp = -600.0 * starDet.det_y + 380.0;
    const xPeakExp = 12.0 * pkDet.det_x - 550.0;
    const yPeakExp = -600.0 * pkDet.det_y + 380.0;

    const hitOnEll = ctrl.findNearestDetectorMorsePeak(xStarExp, yStarExp);
    const hitOnPeak = ctrl.findNearestDetectorMorsePeak(xPeakExp, yPeakExp);
    const hitFarAway = ctrl.findNearestDetectorMorsePeak(50.0, 50.0);

    // Increase σ to 2.0 -> 2D covariance ellipse scales up directly with σ!
    state.morseMahalSigma = 2.00;
    ellipses.length = 0;
    ctrl.renderDetectorMorseExtrema(mockCtx, 800, 500, opts);
    const ell2 = ellipses[0];

    console.log(JSON.stringify({{
      nAt1,
      ell1, ell2,
      xStarExp, yStarExp, xPeakExp, yPeakExp,
      tetherCount: cyanTethers.length,
      tetherStart: cyanTethers[0] ? cyanTethers[0].path[0] : null,
      tetherEnd: cyanTethers[0] ? cyanTethers[0].path[1] : null,
      hitOnEllId: hitOnEll ? hitOnEll.id : null,
      hitOnPeakId: hitOnPeak ? hitOnPeak.id : null,
      hitFarAwayId: hitFarAway ? hitFarAway.id : null,
    }}));
    """
    js_tether_file = tmp_path / "run_det_tether.js"
    js_tether_file.write_text(js_tether, encoding="utf-8")
    proc_t = subprocess.run(
        ["node", str(js_tether_file)], capture_output=True, text=True, check=True
    )
    t_out = json.loads(proc_t.stdout.strip())
    assert t_out["nAt1"] == 1
    # Separation between peak centroid and true G* is substantial (> 15 px), and ellipse is centered on G*!
    sep_px = float(
        np.hypot(
            t_out["xStarExp"] - t_out["xPeakExp"],
            t_out["yStarExp"] - t_out["yPeakExp"],
        )
    )
    assert sep_px > 15.0
    assert abs(t_out["ell1"]["cx"] - t_out["xStarExp"]) < 1e-4
    assert abs(t_out["ell1"]["cy"] - t_out["yStarExp"]) < 1e-4
    assert t_out["ell1"]["rMaj"] > t_out["ell1"]["rMin"] * 1.15
    # Doubling σ doubles the projected 2D covariance ellipse radii!
    assert np.isclose(t_out["ell2"]["rMaj"] / t_out["ell1"]["rMaj"], 2.0, rtol=0.05)
    assert np.isclose(t_out["ell2"]["rMin"] / t_out["ell1"]["rMin"], 2.0, rtol=0.05)
    # Cyan/blue tether connects G* ellipse center directly to Bragg peak centroid
    assert t_out["tetherCount"] >= 1
    assert abs(t_out["tetherStart"][1] - t_out["xStarExp"]) < 1e-4
    assert abs(t_out["tetherStart"][2] - t_out["yStarExp"]) < 1e-4
    assert abs(t_out["tetherEnd"][1] - t_out["xPeakExp"]) < 1e-4
    assert abs(t_out["tetherEnd"][2] - t_out["yPeakExp"]) < 1e-4
    # Both the G* ellipse and the peak centroid handle select peak #77; distant click misses
    assert t_out["hitOnEllId"] == 77
    assert t_out["hitOnPeakId"] == 77
    assert t_out["hitFarAwayId"] is None


def test_recip3d_full_depth_spots_unclipped_with_phased_roi(tmp_path: Path):
    """With phased MTZ loaded (ROI-anchored view scale), all valid d>=d_min peaks in the window render unclipped across full depth."""
    if shutil.which("node") is None:
        return

    js_driver = f"""
    {get_nodal_surfaces_js()}
    global.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
    const arcsDrawn = [];
    const mockCtx = {{
      setTransform() {{}}, clearRect() {{}}, save() {{}}, restore() {{}},
      beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}},
      arc(x, y, r) {{ arcsDrawn.push({{ x, y, r }}); }},
      ellipse() {{}}, fillRect() {{}}, strokeRect() {{}}, roundRect() {{}},
      clip() {{}}, setLineDash() {{}}, fillText() {{}}, drawImage() {{}},
      measureText: (txt) => ({{ width: String(txt).length * 6 }}),
      stroke() {{}}, fill() {{}},
      createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    }};
    const mockCanvas = {{
      width: 500, height: 500,
      getBoundingClientRect: () => ({{ width: 500, height: 500 }}),
      getContext: () => mockCtx,
    }};
    // Large unit cell (a* = 0.025 Å^-1) with d_min = 1.6 Å (invDmin = 0.625 Å^-1 = 25 * a*!)
    // Local ROI radius is only 2.5 * a* = 0.0625 Å^-1 (sceneR = 3.5 * a* = 0.0875 Å^-1).
    // Peaks at (0, 0, +20) [front of sphere, pz = +5.7 * sceneR!], (0, 0, -20) [back of sphere, pz = -5.7 * sceneR!],
    // and co-directional Laue harmonics (1, 1, 5) & (2, 2, 10) must ALL render inside the 500x500 window without clipping!
    const ub = [[0.025, 0, 0], [0, 0.025, 0], [0, 0, 0.025]];
    const peaks = [
      {{ id: 101, hkl: [1, 0, 0] }},      // inside ROI
      {{ id: 102, hkl: [1, 0, 20] }},     // far in FRONT of ROI (previously clipped by D=2.8 AND distC > maxClipR!)
      {{ id: 103, hkl: [-1, 0, -20] }},   // far BEHIND ROI (previously clipped by distC > maxClipR!)
      {{ id: 104, hkl: [1, 1, 6] }},      // harmonic 1 outside ROI
      {{ id: 105, hkl: [2, 2, 12] }},     // harmonic 2 co-directional with 104 (previously thinned by 2D Wulff LOD!)
    ];
    const state = {{
      showStereo: true, stereoViewMode: "recip3d",
      wulffYawDeg: 0.0, wulffPitchDeg: 0.0, recip3dZoom: 1.0, wulffExpanded: true,
      showWulffFriedel: false, showZoneArcs: false,
      showNodalSurfacesRe: false, showNodalSurfacesIm: false,
      showPhaseVortices: false, showAntinodes: false, showMorseCapsules: false,
      nodalRoiMode: "origin", nodalRoiRadiusMult: 2.5,
      dMin: 1.6, lamMin: 0.8, lamMax: 8.0, activeZones: new Set(),
    }};
    const phasedNd = {{
      has_phases: true,
      d_min: 1.6,
      roi: {{ mode: "origin", center_g: [0, 0, 0], radius_g: 0.0625, mean_g_star: 0.025 }},
      brick: {{ center_g: [0, 0, 0], radius_g: 0.0625, mean_g_star: 0.025 }},
      antinode_quantiles: Array.from({{ length: 101 }}, (_, i) => i),
      morse_maxima: [],
    }};
    const ctrl = createNodalSurfacesController({{
      initialNodalData: phasedNd,
      state,
      mat3Mul: (A, B) => A.map((r) => [0,1,2].map(j => r[0]*B[0][j] + r[1]*B[1][j] + r[2]*B[2][j])),
      mat3Inv: () => [[40,0,0],[0,40,0],[0,0,40]],
      mat3Vec: (M, v) => [M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2], M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2], M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2]],
      getActiveGoniometerR: () => [[1,0,0],[0,1,0],[0,0,1]],
      getActiveUbMatrix: () => ub,
      getActiveIncidentBeam: () => [0, 0, 1],
      getActiveSampleOffsetLab: () => [0, 0, 0],
      buildFullFaceDetectorRaycastPanels: () => [],
      projectRayToDetectorWithGap: () => ({{ onPanel: false }}),
      isSphericalDetectorView: () => false,
      detToScreen: () => [0, 0],
      projectToWulff: () => [0, 0, 1, 1, 1],
      getColorCrossover: () => 0.38,
      getActiveZoneObjects: () => [],
      getRecip3DPeakPool: () => peaks,
      getWulffVisiblePool: () => ({{ visiblePeaks: [peaks[0]] }}), // deliberately thinned to prove getRecip3DPeakPool is used!
      getWulffPeakColor: () => "#22d3ee",
      isSameReflection: (a, b) => a === b,
      setStatusLine: () => {{}},
      onUpdated: () => {{}},
    }});

    ctrl.render3DReciprocalView(mockCanvas, true);
    // Hit-test every single reflection on the 500x500 canvas!
    const foundIds = new Set();
    for (const a of arcsDrawn) {{
      const pHit = ctrl.findNearestPeak3D(a.x, a.y);
      if (pHit) foundIds.add(pHit.id);
    }}
    const bounds = ctrl.get3DSceneBounds();
    // Zooming all the way out to 0.08 fits the full 1/d_min sphere comfortably inside the 500x500 window
    state.recip3dZoom = 0.08;
    arcsDrawn.length = 0;
    ctrl.invalidate3D();
    ctrl.render3DReciprocalView(mockCanvas, true);
    const zoomedOutArcCount = arcsDrawn.length;
    console.log(JSON.stringify({{
      foundIds: Array.from(foundIds).sort((a, b) => a - b),
      sceneRadius: bounds.radius,
      invDmin: bounds.invDmin,
      zoomedOutArcCount,
    }}));
    """
    js_file = tmp_path / "run_recip3d_unclipped.js"
    js_file.write_text(js_driver, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_file)], capture_output=True, text=True, check=True
    )
    out = json.loads(proc.stdout.strip())
    # Scene scale remains anchored to ROI (~0.0875 Å^-1 << invDmin = 0.625 Å^-1),
    # yet ALL 5 reflections across the full [-20, +20] depth range and Laue harmonics render unclipped!
    assert np.isclose(out["sceneRadius"], 0.0875, rtol=1e-4)
    assert out["sceneRadius"] < out["invDmin"] * 0.20
    assert out["foundIds"] == [101, 102, 103, 104, 105]
    assert out["zoomedOutArcCount"] >= 5


def test_detector_peak_click_focuses_3d_view_and_unifies_peak_pan(tmp_path: Path):
    """Clicking any peak on the detector panel focuses the 3D view on that peak and unifies Peak/Pan 3D ROI."""
    import re

    if shutil.which("node") is None:
        return

    payload = {
        "instrument": "CG4D",
        "space_group": "P 21 21 21",
        "unit_cell": [50.0, 50.0, 50.0, 90.0, 90.0, 90.0],
        "ub_matrix": [[0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.02]],
        "goniometer_R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "incident_beam": [0.0, 0.0, 1.0],
        "wavelength_range": [2.0, 4.5],
        "d_min": 1.6,
        "panels": [
            {
                "bank": 1,
                "x_min": -170.0,
                "x_max": 170.0,
                "y_min": -0.35,
                "y_max": 0.35,
                "el_min": -38.0,
                "el_max": 38.0,
            }
        ],
        "peaks": [
            {
                "id": 11,
                "hkl": [3, -2, 4],
                "asu_hkl": [2, 3, 4],
                "det_x": -80.0,
                "det_y": 0.05,
                "det_el": 4.0,
                "d_spacing": 2.3,
                "wavelength": 3.1,
                "intensity": 180.0,
                "sigma": 5.0,
                "q_hat": [0.557086, -0.371391, 0.742781],
                "q_hat_lab": [0.557086, -0.371391, 0.742781],
            },
            {
                "id": 22,
                "hkl": [-4, 1, 2],
                "asu_hkl": [1, 2, 4],
                "det_x": 95.0,
                "det_y": -0.10,
                "det_el": -8.0,
                "d_spacing": 2.4,
                "wavelength": 3.3,
                "intensity": 210.0,
                "sigma": 6.0,
                "q_hat": [-0.872872, 0.218218, 0.436436],
                "q_hat_lab": [-0.872872, 0.218218, 0.436436],
            },
        ],
        "sample_peaks": [
            {
                "id": 11,
                "run_index": 0,
                "hkl": [3, -2, 4],
                "asu_hkl": [2, 3, 4],
                "d_spacing": 2.3,
                "wavelength": 3.1,
                "intensity": 180.0,
                "sigma": 5.0,
                "q_hat": [0.557086, -0.371391, 0.742781],
            },
            {
                "id": 22,
                "run_index": 0,
                "hkl": [-4, 1, 2],
                "asu_hkl": [1, 2, 4],
                "d_spacing": 2.4,
                "wavelength": 3.3,
                "intensity": 210.0,
                "sigma": 6.0,
                "q_hat": [-0.872872, 0.218218, 0.436436],
            },
            {
                "id": 33,
                "run_index": 2,
                "hkl": [0, 5, 0],
                "asu_hkl": [0, 5, 0],
                "d_spacing": 2.2,
                "wavelength": 2.9,
                "intensity": 260.0,
                "sigma": 5.0,
                "q_hat": [0.0, 1.0, 0.0],
            },
        ],
        "zones": [],
    }
    html_doc = render_rainbow_html(payload=payload)
    assert 'id="sel-nodal-roi"' not in html_doc
    inline_js = re.findall(r"<script>([\s\S]*?)</script>", html_doc)[-1]
    instrumented_js = (
        inline_js.rstrip()[: -len("})();")]
        + "\nglobalThis.__rzFocus = { state, nodalCtrl, detToScreen, getDetectorPlotBox, getCenteredDetectorAzimuthDeg, getPeakVert, PEAKS, syncWulffUI, syncNodalUI, renderStereoInset, renderDetector };\n})();"
    )
    vm_js = (
        """
const elems = new Map();
const stereoArcs = [];
function makeCtx(isStereo) {
  return {
    fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", textAlign: "left",
    textBaseline: "alphabetic", globalAlpha: 1, imageSmoothingEnabled: true,
    setTransform() {}, resetTransform() {}, scale() {}, translate() {}, rotate() {}, transform() {},
    clearRect() {}, fillRect() {}, strokeRect() {}, beginPath() {}, closePath() {},
    moveTo() {}, lineTo() {},
    arc(x, y, r) { if (isStereo) stereoArcs.push({ x, y, r }); },
    ellipse() {}, quadraticCurveTo() {}, bezierCurveTo() {},
    rect() {}, roundRect() {}, stroke() {}, fill() {}, clip() {}, save() {}, restore() {},
    setLineDash() {}, fillText() {}, strokeText() {}, drawImage() {},
    measureText(t) { return { width: String(t).length * 6 }; },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { return { addColorStop() {} }; },
    getImageData(x, y, w, h) { return { data: new Uint8ClampedArray(Math.max(4, w * h * 4)) }; },
    putImageData() {}, createImageData(w, h) { return { data: new Uint8ClampedArray(Math.max(4, w * h * 4)) }; },
  };
}
function makeEl(id = "") {
  const listeners = {};
  const styleProps = {};
  const el = {
    id, tagName: "DIV", value: "", min: "0.05", max: "0.95", step: "0.01",
    checked: false, disabled: false, textContent: "", innerHTML: "", title: "",
    width: 600, height: 600, clientWidth: 600, clientHeight: 600,
    scrollWidth: 300, scrollHeight: 240, scrollTop: 0, offsetWidth: 300, offsetHeight: 36,
    files: [], options: [], children: [], parentElement: null, dataset: {},
    style: new Proxy(styleProps, {
      get(t, k) {
        if (k === "setProperty") return (p, v) => { t[p] = v; };
        if (k === "getPropertyValue") return (p) => t[p] || "";
        return t[k] ?? "";
      },
      set(t, k, v) { t[k] = v; return true; }
    }),
    classList: {
      _s: new Set(id === "stereo-inset" ? ["hidden"] : []),
      add(...c) { c.forEach(x => this._s.add(x)); },
      remove(...c) { c.forEach(x => this._s.delete(x)); },
      toggle(c, f) { if (f === undefined ? !this._s.has(c) : f) { this._s.add(c); return true; } this._s.delete(c); return false; },
      contains(c) { return this._s.has(c); }
    },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener() {},
    dispatchEvent(evObj) { (listeners[evObj.type] || []).forEach(fn => fn.call(el, evObj)); },
    click() { el.dispatchEvent({ type: "click", target: el, preventDefault() {}, stopPropagation() {} }); },
    focus() {}, blur() {}, select() {}, remove() {},
    appendChild(ch) { this.children.push(ch); ch.parentElement = this; return ch; },
    insertBefore(ch) { this.children.push(ch); parentElement = this; return ch; },
    replaceChildren(...ch) { this.children = ch; },
    setAttribute(k, v) { this[k] = v; },
    getAttribute(k) { return this[k] ?? null; },
    removeAttribute(k) { delete this[k]; },
    contains(target) { return target === el; },
    getBoundingClientRect() {
      if (id === "canvas-stereo") return { left: 600, top: 0, right: 1200, bottom: 600, width: 600, height: 600 };
      return { left: 0, top: 0, right: 600, bottom: 600, width: 600, height: 600 };
    },
    getContext() { if (!el._ctx) el._ctx = makeCtx(id === "canvas-stereo"); return el._ctx; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    closest() { return null; },
  };
  return el;
}
function getEl(id) {
  if (!elems.has(id)) elems.set(id, makeEl(id));
  return elems.get(id);
}
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.parent = globalThis;
globalThis.top = globalThis;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.devicePixelRatio = 1;
globalThis.innerWidth = 1280;
globalThis.innerHeight = 800;
globalThis.localStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.sessionStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.location = { href: "about:srcdoc", origin: "http://localhost:8080", pathname: "/", search: "" };
globalThis.navigator = { clipboard: { writeText: async () => {} } };
globalThis.Image = class { set src(v) { this._src = v; } };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.MutationObserver = class { observe() {} disconnect() {} };
globalThis.AbortController = class { constructor() { this.signal = {}; } abort() {} };
let rafQueue = [];
let nextRafId = 1;
globalThis.requestAnimationFrame = (fn) => { const id = nextRafId++; rafQueue.push({ id, fn }); return id; };
globalThis.cancelAnimationFrame = (id) => { rafQueue = rafQueue.filter(it => it.id !== id); };
function drainRaf(maxFrames = 60) {
  let frames = 0;
  while (rafQueue.length > 0 && frames < maxFrames) {
    const batch = rafQueue.slice();
    rafQueue = [];
    for (const item of batch) item.fn();
    frames++;
  }
  return frames;
}
globalThis.fetch = async () => ({ ok: false, status: 404, json: async () => ({}), text: async () => "" });
globalThis.document = {
  body: makeEl("body"),
  documentElement: makeEl("html"),
  baseURI: "http://localhost:8080/",
  getElementById: (id) => getEl(id),
  createElement: (tag) => makeEl(tag),
  createTextNode: (txt) => ({ textContent: txt }),
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener: () => {},
  removeEventListener: () => {},
};
"""
        + instrumented_js
        + """
const { state, nodalCtrl, detToScreen, getDetectorPlotBox, getCenteredDetectorAzimuthDeg, getPeakVert, PEAKS, syncWulffUI, syncNodalUI, renderStereoInset, renderDetector } = globalThis.__rzFocus;
// Open 3D Reciprocal Space in Split View (WITHOUT any phased MTZ loaded!)
state.showStereo = true;
state.wulffExpanded = true;
state.stereoViewMode = "recip3d";
syncWulffUI();
syncNodalUI();
renderDetector();
renderStereoInset(true);
drainRaf();

// 1. Click peak #11 (-80.0, 0.05) on detector canvas -> must focus 3D view on G(3, -2, 4) = [0.06, -0.04, 0.08]
const pk1 = PEAKS.find(p => p.id === 11);
const [sx1, sy1] = detToScreen(pk1.det_x, getPeakVert(pk1), 600, 600, 0.45);
const detCanvas = getEl("canvas-detector");
rafQueue = [];
detCanvas.dispatchEvent({ type: "click", clientX: sx1, clientY: sy1, preventDefault() {}, stopPropagation() {} });
const glideFramesPeak1 = drainRaf();
const boundsPeak1 = nodalCtrl.get3DSceneBounds();
const modePeak1 = state.nodalRoiMode;
// Peak #11 must now sit right at the 3D canvas center (300, 300)!
const hitAtCenter1 = nodalCtrl.findNearestPeak3D(300.0, 300.0);

// 2. Pan 3D away from peak #11 -> stays in unified "peak" mode and translates center smoothly
nodalCtrl.panByScreenDelta(30.0, -20.0, 600.0, 600.0);
renderStereoInset(true);
const boundsAfterPan = nodalCtrl.get3DSceneBounds();
const modeAfterPan = state.nodalRoiMode;

// 3. Click peak #22 (+95.0, -0.10) on detector canvas -> clears pan offset and glides 3D view to G(-4, 1, 2) = [-0.08, 0.02, 0.04]
const pk2 = PEAKS.find(p => p.id === 22);
const [sx2, sy2] = detToScreen(pk2.det_x, getPeakVert(pk2), 600, 600, 0.45);
rafQueue = [];
detCanvas.dispatchEvent({ type: "click", clientX: sx2, clientY: sy2, preventDefault() {}, stopPropagation() {} });
const glideFramesPeak2 = drainRaf();
const boundsPeak2 = nodalCtrl.get3DSceneBounds();
const hitAtCenter2 = nodalCtrl.findNearestPeak3D(300.0, 300.0);

// 4. Reset 3D crosshairs button restores origin focus [0, 0, 0] WITHOUT resetting zoom level!
state.recip3dZoom = 0.85;
getEl("btn-nodal-reset").click();
const boundsReset = nodalCtrl.get3DSceneBounds();
const modeReset = state.nodalRoiMode;
const zoomAfterCrosshairsReset = state.recip3dZoom;

// 5. Reverse direction: clicking peak #11 in 3D Reciprocal Space (visible on detector!) focuses zoomed-in detector view!
state.detZoom = 2.4;
state.detPanX = 40.0;
state.detPanY = -35.0;
state.wulffScope = "all_runs";
stereoArcs.length = 0;
renderStereoInset(true);
let p1Spot3D = null;
let p33Spot3D = null;
for (const a of stereoArcs) {
  const h = nodalCtrl.findNearestPeak3D(a.x, a.y);
  if (h && h.id === 11 && !p1Spot3D) p1Spot3D = a;
  if (h && h.id === 33 && !p33Spot3D) p33Spot3D = a;
}
const stereoEl = getEl("canvas-stereo");
const stRect = stereoEl.getBoundingClientRect();
rafQueue = [];
stereoEl.dispatchEvent({
  type: "click",
  clientX: stRect.left + p1Spot3D.x,
  clientY: stRect.top + p1Spot3D.y,
  preventDefault() {},
  stopPropagation() {},
});
drainRaf();
const detChiAfter3DClick = getCenteredDetectorAzimuthDeg();
const box = getDetectorPlotBox(600, 600);
const [pk1FocusedScreenX, pk1FocusedScreenY] = detToScreen(pk1.det_x, getPeakVert(pk1), 600, 600, 0.0);
const detBoxCenter = [box.originX + 0.5 * box.plotW, box.originY + 0.5 * box.plotH];
const panSnapBeforeOffDet = [state.detPanX, state.detPanY];

// 6. Clicking peak #33 in 3D (run_index=2, NOT visible on active detector frame) focuses 3D on G(0,5,0)=[0, 0.10, 0]
//    while leaving detector pan completely untouched!
stereoArcs.length = 0;
renderStereoInset(true);
p33Spot3D = null;
for (const a of stereoArcs) {
  const h = nodalCtrl.findNearestPeak3D(a.x, a.y);
  if (h && h.id === 33) { p33Spot3D = a; break; }
}
rafQueue = [];
stereoEl.dispatchEvent({
  type: "click",
  clientX: stRect.left + p33Spot3D.x,
  clientY: stRect.top + p33Spot3D.y,
  preventDefault() {},
  stopPropagation() {},
});
drainRaf();
const boundsPeak33 = nodalCtrl.get3DSceneBounds();
const panSnapAfterOffDet = [state.detPanX, state.detPanY];

console.log(JSON.stringify({
  selectedId1: state.selectedPeakId,
  glideFramesPeak1,
  boundsPeak1: boundsPeak1.center,
  modePeak1,
  hitAtCenter1Id: hitAtCenter1 ? hitAtCenter1.id : null,
  boundsAfterPan: boundsAfterPan.center,
  modeAfterPan,
  glideFramesPeak2,
  boundsPeak2: boundsPeak2.center,
  hitAtCenter2Id: hitAtCenter2 ? hitAtCenter2.id : null,
  boundsReset: boundsReset.center,
  modeReset,
  zoomAfterCrosshairsReset,
  detChiAfter3DClick,
  pk1FocusedScreen: [pk1FocusedScreenX, pk1FocusedScreenY],
  detBoxCenter,
  boundsPeak33: boundsPeak33.center,
  panSnapBeforeOffDet,
  panSnapAfterOffDet,
}));
"""
    )
    js_path = tmp_path / "focus_3d_on_det_click.js"
    js_path.write_text(vm_js, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_path)], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["modePeak1"] == "peak"
    assert out["glideFramesPeak1"] >= 2
    assert np.allclose(out["boundsPeak1"], [0.06, -0.04, 0.08], atol=1e-4)
    assert out["hitAtCenter1Id"] == 11
    # 3D pan stays in unified "peak" mode while translating away from G(3,-2,4)
    assert out["modeAfterPan"] == "peak"
    assert (
        np.linalg.norm(np.array(out["boundsAfterPan"]) - np.array([0.06, -0.04, 0.08]))
        > 0.01
    )
    # Clicking second detector peak re-focuses 3D view onto G(-4, 1, 2) = [-0.08, 0.02, 0.04]
    assert out["glideFramesPeak2"] >= 2
    assert np.allclose(out["boundsPeak2"], [-0.08, 0.02, 0.04], atol=1e-4)
    assert out["hitAtCenter2Id"] == 22
    # Reset 3D crosshairs restores origin without resetting zoom level
    assert out["modeReset"] == "origin"
    assert np.allclose(out["boundsReset"], [0.0, 0.0, 0.0], atol=1e-6)
    assert np.isclose(out["zoomAfterCrosshairsReset"], 0.85, atol=1e-6)
    # Reverse direction: clicking peak #11 in 3D centers zoomed detector both horizontally and vertically!
    assert np.isclose(out["detChiAfter3DClick"], -80.0, atol=1e-4)
    assert np.allclose(out["pk1FocusedScreen"], out["detBoxCenter"], atol=1e-3)
    # Clicking off-detector peak #33 in 3D focuses 3D on [0, 0.10, 0] without moving detector pan!
    assert np.allclose(out["boundsPeak33"], [0.0, 0.10, 0.0], atol=1e-4)
    assert np.allclose(out["panSnapAfterOffDet"], out["panSnapBeforeOffDet"], atol=1e-6)


def test_virtual_goniometer_planning_gimbal_lock_horns_and_image_warp(tmp_path: Path):
    """Verify lock button (locked by default), direct DOF angle controls, continuous Euler & Kappa gimbal-lock breaking, stationary 3D & Wulff Ewald horns, virtual peak reprediction, and detector image warping."""
    if shutil.which("node") is None:
        pytest.skip("node not available")

    import re

    from subhkl.config import beamlines
    from subhkl.instrument.detector import Detector
    from subhkl.viz.rainbow_zones import _encode_panel_textures

    # Build a synthetic MANDI payload with 2 banks (bank 19 and bank 32), crystal UB, and recorded panel geometry
    det_cfgs = {}
    detectors = {}
    for bid in (19, 32):
        raw = dict(beamlines["MANDI"][str(bid)])
        det = Detector(raw)
        detectors[bid] = det
        det_cfgs[str(bid)] = {
            "panel_type": raw.get("panel", "flat"),
            "m": int(det.m),
            "n": int(det.n),
            "width": float(det.width),
            "height": float(det.height),
            "center": [float(x) for x in det.center],
            "uhat": [float(x) for x in det.uhat],
            "vhat": [float(x) for x in det.vhat],
        }
    panels, _ = _encode_panel_textures(
        detectors, None, None, None, None, None, encode_images=False
    )

    payload = build_rainbow_zone_payload()
    ub = np.diag([0.08, 0.08, 0.08]).tolist()
    payload.update(
        {
            "artifact_kind": "solve",
            "instrument": "MANDI",
            "ki": [0.0, 0.0, 1.0],
            "wavelength_range": [1.8, 4.5],
            "d_min": 2.2,
            "frame_index": 0,
            "frames": [
                {
                    "index": 0,
                    "label": "Run 0",
                    "motor_summary": "ω=15.0° χ=25.0° φ=-10.0°",
                }
            ],
            "ub_matrix": ub,
            "u_matrix": np.eye(3).tolist(),
            "b_matrix": ub,
            "detector_configs": det_cfgs,
            "panels": panels,
            "zones": [
                {
                    "zone_id": 0,
                    "uvw": [0, 1, 0],
                    "label": "[0 1 0]",
                    "color": "#ff477e",
                    "order": 1,
                    "n_peaks": 4,
                    "angular_rms_deg": 0.0,
                    "detector_segments": [],
                }
            ],
            "goniometer_kinematics": {
                "instrument": "MANDI",
                "axes": [
                    {
                        "name": "omega",
                        "axis": [0.0, 1.0, 0.0],
                        "sense": 1.0,
                        "editable": True,
                        "fixed_angle_deg": None,
                    },
                    {
                        "name": "chi",
                        "axis": [0.0, 0.0, 1.0],
                        "sense": 1.0,
                        "editable": True,
                        "fixed_angle_deg": None,
                    },
                    {
                        "name": "phi",
                        "axis": [0.0, 1.0, 0.0],
                        "sense": 1.0,
                        "editable": True,
                        "fixed_angle_deg": None,
                    },
                ],
                "angles_deg": [15.0, 25.0, -10.0],
                "angles_per_run": {"0": [15.0, 25.0, -10.0]},
                "residual_R": np.eye(3).tolist(),
                "residual_R_per_run": {"0": np.eye(3).tolist()},
            },
        }
    )
    html = render_rainbow_html(payload)
    assert 'id="btn-gonio-lock"' not in html
    assert 'id="btn-gonio-reset"' in html
    assert "🔒" not in html and "🔓" not in html

    inline_js = re.findall(r"<script>([\s\S]*?)</script>", html)[-1]
    idx_close = inline_js.rfind("})();")
    assert idx_close > 0
    instrumented_js = (
        inline_js[:idx_close]
        + """
globalThis.__rzGonio = {
  DATA, PANELS, PEAKS, bankCanvases, state, nodalCtrl,
  getActiveGoniometerR, getFrameTrueGoniometerR, evalVirtualGoniometerR,
  getGonioAxisLocks, setGonioAxisLocked, toggleGonioAxisLock,
  applyGoniometerAngleChange, stepVirtualGoniometerByLabRotVec,
  resetVirtualGoniometerToFrame, syncVirtualGonioFromFrame,
  getLabEwaldHorns, buildWarpedPanelScreenGrid, detToScreen,
  projectLabUnitToWulff, renderDetectorCanvas, renderStereoInset,
  syncWulffUI, syncNodalUI, updateHUD, mat3Mul, mat3T, mat3Vec,
  rodriguesMat3, so3LogVec,
};
"""
        + inline_js[idx_close:]
    )

    vm_js = (
        r"""
const elems = new Map();
let activeElement = null;
const detDrawCalls = [];
const stereoStrokePolys = [];
let curPath = [];

function makeCtx(kind) {
  return {
    save() {}, restore() {},
    beginPath() { curPath = []; },
    closePath() {},
    moveTo(x, y) { curPath.push([x, y]); },
    lineTo(x, y) { curPath.push([x, y]); },
    arc(x, y, r) {},
    ellipse() {},
    quadraticCurveTo(cx, cy, x, y) { curPath.push([x, y]); },
    bezierCurveTo(c1x, c1y, c2x, c2y, x, y) { curPath.push([x, y]); },
    rect() {}, roundRect() {},
    stroke() {
      if (kind === "stereo" && curPath.length >= 2) {
        stereoStrokePolys.push({ strokeStyle: String(this.strokeStyle || ""), pts: curPath.map(p => [p[0], p[1]]) });
      }
    },
    fill() {}, clip() { if (kind !== "stereo") detDrawCalls.push({ op: "clip" }); },
    fillRect() {}, strokeRect() {}, clearRect() {},
    fillText() {}, strokeText() {}, setLineDash() {},
    setTransform(a, b, c, d, e, f) {
      if (kind !== "stereo") this._xf = [a, b, c, d, e, f];
    },
    transform(a, b, c, d, e, f) {
      if (kind !== "stereo") this._xf = [a, b, c, d, e, f];
    },
    scale() {}, translate() {}, rotate() {},
    drawImage(...args) {
      if (kind !== "stereo") detDrawCalls.push({ op: "drawImage", argc: args.length });
    },
    measureText(s) { return { width: String(s || "").length * 6 }; },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { return { addColorStop() {} }; },
    createPattern() { return {}; },
    getImageData(x, y, w, h) { return { data: new Uint8ClampedArray(w * h * 4) }; },
    putImageData() {},
  };
}

function makeEl(idOrTag) {
  const listeners = {};
  const styleProps = {};
  const el = {
    id: idOrTag,
    tagName: String(idOrTag || "DIV").toUpperCase(),
    type: "text",
    value: "", min: "0.05", max: "0.95", step: "0.01",
    checked: false, disabled: false, textContent: "", innerHTML: "", title: "",
    width: 600, height: 600, clientWidth: 600, clientHeight: 600,
    scrollWidth: 300, scrollHeight: 240, scrollTop: 0, offsetWidth: 300, offsetHeight: 36,
    files: [], options: [], children: [], parentElement: null, dataset: {},
    style: new Proxy(styleProps, {
      get(t, k) {
        if (k === "setProperty") return (p, v) => { t[p] = v; };
        if (k === "getPropertyValue") return (p) => t[p] || "";
        return t[k] ?? "";
      },
      set(t, k, v) { t[k] = v; return true; }
    }),
    classList: {
      _s: new Set(idOrTag === "stereo-inset" ? ["hidden"] : []),
      add(...c) { c.forEach(x => this._s.add(x)); },
      remove(...c) { c.forEach(x => this._s.delete(x)); },
      toggle(c, f) { if (f === undefined ? !this._s.has(c) : f) { this._s.add(c); return true; } this._s.delete(c); return false; },
      contains(c) { return this._s.has(c); }
    },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener() {},
    dispatchEvent(evObj) { (listeners[evObj.type] || []).forEach(fn => fn.call(el, evObj)); },
    click() { el.dispatchEvent({ type: "click", target: el, preventDefault() {}, stopPropagation() {} }); },
    focus() { activeElement = el; },
    blur() { if (activeElement === el) activeElement = null; el.dispatchEvent({ type: "blur", target: el }); },
    select() {}, remove() {},
    replaceWith(newEl) {
      const p = el.parentElement;
      if (p && Array.isArray(p.children)) {
        const idx = p.children.indexOf(el);
        if (idx >= 0) {
          p.children[idx] = newEl;
          newEl.parentElement = p;
        }
      }
    },
    appendChild(ch) { this.children.push(ch); ch.parentElement = el; return ch; },
    replaceChildren(...ch) { this.children = ch; },
    setAttribute(k, v) { this[k] = v; },
    getAttribute(k) { return this[k] ?? null; },
    removeAttribute(k) { delete this[k]; },
    contains(target) {
      let cur = target;
      while (cur) {
        if (cur === el) return true;
        cur = cur.parentElement;
      }
      return false;
    },
    getBoundingClientRect() {
      if (idOrTag === "canvas-stereo") return { left: 600, top: 0, right: 1200, bottom: 600, width: 600, height: 600 };
      return { left: 0, top: 0, right: 600, bottom: 600, width: 600, height: 600 };
    },
    getContext() {
      if (!el._ctx) el._ctx = makeCtx(idOrTag === "canvas-stereo" ? "stereo" : (idOrTag === "canvas-detector" ? "det" : "other"));
      return el._ctx;
    },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    closest() { return null; },
  };
  let _txt = "";
  let _html = "";
  Object.defineProperty(el, "textContent", {
    get() { return _txt; },
    set(v) {
      _txt = String(v ?? "");
      if (_txt === "") {
        for (const c of el.children) c.parentElement = null;
        el.children = [];
      }
    }
  });
  Object.defineProperty(el, "innerHTML", {
    get() { return _html; },
    set(v) {
      _html = String(v ?? "");
      if (_html === "") {
        for (const c of el.children) c.parentElement = null;
        el.children = [];
      }
    }
  });
  return el;
}
function getEl(id) {
  if (!elems.has(id)) elems.set(id, makeEl(id));
  return elems.get(id);
}
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.parent = globalThis;
globalThis.top = globalThis;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.devicePixelRatio = 1;
globalThis.innerWidth = 1280;
globalThis.innerHeight = 800;
globalThis.localStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.sessionStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.location = { href: "about:srcdoc", origin: "http://localhost:8080", pathname: "/", search: "" };
globalThis.navigator = { clipboard: { writeText: async () => {} } };
globalThis.Image = class { set src(v) { this._src = v; } };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.MutationObserver = class { observe() {} disconnect() {} };
globalThis.AbortController = class { constructor() { this.signal = {}; } abort() {} };
let rafQueue = [];
let nextRafId = 1;
globalThis.requestAnimationFrame = (fn) => { const id = nextRafId++; rafQueue.push({ id, fn }); return id; };
globalThis.cancelAnimationFrame = (id) => { rafQueue = rafQueue.filter(it => it.id !== id); };
function drainRaf(maxFrames = 60) {
  let frames = 0;
  while (rafQueue.length > 0 && frames < maxFrames) {
    const batch = rafQueue.slice();
    rafQueue = [];
    for (const item of batch) item.fn();
    frames++;
  }
  return frames;
}
globalThis.fetch = async () => ({ ok: false, status: 404, json: async () => ({}), text: async () => "" });
globalThis.document = {
  body: makeEl("body"),
  documentElement: makeEl("html"),
  get activeElement() { return activeElement; },
  baseURI: "http://localhost:8080/",
  getElementById: (id) => getEl(id),
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  createTextNode: (txt) => ({ textContent: txt }),
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener: () => {},
  removeEventListener: () => {},
};
"""
        + instrumented_js
        + r"""
const G = globalThis.__rzGonio;
const {
  DATA, PANELS, PEAKS, bankCanvases, state, nodalCtrl,
  getActiveGoniometerR, getFrameTrueGoniometerR, evalVirtualGoniometerR,
  getGonioAxisLocks, setGonioAxisLocked, toggleGonioAxisLock,
  applyGoniometerAngleChange, stepVirtualGoniometerByLabRotVec,
  resetVirtualGoniometerToFrame, syncVirtualGonioFromFrame,
  getLabEwaldHorns, buildWarpedPanelScreenGrid, detToScreen,
  projectLabUnitToWulff, renderDetectorCanvas, renderStereoInset,
  syncWulffUI, syncNodalUI, updateHUD, mat3Mul, mat3T, mat3Vec,
  rodriguesMat3, so3LogVec,
} = G;

// Attach mock loaded textures to panels so detector texture rendering & warping execute
for (const pn of PANELS) {
  const tc = makeEl("canvas");
  tc.width = 32;
  tc.height = 32;
  bankCanvases.set(pn.bank, tc);
}
// Align R_frame with initial kinematics [15, 25, -10]
syncVirtualGonioFromFrame(true);
const R_init = evalVirtualGoniometerR([15.0, 25.0, -10.0]);
DATA.goniometer_R = R_init;
DATA.goniometer_R_per_run = { "0": R_init };
resetVirtualGoniometerToFrame();
drainRaf();

function collectTextRecursive(node) {
  let out = String(node?.textContent || "");
  for (const ch of (node?.children || [])) out += collectTextRecursive(ch);
  return out;
}

// 1. Default state: ALL per-axis locks active by default, stylized vector SVGs (zero emojis!), no steppers when locked
const defaultLocked = state.goniometerLocked === true;
const defaultAxisLocks = getGonioAxisLocks().slice();
const gonioPill = getEl("hud-gonio-pill");
const valGonio = getEl("val-gonio");
const dofList0 = valGonio.children[0];
const dofChipCount = dofList0 ? dofList0.children.length : 0;
const defaultSvgStates = dofList0.children.map(ch => {
  const lockBtn = ch.children[0];
  const svg = lockBtn.children[0];
  return {
    tag: svg.tagName,
    stateAttr: svg.getAttribute("data-lock-state"),
    ariaPressed: lockBtn.getAttribute("aria-pressed"),
    childCountWhenLocked: ch.children.length, // [lockBtn, nameEl, valSpan] (no stepCol while locked!)
  };
});
const hasAnyLockEmoji = /[\u{1F512}\u{1F513}]/u.test(collectTextRecursive(gonioPill));

// 1b. Unlock ONLY omega (axis 0) -> selective 1-axis sweep keeps chi & phi strictly locked!
dofList0.children[0].children[0].click();
drainRaf();
const singleAxisUnlockedState = state.goniometerLocked === false;
const singleAxisLocks = getGonioAxisLocks().slice(); // [false, true, true]
const pillUnlockedClass = gonioPill.classList.contains("unlocked");
const dofList1 = valGonio.children[0];
const omegaSvgAfterUnlock = dofList1.children[0].children[0].children[0].getAttribute("data-lock-state");
const chiSvgStillLocked = dofList1.children[1].children[0].children[0].getAttribute("data-lock-state");
const omegaChildrenWhenUnlocked = dofList1.children[0].children.length; // [lockBtn, nameEl, valBtn, stepCol]
const chiChildrenWhenLocked = dofList1.children[1].children.length;     // [lockBtn, nameEl, valSpan]

// Sweep 3D rotation while ONLY omega is unlocked -> chi (25.0) and phi (-10.0) stay completely unchanged!
stepVirtualGoniometerByLabRotVec([0.12, 0.20, -0.15]);
const omegaSweptOnly = state.gonioAnglesDeg.slice();
resetVirtualGoniometerToFrame();
drainRaf();

// Unlock chi & phi as well via their individual per-axis SVG lock buttons
valGonio.children[0].children[1].children[0].click();
valGonio.children[0].children[2].children[0].click();
drainRaf();
const allThreeAxisLocks = getGonioAxisLocks().slice(); // [false, false, false]

// 2. Direct motor angle controls on unlocked chips: stylized SVG up/down stepper + click-to-type unrestricted >360 deg angle!
const omegaChip = valGonio.children[0].children[0]; // [lockBtn, nameEl, valBtn, stepCol]
const omegaStepUp = omegaChip.children[3].children[0];
const stepUpUsesSvg = omegaStepUp.children[0]?.tagName === "SVG";
omegaStepUp.click();
drainRaf();
const omegaAfterStepUp = state.gonioAnglesDeg[0]; // 15.0 + 1.0 = 16.0

// Click-to-type exact unrestricted angle (e.g. 405.5 deg > 2*pi, no axis limits!)
const chiChip = valGonio.children[0].children[1];
const chiValSpan = chiChip.children[2];
chiValSpan.click();
const chiInput = chiChip.children.find(c => c.tagName === "INPUT");
chiInput.value = "405.5";
chiInput.dispatchEvent({ type: "keydown", key: "Enter", preventDefault() {}, stopPropagation() {} });
drainRaf();
const chiAfterDirectEntry = state.gonioAnglesDeg[1];

// Reset button restores frame angles [15, 25, -10] while keeping current lock selections
getEl("btn-gonio-reset").click();
drainRaf();
const anglesAfterReset = state.gonioAnglesDeg.slice();

// 3. Stationary Ewald "horns" in BOTH 3D Reciprocal Space & 2D Wulff Sphere while crystal peaks rotate through
state.showStereo = true;
state.wulffExpanded = true;
state.stereoViewMode = "recip3d";
state.wulffYawDeg = 22.0;
state.wulffPitchDeg = -16.0;
syncWulffUI();
syncNodalUI();

// Also pan 3D view off-origin first to verify rebindLabFixedCenter keeps horns stationary even off-origin!
renderStereoInset(true);
nodalCtrl.panByScreenDelta(30.0, -20.0, 600.0, 600.0);
stereoStrokePolys.length = 0;
renderStereoInset(true);
// Capture 3D Ewald horn amber polylines ("rgba(251, 191, 36, ...)") BEFORE virtual rotation
const horn3DBefore = stereoStrokePolys.filter(s => s.strokeStyle.startsWith("rgba(251, 191, 36,")).map(s => s.pts);
const yawBefore = state.wulffYawDeg;
const pitchBefore = state.wulffPitchDeg;
const predHklBefore = G.PEAKS.slice(0, 8).map(p => `${p.hkl[0]},${p.hkl[1]},${p.hkl[2]}`);

// Rotate virtual goniometer via 3D canvas mouse drag while UNLOCKED!
const stereoCanvas = getEl("canvas-stereo");
const sRect = stereoCanvas.getBoundingClientRect();
stereoCanvas.dispatchEvent({ type: "mousedown", button: 0, buttons: 1, clientX: sRect.left + 260, clientY: sRect.top + 300, preventDefault() {} });
for (let step = 1; step <= 6; step++) {
  stereoCanvas.dispatchEvent({ type: "mousemove", buttons: 1, clientX: sRect.left + 260 + step * 14, clientY: sRect.top + 300 - step * 8, preventDefault() {} });
}
drainRaf();

stereoStrokePolys.length = 0;
renderStereoInset(true);
const horn3DAfter = stereoStrokePolys.filter(s => s.strokeStyle.startsWith("rgba(251, 191, 36,")).map(s => s.pts);
const yawAfter3DDrag = state.wulffYawDeg;
const pitchAfter3DDrag = state.wulffPitchDeg;
const predHklAfter = G.PEAKS.slice(0, 8).map(p => `${p.hkl[0]},${p.hkl[1]},${p.hkl[2]}`);

// Measure max screen-pixel drift of 3D Ewald horns before vs after rotating crystal!
let maxHorn3DDriftPx = 0.0;
for (let i = 0; i < horn3DBefore.length; i++) {
  for (let j = 0; j < horn3DBefore[i].length; j++) {
    const dx = horn3DBefore[i][j][0] - horn3DAfter[i][j][0];
    const dy = horn3DBefore[i][j][1] - horn3DAfter[i][j][1];
    maxHorn3DDriftPx = Math.max(maxHorn3DDriftPx, Math.hypot(dx, dy));
  }
}

// Now switch to 2D Wulff view and verify Wulff Ewald horns stay stationary under unlocked Wulff mouse drag!
state.stereoViewMode = "wulff2d";
stereoStrokePolys.length = 0;
renderStereoInset(true);
const hornWulffBefore = stereoStrokePolys.filter(s => s.strokeStyle.startsWith("rgba(251, 191, 36,")).map(s => s.pts);
stereoCanvas.dispatchEvent({ type: "mousedown", button: 0, buttons: 1, clientX: sRect.left + 300, clientY: sRect.top + 300, preventDefault() {} });
for (let step = 1; step <= 5; step++) {
  stereoCanvas.dispatchEvent({ type: "mousemove", buttons: 1, clientX: sRect.left + 300 - step * 12, clientY: sRect.top + 300 + step * 9, preventDefault() {} });
}
stereoStrokePolys.length = 0;
renderStereoInset(true);
const hornWulffAfter = stereoStrokePolys.filter(s => s.strokeStyle.startsWith("rgba(251, 191, 36,")).map(s => s.pts);
let maxHornWulffDriftPx = 0.0;
for (let i = 0; i < hornWulffBefore.length; i++) {
  for (let j = 0; j < hornWulffBefore[i].length; j++) {
    maxHornWulffDriftPx = Math.max(
      maxHornWulffDriftPx,
      Math.hypot(hornWulffBefore[i][j][0] - hornWulffAfter[i][j][0], hornWulffBefore[i][j][1] - hornWulffAfter[i][j][1])
    );
  }
}

// 4. Detector image warping: overlaps at R_virt === R_frame (DeltaR = I), rotates smoothly when R_virt != R_frame!
state.detAlpha = 0.85;
detDrawCalls.length = 0;
resetVirtualGoniometerToFrame();
drainRaf();
const unwarpedClipCalls = detDrawCalls.filter(c => c.op === "clip").length;
const unwarpedDrawCalls = detDrawCalls.filter(c => c.op === "drawImage").length;

// Check exact pixel identity of buildWarpedPanelScreenGrid at DeltaR = I
const kiVec = [0, 0, 1];
const gridIdentity = buildWarpedPanelScreenGrid(PANELS[0], false, 0.0, [[1,0,0],[0,1,0],[0,0,1]], kiVec, 0.4, 600, 600);
const [exactX0, exactY0] = detToScreen(PANELS[0].mesh[0][0][0], PANELS[0].mesh[0][0][1], 600, 600, 0.0);
const identityOverlapErrPx = Math.hypot(gridIdentity[0][0][0] - exactX0, gridIdentity[0][0][1] - exactY0);

// Now rotate omega by +12 deg -> DeltaR != I -> detector image content rotates via warped triangle mesh!
const shiftedAngles = state.gonioAnglesDeg.slice();
shiftedAngles[0] += 12.0;
detDrawCalls.length = 0;
applyGoniometerAngleChange(shiftedAngles, { dragging: false });
drainRaf();
const RvirtShift = getActiveGoniometerR();
const RframeTrue = getFrameTrueGoniometerR();
const DeltaR = mat3Mul(RvirtShift, mat3T(RframeTrue));
const gridShifted = buildWarpedPanelScreenGrid(PANELS[0], false, 0.0, DeltaR, kiVec, 0.4, 600, 600);
const warpedClipCalls = detDrawCalls.filter(c => c.op === "clip").length;
const warpedDrawCalls = detDrawCalls.filter(c => c.op === "drawImage").length;
detDrawCalls.length = 0;
renderDetectorCanvas(true);
const cachedWarpedBlitCalls = detDrawCalls.filter(c => c.op === "drawImage").length;

// Verify warped image spot shifts in screen space relative to stationary panel outline!
let xId = 0, yId = 0, xShifted = 0, yShifted = 0;
for (let r = 0; r < gridIdentity.length; r++) {
  let found = false;
  for (let c = 0; c < gridIdentity[r].length; c++) {
    if (gridIdentity[r][c] && gridShifted[r][c]) {
      [xId, yId] = gridIdentity[r][c];
      [xShifted, yShifted] = gridShifted[r][c];
      found = true;
      break;
    }
  }
  if (found) break;
}

// 5. CONTINUOUS GIMBAL-LOCK BREAKING!
// (A) Euler 3-circle (omega=Y, chi=Z, phi=Y) starting at EXACT gimbal lock [0, 0, 0] with all 3 axes unlocked:
DATA.goniometer_R = [[1,0,0],[0,1,0],[0,0,1]];
DATA.goniometer_R_per_run = { "0": [[1,0,0],[0,1,0],[0,0,1]] };
DATA.goniometer_kinematics.angles_deg = [0.0, 0.0, 0.0];
DATA.goniometer_kinematics.angles_per_run = { "0": [0.0, 0.0, 0.0] };
DATA.goniometer_kinematics = Object.assign({}, DATA.goniometer_kinematics);
syncVirtualGonioFromFrame(true);
setGonioAxisLocked(0, false);
setGonioAxisLocked(1, false);
setGonioAxisLocked(2, false);
let R_target_euler = evalVirtualGoniometerR([0.0, 0.0, 0.0]);
const eulerMaxMotorJump = [0.0];
for (let k = 0; k < 25; k++) {
  const prevAng = state.gonioAnglesDeg.slice();
  const dPsi = [0.02, 0.0, 0.0]; // Pure singular direction Lab +X (~1.15 deg per step, ~28.6 deg total)
  R_target_euler = mat3Mul(rodriguesMat3([1, 0, 0], 0.02), R_target_euler);
  stepVirtualGoniometerByLabRotVec(dPsi);
  const stepJump = Math.max(
    Math.abs(state.gonioAnglesDeg[0] - prevAng[0]),
    Math.abs(state.gonioAnglesDeg[1] - prevAng[1]),
    Math.abs(state.gonioAnglesDeg[2] - prevAng[2])
  );
  eulerMaxMotorJump[0] = Math.max(eulerMaxMotorJump[0], stepJump);
}
const R_achieved_euler = evalVirtualGoniometerR(state.gonioAnglesDeg);
const eulerFinalChiDeg = state.gonioAnglesDeg[1];
const eulerRotErrVec = so3LogVec(mat3Mul(R_target_euler, mat3T(R_achieved_euler)));
const eulerTrackErrDeg = Math.hypot(eulerRotErrVec[0], eulerRotErrVec[1], eulerRotErrVec[2]) * 180.0 / Math.PI;

// (B) CG4D Kappa 5-stage goniometer with solve.h5-style stripped names (no # flag on virtual stage alpha=45°!):
//     User unlocks omega (DOF 0), kappa (DOF 2), phi (DOF 3) while keeping virtual stage alpha=45° (DOF 1) LOCKED!
DATA.instrument = "CG4D";
DATA.goniometer_R = [[1,0,0],[0,1,0],[0,0,1]];
DATA.goniometer_R_per_run = { "0": [[1,0,0],[0,1,0],[0,0,1]] };
DATA.goniometer_kinematics = {
  instrument: "CG4D",
  axes: [
    { name: "CG4D:Mot:omega", axis: [0, 1, 0], sense: 1 },
    { name: "CG4D:Mot:alpha", axis: [0, 0, 1], sense: 1 },
    { name: "CG4D:Mot:kappa", axis: [0, 1, 0], sense: 1 },
    { name: "CG4D:Mot:alpha", axis: [0, 0, 1], sense: -1 },
    { name: "CG4D:Mot:phi", axis: [0, 1, 0], sense: 1 },
  ],
  angles_deg: [0.0, 45.0, 0.0, 45.0, 0.0],
  angles_per_run: { "0": [0.0, 45.0, 0.0, 45.0, 0.0] },
};
syncVirtualGonioFromFrame(true);
// Verify CG4D renders 4 per-axis lock chips: ω, α, κ, φ (all locked by default!)
updateHUD();
const cg4dChipLabels = valGonio.children[0].children.map(ch => ch.children[1].textContent);
const cg4dDefaultLocks = getGonioAxisLocks().slice(); // [true, true, true, true]
// Unlock ω (0), κ (2), φ (3), leaving rigid virtual stage α=45° (1) LOCKED!
setGonioAxisLocked(0, false);
setGonioAxisLocked(1, true);
setGonioAxisLocked(2, false);
setGonioAxisLocked(3, false);

// At [0, 45, 0, 45, 0], j_omega=(0,1,0), j_kappa=(-sin45, cos45, 0), j_phi=(0,1,0) -> singular direction is j_omega x j_kappa = (0, 0, 1) (Lab +Z)!
let R_target_kappa = evalVirtualGoniometerR(state.gonioAnglesDeg);
let kappaMaxMotorJump = 0.0;
for (let k = 0; k < 25; k++) {
  const prevAng = state.gonioAnglesDeg.slice();
  const dPsi = [0.0, 0.0, 0.02]; // Pure singular direction Lab +Z!
  R_target_kappa = mat3Mul(rodriguesMat3([0, 0, 1], 0.02), R_target_kappa);
  stepVirtualGoniometerByLabRotVec(dPsi);
  for (const idx of [0, 2, 4]) {
    kappaMaxMotorJump = Math.max(kappaMaxMotorJump, Math.abs(state.gonioAnglesDeg[idx] - prevAng[idx]));
  }
}
const R_achieved_kappa = evalVirtualGoniometerR(state.gonioAnglesDeg);
const kappaRotErrVec = so3LogVec(mat3Mul(R_target_kappa, mat3T(R_achieved_kappa)));
const kappaTrackErrDeg = Math.hypot(kappaRotErrVec[0], kappaRotErrVec[1], kappaRotErrVec[2]) * 180.0 / Math.PI;
const cg4dLockedAlphaPreserved = (
  Math.abs(state.gonioAnglesDeg[1] - 45.0) < 1e-9 &&
  Math.abs(state.gonioAnglesDeg[3] - 45.0) < 1e-9
);
const kappaOpenedDeg = state.gonioAnglesDeg[2];

// (C) Selective single-axis sweep on CG4D: lock ω, α, κ and unlock ONLY φ (DOF 3) -> sweeps strictly φ!
resetVirtualGoniometerToFrame();
setGonioAxisLocked(0, true);
setGonioAxisLocked(1, true);
setGonioAxisLocked(2, true);
setGonioAxisLocked(3, false);
stepVirtualGoniometerByLabRotVec([0.15, 0.25, -0.18]);
const cg4dPhiOnlyAngles = state.gonioAnglesDeg.slice();

console.log(JSON.stringify({
  defaultLocked,
  defaultAxisLocks,
  dofChipCount,
  defaultSvgStates,
  hasAnyLockEmoji,
  singleAxisUnlockedState,
  singleAxisLocks,
  pillUnlockedClass,
  omegaSvgAfterUnlock,
  chiSvgStillLocked,
  omegaChildrenWhenUnlocked,
  chiChildrenWhenLocked,
  omegaSweptOnly,
  allThreeAxisLocks,
  stepUpUsesSvg,
  omegaAfterStepUp,
  chiAfterDirectEntry,
  anglesAfterReset,
  horn3DCount: horn3DBefore.length,
  maxHorn3DDriftPx,
  yawUnchanged: Math.abs(yawAfter3DDrag - yawBefore) < 1e-9 && Math.abs(pitchAfter3DDrag - pitchBefore) < 1e-9,
  peaksRotatedThroughHorns: JSON.stringify(predHklBefore) !== JSON.stringify(predHklAfter) && G.PEAKS.length > 0,
  hornWulffCount: hornWulffBefore.length,
  maxHornWulffDriftPx,
  unwarpedClipCalls,
  unwarpedDrawCalls,
  warpedClipCalls,
  warpedDrawCalls,
  cachedWarpedBlitCalls,
  identityOverlapErrPx,
  imageShiftedPx: Math.hypot(xShifted - xId, yShifted - yId),
  eulerFinalChiDeg,
  eulerTrackErrDeg,
  eulerMaxMotorJump: eulerMaxMotorJump[0],
  cg4dChipLabels,
  cg4dDefaultLocks,
  cg4dLockedAlphaPreserved,
  kappaOpenedDeg,
  kappaTrackErrDeg,
  kappaMaxMotorJump,
  cg4dPhiOnlyAngles,
}));
"""
    )
    js_path = tmp_path / "virtual_goniometer_e2e.js"
    js_path.write_text(vm_js, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_path)], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # 1. Per-axis stylized SVG lock buttons (all locked by default, zero emojis, selective 1-axis unlocking)
    assert out["defaultLocked"] is True
    assert out["defaultAxisLocks"] == [True, True, True]
    assert out["dofChipCount"] == 3
    assert out["hasAnyLockEmoji"] is False
    for svg_info in out["defaultSvgStates"]:
        assert svg_info["tag"] == "SVG"
        assert svg_info["stateAttr"] == "locked"
        assert svg_info["ariaPressed"] == "true"
        assert svg_info["childCountWhenLocked"] == 3
    assert out["singleAxisUnlockedState"] is True
    assert out["singleAxisLocks"] == [False, True, True]
    assert out["pillUnlockedClass"] is True
    assert out["omegaSvgAfterUnlock"] == "unlocked"
    assert out["chiSvgStillLocked"] == "locked"
    assert out["omegaChildrenWhenUnlocked"] == 4
    assert out["chiChildrenWhenLocked"] == 3
    # Only omega moved; locked chi (25.0) & phi (-10.0) remained invariant!
    assert abs(out["omegaSweptOnly"][0] - 15.0) > 5.0
    assert np.isclose(out["omegaSweptOnly"][1], 25.0, atol=1e-9)
    assert np.isclose(out["omegaSweptOnly"][2], -10.0, atol=1e-9)
    assert out["allThreeAxisLocks"] == [False, False, False]

    # 2. Direct motor angle SVG up/down & unrestricted >2pi angle entry + reset
    assert out["stepUpUsesSvg"] is True
    assert np.isclose(out["omegaAfterStepUp"], 16.0, atol=1e-6)
    assert np.isclose(out["chiAfterDirectEntry"], 405.5, atol=1e-6)
    assert np.allclose(out["anglesAfterReset"], [15.0, 25.0, -10.0], atol=1e-6)

    # 3. Stationary Ewald horns in 3D & Wulff while crystal peaks rotate through and repredict
    assert out["horn3DCount"] >= 2
    assert out["maxHorn3DDriftPx"] < 1e-9
    assert out["yawUnchanged"] is True
    assert out["peaksRotatedThroughHorns"] is True
    assert out["hornWulffCount"] == 2
    assert out["maxHornWulffDriftPx"] < 1e-9

    # 4. Detector image content overlaps at frame R (DeltaR = I) and rotates smoothly under virtual R (with O(1) layer cache)
    assert out["identityOverlapErrPx"] < 1e-4
    assert out["warpedClipCalls"] > 10
    assert out["warpedDrawCalls"] > 10
    assert out["cachedWarpedBlitCalls"] == 1
    assert out["imageShiftedPx"] > 8.0

    # 5. Continuous Lie-bracket gimbal-lock breaking + CG4D locked virtual stage alpha=45° + selective single-axis sweep
    assert abs(out["eulerFinalChiDeg"]) > 20.0
    assert out["eulerTrackErrDeg"] < 2.2
    assert out["eulerMaxMotorJump"] < 30.0  # smooth continuous path, no 180° flip!
    assert out["cg4dChipLabels"] == ["ω", "α", "κ", "φ"]
    assert out["cg4dDefaultLocks"] == [True, True, True, True]
    assert out["cg4dLockedAlphaPreserved"] is True
    assert abs(out["kappaOpenedDeg"]) > 25.0
    assert out["kappaTrackErrDeg"] < 2.5
    assert out["kappaMaxMotorJump"] < 30.0
    # Selective φ-only sweep on CG4D leaves locked ω=0, α=45, κ=0 strictly untouched!
    assert np.allclose(out["cg4dPhiOnlyAngles"][:4], [0.0, 45.0, 0.0, 45.0], atol=1e-9)
    assert np.isclose(out["cg4dPhiOnlyAngles"][4], np.rad2deg(0.25), atol=0.15)


def test_all_peaks_bragg_visibility_and_interactive_3d_roi_resize(tmp_path: Path):
    """Verify All-Peaks scope, Peaks visibility switch preserving Morse extrema, crosshairs Reset 3D, removed Wulff color selector, and interactive 3D spherical ROI resizing."""
    if shutil.which("node") is None:
        pytest.skip("node not available")

    import re

    # Cubic cell a = 10 Å (UB = diag(0.1, 0.1, 0.1)), d_min = 2.0 Å (|hkl| <= 5), lam_range = [1.0, 4.5] Å (2d > 1.0 Å always satisfied for d >= 2.0 Å).
    # Reflection (2, 0, -2) satisfies Laue diffraction on the detector at R = I, while global Morse extremum at (0, 0, +4) has G_z > 0 (blind zone at R = I!).
    morse_rows = np.array(
        [
            # Global Morse extremum right at blind-zone reflection (0, 0, 4) [d = 2.5 Å >= 2.0 Å, 2d = 5.0 Å > 1.0 Å, outside Ewald horn at R=I!]
            [
                0.02,
                0.0,
                3.98,
                85.0,
                0.0,
                6.0,
                6.0,
                6.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
            ],
            # Second Morse extremum near detector-visible reflection (2, 0, -2)
            [
                1.95,
                0.0,
                -2.02,
                62.0,
                0.0,
                6.0,
                6.0,
                6.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
            ],
        ],
        dtype="<f4",
    )
    morse_b64 = base64.b64encode(morse_rows.tobytes()).decode("ascii")
    nodal_data = {
        "has_phases": True,
        "d_min": 2.0,
        "roi": {
            "mode": "origin",
            "center_g": [0.0, 0.0, 0.0],
            "radius_g": 0.25,
            "mean_g_star": 0.10,
        },
        "brick": {
            "center_g": [0.0, 0.0, 0.0],
            "radius_g": 0.25,
            "mean_g_star": 0.10,
        },
        "antinode_quantiles": [float(i) for i in range(101)],
        "detector_antinode_quantiles": [float(i) for i in range(101)],
        "morse_maxima": [
            {
                "hkl_cont": [0.02, 0.0, 3.98],
                "g_vec": [0.002, 0.0, 0.398],
                "re_val": 85.0,
                "im_val": 0.0,
                "abs_val": 85.0,
                "sign": 1,
                "prec_h": [6.0, 6.0, 6.0, 0.0, 0.0, 0.0],
                "axes_g": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "semi_1sigma_g": [0.04, 0.04, 0.04],
                "axis_g": [0.0, 0.0, 1.0],
                "aspect": 1.0,
                "radius_g": 0.04,
                "half_len_g": 0.0,
            }
        ],
        "detector_morse_count": 2,
        "detector_morse_b64": morse_b64,
    }
    payload = {
        "instrument": "MANDI",
        "space_group": "P 1",
        "unit_cell": [10.0, 10.0, 10.0, 90.0, 90.0, 90.0],
        "ub_matrix": [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
        "goniometer_R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "incident_beam": [0.0, 0.0, 1.0],
        "wavelength_range": [1.0, 4.5],
        "d_min": 2.0,
        "mtz_has_phases": True,
        "nodal_data": nodal_data,
        "panels": [
            {
                "bank": 1,
                "x_min": -170.0,
                "x_max": 170.0,
                "y_min": -0.35,
                "y_max": 0.35,
                "el_min": -38.0,
                "el_max": 38.0,
            }
        ],
        "peaks": [
            {
                "id": 1,
                "hkl": [2, 0, -2],
                "asu_hkl": [2, 0, 2],
                "det_x": 90.0,
                "det_y": 0.0,
                "det_el": 0.0,
                "d_spacing": 3.5355,
                "wavelength": 3.5355,
                "intensity": 240.0,
                "sigma": 6.0,
                "q_hat": [0.707107, 0.0, -0.707107],
                "q_hat_lab": [0.707107, 0.0, -0.707107],
            },
            {
                "id": 2,
                "hkl": [1, 1, -2],
                "asu_hkl": [1, 1, 2],
                "det_x": 65.0,
                "det_y": 0.12,
                "det_el": 7.0,
                "d_spacing": 4.0825,
                "wavelength": 3.3333,
                "intensity": 180.0,
                "sigma": 5.0,
                "q_hat": [0.408248, 0.408248, -0.816497],
                "q_hat_lab": [0.408248, 0.408248, -0.816497],
            },
        ],
        "sample_peaks": [
            {
                "id": 1,
                "run_index": 0,
                "hkl": [2, 0, -2],
                "asu_hkl": [2, 0, 2],
                "d_spacing": 3.5355,
                "wavelength": 3.5355,
                "intensity": 240.0,
                "sigma": 6.0,
                "q_hat": [0.707107, 0.0, -0.707107],
            },
            {
                "id": 2,
                "run_index": 0,
                "hkl": [1, 1, -2],
                "asu_hkl": [1, 1, 2],
                "d_spacing": 4.0825,
                "wavelength": 3.3333,
                "intensity": 180.0,
                "sigma": 5.0,
                "q_hat": [0.408248, 0.408248, -0.816497],
            },
        ],
        "zones": [],
    }
    html_doc = render_rainbow_html(payload=payload)
    # 1. Verify UI HTML invariants
    assert "sel-wulff-color" not in html_doc
    assert 'id="sel-spot-color"' in html_doc
    assert 'id="slider-nodal-roi"' not in html_doc
    assert 'id="btn-nodal-peaks"' in html_doc
    assert (
        re.search(
            r'id="btn-nodal-reset"[^>]*class="nodal-reset-icon-btn"[^>]*>\s*<svg\b',
            html_doc,
        )
        is not None
    )

    inline_js = re.findall(r"<script>([\s\S]*?)</script>", html_doc)[-1]
    instrumented_js = (
        inline_js.rstrip()[: -len("})();")]
        + "\nglobalThis.__rzAllPeaks = { state, nodalCtrl, getAllReciprocalPeaksPool, getWulffPoolCache, getWulffLodState, findNearestPeakDetector, findNearestPeakWulff, detToScreen, getPeakVert, PEAKS, syncWulffUI, syncNodalUI, renderStereoInset, renderDetector };\n})();"
    )
    vm_js = (
        """
const elems = new Map();
const winListeners = {};
const detArcs = [];
const stereoArcs = [];
function makeCtx(kind) {
  return {
    fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", textAlign: "left",
    textBaseline: "alphabetic", globalAlpha: 1, imageSmoothingEnabled: true,
    setTransform() {}, resetTransform() {}, scale() {}, translate() {}, rotate() {}, transform() {},
    clearRect() {}, fillRect() {}, strokeRect() {}, beginPath() {}, closePath() {},
    moveTo() {}, lineTo() {},
    arc(x, y, r) {
      if (kind === "det") detArcs.push({ x, y, r });
      if (kind === "stereo") stereoArcs.push({ x, y, r });
    },
    ellipse() {}, quadraticCurveTo() {}, bezierCurveTo() {},
    rect() {}, roundRect() {}, stroke() {}, fill() {}, clip() {}, save() {}, restore() {},
    setLineDash() {}, fillText() {}, strokeText() {}, drawImage() {},
    measureText(t) { return { width: String(t).length * 6 }; },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { return { addColorStop() {} }; },
    getImageData(x, y, w, h) { return { data: new Uint8ClampedArray(Math.max(4, w * h * 4)) }; },
    putImageData() {}, createImageData(w, h) { return { data: new Uint8ClampedArray(Math.max(4, w * h * 4)) }; },
  };
}
function makeEl(id = "") {
  const listeners = {};
  const styleProps = {};
  const el = {
    id, tagName: "DIV", value: "", min: "0", max: "1000", step: "1",
    checked: false, disabled: false, textContent: "", innerHTML: "", title: "",
    width: 600, height: 600, clientWidth: 600, clientHeight: 600,
    scrollWidth: 300, scrollHeight: 240, scrollTop: 0, offsetWidth: 300, offsetHeight: 36,
    files: [], options: [], children: [], parentElement: null, dataset: {},
    style: new Proxy(styleProps, {
      get(t, k) {
        if (k === "setProperty") return (p, v) => { t[p] = v; };
        if (k === "getPropertyValue") return (p) => t[p] || "";
        return t[k] ?? "";
      },
      set(t, k, v) { t[k] = v; return true; }
    }),
    classList: {
      _s: new Set(id === "stereo-inset" ? ["hidden"] : []),
      add(...c) { c.forEach(x => this._s.add(x)); },
      remove(...c) { c.forEach(x => this._s.delete(x)); },
      toggle(c, f) { if (f === undefined ? !this._s.has(c) : f) { this._s.add(c); return true; } this._s.delete(c); return false; },
      contains(c) { return this._s.has(c); }
    },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener() {},
    dispatchEvent(evObj) { (listeners[evObj.type] || []).forEach(fn => fn.call(el, evObj)); },
    click() { el.dispatchEvent({ type: "click", target: el, preventDefault() {}, stopPropagation() {} }); },
    focus() {}, blur() {}, select() {}, remove() {},
    setPointerCapture() {}, releasePointerCapture() {},
    appendChild(ch) { this.children.push(ch); ch.parentElement = this; return ch; },
    insertBefore(ch) { this.children.push(ch); ch.parentElement = this; return ch; },
    replaceChildren(...ch) { this.children = ch; },
    setAttribute(k, v) { this[k] = v; },
    getAttribute(k) { return this[k] ?? null; },
    removeAttribute(k) { delete this[k]; },
    contains(target) { return target === el; },
    getBoundingClientRect() {
      if (id === "canvas-stereo") return { left: 600, top: 0, right: 1200, bottom: 600, width: 600, height: 600 };
      if (id === "slider-antinode-pct") return { left: 200, top: 0, right: 268, bottom: 18, width: 68, height: 18 };
      return { left: 0, top: 0, right: 600, bottom: 600, width: 600, height: 600 };
    },
    getContext() {
      if (!el._ctx) el._ctx = makeCtx(id === "canvas-stereo" ? "stereo" : (id === "canvas-detector" ? "det" : "other"));
      return el._ctx;
    },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    closest() { return null; },
  };
  return el;
}
function getEl(id) {
  if (!elems.has(id)) elems.set(id, makeEl(id));
  return elems.get(id);
}
globalThis.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.parent = globalThis;
globalThis.top = globalThis;
globalThis.addEventListener = (ev, fn) => { (winListeners[ev] = winListeners[ev] || []).push(fn); };
globalThis.removeEventListener = () => {};
globalThis.dispatchWindowEvent = (evObj) => { (winListeners[evObj.type] || []).forEach(fn => fn(evObj)); };
globalThis.devicePixelRatio = 1;
globalThis.innerWidth = 1280;
globalThis.innerHeight = 800;
globalThis.localStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.sessionStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.location = { href: "about:srcdoc", origin: "http://localhost:8080", pathname: "/", search: "" };
globalThis.navigator = { clipboard: { writeText: async () => {} } };
globalThis.Image = class { set src(v) { this._src = v; } };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.MutationObserver = class { observe() {} disconnect() {} };
globalThis.AbortController = class { constructor() { this.signal = {}; } abort() {} };
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ ok: true }) });
globalThis.document = {
  body: makeEl("body"),
  documentElement: makeEl("html"),
  activeElement: null,
  baseURI: "http://localhost:8080/",
  getElementById: (id) => getEl(id),
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  createTextNode: (txt) => ({ textContent: txt }),
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener: () => {},
  removeEventListener: () => {},
};
"""
        + instrumented_js
        + """
const {
  state, nodalCtrl, getAllReciprocalPeaksPool, getWulffPoolCache, getWulffLodState,
  findNearestPeakDetector, detToScreen, getPeakVert, PEAKS,
  syncWulffUI, syncNodalUI, renderStereoInset, renderDetector,
} = globalThis.__rzAllPeaks;

state.showStereo = true;
state.wulffExpanded = true;
state.stereoViewMode = "recip3d";
state.showMorseCapsules = true;
state.antinodePercentile = 0.50;
state.morseMahalSigma = 1.50;
syncWulffUI();
syncNodalUI();

// A. Cycle #btn-wulff-scope: 1-Frame -> All-Runs -> All-Peaks -> 1-Frame
const btnScope = getEl("btn-wulff-scope");
const scope0 = { mode: state.wulffScope, lbl: btnScope.textContent, count: getWulffPoolCache().uniquePeaks.length };
btnScope.click();
const scope1 = { mode: state.wulffScope, lbl: btnScope.textContent, count: getWulffPoolCache().uniquePeaks.length };
btnScope.click();
const scope2 = { mode: state.wulffScope, lbl: btnScope.textContent, count: getWulffPoolCache().uniquePeaks.length };
// Verify blind-zone reflection (0, 0, 4) [G_z > 0, outside Ewald horn at R=I!] is present in All-Peaks!
const allPool = getAllReciprocalPeaksPool();
const blindMorsePeak = allPool.find(p => p.hkl[0] === 0 && p.hkl[1] === 0 && p.hkl[2] === 4);
btnScope.click();
const scope3 = { mode: state.wulffScope, lbl: btnScope.textContent };

// Switch back to All-Peaks for global Morse inspection
state.wulffScope = "all_peaks";
syncWulffUI();

// B. Peaks visibility switch (#btn-nodal-peaks): ON by default -> toggling OFF hides ordinary peaks while keeping Morse-highlighted peaks!
const defaultShowPeaks = state.showBraggPeaks === true && getEl("btn-nodal-peaks").classList.contains("active-btn");
renderStereoInset(true);
// Count clickable 3D Bragg peaks with Peaks ON vs Peaks OFF
const count3DPeaks = () => {
  let n = 0;
  const seen = new Set();
  for (const a of stereoArcs) {
    const h = nodalCtrl.findNearestPeak3D(a.x, a.y);
    if (h && !seen.has(h.id)) { seen.add(h.id); n++; }
  }
  return { count: n, hkls: Array.from(seen).map(id => { const p = allPool.find(x => x.id === id); return p ? p.hkl : null; }) };
};
stereoArcs.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const recipPeaksOn = count3DPeaks();

// Detector hit-test for Morse peak #1 (2,0,-2) vs ordinary non-Morse peak #2 (1,1,-2)
renderDetector();
const [p1x, p1y] = detToScreen(PEAKS[0].det_x, getPeakVert(PEAKS[0]), 600, 600, 0.0);
const [p2x, p2y] = detToScreen(PEAKS[1].det_x, getPeakVert(PEAKS[1]), 600, 600, 0.0);
const detHitOn1 = findNearestPeakDetector(p1x, p1y);
const detHitOn2 = findNearestPeakDetector(p2x, p2y);

// Toggle Peaks OFF via #btn-nodal-peaks!
getEl("btn-nodal-peaks").click();
const toggledShowPeaks = state.showBraggPeaks;
const btnPeaksActiveAfterToggle = getEl("btn-nodal-peaks").classList.contains("active-btn");
stereoArcs.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const recipPeaksOff = count3DPeaks();

// Also check 2D Wulff view when Peaks is OFF: only Morse-matched reflections survive!
state.stereoViewMode = "wulff2d";
const wulffVisOff = getWulffLodState().visiblePeaks.slice();
renderStereoInset(true);
const detHitOff1 = findNearestPeakDetector(p1x, p1y); // Morse-matched peak (2,0,-2) MUST remain selectable!
const detHitOff2 = findNearestPeakDetector(p2x, p2y); // Ordinary peak (1,1,-2) MUST be hidden!

// Turn Peaks back ON and return to 3D Reciprocal Space
getEl("btn-nodal-peaks").click();
state.stereoViewMode = "recip3d";
renderStereoInset(true);

// C. Interactive 3D spherical ROI click + drag + wheel resize (without rescaling lattice scene bounds!)
const sceneBoundsBeforeResize = nodalCtrl.get3DSceneBounds();
const roiBefore = nodalCtrl.resolveLiveRoi();
// Find exact projected screen radius of the 3D ROI silhouette ring:
// At center=[0,0,0], viewDist = camDist, screenR = radiusG * (camDist / sqrt(camDist^2 - radiusG^2)) * scalePx
let ringHitX = null;
for (let xProbe = 310; xProbe < 590; xProbe += 2) {
  const rh = nodalCtrl.hitTestRoiSphere3D(xProbe, 300.0);
  if (rh && rh.hitRing) {
    ringHitX = Math.round(rh.cx + rh.rPx);
    break;
  }
}
const stereoCanvas = getEl("canvas-stereo");
const sRect = stereoCanvas.getBoundingClientRect();
const yawBeforeRoiDrag = state.wulffYawDeg;
// Click & drag ROI sphere ring outward by +45 px!
stereoCanvas.dispatchEvent({
  type: "mousedown",
  button: 0,
  buttons: 1,
  clientX: sRect.left + ringHitX,
  clientY: sRect.top + 300.0,
  preventDefault() {},
});
const selectedOnDown = nodalCtrl.isRoiResizing();
stereoCanvas.dispatchEvent({
  type: "mousemove",
  buttons: 1,
  clientX: sRect.left + ringHitX + 45.0,
  clientY: sRect.top + 300.0,
  preventDefault() {},
});
globalThis.dispatchWindowEvent({ type: "mouseup", clientX: sRect.left + ringHitX + 45.0, clientY: sRect.top + 300.0 });
const selectedAfterDrag = nodalCtrl.isRoiResizeSelected();
const roiAfterDrag = nodalCtrl.resolveLiveRoi();
const sceneBoundsAfterDrag = nodalCtrl.get3DSceneBounds();
const yawAfterRoiDrag = state.wulffYawDeg;

// While ROI sphere remains selected, wheel scroll adjusts ROI radius rather than camera zoom!
const zoomBeforeWheel = state.recip3dZoom;
stereoCanvas.dispatchEvent({
  type: "wheel",
  deltaY: -100,
  clientX: sRect.left + 300,
  clientY: sRect.top + 300,
  preventDefault() {},
});
const roiAfterWheel = nodalCtrl.resolveLiveRoi();
const zoomAfterWheel = state.recip3dZoom;

// Escape deselects ROI sphere resize mode
globalThis.dispatchWindowEvent({ type: "keydown", key: "Escape" });
const selectedAfterEsc = nodalCtrl.isRoiResizeSelected();

// D. Full-DOM check that #slider-antinode-pct ignores unpressed mouse movements (buttons: 0)
const slAnti = getEl("slider-antinode-pct");
slAnti.dispatchEvent({ type: "pointerdown", button: 0, buttons: 1, pointerId: 3, clientX: 205, preventDefault() {} });
const tauPctOnDown = state.antinodePercentile;
slAnti.dispatchEvent({ type: "pointermove", buttons: 0, pointerId: 3, clientX: 263, preventDefault() {} });
const tauPctAfterHover = state.antinodePercentile;

console.log(JSON.stringify({
  scope0, scope1, scope2, scope3,
  blindMorsePeakFound: Boolean(blindMorsePeak),
  blindMorseOutOfHorn: blindMorsePeak ? blindMorsePeak._inEwaldHorn === false : false,
  defaultShowPeaks,
  toggledShowPeaks,
  btnPeaksActiveAfterToggle,
  recipPeaksOnCount: recipPeaksOn.count,
  recipPeaksOffCount: recipPeaksOff.count,
  recipPeaksOffHkls: recipPeaksOff.hkls,
  wulffVisOffCount: wulffVisOff.length,
  detHitOn1Id: detHitOn1 ? detHitOn1.id : null,
  detHitOn2Id: detHitOn2 ? detHitOn2.id : null,
  detHitOff1Id: detHitOff1 ? detHitOff1.id : null,
  detHitOff2Id: detHitOff2 ? detHitOff2.id : null,
  ringHitX,
  selectedOnDown,
  selectedAfterDrag,
  roiBeforeRadiusG: roiBefore.radiusG,
  roiAfterDragRadiusG: roiAfterDrag.radiusG,
  roiAfterWheelRadiusG: roiAfterWheel.radiusG,
  sceneRadiusBefore: sceneBoundsBeforeResize.radius,
  sceneRadiusAfter: sceneBoundsAfterDrag.radius,
  yawUnchangedDuringRoiResize: Math.abs(yawAfterRoiDrag - yawBeforeRoiDrag) < 1e-9,
  zoomUnchangedDuringRoiWheel: Math.abs(zoomAfterWheel - zoomBeforeWheel) < 1e-9,
  selectedAfterEsc,
  tauPctOnDown,
  tauPctAfterHover,
}));
"""
    )
    js_path = tmp_path / "all_peaks_peaks_switch_roi_resize.js"
    js_path.write_text(vm_js, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_path)], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # A. 3-state scope toggle: 1-Frame -> All-Runs -> All-Peaks -> 1-Frame
    assert out["scope0"]["mode"] == "single_frame" and out["scope0"]["lbl"] == "1-Frame"
    assert out["scope1"]["mode"] == "all_runs" and out["scope1"]["lbl"] == "All-Runs"
    assert out["scope2"]["mode"] == "all_peaks" and out["scope2"]["lbl"] == "All-Peaks"
    assert out["scope2"]["count"] > 200  # full |hkl| <= 5 reciprocal sphere!
    assert out["scope3"]["mode"] == "single_frame" and out["scope3"]["lbl"] == "1-Frame"
    assert out["blindMorsePeakFound"] is True

    # B. Peaks visibility switch: ON by default; OFF hides ordinary peaks while keeping Morse-matched peaks!
    assert out["defaultShowPeaks"] is True
    assert out["toggledShowPeaks"] is False
    assert out["btnPeaksActiveAfterToggle"] is False
    assert out["recipPeaksOnCount"] > 50
    assert (
        1 <= out["recipPeaksOffCount"] <= 4
    )  # ONLY Morse-matched peaks (+ Friedel mates if any) remain!
    assert any(h == [0, 0, 4] or h == [2, 0, -2] for h in out["recipPeaksOffHkls"])
    assert out["detHitOn1Id"] == 1 and out["detHitOn2Id"] == 2
    assert (
        out["detHitOff1Id"] == 1
    )  # Morse-highlighted peak stays visible & selectable!
    assert out["detHitOff2Id"] is None  # Ordinary Bragg peak hidden!

    # C. Interactive 3D spherical ROI click, drag, wheel resize, and Escape deselect
    assert out["ringHitX"] is not None
    assert out["selectedOnDown"] is True
    assert out["selectedAfterDrag"] is True
    assert out["roiAfterDragRadiusG"] > out["roiBeforeRadiusG"] * 1.15
    assert out["roiAfterWheelRadiusG"] > out["roiAfterDragRadiusG"] * 1.03
    # Scene scale stays anchored to lattice so dragging ROI sphere never rescales the crystal underneath!
    assert np.isclose(out["sceneRadiusBefore"], out["sceneRadiusAfter"], atol=1e-9)
    assert out["yawUnchangedDuringRoiResize"] is True
    assert out["zoomUnchangedDuringRoiWheel"] is True
    assert out["selectedAfterEsc"] is False

    # D. Tau percentile slider ignores unpressed cursor movement (anti-jump re-grab keeps 0.50)
    assert np.isclose(out["tauPctOnDown"], 0.50, atol=1e-6)
    assert np.isclose(out["tauPctAfterHover"], 0.50, atol=1e-6)


def test_all_peaks_lod_and_solid_dashed_roi_morse_boundary_resize(tmp_path: Path):
    """Verify All-Peaks Wulff/3D LOD pruning, constant-thickness solid/dashed ROI & Morse boundaries, two-triangle cursor, unpressed-cursor immunity, and global Morse sigma resizing."""
    if shutil.which("node") is None:
        pytest.skip("node not available")

    import re

    # Large cell (a = 22 Å, UB = diag(0.04545, ...)) with d_min = 1.6 Å -> > 8,000 reflections in All-Peaks!
    a_star = 1.0 / 22.0
    morse_rows = np.array(
        [
            # Morse #1 inside ROI near (2, 0, -2) [also visible on detector!]
            [
                2.04,
                0.0,
                -1.96,
                95.0,
                0.0,
                5.0,
                9.0,
                9.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.35,
            ],
            # Morse #2 inside ROI near (-1, 2, 0) [distinct 3D ellipsoid that must scale simultaneously!]
            [
                -1.03,
                1.97,
                0.02,
                88.0,
                0.0,
                8.0,
                4.5,
                9.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                1.40,
            ],
        ],
        dtype="<f4",
    )
    morse_b64 = base64.b64encode(morse_rows.tobytes()).decode("ascii")
    nodal_data = {
        "has_phases": True,
        "d_min": 1.6,
        "roi": {
            "mode": "origin",
            "center_g": [0.0, 0.0, 0.0],
            "radius_g": 4.5 * a_star,
            "mean_g_star": a_star,
        },
        "brick": {
            "center_g": [0.0, 0.0, 0.0],
            "radius_g": 4.5 * a_star,
            "mean_g_star": a_star,
        },
        "antinode_quantiles": [float(i) for i in range(101)],
        "antinode_log_tail_quantiles": [float(i) * 0.4 for i in range(251)],
        "detector_antinode_quantiles": [float(i) for i in range(101)],
        "detector_antinode_log_tail_quantiles": [float(i) * 0.4 for i in range(251)],
        "morse_maxima": [
            {
                "hkl_cont": [2.04, 0.0, -1.96],
                "pos_g": [2.04 * a_star, 0.0, -1.96 * a_star],
                "g_vec": [2.04 * a_star, 0.0, -1.96 * a_star],
                "re_val": 95.0,
                "im_val": 0.0,
                "abs_val": 95.0,
                "sign": 1,
                "prec_h": [5.0, 9.0, 9.0, 0.0, 0.0, 0.0],
                "axes_g": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "semi_1sigma_g": [0.020, 0.015, 0.015],
                "axis_g": [1.0, 0.0, 0.0],
                "aspect": 1.33,
                "radius_g": 0.015,
                "half_len_g": 0.005,
            },
            {
                "hkl_cont": [-1.03, 1.97, 0.02],
                "pos_g": [-1.03 * a_star, 1.97 * a_star, 0.02 * a_star],
                "g_vec": [-1.03 * a_star, 1.97 * a_star, 0.02 * a_star],
                "re_val": 88.0,
                "im_val": 0.0,
                "abs_val": 88.0,
                "sign": 1,
                "prec_h": [8.0, 4.5, 9.0, 0.0, 0.0, 0.0],
                "axes_g": [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                "semi_1sigma_g": [0.021, 0.016, 0.015],
                "axis_g": [0.0, 1.0, 0.0],
                "aspect": 1.35,
                "radius_g": 0.016,
                "half_len_g": 0.005,
            },
        ],
        "detector_morse_count": 2,
        "detector_morse_b64": morse_b64,
    }
    payload = {
        "instrument": "MANDI",
        "space_group": "P 1",
        "unit_cell": [22.0, 22.0, 22.0, 90.0, 90.0, 90.0],
        "ub_matrix": [[a_star, 0.0, 0.0], [0.0, a_star, 0.0], [0.0, 0.0, a_star]],
        "goniometer_R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "incident_beam": [0.0, 0.0, 1.0],
        "wavelength_range": [0.8, 5.0],
        "d_min": 1.6,
        "mtz_has_phases": True,
        "nodal_data": nodal_data,
        "panels": [
            {
                "bank": 1,
                "x_min": -170.0,
                "x_max": 170.0,
                "y_min": -0.35,
                "y_max": 0.35,
                "el_min": -38.0,
                "el_max": 38.0,
            }
        ],
        "peaks": [
            {
                "id": 1,
                "hkl": [2, 0, -2],
                "asu_hkl": [2, 0, 2],
                "det_x": 90.0,
                "det_y": 0.0,
                "det_el": 0.0,
                "d_spacing": 7.778,
                "wavelength": 3.5,
                "intensity": 320.0,
                "sigma": 8.0,
                "q_hat": [0.707107, 0.0, -0.707107],
                "q_hat_lab": [0.707107, 0.0, -0.707107],
            }
        ],
        "sample_peaks": [],
        "zones": [],
    }
    html_doc = render_rainbow_html(payload=payload)
    assert 'id="slider-morse-mahal"' not in html_doc
    assert 'id="lbl-morse-mahal"' not in html_doc

    inline_js = re.findall(r"<script>([\s\S]*?)</script>", html_doc)[-1]
    instrumented_js = (
        inline_js.rstrip()[: -len("})();")]
        + "\nglobalThis.__rzLodResize = { state, nodalCtrl, getAllReciprocalPeaksPool, getWulffPoolCache, getWulffLodState, syncWulffUI, syncNodalUI, renderStereoInset, renderDetector };\n})();"
    )
    vm_js = (
        """
const elems = new Map();
const winListeners = {};
const stereoStrokes = [];
const detStrokes = [];
const stereoArcs = [];
function makeCtx(kind) {
  let curDash = [];
  let curOps = [];
  return {
    fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", textAlign: "left",
    textBaseline: "alphabetic", globalAlpha: 1, imageSmoothingEnabled: true,
    setTransform() {}, resetTransform() {}, scale() {}, translate() {}, rotate() {}, transform() {},
    clearRect() {}, fillRect() {}, strokeRect() {},
    beginPath() { curOps = []; },
    closePath() {},
    moveTo(x, y) { curOps.push(["M", x, y]); },
    lineTo(x, y) { curOps.push(["L", x, y]); },
    arc(x, y, r) {
      curOps.push(["A", x, y, r]);
      if (kind === "stereo") stereoArcs.push({ x, y, r });
    },
    ellipse(cx, cy, rx, ry, rot) { curOps.push(["E", cx, cy, rx, ry, rot]); },
    quadraticCurveTo() {}, bezierCurveTo() {},
    rect() {}, roundRect() {},
    setLineDash(d) { curDash = Array.isArray(d) ? d.slice() : []; },
    stroke() {
      const rec = { strokeStyle: String(this.strokeStyle), lineWidth: Number(this.lineWidth), dash: curDash.slice(), ops: curOps.slice() };
      if (kind === "stereo") stereoStrokes.push(rec);
      if (kind === "det") detStrokes.push(rec);
    },
    fill() {}, clip() {}, save() {}, restore() {},
    fillText() {}, strokeText() {}, drawImage() {},
    measureText(t) { return { width: String(t).length * 6 }; },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { return { addColorStop() {} }; },
    getImageData(x, y, w, h) { return { data: new Uint8ClampedArray(Math.max(4, w * h * 4)) }; },
    putImageData() {}, createImageData(w, h) { return { data: new Uint8ClampedArray(Math.max(4, w * h * 4)) }; },
  };
}
function makeEl(id = "") {
  const listeners = {};
  const styleProps = {};
  const el = {
    id, tagName: "DIV", value: "", min: "0", max: "1000", step: "1",
    checked: false, disabled: false, textContent: "", innerHTML: "", title: "",
    width: 600, height: 600, clientWidth: 600, clientHeight: 600,
    scrollWidth: 300, scrollHeight: 240, scrollTop: 0, offsetWidth: 300, offsetHeight: 36,
    files: [], options: [], children: [], parentElement: null, dataset: {},
    style: new Proxy(styleProps, {
      get(t, k) {
        if (k === "setProperty") return (p, v) => { t[p] = v; };
        if (k === "getPropertyValue") return (p) => t[p] || "";
        return t[k] ?? "";
      },
      set(t, k, v) { t[k] = v; return true; }
    }),
    classList: {
      _s: new Set(id === "stereo-inset" ? ["hidden"] : []),
      add(...c) { c.forEach(x => this._s.add(x)); },
      remove(...c) { c.forEach(x => this._s.delete(x)); },
      toggle(c, f) { if (f === undefined ? !this._s.has(c) : f) { this._s.add(c); return true; } this._s.delete(c); return false; },
      contains(c) { return this._s.has(c); }
    },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener() {},
    dispatchEvent(evObj) { (listeners[evObj.type] || []).forEach(fn => fn.call(el, evObj)); },
    click() { el.dispatchEvent({ type: "click", target: el, preventDefault() {}, stopPropagation() {} }); },
    focus() {}, blur() {}, select() {}, remove() {},
    setPointerCapture() {}, releasePointerCapture() {},
    appendChild(ch) { this.children.push(ch); ch.parentElement = this; return ch; },
    insertBefore(ch) { this.children.push(ch); ch.parentElement = this; return ch; },
    replaceChildren(...ch) { this.children = ch; },
    setAttribute(k, v) { this[k] = v; },
    getAttribute(k) { return this[k] ?? null; },
    removeAttribute(k) { delete this[k]; },
    contains(target) { return target === el; },
    getBoundingClientRect() {
      if (id === "canvas-stereo") return { left: 600, top: 0, right: 1200, bottom: 600, width: 600, height: 600 };
      return { left: 0, top: 0, right: 600, bottom: 600, width: 600, height: 600 };
    },
    getContext() {
      if (!el._ctx) el._ctx = makeCtx(id === "canvas-stereo" ? "stereo" : (id === "canvas-detector" ? "det" : "other"));
      return el._ctx;
    },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    closest() { return null; },
  };
  return el;
}
function getEl(id) {
  if (!elems.has(id)) elems.set(id, makeEl(id));
  return elems.get(id);
}
globalThis.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.parent = globalThis;
globalThis.top = globalThis;
globalThis.addEventListener = (ev, fn) => { (winListeners[ev] = winListeners[ev] || []).push(fn); };
globalThis.removeEventListener = () => {};
globalThis.dispatchWindowEvent = (evObj) => { (winListeners[evObj.type] || []).forEach(fn => fn(evObj)); };
globalThis.devicePixelRatio = 1;
globalThis.innerWidth = 1280;
globalThis.innerHeight = 800;
globalThis.localStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.sessionStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.location = { href: "about:srcdoc", origin: "http://localhost:8080", pathname: "/", search: "" };
globalThis.navigator = { clipboard: { writeText: async () => {} } };
globalThis.Image = class { set src(v) { this._src = v; } };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.MutationObserver = class { observe() {} disconnect() {} };
globalThis.AbortController = class { constructor() { this.signal = {}; } abort() {} };
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ ok: true }) });
globalThis.document = {
  body: makeEl("body"),
  documentElement: makeEl("html"),
  activeElement: null,
  baseURI: "http://localhost:8080/",
  getElementById: (id) => getEl(id),
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  createTextNode: (txt) => ({ textContent: txt }),
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener: () => {},
  removeEventListener: () => {},
};
"""
        + instrumented_js
        + """
const {
  state, nodalCtrl, getAllReciprocalPeaksPool, getWulffPoolCache, getWulffLodState,
  syncWulffUI, syncNodalUI, renderStereoInset, renderDetector,
} = globalThis.__rzLodResize;

state.showStereo = true;
state.wulffExpanded = true;
state.wulffScope = "all_peaks";
state.showMorseCapsules = true;
state.antinodePercentile = 0.20;
state.morseMahalSigma = 1.00;
state.nodalRoiRadiusMult = 4.5;
syncWulffUI();
syncNodalUI();

// 1. O(1) pool caching + aggressive 2D Wulff All-Peaks LOD pruning when zoomed out
const poolRef1 = getAllReciprocalPeaksPool();
state.wulffZoom = 0.75;
const poolRef2 = getAllReciprocalPeaksPool();
const poolCachedRefEqual = (poolRef1 === poolRef2);
const totalAllPeaks = getWulffPoolCache().uniquePeaks.length;

state.stereoViewMode = "wulff2d";
state.wulffZoom = 0.75;
const wulffZoomedOutVis = getWulffLodState().visiblePeaks.slice();
const morseSurvivedZoomOut = wulffZoomedOutVis.some(p => p.hkl[0] === 2 && p.hkl[1] === 0 && p.hkl[2] === -2);

state.wulffZoom = 5.0;
const wulffZoomedInVis = getWulffLodState().visiblePeaks.slice();

// 2. 3D All-Peaks zoomed-out LOD + O(|Morse|) fast path when Peaks is OFF
state.stereoViewMode = "recip3d";
state.recip3dZoom = 0.35;
stereoArcs.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const arcs3dZoomedOutPeaksOn = stereoArcs.length;

state.showBraggPeaks = false;
stereoArcs.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const arcs3dZoomedOutPeaksOff = stereoArcs.length;
state.showBraggPeaks = true;

// 3. Constant screen-coordinate ROI boundary thickness & dashed (not resizing) vs solid (resizing) + two-triangle cursor
const stereoCanvas = getEl("canvas-stereo");
const sRect = stereoCanvas.getBoundingClientRect();
nodalCtrl.clearAllResizeModes();

state.recip3dZoom = 0.25;
stereoStrokes.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const roiHitZoom025 = nodalCtrl.hitTestRoiSphere3D(300, 300);
const roiStrokeZoom025 = stereoStrokes.find(s => !String(s.strokeStyle).startsWith("rgba(7,") && s.ops.length === 1 && s.ops[0][0] === "A" && Math.abs(s.ops[0][3] - roiHitZoom025.rPx) < 0.5);

state.recip3dZoom = 1.50;
stereoStrokes.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const roiHitZoom150 = nodalCtrl.hitTestRoiSphere3D(300, 300);
const roiStrokeZoom150 = stereoStrokes.find(s => !String(s.strokeStyle).startsWith("rgba(7,") && s.ops.length === 1 && s.ops[0][0] === "A" && Math.abs(s.ops[0][3] - roiHitZoom150.rPx) < 0.5);

// Unpressed cursor sweep across canvas & across ROI boundary NEVER mutates nodalRoiRadiusMult!
const multBeforeUnpressed = state.nodalRoiRadiusMult;
const roiEdgeX = roiHitZoom150.cx + roiHitZoom150.rPx;
const roiEdgeY = roiHitZoom150.cy;
stereoCanvas.dispatchEvent({ type: "mousemove", buttons: 0, clientX: sRect.left + 40, clientY: sRect.top + 40, preventDefault() {} });
const resizingFarAway = nodalCtrl.isRoiResizing();
stereoCanvas.dispatchEvent({ type: "mousemove", buttons: 0, clientX: sRect.left + roiEdgeX, clientY: sRect.top + roiEdgeY, preventDefault() {} });
const resizingOnBoundaryHover = nodalCtrl.isRoiResizing();
const cursorOnBoundaryHover = stereoCanvas.style.cursor;

stereoStrokes.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const roiStrokeWhileHoverResizing = stereoStrokes.find(s => !String(s.strokeStyle).startsWith("rgba(7,") && s.ops.length >= 1 && s.ops[0][0] === "A" && Math.abs(s.ops[0][3] - roiHitZoom150.rPx) < 0.5);

// Move unpressed cursor inside sphere: stays armed (solid!) without changing radius!
stereoCanvas.dispatchEvent({ type: "mousemove", buttons: 0, clientX: sRect.left + roiHitZoom150.cx + 15, clientY: sRect.top + roiHitZoom150.cy, preventDefault() {} });
const resizingInsideAfterHover = nodalCtrl.isRoiResizing();
const multAfterUnpressedMoves = state.nodalRoiRadiusMult;

// Move cursor outside sphere (without clicking): disarms back to dashed!
const outsideX = roiHitZoom150.cx + roiHitZoom150.rPx + 45;
const outsideY = roiHitZoom150.cy;
stereoCanvas.dispatchEvent({ type: "mousemove", buttons: 0, clientX: sRect.left + outsideX, clientY: sRect.top + outsideY, preventDefault() {} });
const resizingAfterLeavingSphere = nodalCtrl.isRoiResizing();

// Click ROI boundary to pin solid resize mode -> wheel zoom works even when cursor is far outside the sphere!
stereoCanvas.dispatchEvent({ type: "click", clientX: sRect.left + roiEdgeX, clientY: sRect.top + roiEdgeY, preventDefault() {}, stopPropagation() {} });
const pinnedAfterClick = nodalCtrl.isRoiResizing();
stereoCanvas.dispatchEvent({ type: "mousemove", buttons: 0, clientX: sRect.left + outsideX, clientY: sRect.top + outsideY, preventDefault() {} });
const stillResizingAwayWhenPinned = nodalCtrl.isRoiResizing();
stereoCanvas.dispatchEvent({ type: "wheel", deltaY: -80, clientX: sRect.left + outsideX, clientY: sRect.top + outsideY, preventDefault() {} });
const multAfterPinnedAwayWheel = state.nodalRoiRadiusMult;

// Escape clears resize mode back to dashed
globalThis.dispatchWindowEvent({ type: "keydown", key: "Escape" });
const resizingAfterEscape = nodalCtrl.isRoiResizing();

// 4. Unified Morse sigma boundary resize across 3D ellipsoids and 2D detector ellipses
state.morseMahalSigma = 1.00;
nodalCtrl.invalidate3D();
renderStereoInset(true);
renderDetector();

// Locate a 3D Morse ellipsoid silhouette boundary point (avoiding direct Bragg peak hit)
let morse3dEdge = null;
for (let py = 60; py <= 540 && !morse3dEdge; py += 2) {
  for (let px = 60; px <= 540; px += 2) {
    const mh = nodalCtrl.hitTestMorse3D(px, py);
    if (mh && mh.hitRing && !nodalCtrl.findNearestPeak3D(px, py, Math.max(4.0, mh.ringErr))) {
      morse3dEdge = { x: px, y: py, cx: mh.cx, cy: mh.cy, ux: (px - mh.cx) / Math.max(1e-6, Math.hypot(px - mh.cx, py - mh.cy)), uy: (py - mh.cy) / Math.max(1e-6, Math.hypot(px - mh.cx, py - mh.cy)) };
      break;
    }
  }
}

// Measure second 3D Morse ellipsoid radius & 2D detector ellipse radius BEFORE resizing Morse #1
stereoStrokes.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const stereoEllipsesBefore = stereoStrokes.filter(s => !String(s.strokeStyle).startsWith("rgba(7,") && s.ops.some(op => op[0] === "E"));
const stereoOtherMorseRxBefore = stereoEllipsesBefore.length >= 2 ? stereoEllipsesBefore[0].ops.find(op => op[0] === "E")[3] : null;
detStrokes.length = 0;
renderDetector();
const detEllipseBefore = detStrokes.find(s => !String(s.strokeStyle).startsWith("rgba(7,") && s.ops.some(op => op[0] === "E"));

// Hover onto 3D Morse boundary (buttons: 0) -> dashed becomes solid & two-triangle cursor appears, sigma unchanged!
stereoCanvas.dispatchEvent({ type: "mousemove", buttons: 0, clientX: sRect.left + morse3dEdge.x, clientY: sRect.top + morse3dEdge.y, preventDefault() {} });
const morseResizingOnHover = nodalCtrl.isMorseResizing();
const morseCursorOnHover = stereoCanvas.style.cursor;
const sigmaAfterUnpressedHover = state.morseMahalSigma;

// Drag 3D Morse boundary outward -> scales state.morseMahalSigma globally AND scales 2D detector ellipses!
stereoCanvas.dispatchEvent({ type: "mousedown", button: 0, buttons: 1, clientX: sRect.left + morse3dEdge.x, clientY: sRect.top + morse3dEdge.y, preventDefault() {} });
stereoCanvas.dispatchEvent({
  type: "mousemove",
  buttons: 1,
  clientX: sRect.left + morse3dEdge.x + morse3dEdge.ux * 22.0,
  clientY: sRect.top + morse3dEdge.y + morse3dEdge.uy * 22.0,
  preventDefault() {},
});
globalThis.dispatchWindowEvent({ type: "mouseup", clientX: sRect.left + morse3dEdge.x + morse3dEdge.ux * 22.0, clientY: sRect.top + morse3dEdge.y + morse3dEdge.uy * 22.0 });
const sigmaAfter3dDrag = state.morseMahalSigma;

stereoStrokes.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const stereoEllipsesAfter = stereoStrokes.filter(s => !String(s.strokeStyle).startsWith("rgba(7,") && s.ops.some(op => op[0] === "E"));
const stereoOtherMorseRxAfter = stereoEllipsesAfter.length >= 2 ? stereoEllipsesAfter[0].ops.find(op => op[0] === "E")[3] : null;

detStrokes.length = 0;
renderDetector();
const detEllipseAfter3dDrag = detStrokes.find(s => !String(s.strokeStyle).startsWith("rgba(7,") && s.ops.some(op => op[0] === "E"));

// Also resize from 2D Detector Morse ellipse boundary via wheel while highlighted!
const detCanvas = getEl("canvas-detector");
detCanvas.dispatchEvent({ type: "wheel", deltaY: 90, clientX: 300, clientY: 300, preventDefault() {} });
const sigmaAfterDetWheel = state.morseMahalSigma;

console.log(JSON.stringify({
  poolCachedRefEqual,
  totalAllPeaks,
  wulffZoomedOutCount: wulffZoomedOutVis.length,
  wulffZoomedInCount: wulffZoomedInVis.length,
  morseSurvivedZoomOut,
  arcs3dZoomedOutPeaksOn,
  arcs3dZoomedOutPeaksOff,
  roiR025: roiHitZoom025 ? roiHitZoom025.rPx : null,
  roiR150: roiHitZoom150 ? roiHitZoom150.rPx : null,
  roiWidth025: roiStrokeZoom025 ? roiStrokeZoom025.lineWidth : null,
  roiWidth150: roiStrokeZoom150 ? roiStrokeZoom150.lineWidth : null,
  roiDashNotResizing: roiStrokeZoom150 ? roiStrokeZoom150.dash : null,
  roiDashWhileResizing: roiStrokeWhileHoverResizing ? roiStrokeWhileHoverResizing.dash : null,
  resizingFarAway,
  resizingOnBoundaryHover,
  cursorOnBoundaryHover,
  resizingInsideAfterHover,
  multBeforeUnpressed,
  multAfterUnpressedMoves,
  resizingAfterLeavingSphere,
  pinnedAfterClick,
  stillResizingAwayWhenPinned,
  multAfterPinnedAwayWheel,
  resizingAfterEscape,
  morse3dEdgeFound: Boolean(morse3dEdge),
  morseResizingOnHover,
  morseCursorOnHover,
  sigmaAfterUnpressedHover,
  sigmaAfter3dDrag,
  sigmaAfterDetWheel,
  stereoOtherMorseRxBefore,
  stereoOtherMorseRxAfter,
  detEllipseDashWhenNotResizing: detEllipseBefore ? detEllipseBefore.dash : null,
  detEllipseDashWhenResizing: detEllipseAfter3dDrag ? detEllipseAfter3dDrag.dash : null,
  detEllipseRxBefore: detEllipseBefore ? detEllipseBefore.ops.find(op => op[0] === "E")[3] : null,
  detEllipseRxAfter3dDrag: detEllipseAfter3dDrag ? detEllipseAfter3dDrag.ops.find(op => op[0] === "E")[3] : null,
}));
"""
    )
    js_path = tmp_path / "all_peaks_lod_and_boundary_resize.js"
    js_path.write_text(vm_js, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_path)], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # 1. All-Peaks O(1) pool cache + balanced zoomed-out 2D Wulff LOD pruning (no uniform carpet, not over-thinned!)
    assert out["poolCachedRefEqual"] is True
    assert out["totalAllPeaks"] > 4000
    assert 200 < out["wulffZoomedOutCount"] < 450
    assert out["wulffZoomedInCount"] > out["wulffZoomedOutCount"] * 1.4
    assert out["morseSurvivedZoomOut"] is True

    # 2. 3D All-Peaks zoomed-out LOD + instant O(|Morse|) rendering when Peaks is OFF
    assert out["arcs3dZoomedOutPeaksOn"] < out["totalAllPeaks"] * 0.25
    assert out["arcs3dZoomedOutPeaksOff"] <= 20

    # 3. Constant screen-space ROI thickness + dashed == not resizing / solid == resizing + two-triangle cursor + unpressed immunity
    assert out["roiR025"] >= 5.5
    assert out["roiR150"] > out["roiR025"] * 2.5
    assert np.isclose(out["roiWidth025"], out["roiWidth150"], atol=1e-6)
    assert len(out["roiDashNotResizing"]) == 2  # dashed when NOT resizing!
    assert out["roiDashWhileResizing"] == []  # solid when resizing!
    assert out["resizingFarAway"] is False
    assert out["resizingOnBoundaryHover"] is True
    assert out["cursorOnBoundaryHover"].startswith('url("data:image/svg+xml,')
    assert out["resizingInsideAfterHover"] is True
    assert np.isclose(
        out["multBeforeUnpressed"], out["multAfterUnpressedMoves"], atol=1e-9
    )
    assert out["resizingAfterLeavingSphere"] is False
    assert out["pinnedAfterClick"] is True
    assert out["stillResizingAwayWhenPinned"] is True
    assert out["multAfterPinnedAwayWheel"] > out["multBeforeUnpressed"] * 1.04
    assert out["resizingAfterEscape"] is False

    # 4. Unified Morse sigma boundary resize (3D ellipsoid <-> 2D detector ellipse, dashed -> solid, two-triangle cursor)
    assert out["morse3dEdgeFound"] is True
    assert out["morseResizingOnHover"] is True
    assert out["morseCursorOnHover"].startswith('url("data:image/svg+xml,')
    assert np.isclose(out["sigmaAfterUnpressedHover"], 1.00, atol=1e-9)
    assert out["sigmaAfter3dDrag"] > 1.15
    assert len(out["detEllipseDashWhenNotResizing"]) == 2  # dashed before resizing
    assert out["detEllipseDashWhenResizing"] == []  # solid while resize mode active!
    assert out["stereoOtherMorseRxAfter"] > out["stereoOtherMorseRxBefore"] * 1.12
    assert out["detEllipseRxAfter3dDrag"] > out["detEllipseRxBefore"] * 1.12
    assert out["sigmaAfterDetWheel"] < out["sigmaAfter3dDrag"]


def test_pop_free_all_peaks_lod_and_three_tier_morse_highlights(tmp_path: Path):
    """Verify full-extent 3D spatial octree LOD, zero-pop rotation/zoom, and bright yellow/purple in-view Morse color highlights."""
    if shutil.which("node") is None:
        pytest.skip("node not available")

    import re

    # Cubic cell a = 20 Å -> a* = 0.05 Å^-1. At d_min = 1.25 Å (g_max = 0.80 Å^-1), All-Peaks has ~17,000 reflections
    # while sceneBounds.radius = 3.5 * a* = 0.175 Å^-1 (4.57× smaller than g_max!), reproducing the exact zoomed-out
    # detector-wireframe vs inner-sphere regime.
    a_star = 0.05
    # Four Morse extrema:
    # A: (6, 0, -6)    -> Re = +96.0 (>0), d = 2.357 Å >= 1.25, at Rg=I hits +x Bank 1 -> inView=true (bright yellow #fde047)
    # B: (0, 6, -6)    -> Re = -92.0 (<0), d = 2.357 Å >= 1.25, 90° away around z -> inView=false at Rg=I, becomes inView=true (bright purple #e879f9) at φ=-90°!
    # C: (0, 8, 0)     -> Re = +88.0 (>0), d = 2.500 Å >= 1.25, off detector -> inView=false
    # D: (14, 0, -14)  -> d = 1.010 Å < d_min = 1.25 -> excluded by resolution filter (no out-of-limits stub)
    morse_rows = np.array(
        [
            [
                6.02,
                0.0,
                -5.98,
                96.0,
                0.0,
                9.0,
                9.0,
                9.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.2,
            ],
            [
                0.0,
                6.02,
                -5.98,
                -92.0,
                0.0,
                9.0,
                9.0,
                9.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                1.2,
            ],
            [
                0.0,
                8.01,
                0.0,
                88.0,
                0.0,
                9.0,
                9.0,
                9.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                1.2,
            ],
            [
                14.02,
                0.0,
                -13.98,
                85.0,
                0.0,
                9.0,
                9.0,
                9.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.2,
            ],
        ],
        dtype="<f4",
    )
    morse_b64 = base64.b64encode(morse_rows.tobytes()).decode("ascii")
    nodal_data = {
        "has_phases": True,
        "d_min": 0.9,
        "roi": {
            "mode": "origin",
            "center_g": [0.0, 0.0, 0.0],
            "radius_g": 3.5 * a_star,
            "mean_g_star": a_star,
        },
        "brick": {
            "center_g": [0.0, 0.0, 0.0],
            "radius_g": 3.5 * a_star,
            "mean_g_star": a_star,
        },
        "antinode_quantiles": [float(i) for i in range(101)],
        "antinode_log_tail_quantiles": [float(i) * 0.4 for i in range(251)],
        "detector_antinode_quantiles": [float(i) for i in range(101)],
        "detector_antinode_log_tail_quantiles": [float(i) * 0.4 for i in range(251)],
        "morse_maxima": [],
        "detector_morse_count": 4,
        "detector_morse_b64": morse_b64,
    }
    payload = {
        "instrument": "MANDI",
        "space_group": "P 1",
        "unit_cell": [20.0, 20.0, 20.0, 90.0, 90.0, 90.0],
        "ub_matrix": [[a_star, 0.0, 0.0], [0.0, a_star, 0.0], [0.0, 0.0, a_star]],
        "goniometer_R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "goniometer_kinematics": {
            "instrument": "TEST3AX",
            "axes": [
                {
                    "name": "omega",
                    "short_label": "ω",
                    "axis": [0.0, 1.0, 0.0],
                    "sense": 1,
                    "default_angle_deg": 0.0,
                },
                {
                    "name": "chi",
                    "short_label": "χ",
                    "axis": [1.0, 0.0, 0.0],
                    "sense": 1,
                    "default_angle_deg": 0.0,
                },
                {
                    "name": "phi",
                    "short_label": "φ",
                    "axis": [0.0, 0.0, 1.0],
                    "sense": 1,
                    "default_angle_deg": 0.0,
                },
            ],
            "zero_offsets_deg": [0.0, 0.0, 0.0],
            "angles_deg": [0.0, 0.0, 0.0],
            "angles_per_run": {"0": [0.0, 0.0, 0.0]},
        },
        "incident_beam": [0.0, 0.0, 1.0],
        "wavelength_range": [1.0, 4.0],
        "d_min": 1.25,
        "mtz_has_phases": True,
        "nodal_data": nodal_data,
        "detector_configs": {
            "1": {
                "panel_type": "flat",
                "center": [0.40, -0.15, -0.15],
                "uhat": [0.0, 0.0, 1.0],
                "vhat": [0.0, 1.0, 0.0],
                "width": 0.30,
                "height": 0.30,
                "m": 256,
                "n": 256,
            }
        },
        "panels": [
            {
                "bank": 1,
                "az_min": 69.0,
                "az_max": 111.0,
                "el_min": -21.0,
                "el_max": 21.0,
            }
        ],
        "peaks": [
            {
                "id": 1,
                "hkl": [6, 0, -6],
                "asu_hkl": [6, 0, 6],
                "bank": 1,
                "det_x": 90.0,
                "det_y": 0.0,
                "det_el": 0.0,
                "d_spacing": 2.357,
                "wavelength": 3.3333,
                "intensity": 400.0,
                "sigma": 8.0,
                "q_hat": [0.707107, 0.0, -0.707107],
                "q_hat_lab": [0.707107, 0.0, -0.707107],
            }
        ],
        "sample_peaks": [],
        "zones": [],
    }
    html_doc = render_rainbow_html(payload=payload)
    inline_js = re.findall(r"<script>([\s\S]*?)</script>", html_doc)[-1]
    instrumented_js = (
        inline_js.rstrip()[: -len("})();")]
        + "\nglobalThis.__rzPopMorse = { state, nodalCtrl, getWulffLodState, getAllReciprocalPeaksPool, getRecip3DLodInfo, getWulffPoolCache, buildReciprocalSublatticeChain, setGonioAxisLocked, applyGoniometerAngleChange, syncWulffUI, syncNodalUI, renderStereoInset };\n})();"
    )
    vm_js = (
        """
const elems = new Map();
const winListeners = {};
const stereoStrokes = [];
const stereoFills = [];
const stereoTexts = [];
function makeCtx(kind) {
  let curDash = [];
  let curOps = [];
  return {
    fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", textAlign: "left",
    textBaseline: "alphabetic", globalAlpha: 1, imageSmoothingEnabled: true,
    setTransform() {}, resetTransform() {}, scale() {}, translate() {}, rotate() {}, transform() {},
    clearRect() {}, fillRect() {}, strokeRect() {},
    beginPath() { curOps = []; },
    closePath() { curOps.push(["Z"]); },
    moveTo(x, y) { curOps.push(["M", x, y]); },
    lineTo(x, y) { curOps.push(["L", x, y]); },
    arc(x, y, r) { curOps.push(["A", x, y, r]); },
    ellipse(cx, cy, rx, ry, rot) { curOps.push(["E", cx, cy, rx, ry, rot]); },
    quadraticCurveTo() {}, bezierCurveTo() {},
    rect() {}, roundRect() {},
    setLineDash(d) { curDash = Array.isArray(d) ? d.slice() : []; },
    stroke() {
      if (kind === "stereo") {
        stereoStrokes.push({
          strokeStyle: String(this.strokeStyle),
          lineWidth: Number(this.lineWidth),
          alpha: Number(this.globalAlpha),
          dash: curDash.slice(),
          ops: curOps.slice(),
        });
      }
    },
    fill() {
      if (kind === "stereo") {
        stereoFills.push({
          fillStyle: String(this.fillStyle),
          alpha: Number(this.globalAlpha),
          ops: curOps.slice(),
        });
      }
    },
    clip() {}, save() {}, restore() {},
    fillText(txt) { if (kind === "stereo") stereoTexts.push(String(txt)); },
    strokeText() {}, drawImage() {},
    measureText(t) { return { width: String(t).length * 6 }; },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { return { addColorStop() {} }; },
    getImageData(x, y, w, h) { return { data: new Uint8ClampedArray(Math.max(4, w * h * 4)) }; },
    putImageData() {}, createImageData(w, h) { return { data: new Uint8ClampedArray(Math.max(4, w * h * 4)) }; },
  };
}
function makeEl(id = "") {
  const listeners = {};
  const styleProps = {};
  const el = {
    id, tagName: "DIV", value: "", min: "0", max: "1000", step: "1",
    checked: false, disabled: false, textContent: "", innerHTML: "", title: "",
    width: 600, height: 600, clientWidth: 600, clientHeight: 600,
    scrollWidth: 300, scrollHeight: 240, scrollTop: 0, offsetWidth: 300, offsetHeight: 36,
    files: [], options: [], children: [], parentElement: null, dataset: {},
    style: new Proxy(styleProps, {
      get(t, k) {
        if (k === "setProperty") return (p, v) => { t[p] = v; };
        if (k === "getPropertyValue") return (p) => t[p] || "";
        return t[k] ?? "";
      },
      set(t, k, v) { t[k] = v; return true; }
    }),
    classList: {
      _s: new Set(id === "stereo-inset" ? ["hidden"] : []),
      add(...c) { c.forEach(x => this._s.add(x)); },
      remove(...c) { c.forEach(x => this._s.delete(x)); },
      toggle(c, f) { if (f === undefined ? !this._s.has(c) : f) { this._s.add(c); return true; } this._s.delete(c); return false; },
      contains(c) { return this._s.has(c); }
    },
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    removeEventListener() {},
    dispatchEvent(evObj) { (listeners[evObj.type] || []).forEach(fn => fn.call(el, evObj)); },
    click() { el.dispatchEvent({ type: "click", target: el, preventDefault() {}, stopPropagation() {} }); },
    focus() {}, blur() {}, select() {}, remove() {},
    setPointerCapture() {}, releasePointerCapture() {},
    appendChild(ch) { this.children.push(ch); ch.parentElement = this; return ch; },
    insertBefore(ch) { this.children.push(ch); ch.parentElement = this; return ch; },
    replaceChildren(...ch) { this.children = ch; },
    setAttribute(k, v) { this[k] = v; },
    getAttribute(k) { return this[k] ?? null; },
    removeAttribute(k) { delete this[k]; },
    contains(target) { return target === el; },
    getBoundingClientRect() {
      if (id === "canvas-stereo") return { left: 600, top: 0, right: 1200, bottom: 600, width: 600, height: 600 };
      return { left: 0, top: 0, right: 600, bottom: 600, width: 600, height: 600 };
    },
    getContext() {
      if (!el._ctx) el._ctx = makeCtx(id === "canvas-stereo" ? "stereo" : "other");
      return el._ctx;
    },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    closest() { return null; },
  };
  return el;
}
function getEl(id) {
  if (!elems.has(id)) elems.set(id, makeEl(id));
  return elems.get(id);
}
globalThis.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.parent = globalThis;
globalThis.top = globalThis;
globalThis.addEventListener = (ev, fn) => { (winListeners[ev] = winListeners[ev] || []).push(fn); };
globalThis.removeEventListener = () => {};
globalThis.dispatchWindowEvent = (evObj) => { (winListeners[evObj.type] || []).forEach(fn => fn(evObj)); };
globalThis.devicePixelRatio = 1;
globalThis.innerWidth = 1280;
globalThis.innerHeight = 800;
globalThis.localStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.sessionStorage = { getItem() { return null; }, setItem() {}, removeItem() {} };
globalThis.location = { href: "about:srcdoc", origin: "http://localhost:8080", pathname: "/", search: "" };
globalThis.navigator = { clipboard: { writeText: async () => {} } };
globalThis.Image = class { set src(v) { this._src = v; } };
globalThis.ResizeObserver = class { observe() {} disconnect() {} };
globalThis.MutationObserver = class { observe() {} disconnect() {} };
globalThis.AbortController = class { constructor() { this.signal = {}; } abort() {} };
globalThis.requestAnimationFrame = () => 1;
globalThis.cancelAnimationFrame = () => {};
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => ({ ok: true }) });
globalThis.document = {
  body: makeEl("body"),
  documentElement: makeEl("html"),
  activeElement: null,
  baseURI: "http://localhost:8080/",
  getElementById: (id) => getEl(id),
  createElement: (tag) => makeEl(tag),
  createElementNS: (_ns, tag) => makeEl(tag),
  createTextNode: (txt) => ({ textContent: txt }),
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener: () => {},
  removeEventListener: () => {},
};
"""
        + instrumented_js
        + """
const {
  state, nodalCtrl, getWulffLodState, getAllReciprocalPeaksPool,
  getRecip3DLodInfo, getWulffPoolCache, buildReciprocalSublatticeChain,
  setGonioAxisLocked, applyGoniometerAngleChange,
  syncWulffUI, syncNodalUI, renderStereoInset,
} = globalThis.__rzPopMorse;

state.showStereo = true;
state.wulffExpanded = true;
state.wulffScope = "all_peaks";
state.showMorseCapsules = true;
state.antinodePercentile = 0.20;
state.morseMahalSigma = 1.0;
state.dMin = 1.25;
state.lamMin = 1.0;
state.lamMax = 4.0;
syncWulffUI();
syncNodalUI();

const poolSize125 = getAllReciprocalPeaksPool().length;

// 1. 2D Wulff All-Peaks: ZERO rotation popping across 10 orientation steps & ZERO zoom-in disappearance!
state.stereoViewMode = "wulff2d";
state.wulffZoom = 1.0;
state.wulffYawDeg = 0.0;
state.wulffPitchDeg = 0.0;
const baseSetWulff = new Set(getWulffLodState(true).visiblePeaks.map(p => p._hklKey));
let wulffRotPopTotal = 0;
for (let step = 1; step <= 10; step++) {
  state.wulffYawDeg = step * 19.0;
  state.wulffPitchDeg = -28.0 + step * 5.6;
  const curSet = new Set(getWulffLodState(true).visiblePeaks.map(p => p._hklKey));
  baseSetWulff.forEach(k => { if (!curSet.has(k)) wulffRotPopTotal += 1; });
  curSet.forEach(k => { if (!baseSetWulff.has(k)) wulffRotPopTotal += 1; });
}

state.wulffYawDeg = 0.0;
state.wulffPitchDeg = 0.0;
let wulffZoomDisappeared = 0;
const zoomSteps = [0.75, 0.90, 1.05, 1.25, 1.40];
let prevZoomSet = null;
for (const z of zoomSteps) {
  state.wulffZoom = z;
  const curSet = new Set(getWulffLodState(true).visiblePeaks.map(p => p._hklKey));
  if (prevZoomSet) {
    prevZoomSet.forEach(k => { if (!curSet.has(k)) wulffZoomDisappeared += 1; });
  }
  prevZoomSet = curSet;
}

// 2. 3D Reciprocal View zoomed far out (zoom = 0.14 so the ENTIRE 1/d_min sphere & blue detector wireframe
//    fit inside 600x600 despite sceneBounds.radius = 3.5*a* = 0.175 << g_max = 0.80!):
//    Verify full radial extent matching the blue detector wireframe AND zero rotation popping!
state.stereoViewMode = "recip3d";
state.showBraggPeaks = true;
state.showWulffFriedel = false;
state.recip3dZoom = 0.14;
state.wulffYawDeg = 0.0;
state.wulffPitchDeg = 0.0;
stereoStrokes.length = 0;
stereoFills.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);

const spotFillsYaw0 = stereoFills.filter(
  f => f.ops.length === 1 && f.ops[0][0] === "A" && f.ops[0][3] < 12.0
);
let maxSpotScreenRad = 0.0;
for (const f of spotFillsYaw0) {
  const rScreen = Math.hypot(f.ops[0][1] - 300.0, f.ops[0][2] - 300.0);
  if (rScreen > maxSpotScreenRad) maxSpotScreenRad = rScreen;
}
// Blue detector Ewald horn outer wireframe uses multi-segment "L" strokes in rgba(56, 189, 248, ...)
let maxHornScreenRad = 0.0;
for (const s of stereoStrokes) {
  if (s.strokeStyle.startsWith("rgba(56, 189, 248") && s.ops.length >= 4) {
    for (const op of s.ops) {
      if (op[0] === "M" || op[0] === "L") {
        const rH = Math.hypot(op[1] - 300.0, op[2] - 300.0);
        if (rH > maxHornScreenRad) maxHornScreenRad = rH;
      }
    }
  }
}

const spotsCountYaw0 = spotFillsYaw0.length;
state.wulffYawDeg = 17.5;
state.wulffPitchDeg = -14.0;
stereoStrokes.length = 0;
stereoFills.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const spotsCountYawRot = stereoFills.filter(
  f => f.ops.length === 1 && f.ops[0][0] === "A" && f.ops[0][3] < 12.0
).length;

// Verify smooth perspective-guided zoom across fine steps (NO flat threshold plateaus or 4x cliff jumps!)
state.wulffYawDeg = 0.0;
state.wulffPitchDeg = 0.0;
const fineZoomLevels = [0.11, 0.13, 0.16, 0.19, 0.23, 0.27, 0.32, 0.38];
const zoomCounts3D = [];
let hasSoftFadeSpotsAt014 = false;
for (const z3 of fineZoomLevels) {
  state.recip3dZoom = z3;
  stereoFills.length = 0;
  nodalCtrl.invalidate3D();
  renderStereoInset(true);
  const fillsAtZ = stereoFills.filter(f => f.ops.length === 1 && f.ops[0][0] === "A" && f.ops[0][3] < 12.0);
  zoomCounts3D.push(fillsAtZ.length);
  if (Math.abs(z3 - 0.16) < 1e-6) {
    hasSoftFadeSpotsAt014 = fillsAtZ.some(f => f.alpha > 0.01 && f.alpha < 0.35);
  }
}

// Verify foreground-before-background perspective emergence via coherence window Δq(z)/a*:
// at zoom = 0.19 (yaw=0, pitch=0 -> camera looks from +z toward -z, so pz > 0 is foreground closest to viewer),
// clickable/visible peaks in the emerging S=2 dyadic shell ((2Z)^3 minus (4Z)^3) have mean gz > 0!
state.recip3dZoom = 0.19;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const lodInfoCubic = getRecip3DLodInfo();
const peaksCubic = getWulffPoolCache().uniquePeaks;
const endsCubic = Array.from(lodInfoCubic.levelEnds);
const stridesCubic = Array.from(lodInfoCubic.levelStride);
const idxS4 = stridesCubic.indexOf(4);
const idxS2 = stridesCubic.indexOf(2);
const p4End = idxS4 >= 0 ? endsCubic[idxS4] : 0;
const p2End = idxS2 >= 0 ? endsCubic[idxS2] : 0;
const s2ShellKeySet = new Set();
for (let r = p4End; r < p2End; r++) {
  const p = peaksCubic[lodInfoCubic.order[r]];
  s2ShellKeySet.add(`${p.hkl[0]},${p.hkl[1]},${p.hkl[2]}`);
}
let emergingShellCount = 0;
let emergingShellMeanGz = 0.0;
let emergingEvenSumCount = 0;
for (let yProbe = 60; yProbe <= 540; yProbe += 12) {
  for (let xProbe = 60; xProbe <= 540; xProbe += 12) {
    const hitP = nodalCtrl.findNearestPeak3D(xProbe, yProbe);
    if (hitP && Array.isArray(hitP.hkl)) {
      const k = `${hitP.hkl[0]},${hitP.hkl[1]},${hitP.hkl[2]}`;
      if (s2ShellKeySet.has(k)) {
        s2ShellKeySet.delete(k);
        emergingShellCount += 1;
        emergingShellMeanGz += hitP.hkl[2] * 0.05;
        if ((((hitP.hkl[0] >> 1) + (hitP.hkl[1] >> 1) + (hitP.hkl[2] >> 1)) & 1) === 0) {
          emergingEvenSumCount += 1;
        }
      }
    }
  }
}
if (emergingShellCount > 0) emergingShellMeanGz /= emergingShellCount;
const emergingParityRatio = emergingShellCount > 0 ? (emergingEvenSumCount / emergingShellCount) : 0.0;

// Verify 100% pure integer-dyadic sublattice law (h ≡ 0 mod S, k ≡ 0 mod S, l ≡ 0 mod S, S = 2^e, NO fractal parity tiers!)
let dyadicViolations = 0;
let prevEnd = 0;
for (let sh = 0; sh < endsCubic.length; sh++) {
  const S = stridesCubic[sh];
  if (S <= 0 || (S & (S - 1)) !== 0) dyadicViolations += 1;
  for (let r = 0; r < endsCubic[sh]; r++) {
    const hkl = peaksCubic[lodInfoCubic.order[r]].hkl;
    if ((hkl[0] % S) !== 0 || (hkl[1] % S) !== 0 || (hkl[2] % S) !== 0) dyadicViolations += 1;
  }
  prevEnd = endsCubic[sh];
}

// Verify isotropic powers-of-two point-group symmetry preservation across all unit cells (shrinking real-space cell by 1/S)
const anisoRules = buildReciprocalSublatticeChain(
  [[1.0 / 16.0, 0.0, 0.0], [0.0, 1.0 / 32.0, 0.0], [0.0, 0.0, 1.0 / 64.0]],
  16, 32, 64
);
const pureIsotropicDyadic = anisoRules.length >= 6 && anisoRules.every(
  r => r.kind === 0 && r.eh === r.ek && r.ek === r.el && r.stride === (1 << r.exp)
);

// 3. Simplified Morse Peak Highlights in 3D (Peaks OFF to inspect Morse spots cleanly!):
//    - No green circle (#4ade80 arc)
//    - No crosshair ticks (#bbf7d0)
//    - No 45-deg rotated square (#38bdf8 closed polygon "Z")
//    - In-view Morse peak (6,0,-6) (Re > 0) filled in bright yellow (#fde047)!
state.showBraggPeaks = false;
state.recip3dZoom = 0.18;
state.wulffYawDeg = 18.0;
state.wulffPitchDeg = 12.0;
stereoStrokes.length = 0;
stereoFills.length = 0;
stereoTexts.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const initialSummary = JSON.parse(JSON.stringify(nodalCtrl.getLastMorse3DSummary()));
const hasGreenCircleStroke = stereoStrokes.some(s => s.strokeStyle === "#4ade80" && s.ops.some(o => o[0] === "A"));
const hasCrosshairTickStroke = stereoStrokes.some(s => s.strokeStyle === "#bbf7d0");
const hasRotatedSquareStroke = stereoStrokes.some(s => s.strokeStyle === "#38bdf8" && s.ops.some(o => o[0] === "Z"));
const hasBrightYellowFillInit = stereoFills.some(f => f.fillStyle === "#fde047" && f.ops.length === 1 && f.ops[0][0] === "A" && f.ops[0][1] > 40.0);
const hasBrightPurpleFillInit = stereoFills.some(f => f.fillStyle === "#e879f9" && f.ops.length === 1 && f.ops[0][0] === "A" && f.ops[0][1] > 40.0);
const hudHasCleanMorsePill = stereoTexts.some(t => t.includes("Morse ∇Re=0") && t.includes("1/3 in view"));

// 4. Unlock φ (dof 2, z-axis) and rotate φ by -90° so (0, 6, -6) (Re = -92 < 0) lands on Bank 1
//    while (6, 0, -6) rotates off Bank 1 -> bright purple (#e879f9) replaces bright yellow (#fde047)!
setGonioAxisLocked(2, false);
applyGoniometerAngleChange([0.0, 0.0, -90.0], { dragging: false });
stereoStrokes.length = 0;
stereoFills.length = 0;
nodalCtrl.invalidate3D();
renderStereoInset(true);
const afterPhiMinus90Summary = JSON.parse(JSON.stringify(nodalCtrl.getLastMorse3DSummary()));
const hasBrightYellowFillAfter = stereoFills.some(f => f.fillStyle === "#fde047" && f.ops.length === 1 && f.ops[0][0] === "A" && f.ops[0][1] > 40.0);
const hasBrightPurpleFillAfter = stereoFills.some(f => f.fillStyle === "#e879f9" && f.ops.length === 1 && f.ops[0][0] === "A" && f.ops[0][1] > 40.0);

// 4b. Virtual goniometer mode (unlocked φ, 1-Run scope, Peaks ON):
//     Verify reciprocal Bravais sublattice LOD filters peaks smoothly (including in-horn peaks!)
//     AND reuses the cached 3D sublattice LOD in O(1) across goniometer rotations!
state.wulffScope = "single";
state.showBraggPeaks = true;
state.dMin = 1.00;
syncWulffUI();
applyGoniometerAngleChange([0.0, 0.0, -45.0], { dragging: true });
const virtPoolBefore = getWulffPoolCache().uniquePeaks;
const virtInHornTotal = virtPoolBefore.filter(p => p && p._inEwaldHorn === true).length;
const virtLodBeforeRot = getRecip3DLodInfo();

const virtGonioZoomCounts = [];
for (const vz of [0.12, 0.17, 0.25]) {
  state.recip3dZoom = vz;
  stereoFills.length = 0;
  nodalCtrl.invalidate3D();
  renderStereoInset(true);
  virtGonioZoomCounts.push(
    stereoFills.filter(f => f.ops.length === 1 && f.ops[0][0] === "A" && f.ops[0][3] < 12.0).length
  );
}
applyGoniometerAngleChange([0.0, 0.0, -72.0], { dragging: true });
const virtLodAfterRot = getRecip3DLodInfo();
const virtLodReusedAcrossRot = (virtLodBeforeRot === virtLodAfterRot);

// Also verify crosshairs reset button (#btn-nodal-reset) resets 3D origin while preserving zoom!
state.recip3dZoom = 0.27;
nodalCtrl.panByScreenDelta(42.0, -28.0, 600.0, 600.0);
const centerBeforeResetBtn = nodalCtrl.resolveLiveRoi().centerG.slice();
getEl("btn-nodal-reset").click();
const centerAfterResetBtn = nodalCtrl.resolveLiveRoi().centerG.slice();
const zoomAfterResetBtn = state.recip3dZoom;

// 5. Verify high-resolution (>2,000,000 lattice points) direct sphere sampler fallback also spans full 1/d_min!
state.wulffScope = "all_peaks";
state.dMin = 0.50;
const highResPool = getAllReciprocalPeaksPool();
let minHighResD = 999.0;
for (let i = 0; i < highResPool.length; i++) {
  if (highResPool[i].d_spacing < minHighResD) minHighResD = highResPool[i].d_spacing;
}

console.log(JSON.stringify({
  poolSize125,
  wulffBaseCount: baseSetWulff.size,
  wulffRotPopTotal,
  wulffZoomDisappeared,
  spotsCountYaw0,
  spotsCountYawRot,
  maxSpotScreenRad,
  maxHornScreenRad,
  zoomCounts3D,
  hasSoftFadeSpotsAt014,
  emergingShellCount,
  emergingShellMeanGz,
  emergingParityRatio,
  stridesCubic,
  p4End,
  p2End,
  dyadicViolations,
  pureIsotropicDyadic,
  initialSummary,
  hasGreenCircleStroke,
  hasCrosshairTickStroke,
  hasRotatedSquareStroke,
  hasBrightYellowFillInit,
  hasBrightPurpleFillInit,
  hudHasCleanMorsePill,
  afterPhiMinus90Summary,
  hasBrightYellowFillAfter,
  hasBrightPurpleFillAfter,
  virtPoolLen: virtPoolBefore.length,
  virtInHornTotal,
  virtGonioZoomCounts,
  virtLodReusedAcrossRot,
  centerBeforeResetBtn,
  centerAfterResetBtn,
  zoomAfterResetBtn,
  highResPoolLen: highResPool.length,
  minHighResD,
}));
"""
    )
    js_path = tmp_path / "pop_free_lod_and_morse_color.js"
    js_path.write_text(vm_js, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(js_path)], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    # 1. Dense All-Peaks pool (~17,000 reflections) + zero-pop 2D Wulff LOD
    assert out["poolSize125"] > 14000
    assert out["wulffBaseCount"] > 400
    assert out["wulffRotPopTotal"] == 0
    assert out["wulffZoomDisappeared"] == 0

    # 2. Full radial 3D coverage out to the blue detector wireframe + smooth dyadic coherence-window zoom
    assert out["spotsCountYaw0"] > 280
    assert (
        abs(out["spotsCountYaw0"] - out["spotsCountYawRot"])
        <= 0.05 * out["spotsCountYaw0"]
    )
    assert out["maxHornScreenRad"] > 50.0
    assert out["maxSpotScreenRad"] >= 0.90 * out["maxHornScreenRad"]
    # Every fine zoom increment smoothly brings more reflections into view without flat plateaus or >1.8x jumps
    zc = out["zoomCounts3D"]
    assert len(zc) == 8
    for i in range(len(zc) - 1):
        assert zc[i] < zc[i + 1], f"Expected smooth zoom growth at step {i}: {zc}"
        assert zc[i + 1] < zc[i] * 1.85, (
            f"Expected gradual non-thresholded zoom step at {i}: {zc}"
        )
    assert out["hasSoftFadeSpotsAt014"] is True
    assert out["emergingShellCount"] >= 15
    assert out["emergingShellMeanGz"] > 0.15
    # Both even-sum and odd-sum cosets of (2Z)^3 \ (4Z)^3 appear together (no fractal parity checkerboard!)
    assert 0.20 < out["emergingParityRatio"] < 0.80
    assert out["stridesCubic"] == [16, 8, 4, 2, 1]
    assert out["p4End"] > 200
    assert out["p2End"] > 1800
    assert out["dyadicViolations"] == 0
    assert out["pureIsotropicDyadic"] is True

    # 3. Simplified Morse highlight: only peaks satisfying d >= d_min & lam limits are in summary (total = 3, no (14,0,-14) stub);
    #    no green circle, no crosshair ticks, no 45° rotated square; in-view (6,0,-6) (Re>0) filled in bright yellow (#fde047)!
    by_k0 = out["initialSummary"]["byKey"]
    assert out["initialSummary"]["total"] == 3
    assert out["initialSummary"]["inView"] == 1
    assert by_k0["6,0,-6"] is True
    assert by_k0["0,6,-6"] is False
    assert by_k0["0,8,0"] is False
    assert "14,0,-14" not in by_k0
    assert out["hasGreenCircleStroke"] is False
    assert out["hasCrosshairTickStroke"] is False
    assert out["hasRotatedSquareStroke"] is False
    assert out["hasBrightYellowFillInit"] is True
    assert out["hasBrightPurpleFillInit"] is False
    assert out["hudHasCleanMorsePill"] is True

    # 4. Rotating φ = -90° rotates (0,6,-6) (Re<0) onto Bank 1 -> bright purple (#e879f9) fill, while (6,0,-6) leaves Bank 1!
    by_rot = out["afterPhiMinus90Summary"]["byKey"]
    assert out["afterPhiMinus90Summary"]["inView"] == 1
    assert by_rot["0,6,-6"] is True
    assert by_rot["6,0,-6"] is False
    assert out["hasBrightYellowFillAfter"] is False
    assert out["hasBrightPurpleFillAfter"] is True

    # 4b. Virtual goniometer mode (unlocked φ, 1-Run scope, Peaks ON) applies smooth reciprocal LOD + O(1) rotation LOD reuse,
    #     and crosshairs reset (#btn-nodal-reset) resets origin [0,0,0] without changing recip3dZoom!
    assert out["virtPoolLen"] > 20000
    assert out["virtInHornTotal"] > 250
    vzc = out["virtGonioZoomCounts"]
    assert vzc[0] < vzc[1] < vzc[2]
    assert vzc[1] < out["virtPoolLen"] * 0.10
    assert out["virtLodReusedAcrossRot"] is True
    assert np.linalg.norm(out["centerBeforeResetBtn"]) > 0.01
    assert np.allclose(out["centerAfterResetBtn"], [0.0, 0.0, 0.0], atol=1e-6)
    assert np.isclose(out["zoomAfterResetBtn"], 0.27, atol=1e-6)

    # 5. Huge-sphere fallback (> 2,000,000 lattice points at d_min = 0.50 Å) samples right out to d_min = 0.50 Å
    assert out["highResPoolLen"] > 20000
    assert out["minHighResD"] <= 0.52
