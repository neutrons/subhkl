"""Tests for blind unit-cell and crystal-symmetry discovery UI & workflow orchestration."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import gemmi
import h5py
import numpy as np
import pytest

from subhkl.config import reduction_settings
from subhkl.io.events import ANGSTROM_M_PER_US, write_events
from subhkl.viz.blind_workflow import (
    PLACEHOLDER_BLIND_CELL,
    apply_detected_space_group,
    detect_symmetry_report,
    parse_blind_flags,
    read_blind_metadata,
    resolve_integration_space_group,
    stamp_blind_metadata,
    strip_placeholder_cell_from_merged,
)
from subhkl.viz.rainbow_zones import build_rainbow_zone_payload, render_rainbow_html


def _hkl_ops(name: str) -> list[np.ndarray]:
    out = []
    for op in gemmi.SpaceGroup(name).operations().sym_ops:
        w = np.array(op.rot, dtype=float) / gemmi.Op.DEN
        out.append(np.rint(np.linalg.inv(w).T).astype(int))
    return out


def _write_merged_mtz(
    path: Path,
    cell: tuple[float, float, float, float, float, float],
    space_group: str,
    hkl: np.ndarray,
    f_vals: np.ndarray,
    sig_vals: np.ndarray,
    *,
    half_vals: np.ndarray | None = None,
) -> None:
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name(space_group)
    mtz.set_cell_for_all(gemmi.UnitCell(*cell))
    mtz.add_dataset("crystal")
    mtz.add_column("F", "F")
    mtz.add_column("SigF", "Q")
    cols = [
        hkl[:, 0].astype(np.float32),
        hkl[:, 1].astype(np.float32),
        hkl[:, 2].astype(np.float32),
        f_vals.astype(np.float32),
        sig_vals.astype(np.float32),
    ]
    if half_vals is not None:
        mtz.add_column("half", "I")
        cols.append(half_vals.astype(np.float32))
    data = np.column_stack(cols)
    mtz.set_data(data)
    mtz.write_to_file(str(path))


def test_parse_blind_flags_and_placeholder_stripping(tmp_path: Path):
    # Explicit toggles
    flags = parse_blind_flags(
        {
            "blind_cell": True,
            "blind_symmetry": True,
            "cell_length": "37.5",
            "cell_volume": "",
            "sohncke": True,
        }
    )
    assert flags["blind_cell"] is True
    assert flags["blind_symmetry"] is True
    assert flags["cell_length"] == pytest.approx(37.5)
    assert flags["cell_volume"] is None
    assert flags["sohncke"] is True

    # Implicit blind cell when cell params are None, and implicit blind SG on "auto"
    flags_auto = parse_blind_flags(
        {
            "a": None,
            "b": None,
            "c": None,
            "alpha": None,
            "beta": None,
            "gamma": None,
            "space_group": "auto",
        }
    )
    assert flags_auto["blind_cell"] is True
    assert flags_auto["blind_symmetry"] is True

    # Explicit cell + SG disables blind flags
    flags_known = parse_blind_flags(
        {
            "a": 54.0,
            "b": 62.0,
            "c": 78.0,
            "alpha": 90.0,
            "beta": 90.0,
            "gamma": 90.0,
            "space_group": "P 21 21 21",
        }
    )
    assert flags_known["blind_cell"] is False
    assert flags_known["blind_symmetry"] is False

    # Placeholder cell stripping ensures scan_refine._blind_cell triggers
    merged_h5 = tmp_path / "merged.h5"
    with h5py.File(merged_h5, "w") as f:
        for name, val in zip(
            ("a", "b", "c", "alpha", "beta", "gamma"),
            PLACEHOLDER_BLIND_CELL,
            strict=False,
        ):
            f[f"sample/{name}"] = float(val)
        f["sample/space_group"] = "P 1"
        f["instrument/wavelength"] = [2.0, 4.5]

    strip_placeholder_cell_from_merged(merged_h5, blind_symmetry=True)

    with h5py.File(merged_h5, "r") as f:
        assert "sample/a" not in f
        assert bool(f["blind/blind_cell"][()]) is True
        assert bool(f["blind/blind_symmetry"][()]) is True


def test_blind_metadata_and_integration_space_group_resolution(tmp_path: Path):
    solve_h5 = tmp_path / "solve.h5"
    with h5py.File(solve_h5, "w") as f:
        f["sample/a"] = 78.0
        f["sample/b"] = 82.0
        f["sample/c"] = 95.0
        f["sample/alpha"] = 90.0
        f["sample/beta"] = 90.0
        f["sample/gamma"] = 90.0
        f["sample/space_group"] = "I 2 2 2"

    stamp_blind_metadata(
        solve_h5,
        found={
            "centring": "I",
            "lattice_group": "I 2 2 2",
            "setting_group": "I 2 2 2",
            "p1_symbol": "I 1",
            "multiplicity": 2,
            "diagnostics": {"scale_determined": True, "scale_source": "TOF events"},
        },
        blind_cell=True,
        blind_symmetry=True,
    )
    meta = read_blind_metadata(solve_h5)
    assert meta["blind_cell"] is True
    assert meta["blind_symmetry"] is True
    assert meta["centring"] == "I"
    assert meta["p1_symbol"] == "I 1"

    # In blind symmetry mode, Step 3 integrates in centred P 1 ("I 1") rather than "I 2 2 2"
    sg_int = resolve_integration_space_group(
        solve_h5=solve_h5,
        requested_sg="auto",
        blind_symmetry=True,
    )
    assert sg_int == "I 1"

    # When blind_symmetry is False and user explicitly selected I 21 21 21, respect it
    sg_explicit = resolve_integration_space_group(
        solve_h5=solve_h5,
        requested_sg="I 21 21 21",
        blind_symmetry=False,
    )
    assert sg_explicit == "I 21 21 21"


def test_detect_symmetry_lattice_preview_and_quasi_laue_mtz(tmp_path: Path):
    rng = np.random.default_rng(42)
    cell = (52.0, 58.0, 66.0, 90.0, 90.0, 90.0)
    uc = gemmi.UnitCell(*cell)
    basis = np.array(uc.orth.mat.tolist(), dtype=float)
    B = np.linalg.inv(basis).T

    solve_h5 = tmp_path / "solve.h5"
    with h5py.File(solve_h5, "w") as f:
        for k, v in zip(("a", "b", "c", "alpha", "beta", "gamma"), cell, strict=False):
            f[f"sample/{k}"] = float(v)
        f["sample/B"] = B
        f["sample/U"] = np.eye(3)
        f["sample/space_group"] = "P 1"
    stamp_blind_metadata(
        solve_h5,
        found={
            "centring": "P",
            "lattice_group": "P 2 2 2",
            "setting_group": "P 2 2 2",
            "p1_symbol": "P 1",
            "multiplicity": 1,
            "diagnostics": {"scale_determined": True, "scale_source": "band limits"},
        },
        blind_cell=True,
        blind_symmetry=True,
    )

    # 1. Before integration/merge, detect_symmetry_report returns metric lattice preview
    preview = detect_symmetry_report(solve_h5=solve_h5, d_min=2.0, sohncke=True)
    assert preview["mode"] == "lattice_only"
    assert preview["lattice_group"] == "P 2 2 2"
    assert preview["centring"] == "P"

    # 2. Synthetic quasi-Laue Careless P 1 merge with P 21 21 21 symmetry + odd axial absences
    ops = [s * m for m in _hkl_ops("P 2 2 2") for s in (1, -1)]
    r = np.arange(-12, 13)
    hkl = np.array(
        [
            (h, k, l_idx)
            for h in r
            for k in r
            for l_idx in r
            if (l_idx > 0) or (l_idx == 0 and (k > 0 or (k == 0 and h > 0)))
        ],
        dtype=np.int64,
    )
    d = 1.0 / np.linalg.norm(hkl @ np.linalg.inv(basis), axis=1)
    hkl = hkl[d >= 2.2]
    d = d[d >= 2.2]

    orbit = np.stack([hkl @ m.T for m in ops], axis=1)
    code = (
        (orbit[..., 0] + 64) * 20000 + (orbit[..., 1] + 64) * 150 + (orbit[..., 2] + 64)
    )
    _, inv = np.unique(code.min(axis=1), return_inverse=True)
    truth_f = rng.exponential(25.0, inv.max() + 1)[inv.ravel()] + 8.0

    # Impose 2_1 screw absences along h00, 0k0, 00l (odd indices near zero)
    is_h00_odd = (hkl[:, 1] == 0) & (hkl[:, 2] == 0) & (hkl[:, 0] % 2 != 0)
    is_0k0_odd = (hkl[:, 0] == 0) & (hkl[:, 2] == 0) & (hkl[:, 1] % 2 != 0)
    is_00l_odd = (hkl[:, 0] == 0) & (hkl[:, 1] == 0) & (hkl[:, 2] % 2 != 0)
    absent = is_h00_odd | is_0k0_odd | is_00l_odd
    truth_f[absent] = 0.05

    f_merged = np.maximum(0.01, truth_f + rng.normal(0.0, 0.35, size=len(truth_f)))
    sig_f = np.where(absent, 1.5, 0.8)
    merged_mtz = tmp_path / "careless_p1.mtz"
    _write_merged_mtz(merged_mtz, cell, "P 1", hkl, f_merged, sig_f)

    # Half-dataset xval MTZ
    f_h0 = np.maximum(0.01, truth_f + rng.normal(0.0, 0.5, size=len(truth_f)))
    f_h1 = np.maximum(0.01, truth_f + rng.normal(0.0, 0.5, size=len(truth_f)))
    xval_mtz = tmp_path / "careless_xval.mtz"
    _write_merged_mtz(
        xval_mtz,
        cell,
        "P 1",
        np.vstack([hkl, hkl]),
        np.concatenate([f_h0, f_h1]),
        np.concatenate([sig_f, sig_f]),
        half_vals=np.concatenate([np.zeros(len(hkl)), np.ones(len(hkl))]),
    )

    rep_laue = detect_symmetry_report(
        solve_h5=solve_h5,
        merged_mtz=merged_mtz,
        xval_mtz=xval_mtz,
        d_min=2.4,
        sohncke=True,
    )
    assert rep_laue["mode"] == "quasi_laue"
    assert rep_laue["experimental"] is True
    assert rep_laue["point_group"] == "222"
    assert "P 21 21 21" in rep_laue["recommended_space_groups"]
    assert any("Experimental" in w for w in rep_laue["warnings"])


def test_tof_symmetry_detection_and_apply_space_group(tmp_path: Path):
    """TOF presence + raw event node counts + one-click apply_detected_space_group."""
    rng = np.random.default_rng(7)
    cell = (48.0, 48.0, 72.0, 90.0, 90.0, 90.0)
    uc = gemmi.UnitCell(*cell)
    basis = np.array(uc.orth.mat.tolist(), dtype=float)
    B = np.linalg.inv(basis).T

    # Build a minimal TOF events HDF5 file with events placed on non-absent nodes of P 41 21 2
    # (00l present only when l % 4 == 0, h00/0k0 present only when even)
    frames_h5 = tmp_path / "aligned_merged.h5"
    l1 = float(reduction_settings["MANDI"]["L1"])
    # Create a tiny synthetic 4x4 single-bank detector at z = -0.3m, x,y != 0 so scattering occurs
    px_grid = np.array(
        [
            [0.15 + 0.02 * ix, 0.12 + 0.02 * iy, 0.25]
            for ix in range(4)
            for iy in range(4)
        ],
        dtype=np.float64,
    )
    # Place events for 004, 008, 200, 020 via tailored goniometer rotations so q_lab lands on pixel 0!
    target_nodes = [
        (0, 0, 4),
        (0, 0, 8),
        (2, 0, 0),
        (0, 2, 0),
        (1, 1, 2),
        (-1, 1, 2),
    ]
    p0 = px_grid[0]
    l2_0 = float(np.linalg.norm(p0))
    s_dir = p0 / l2_0 - np.array([0.0, 0.0, 1.0])  # direction of q_lab
    s_norm = float(np.linalg.norm(s_dir))
    s_hat = s_dir / s_norm

    rots = []
    img_list = []
    tof_per_image = []

    for h_node in target_nodes:
        q_sample = B @ np.array(h_node, dtype=float)
        q_len = float(np.linalg.norm(q_sample))
        q_hat = q_sample / q_len
        # Rotation mapping q_hat -> s_hat
        v = np.cross(q_hat, s_hat)
        c = float(np.dot(q_hat, s_hat))
        s = float(np.linalg.norm(v))
        if s < 1e-10:
            R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            vx = np.array(
                [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=float
            )
            R = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
        rots.append(R)
        lam = s_norm / q_len
        tof_val = lam * (l1 + l2_0) / ANGSTROM_M_PER_US
        n_ev = 40
        tof_per_image.append(np.full(n_ev, tof_val, dtype=np.float32))
        img = np.zeros((4, 4), dtype=np.int32)
        img[0, 0] = n_ev
        img_list.append(img)

    with h5py.File(frames_h5, "w") as f:
        f["images"] = np.stack(img_list, axis=0)
        f["bank_ids"] = np.zeros(len(img_list), dtype=np.int32)
        write_events(f, tof_per_image, l1=l1)

    # Synthetic integrated.h5 with 422 point-group presence & matched-wavelength intensities
    ops_422 = [s * m for m in _hkl_ops("P 4 2 2") for s in (1, -1)]
    grid = np.arange(-5, 6)
    hkl_all = np.array(
        [
            (h, k, l_idx)
            for h in grid
            for k in grid
            for l_idx in grid
            if (h, k, l_idx) != (0, 0, 0)
        ],
        dtype=np.int64,
    )
    d_all = 1.0 / np.linalg.norm(hkl_all @ B.T, axis=1)
    keep = d_all > 3.0
    hkl_all = hkl_all[keep]
    orbit = np.stack([hkl_all @ m.T for m in ops_422], axis=1)
    code = (
        (orbit[..., 0] + 20) * 2500 + (orbit[..., 1] + 20) * 50 + (orbit[..., 2] + 20)
    )
    _, inv = np.unique(code.min(axis=1), return_inverse=True)
    truth_i = rng.exponential(800.0, inv.max() + 1)[inv.ravel()]
    sig_i = 0.02 * truth_i + 3.0
    i_run0 = truth_i + rng.normal(0.0, sig_i)
    i_run1 = truth_i + rng.normal(0.0, sig_i)

    integrated_h5 = tmp_path / "integrated.h5"
    hkl_2 = np.vstack([hkl_all, hkl_all])
    with h5py.File(integrated_h5, "w") as f:
        for k, v in zip(("a", "b", "c", "alpha", "beta", "gamma"), cell, strict=False):
            f[f"sample/{k}"] = float(v)
        f["sample/B"] = B
        f["sample/U"] = np.eye(3)
        f["sample/space_group"] = "P 1"
        f["instrument/name"] = "MANDI"
        f["instrument/wavelength"] = [2.0, 4.0]
        f["goniometer/R"] = np.stack(rots, axis=0)
        f["peaks/h"] = hkl_2[:, 0]
        f["peaks/k"] = hkl_2[:, 1]
        f["peaks/l"] = hkl_2[:, 2]
        f["peaks/intensity"] = np.concatenate([i_run0, i_run1])
        f["peaks/sigma"] = np.concatenate([sig_i, sig_i])
        f["peaks/lambda"] = np.full(len(hkl_2), 2.5)
        f["peaks/two_theta"] = np.full(len(hkl_2), 0.45)
        f["peaks/azimuthal"] = np.full(len(hkl_2), 0.30)
        f["peaks/run_index"] = np.repeat([0, 1], len(hkl_all))
        f["peaks/bank"] = np.zeros(len(hkl_2), dtype=np.int32)
        f["peaks/xyz"] = np.tile(np.array([[0.15, 0.12, 0.25]]), (len(hkl_2), 1))

    # Write a P 1 reflections.mtz alongside integrated.h5 so apply_detected_space_group updates it
    refl_mtz = tmp_path / "reflections.mtz"
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    mtz.set_cell_for_all(uc)
    mtz.add_dataset("crystal")
    mtz.add_column("I", "J")
    mtz.add_column("SIGI", "Q")
    mtz.set_data(
        np.column_stack(
            [
                hkl_all[:, 0].astype(np.float32),
                hkl_all[:, 1].astype(np.float32),
                hkl_all[:, 2].astype(np.float32),
                i_run0.astype(np.float32),
                sig_i.astype(np.float32),
            ]
        )
    )
    mtz.write_to_file(str(refl_mtz))

    # Test full TOF Laue presence + raw event node counts via detect_symmetry_report
    rep = detect_symmetry_report(
        images_h5=frames_h5,
        integrated_h5=integrated_h5,
        instrument="MANDI",
        d_min=3.1,
        sohncke=True,
        pixel_positions=lambda _bank, _shape: px_grid,
    )
    assert rep["mode"] == "tof"
    assert rep["point_group"] == "422"
    assert rep["laue_class"] == "4/mmm"
    assert rep["crosscheck"]["agrees"] is True
    assert any(
        "P 41 21 2" in c["space_groups"] and c["consistent"] for c in rep["candidates"]
    )

    # Apply space group P 41 21 2 and verify HDF5 + reflections.mtz are updated
    applied = apply_detected_space_group(
        "P 41 21 2",
        integrated_h5=integrated_h5,
        mtz_path=refl_mtz,
    )
    assert applied["space_group"] == "P 41 21 2"
    with h5py.File(integrated_h5, "r") as f:
        sg_raw = f["sample/space_group"][()]
        if isinstance(sg_raw, bytes):
            sg_raw = sg_raw.decode()
        assert sg_raw == "P 41 21 2"
        assert bool(f["blind/blind_symmetry"][()]) is False
    updated_mtz = gemmi.read_mtz_file(str(refl_mtz))
    assert updated_mtz.spacegroup.hm == "P 41 21 2"

    # Payload exposes blind_info cleanly
    payload = build_rainbow_zone_payload(replay_h5=integrated_h5)
    assert "blind_info" in payload
    assert payload["blind_info"]["applied_space_group"] == "P 41 21 2"


def test_rainbow_html_blind_ui_controls_and_js_syntax():
    payload = {
        "instrument": "MANDI",
        "space_group": "I 1",
        "artifact_kind": "merged",
        "has_tof_data": True,
        "cell": [68.7, 69.8, 156.9, 90.0, 90.0, 90.0],
        "blind_info": {
            "blind_cell": True,
            "blind_symmetry": True,
            "centring": "I",
            "lattice_group": "I 2 2 2",
            "p1_symbol": "I 1",
            "scale_determined": True,
            "scale_source": "TOF events",
            "symmetry_report": {
                "mode": "tof_events",
                "centring": "I",
                "multiplicity": 2,
                "lattice_group": "I 2 2 2",
                "p1_symbol": "I 1",
                "point_group": "222",
                "laue_group": "mmm",
                "recommended_space_group": "I 2 2 2",
                "recommended_space_groups": ["I 2 2 2"],
                "operations": [
                    {
                        "description": "2-fold about [1 0 0]",
                        "n_pairs": 140,
                        "score": 0.02,
                        "verdict": "symmetry",
                    }
                ],
                "candidates": [
                    {
                        "consistent": True,
                        "n_forbidden": 12,
                        "n_present_forbidden": 0,
                        "n_untestable": 0,
                        "worst_fraction": 0.0,
                        "space_groups": ["I 21 21 21"],
                        "label": "I 21 21 21",
                    }
                ],
                "warnings": [],
            },
        },
        "peaks": [],
        "panels": [],
    }
    html = render_rainbow_html(payload)
    for required_id in (
        'id="btn-blind-cell"',
        'id="btn-blind-sg"',
        'id="btn-detect-symmetry"',
        'id="modal-symmetry-detect"',
        'id="chk-nd-blind-cell"',
        'id="chk-nd-blind-sg"',
        'id="sym-cands-tbody"',
    ):
        assert required_id in html

    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL)
    assert scripts
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(scripts[-1])
        js_path = tf.name
    try:
        chk = subprocess.run(
            ["node", "--check", js_path],
            check=False,
            capture_output=True,
            text=True,
        )
        assert chk.returncode == 0, f"JavaScript syntax check failed:\n{chk.stderr}"
    finally:
        os.unlink(js_path)


def test_write_aligned_images_updates_stored_goniometer_R(tmp_path: Path):
    """Regression test: write_aligned_images must update goniometer/R alongside angles."""
    from scipy.spatial.transform import Rotation

    from subhkl.instrument.goniometer import calc_goniometer_rotation_matrix
    from subhkl.search.blind_cell import write_aligned_images

    axes = np.array(
        [
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    angles_nom = np.array(
        [
            [10.0, 15.0, 25.0],
            [10.0, 15.0, 25.0],
            [40.0, 15.0, 55.0],
            [40.0, 15.0, 55.0],
        ],
        dtype=np.float64,
    )
    r_nom = np.stack([calc_goniometer_rotation_matrix(axes, a) for a in angles_nom])

    src_h5 = tmp_path / "merged_tof.h5"
    with h5py.File(src_h5, "w") as f:
        f["images"] = np.zeros((4, 8, 8), dtype=np.int32)
        f["bank_ids"] = np.array([1, 2, 1, 2], dtype=np.int32)
        f["file_offsets"] = np.array([0, 2], dtype=np.int64)
        f["goniometer/axes"] = axes
        f["goniometer/angles"] = angles_nom
        f["goniometer/R"] = r_nom

    # Perturb run 1 (frames 2 & 3) by a 2.5 deg rotation about y so R_target differs from r_nom by >> 1e-6
    rot_delta = Rotation.from_rotvec(np.deg2rad([0.0, 2.5, 0.0])).as_matrix()
    target_rots = np.stack(
        [r_nom[0], r_nom[1], rot_delta @ r_nom[2], rot_delta @ r_nom[3]], axis=0
    )

    aligned_h5 = tmp_path / "aligned_tof.h5"
    miss = write_aligned_images(src_h5, target_rots, aligned_h5)
    assert miss < 1e-3

    with h5py.File(aligned_h5, "r") as f:
        out_axes = f["goniometer/axes"][()]
        out_angles = f["goniometer/angles"][()]
        out_r = f["goniometer/R"][()]
        recomputed = np.stack(
            [calc_goniometer_rotation_matrix(out_axes, a) for a in out_angles]
        )
        assert np.allclose(out_r, recomputed, atol=1e-6)
        assert not np.allclose(out_r[2], r_nom[2], atol=1e-3)


def test_cli_merge_images_and_solve_blind_flags_and_inline_mtz_corr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """CLI merge-images & solve support blind cell/symmetry, and MTZExporter reads inline per_run."""
    from typer.testing import CliRunner

    from subhkl.io.export import MTZExporter
    from subhkl.io.parser import app

    runner = CliRunner()

    # 1. Reduced single-frame input -> cell-free & SG-free merge-images
    part_h5 = tmp_path / "run1.reduce.h5"
    with h5py.File(part_h5, "w") as f:
        f["images"] = np.ones((1, 4, 4), dtype=np.int32)
        f["bank_ids"] = np.array([1], dtype=np.int32)
        f["goniometer/angles"] = np.zeros((1, 3), dtype=np.float64)
        f["goniometer/axes"] = np.array(
            [[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]]
        )
        f["instrument/wavelength"] = [2.0, 4.0]
        f.attrs["instrument"] = "MANDI"

    merged_blind = tmp_path / "merged_blind.h5"
    res_m = runner.invoke(
        app,
        [
            "merge-images",
            str(part_h5),
            str(merged_blind),
            "--blind-cell",
            "--blind-symmetry",
            "--source-file",
            "/SNS/MANDI/IPTS-30763/nexus/MANDI_11324.nxs.h5",
            "--instrument",
            "MANDI",
        ],
    )
    assert res_m.exit_code == 0, res_m.output
    with h5py.File(merged_blind, "r") as f:
        assert "sample/a" not in f
        assert "sample/space_group" not in f
        assert bool(f["blind/blind_cell"][()]) is True
        assert bool(f["blind/blind_symmetry"][()]) is True

    # Backward-compatible positional cell + SG still embeds sample/*
    merged_known = tmp_path / "merged_known.h5"
    res_mk = runner.invoke(
        app,
        [
            "merge-images",
            str(part_h5),
            str(merged_known),
            "18.39",
            "56.55",
            "6.54",
            "90",
            "90",
            "90",
            "Fdd2",
        ],
    )
    assert res_mk.exit_code == 0, res_mk.output
    with h5py.File(merged_known, "r") as f:
        assert float(f["sample/a"][()]) == pytest.approx(18.39)
        assert f["sample/space_group"][()].decode("utf-8") == "Fdd2"

    # 2. `subhkl solve --blind-cell --blind-symmetry` dispatches run_blind_solve_stage
    captured_solve_kwargs: dict[str, object] = {}

    def _fake_blind_solve(**kwargs: object) -> dict[str, object]:
        captured_solve_kwargs.update(kwargs)
        out_p = str(kwargs["output_h5"])
        with h5py.File(out_p, "w") as hf:
            for k, v in zip(
                ("a", "b", "c", "alpha", "beta", "gamma"),
                (38.0, 52.0, 74.0, 90.0, 90.0, 90.0),
                strict=False,
            ):
                hf[f"sample/{k}"] = float(v)
            hf["sample/space_group"] = b"I m m m"
            hf["instrument/wavelength"] = [2.0, 4.0]
        stamp_blind_metadata(
            out_p,
            found={
                "centring": "I",
                "lattice_group": "I m m m",
                "setting_group": "I m m m",
                "p1_symbol": "I 1",
                "multiplicity": 2,
            },
            blind_cell=True,
            blind_symmetry=True,
        )
        return {"status": "converged"}

    monkeypatch.setattr(
        "subhkl.viz.blind_workflow.run_blind_solve_stage", _fake_blind_solve
    )
    solve_out = tmp_path / "solve_blind.h5"
    res_s = runner.invoke(
        app,
        [
            "solve",
            str(merged_blind),
            str(solve_out),
            "--refinement",
            "band",
            "--instrument",
            "MANDI",
            "--blind-cell",
            "--blind-symmetry",
            "--cell-volume",
            "145000",
            "--border-width",
            "6",
            "--refine-modes",
            "cylindrical,sample,cell,per_run",
        ],
    )
    assert res_s.exit_code == 0, res_s.output
    assert captured_solve_kwargs["blind_cell"] is True
    assert captured_solve_kwargs["blind_symmetry"] is True
    assert captured_solve_kwargs["cell_volume"] == pytest.approx(145000.0)
    assert captured_solve_kwargs["border_width"] == 6
    assert captured_solve_kwargs["refine_modes"] == "cylindrical,sample,cell,per_run"
    with h5py.File(solve_out, "r") as hf:
        # Provenance copy must not clobber solve's lattice-group / blind metadata
        assert hf["sample/space_group"][()].decode("utf-8") == "I m m m"
        assert hf["blind/p1_symbol"][()].decode("utf-8") == "I 1"
        assert "source_files" in hf

    # 3. MTZExporter extracts DPHI & DTX..DTZ directly from integrator.h5 when corrections_file is omitted
    int_h5 = tmp_path / "integrator_inline_corr.h5"
    uc_i = gemmi.UnitCell(38.0, 52.0, 74.0, 90.0, 90.0, 90.0)
    b_i = np.linalg.inv(np.array(uc_i.orth.mat.tolist(), dtype=float)).T
    with h5py.File(int_h5, "w") as hf:
        for k, v in zip(
            ("a", "b", "c", "alpha", "beta", "gamma"),
            (38.0, 52.0, 74.0, 90.0, 90.0, 90.0),
            strict=False,
        ):
            hf[f"sample/{k}"] = float(v)
        hf["sample/B"] = b_i
        hf["sample/U"] = np.eye(3)
        hf["sample/space_group"] = b"I 1"
        hf["peaks/h"] = np.array([1, 2], dtype=np.int32)
        hf["peaks/k"] = np.array([1, 0], dtype=np.int32)
        hf["peaks/l"] = np.array([0, 2], dtype=np.int32)
        hf["peaks/intensity"] = np.array([120.0, 240.0], dtype=np.float32)
        hf["peaks/sigma"] = np.array([10.0, 14.0], dtype=np.float32)
        hf["peaks/lambda"] = np.array([2.4, 2.8], dtype=np.float32)
        hf["peaks/two_theta"] = np.array([0.4, 0.5], dtype=np.float32)
        hf["peaks/azimuthal"] = np.array([0.1, 0.2], dtype=np.float32)
        hf["peaks/image_index"] = np.array([0, 1], dtype=np.int32)
        hf["peaks/run_index"] = np.array([0, 1], dtype=np.int32)
        hf["peaks/bank"] = np.array([1, 1], dtype=np.int32)
        hf["peaks/xyz"] = np.array(
            [[0.15, 0.10, 0.25], [0.16, 0.12, 0.25]], dtype=np.float32
        )
        hf["peaks/var_u"] = np.array([1.2, 1.5], dtype=np.float32)
        hf["peaks/var_v"] = np.array([1.1, 1.4], dtype=np.float32)
        hf["peaks/cov_uv"] = np.array([0.05, -0.05], dtype=np.float32)
        hf["goniometer/per_run/delta_deg"] = np.array([0.15, -0.22], dtype=np.float64)
        hf["goniometer/per_run/trans_m"] = np.array(
            [[1e-4, -2e-4, 3e-4], [-1e-4, 0.0, 2e-4]], dtype=np.float64
        )
        hf["goniometer/per_run/frame_to_run"] = np.array([0, 1], dtype=np.int32)

    out_mtz = tmp_path / "inline_corr.mtz"
    MTZExporter(str(int_h5), None).write_mtz(str(out_mtz))
    mtz_chk = gemmi.read_mtz_file(str(out_mtz))
    assert mtz_chk.spacegroup.hm == "I 1"
    col_labels = {c.label for c in mtz_chk.columns}
    assert {"DPHI", "DTX", "DTY", "DTZ", "SIGEFF"}.issubset(col_labels)


def test_galaxy_exec_mode_routes_blind_solve_and_invalidates_stale_hdas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """In SUBHKL_EXEC_MODE=galaxy, blind solve routes to Galaxy/Pulsar GPU and apply_space_group evicts stale caches."""
    from subhkl.viz.nova_rainbow_view import NovaGalaxyPipelineRunner

    monkeypatch.setenv("SUBHKL_EXEC_MODE", "galaxy")
    bridge = NovaGalaxyPipelineRunner(
        galaxy_url="https://ndip-test.ornl.gov",
        galaxy_api_key="fake_key",
    )
    run_local, reason = bridge._should_run_stage_locally(
        "solve",
        {"blind_cell": True, "blind_symmetry": True, "instrument": "MANDI"},
    )
    assert run_local is False
    assert reason == ""

    # Prepare workspace with galaxy_dataset_id provenance + cached dataset maps
    solve_p = tmp_path / "solve.h5"
    int_p = tmp_path / "integrated.h5"
    mtz_p = tmp_path / "reflections.mtz"
    uc = gemmi.UnitCell(40.0, 50.0, 60.0, 90.0, 90.0, 90.0)
    b_mat = np.linalg.inv(np.array(uc.orth.mat.tolist(), dtype=float)).T
    for p_h5, ds_id in ((solve_p, "hda_solve_old"), (int_p, "hda_int_old")):
        with h5py.File(p_h5, "w") as hf:
            for k, v in zip(
                ("a", "b", "c", "alpha", "beta", "gamma"),
                (40.0, 50.0, 60.0, 90.0, 90.0, 90.0),
                strict=False,
            ):
                hf[f"sample/{k}"] = float(v)
            hf["sample/B"] = b_mat
            hf["sample/U"] = np.eye(3)
            hf["sample/space_group"] = b"P 1"
            hf.attrs["galaxy_dataset_id"] = ds_id
            hf.attrs["galaxy_file_size"] = 1234
            if p_h5 == int_p:
                hf["peaks/h"] = np.array([1], dtype=np.int32)
                hf["peaks/k"] = np.array([2], dtype=np.int32)
                hf["peaks/l"] = np.array([3], dtype=np.int32)
                hf["peaks/intensity"] = np.array([100.0], dtype=np.float32)
                hf["peaks/sigma"] = np.array([8.0], dtype=np.float32)
                hf["peaks/lambda"] = np.array([2.2], dtype=np.float32)
                hf["peaks/two_theta"] = np.array([0.4], dtype=np.float32)
                hf["peaks/azimuthal"] = np.array([0.2], dtype=np.float32)
                hf["peaks/image_index"] = np.array([0], dtype=np.int32)
                hf["peaks/run_index"] = np.array([0], dtype=np.int32)
                hf["peaks/bank"] = np.array([1], dtype=np.int32)
                hf["peaks/xyz"] = np.array([[0.1, 0.1, 0.2]], dtype=np.float32)
        stamp_blind_metadata(
            p_h5,
            blind_cell=True,
            blind_symmetry=True,
            symmetry_report={
                "status": "ok",
                "mode": "tof",
                "sohncke": True,
                "d_min": 1.65,
                "point_group": "222",
                "laue_class": "mmm",
                "recommended_space_group": "P 21 21 21",
            },
        )

    # On CPU-only UI hosts, detect_symmetry reuses the Pulsar GPU symmetry_report without rescanning events
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    rep_cached = bridge.detect_symmetry(
        {"instrument": "MANDI", "sohncke": True},
        replay_h5=str(int_p),
    )
    assert rep_cached["mode"] == "tof"
    assert rep_cached["recommended_space_group"] == "P 21 21 21"

    bridge._dataset_id_by_path = {
        str(solve_p.resolve()): "hda_solve_old",
        str(int_p.resolve()): "hda_int_old",
        str(mtz_p.resolve()): "hda_mtz_old",
    }
    bridge._dataset_sig_by_path = {
        str(mtz_p.resolve()): (100, 200, "hda_mtz_old"),
    }
    applied = bridge.apply_space_group(
        {"space_group": "P 21 21 21"},
        replay_h5=str(int_p),
    )
    assert applied["space_group"] == "P 21 21 21"
    assert str(solve_p.resolve()) not in bridge._dataset_id_by_path
    assert str(int_p.resolve()) not in bridge._dataset_id_by_path
    assert str(mtz_p.resolve()) not in bridge._dataset_sig_by_path
    with h5py.File(solve_p, "r") as hf:
        assert "galaxy_dataset_id" not in hf.attrs
        assert hf["sample/space_group"][()].decode("utf-8") == "P 21 21 21"

    # End-to-end Galaxy tool_inputs verification for blind Reduce -> Solve -> Integrate (0.4.0)
    from types import SimpleNamespace

    from subhkl.io.shared_storage import (
        allocate_shared_artifact_path,
        write_shared_pointer,
    )

    nvme_dir = tmp_path / "gx_nvme"
    shared_dir = tmp_path / "gx_shared"
    nvme_dir.mkdir()
    shared_dir.mkdir()
    monkeypatch.setenv("SUBHKL_STAGING_DIR", str(nvme_dir))
    monkeypatch.setenv("SUBHKL_SHARED_DIR", str(shared_dir))

    shared_m, _ = allocate_shared_artifact_path("merged.h5", tag="MANDI_11324")
    with h5py.File(shared_m, "w") as mf:
        mf.attrs["instrument"] = "MANDI"
        mf.create_dataset("images", data=np.ones((1, 4, 4), dtype=np.float32))
        mf.create_dataset("bank_ids", data=np.array([1], dtype=np.int32))
    scan_ptr = tmp_path / "scan_blind.ref.json"
    write_shared_pointer(scan_ptr, shared_m, artifact="merged.h5")

    solve_hda = tmp_path / "solve_blind_hda.h5"
    with h5py.File(solve_hda, "w") as sf:
        sf.attrs["instrument"] = "MANDI"
        sf["sample/U"] = np.eye(3)
        sf["sample/B"] = b_mat
        for k, v in zip(
            ("a", "b", "c", "alpha", "beta", "gamma"),
            (40.0, 50.0, 60.0, 90.0, 90.0, 90.0),
            strict=False,
        ):
            sf[f"sample/{k}"] = float(v)
        sf["sample/space_group"] = b"I m m m"
        sf["instrument/wavelength"] = np.array([2.15, 3.85])
    stamp_blind_metadata(
        solve_hda,
        found={
            "centring": "I",
            "lattice_group": "I m m m",
            "setting_group": "I m m m",
            "p1_symbol": "I 1",
            "multiplicity": 2,
        },
        blind_cell=True,
        blind_symmetry=True,
    )

    pred_shared, _ = allocate_shared_artifact_path("peak_predictor.h5", tag="MANDI")
    with h5py.File(pred_shared, "w") as pf:
        pf.create_group("peaks").create_dataset("hkl", data=np.array([[1, 1, 0]]))
    pred_ptr = tmp_path / "pred_blind.ref.json"
    write_shared_pointer(
        pred_ptr, pred_shared, artifact="peak_predictor.h5", delete_after_use=True
    )

    int_hda = tmp_path / "int_blind_hda.h5"
    with h5py.File(int_hda, "w") as inf:
        inf.attrs["instrument"] = "MANDI"
        inf.create_group("peaks").create_dataset("intensity", data=np.array([42.0]))
    stamp_blind_metadata(
        int_hda,
        blind_cell=True,
        blind_symmetry=True,
        symmetry_report={
            "status": "ok",
            "mode": "tof",
            "sohncke": True,
            "d_min": 1.5,
            "point_group": "222",
            "laue_class": "mmm",
            "recommended_space_group": "I 21 21 21",
        },
    )

    blobs = {
        "ds_scan": scan_ptr,
        "ds_solve": solve_hda,
        "ds_pred": pred_ptr,
        "ds_int": int_hda,
    }
    calls: list[tuple[str, dict[str, object]]] = []

    class _Tools:
        def upload_file(self, path: str, **_kw: object):
            return {"outputs": [{"id": "up_solve_hda"}]}

        def run_tool(
            self, history_id: str, tool_id: str, tool_inputs: dict[str, object]
        ):
            calls.append((tool_id, dict(tool_inputs)))
            out_map = {
                "imaginex_subhkl_prepare_peaks": (
                    "j1",
                    "ds_scan",
                    "scan.ref.json",
                    "json",
                ),
                "imaginex_subhkl_solve": ("j2", "ds_solve", "solve.h5", "h5"),
                "imaginex_subhkl_predict": ("j3", "ds_pred", "pred.ref.json", "json"),
                "imaginex_subhkl_integrate": ("j4", "ds_int", "integrator.h5", "h5"),
            }
            jid, oid, oname, oext = out_map[tool_id]
            return {
                "jobs": [{"id": jid}],
                "outputs": [{"id": oid, "name": oname, "file_ext": oext}],
            }

    class _Datasets:
        def show_dataset(self, ds_id: str):
            return {"id": ds_id, "name": ds_id, "state": "ok", "deleted": False}

        def get_datasets(self, **_kw: object):
            return []

        def wait_for_dataset(self, *_a: object, **_kw: object):
            return None

    fake_store = SimpleNamespace(
        history_id="h_blind",
        nova_connection=SimpleNamespace(
            galaxy_instance=SimpleNamespace(
                base_url="https://ndip-test.ornl.gov",
                tools=_Tools(),
                datasets=_Datasets(),
            )
        ),
    )
    monkeypatch.setattr(
        bridge,
        "_api_request",
        lambda method, path, payload=None: (
            {"state": "ok", "exit_code": 0, "tool_stdout": "ok\n", "tool_stderr": ""}
            if "/api/jobs/" in path
            else {"id": "x", "state": "ok", "deleted": False}
        ),
    )
    monkeypatch.setattr(
        bridge,
        "_download_dataset_to_file",
        lambda did, dest, **_kw: (
            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True),
            Path(dest).write_bytes(blobs[did].read_bytes()),
        )[1],
    )
    monkeypatch.setattr(bridge, "get_datastore", lambda *_a, **_k: fake_store)
    monkeypatch.setattr(bridge, "_has_tool_on_galaxy", lambda _t: True)
    monkeypatch.setattr(bridge, "_get_tool_version", lambda _t: "0.4.0")
    monkeypatch.setattr(
        bridge, "attach_dataset_cell_metadata_from_file", lambda *_a, **_k: None
    )

    rec_r: dict[str, object] = {"job_id": "r", "stage_id": "reduce", "stdout": ""}
    bridge._dispatch_nova_galaxy_thread(
        "reduce",
        {
            "instrument": "MANDI",
            "nexus_files": ["/SNS/MANDI/IPTS-30763/nexus/MANDI_11324.nxs.h5"],
            "blind_cell": True,
            "blind_symmetry": True,
        },
        rec_r,
    )
    assert calls[-1][0] == "imaginex_subhkl_prepare_peaks"
    assert calls[-1][1]["blindCell"] is True
    assert calls[-1][1]["blindSymmetry"] is True
    assert "a" not in calls[-1][1]
    assert calls[-1][1]["spaceGroup"] == ""

    rec_s: dict[str, object] = {"job_id": "s", "stage_id": "solve", "stdout": ""}
    bridge._dispatch_nova_galaxy_thread(
        "solve",
        {
            "instrument": "MANDI",
            "images_file": str(rec_r["output_h5_path"]),
            "blind_cell": True,
            "blind_symmetry": True,
            "cell_volume": 120000.0,
            "border_width": 4,
            "refine_modes": "cylindrical,sample,cell,per_run",
        },
        rec_s,
    )
    assert calls[-1][0] == "imaginex_subhkl_solve"
    assert calls[-1][1]["blindCell"] is True
    assert calls[-1][1]["blindSymmetry"] is True
    assert "a" not in calls[-1][1]
    assert calls[-1][1]["cellVolume"] == pytest.approx(120000.0)
    assert calls[-1][1]["borderWidth"] == 4
    assert calls[-1][1]["modes"] == "cylindrical,sample,cell,per_run"

    rec_i: dict[str, object] = {"job_id": "i", "stage_id": "integrate", "stdout": ""}
    bridge._dispatch_nova_galaxy_thread(
        "integrate",
        {
            "instrument": "MANDI",
            "images_file": str(rec_r["output_h5_path"]),
            "peaks_file": str(rec_s["output_h5_path"]),
            "blind_cell": True,
            "blind_symmetry": True,
            "rel_border_width": 0.03,
        },
        rec_i,
    )
    pred_call = next(inp for tid, inp in calls if tid == "imaginex_subhkl_predict")
    assert pred_call["space"] == "I 1"
    assert pred_call["wavelengthMin"] == pytest.approx(2.15)
    assert pred_call["wavelengthMax"] == pytest.approx(3.85)
    assert pred_call["relBorder"] == pytest.approx(0.03)
    assert "recommended space group: I 21 21 21" in str(rec_i["stdout"])
