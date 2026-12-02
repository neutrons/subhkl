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
