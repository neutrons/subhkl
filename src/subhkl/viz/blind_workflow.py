"""Blind unit-cell and crystal-symmetry workflow helpers for the SubHKL / NOVA UI.

Bridges the blind discovery primitives in :mod:`subhkl.search.blind_cell`,
:mod:`subhkl.search.space_group`, and :mod:`subhkl.scan_refine` to the
interactive 4-stage Rainbow Zones / NOVA pipeline:

1. **Reduce (`merged.h5`)**: Allows omitting/deferring unit-cell and space-group
   inputs (`blind_cell`, `blind_symmetry`) without stamping a fake user cell
   that would block ``scan_refine._blind_cell``.
2. **Solve (`solve.h5`)**:
   - **TOF (`has_events=True`)**: Runs per-run blind goniometer alignment
     (:func:`align_runs` + :func:`write_aligned_images`), 3D-FFT reciprocal
     lattice discovery (:func:`find_cell`), orientation seeding
     (:func:`write_seed`), and band refinement in the metric lattice group.
   - **Laue / images-only (`has_events=False`)**: Runs ``run_scan_refinement``
     with ``cell=None`` (detector shift search + Laue ladder cell chain +
     band refinement), forwarding optional ``--cell-volume``, ``--cell-length``,
     and ``--geometry-from-h5`` scale/geometry hints.
   - **Known cell + blind symmetry**: Constrains ``solve`` to the lattice's
     metric rotation group while marking ``p1_symbol`` (`P 1`, `I 1`, `C 1`,
     `F 1`, ...) for symmetry-free integration.
3. **Integrate (`integrated.h5`)**: Predicts and integrates once in
   ``p1_symbol`` (lattice centring only, no point symmetry assumed) when
   crystal symmetry is unknown.
4. **Symmetry Detection & Space-Group Selection**:
   - **TOF**: Presence/absence Laue-class test (:func:`laue_class_presence`)
     with matched-wavelength cross-check (:func:`laue_class`) + raw-event
     systematic-absence scoring (:func:`event_node_counts`,
     :func:`space_group_candidates`, :func:`best_candidates`).
   - **Quasi-Laue**: Experimental post-`P 1` Careless merge hypothesis testing
     (:func:`laue_class_merged`, scaled :func:`Observations.scaled`,
     :func:`merged_node_counts`, :func:`space_group_candidates`).
   - **Apply Space Group**: Stamps the chosen space group into ``solve.h5`` /
     ``integrated.h5`` and re-exports ``reflections.mtz`` so Careless can
     immediately merge in the selected crystal symmetry.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
from pathlib import Path
from typing import Any

import gemmi
import h5py
import numpy as np

from subhkl.search.blind_cell import (
    BlindCell,
    align_runs,
    cell_of,
    conventional_basis,
    describe_lattice,
    find_cell,
    has_events,
    lattice_operations,
    operations_in_basis,
    write_aligned_images,
    write_seed,
)
from subhkl.search.space_group import (
    Observations,
    best_candidates,
    contradictions,
    event_node_counts,
    laue_class,
    laue_class_merged,
    laue_class_presence,
    merged_node_counts,
    space_group_candidates,
)

BLIND_SG_SENTINELS = frozenset({"", "auto", "blind", "unknown", "?", "none"})
PLACEHOLDER_BLIND_CELL = (50.0, 50.0, 50.0, 90.0, 90.0, 90.0)


def _decode_h5_scalar(val: Any, default: str = "") -> str:
    if val is None:
        return default
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return default
        val = val.flat[0]
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace").strip()
    return str(val).strip()


def _positive_float_or_none(val: Any) -> float | None:
    if val in (None, "", "auto", "none", "null"):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if np.isfinite(fv) and fv > 0.0 else None


def parse_blind_flags(params: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize blind cell / blind symmetry flags and optional hints from UI params."""
    p = dict(params or {})
    explicit_blind_cell = p.get("blind_cell")
    raw_cell = p.get("cell")
    if isinstance(explicit_blind_cell, bool):
        blind_cell = explicit_blind_cell
    elif str(explicit_blind_cell or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "auto",
    ) or (
        isinstance(raw_cell, str)
        and raw_cell.strip().lower() in ("", "auto", "blind", "none")
    ):
        blind_cell = True
    else:
        nums: list[float] = []
        if isinstance(raw_cell, (list, tuple)) and len(raw_cell) >= 6:
            for x in raw_cell[:6]:
                fv = _positive_float_or_none(x)
                if fv is not None:
                    nums.append(fv)
        elif any(k in p for k in ("a", "b", "c")):
            for k in ("a", "b", "c", "alpha", "beta", "gamma"):
                fv = _positive_float_or_none(p.get(k))
                if fv is not None:
                    nums.append(fv)
        else:
            nums = list(PLACEHOLDER_BLIND_CELL)
        blind_cell = len(nums) < 6

    explicit_blind_sg = p.get("blind_symmetry")
    sg_raw = str(p.get("space_group") or "").strip()
    if isinstance(explicit_blind_sg, bool):
        blind_symmetry = explicit_blind_sg
    elif str(explicit_blind_sg or "").strip().lower() in ("1", "true", "yes", "auto"):
        blind_symmetry = True
    else:
        blind_symmetry = sg_raw.lower() in BLIND_SG_SENTINELS

    sohncke_raw = p.get("sohncke")
    if isinstance(sohncke_raw, bool):
        sohncke = sohncke_raw
    elif sohncke_raw is None:
        sohncke = True
    else:
        sohncke = str(sohncke_raw).strip().lower() not in ("0", "false", "no", "all")

    geom_from = str(p.get("geometry_from_h5") or "").strip() or None
    if geom_from and not os.path.isfile(geom_from):
        geom_from = None

    return {
        "blind_cell": bool(blind_cell),
        "blind_symmetry": bool(blind_symmetry),
        "cell_volume": _positive_float_or_none(p.get("cell_volume")),
        "cell_length": _positive_float_or_none(p.get("cell_length")),
        "geometry_from_h5": geom_from,
        "sohncke": bool(sohncke),
    }


def strip_placeholder_cell_from_merged(
    merged_h5: str | os.PathLike[str],
    *,
    blind_cell: bool = True,
    blind_symmetry: bool = False,
) -> None:
    """Remove placeholder ``sample/a..gamma`` from ``merged.h5`` when cell is blind.

    ``scan_refine.run_scan_refinement`` triggers ``_blind_cell`` when
    ``cell is None and "sample/a" not in f``. Removing placeholder cell keys
    from ``merged.h5`` ensures both UI and CLI invocations recognize the scan
    as having no user-supplied cell while recording ``blind/`` intent flags.
    """
    if not os.path.isfile(merged_h5):
        return
    with h5py.File(merged_h5, "r+") as hf:
        if blind_cell and "sample" in hf and isinstance(hf["sample"], h5py.Group):
            sgrp = hf["sample"]
            for key in ("a", "b", "c", "alpha", "beta", "gamma", "B"):
                if key in sgrp:
                    del sgrp[key]
            if blind_symmetry and "space_group" in sgrp:
                del sgrp["space_group"]
            if len(sgrp.keys()) == 0:
                del hf["sample"]
        bgrp = hf.require_group("blind")
        for k, v in (
            ("blind_cell", bool(blind_cell)),
            ("blind_symmetry", bool(blind_symmetry)),
        ):
            if k in bgrp:
                del bgrp[k]
            bgrp.create_dataset(k, data=bool(v))
        hf.flush()


def stamp_blind_metadata(
    h5_path: str | os.PathLike[str],
    found: BlindCell | dict[str, Any] | None = None,
    *,
    blind_cell: bool | None = None,
    blind_symmetry: bool | None = None,
    aligned_images_h5: str | None = None,
    applied_space_group: str | None = None,
    symmetry_report: dict[str, Any] | None = None,
) -> None:
    """Persist blind cell & symmetry provenance inside ``blind/`` of an HDF5 file."""
    if not os.path.isfile(h5_path):
        return
    dt_str = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "r+") as hf:
        bgrp = hf.require_group("blind")

        def _put_str(name: str, val: str) -> None:
            if name in bgrp:
                del bgrp[name]
            bgrp.create_dataset(name, data=str(val), dtype=dt_str)

        def _put_arr(name: str, arr: Any) -> None:
            if name in bgrp:
                del bgrp[name]
            bgrp.create_dataset(name, data=np.asarray(arr))

        def _put_bool(name: str, flag: bool) -> None:
            if name in bgrp:
                del bgrp[name]
            bgrp.create_dataset(name, data=bool(flag))

        if blind_cell is not None:
            _put_bool("blind_cell", blind_cell)
        if blind_symmetry is not None:
            _put_bool("blind_symmetry", blind_symmetry)
        if aligned_images_h5:
            _put_str("aligned_images_h5", str(aligned_images_h5))
        if applied_space_group:
            _put_str("applied_space_group", str(applied_space_group))

        if found is not None:
            if isinstance(found, BlindCell):
                centring = found.centring
                lattice_group = found.lattice_group
                setting_group = found.setting_group
                p1_symbol = found.p1_symbol
                multiplicity = int(found.multiplicity)
                setting_cell = [float(x) for x in found.setting_cell]
                conv_cell = [float(x) for x in found.conventional_cell]
                red_cell = [float(x) for x in found.cell]
                setting_ops = np.asarray(found.setting_operations, dtype=np.int32)
                diag = dict(found.diagnostics or {})
            else:
                centring = str(found.get("centring") or "P")
                lattice_group = str(found.get("lattice_group") or "P 1")
                setting_group = str(found.get("setting_group") or lattice_group)
                p1_symbol = str(found.get("p1_symbol") or "P 1")
                multiplicity = int(found.get("multiplicity") or 1)
                setting_cell = [float(x) for x in found.get("setting_cell", ())]
                conv_cell = [
                    float(x) for x in found.get("conventional_cell", setting_cell)
                ]
                red_cell = [float(x) for x in found.get("cell", setting_cell)]
                setting_ops = np.asarray(
                    found.get("setting_operations", [np.eye(3, dtype=int)]),
                    dtype=np.int32,
                )
                diag = dict(found.get("diagnostics") or {})

            _put_str("centring", centring)
            _put_str("lattice_group", lattice_group)
            _put_str("setting_group", setting_group)
            _put_str("p1_symbol", p1_symbol)
            if "multiplicity" in bgrp:
                del bgrp["multiplicity"]
            bgrp.create_dataset("multiplicity", data=int(multiplicity))
            if len(setting_cell) == 6:
                _put_arr("setting_cell", np.asarray(setting_cell, dtype=np.float64))
            if len(conv_cell) == 6:
                _put_arr("conventional_cell", np.asarray(conv_cell, dtype=np.float64))
            if len(red_cell) == 6:
                _put_arr("reduced_cell", np.asarray(red_cell, dtype=np.float64))
            if setting_ops.ndim == 3 and setting_ops.shape[1:] == (3, 3):
                _put_arr("setting_operations", setting_ops)
            scale_det = bool(diag.get("scale_determined", True))
            _put_bool("scale_determined", scale_det)
            _put_str("scale_source", str(diag.get("scale_source") or "known"))
            clean_diag = {
                str(k): (
                    v.tolist()
                    if isinstance(v, np.ndarray)
                    else (
                        float(v)
                        if isinstance(v, np.floating)
                        else (int(v) if isinstance(v, np.integer) else v)
                    )
                )
                for k, v in diag.items()
            }
            _put_str("diagnostics_json", json.dumps(clean_diag))

        if symmetry_report is not None:
            _put_str("symmetry_report_json", json.dumps(symmetry_report))
        hf.flush()


def read_blind_metadata(
    *h5_paths: str | os.PathLike[str] | None,
) -> dict[str, Any] | None:
    """Read merged ``blind/`` metadata across candidate HDF5 files (derived first)."""
    merged_doc: dict[str, Any] = {}
    for raw_p in h5_paths:
        if not raw_p:
            continue
        p = str(raw_p)
        if not os.path.isfile(p):
            continue
        with (
            contextlib.suppress(OSError, RuntimeError, ValueError, KeyError),
            h5py.File(p, "r") as hf,
        ):
            if "blind" not in hf or not isinstance(hf["blind"], h5py.Group):
                continue
            bgrp = hf["blind"]
            for bkey in ("blind_cell", "blind_symmetry", "scale_determined"):
                if bkey in bgrp and bkey not in merged_doc:
                    merged_doc[bkey] = bool(bgrp[bkey][()])
            for skey in (
                "centring",
                "lattice_group",
                "setting_group",
                "p1_symbol",
                "scale_source",
                "aligned_images_h5",
                "applied_space_group",
            ):
                if skey in bgrp and skey not in merged_doc:
                    val = _decode_h5_scalar(bgrp[skey][()])
                    if val:
                        merged_doc[skey] = val
            if "multiplicity" in bgrp and "multiplicity" not in merged_doc:
                merged_doc["multiplicity"] = int(bgrp["multiplicity"][()])
            for akey in ("setting_cell", "conventional_cell", "reduced_cell"):
                if akey in bgrp and akey not in merged_doc:
                    arr = np.asarray(bgrp[akey][()], dtype=float).ravel()
                    if len(arr) == 6:
                        merged_doc[akey] = [round(float(x), 4) for x in arr]
            if "diagnostics_json" in bgrp and "diagnostics" not in merged_doc:
                raw_dj = _decode_h5_scalar(bgrp["diagnostics_json"][()])
                if raw_dj:
                    with contextlib.suppress(ValueError, TypeError):
                        merged_doc["diagnostics"] = json.loads(raw_dj)
            if "symmetry_report_json" in bgrp and "symmetry_report" not in merged_doc:
                raw_sj = _decode_h5_scalar(bgrp["symmetry_report_json"][()])
                if raw_sj:
                    with contextlib.suppress(ValueError, TypeError):
                        merged_doc["symmetry_report"] = json.loads(raw_sj)
    return merged_doc or None


def lattice_info_for_cell(
    cell: list[float] | tuple[float, ...],
    space_group_hint: str | None = None,
) -> dict[str, Any]:
    """Compute lattice rotation operations, metric holohedry, and ``p1_symbol`` for a cell.

    Preserves the active axis setting of ``cell`` while identifying any centring
    implied by ``space_group_hint`` (or primitive ``P 1`` if unspecified).
    """
    gemmi_cell = gemmi.UnitCell(*[float(x) for x in cell[:6]])
    basis = np.asarray(gemmi_cell.orth.mat.tolist(), dtype=float)
    mats, metric_group = lattice_operations(tuple(float(x) for x in cell[:6]))
    centring = "P"
    p1_symbol = "P 1"
    if space_group_hint:
        sg_obj = gemmi.find_spacegroup_by_name(str(space_group_hint).strip())
        if sg_obj is not None and sg_obj.centring_type() != "P":
            c_let = sg_obj.centring_type()
            centring = c_let
            cand_p1 = f"{c_let} 1"
            if gemmi.find_spacegroup_by_name(cand_p1) is not None:
                p1_symbol = cand_p1
    setting_group = metric_group if metric_group != "unknown" else "P 1"
    if centring != "P" and setting_group.startswith("P "):
        cand_grp = f"{centring} {setting_group[2:]}"
        if gemmi.find_spacegroup_by_name(cand_grp) is not None:
            setting_group = cand_grp
    return {
        "basis": basis,
        "cell": tuple(float(x) for x in cell[:6]),
        "conventional_cell": tuple(float(x) for x in cell[:6]),
        "setting_cell": tuple(float(x) for x in cell[:6]),
        "setting_operations": mats,
        "centring": centring,
        "multiplicity": 1
        if centring == "P"
        else (4 if centring == "F" else (3 if centring == "R" else 2)),
        "lattice_group": setting_group,
        "setting_group": setting_group,
        "p1_symbol": p1_symbol,
        "diagnostics": {"scale_determined": True, "scale_source": "user cell"},
    }


def resolve_integration_space_group(
    solve_h5: str | os.PathLike[str],
    requested_sg: str | None,
    *,
    blind_symmetry: bool | None = None,
) -> str:
    """Choose the space group for ``peak-predictor`` in Step 3 (`Integrate`).

    When crystal symmetry is unknown (``blind_symmetry=True`` or ``requested_sg``
    is ``auto``/blank), integrates once in the lattice's symmetry-free symbol
    (``p1_symbol``, e.g. ``P 1``, ``I 1``, ``C 1``, ``F 1``) stored on ``solve.h5``.
    """
    req = str(requested_sg or "").strip()
    bmeta = read_blind_metadata(solve_h5) or {}
    if blind_symmetry is None:
        is_blind = (
            bool(bmeta.get("blind_symmetry")) or req.lower() in BLIND_SG_SENTINELS
        )
    else:
        is_blind = bool(blind_symmetry) or req.lower() in BLIND_SG_SENTINELS
    if not is_blind:
        return req or "P 1"
    if bmeta.get("p1_symbol"):
        return str(bmeta["p1_symbol"])
    with (
        contextlib.suppress(OSError, RuntimeError, ValueError, KeyError),
        h5py.File(solve_h5, "r") as sf,
    ):
        if "sample/space_group" in sf:
            cur_sg = _decode_h5_scalar(sf["sample/space_group"][()], "P 1")
            sg_obj = gemmi.find_spacegroup_by_name(cur_sg)
            if sg_obj is not None:
                c_let = sg_obj.centring_type()
                cand_p1 = f"{c_let} 1"
                if gemmi.find_spacegroup_by_name(cand_p1) is not None:
                    return cand_p1
    return "P 1"


def _mtz_columns(
    path: str | os.PathLike[str],
) -> tuple[gemmi.Mtz, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    mtz = gemmi.read_mtz_file(str(path))
    col = {c.label: np.array(c, dtype=float) for c in mtz.columns}
    hkl = np.stack([col["H"], col["K"], col["L"]], axis=1).astype(int)
    d = np.asarray(mtz.cell.calculate_d_array(hkl), dtype=float)
    return mtz, col, hkl, d


def _half_dataset_cc(
    xval_mtz_path: str | os.PathLike[str], d_min: float
) -> float | None:
    if not os.path.isfile(xval_mtz_path):
        return None
    try:
        _mtz, col, hkl, d = _mtz_columns(xval_mtz_path)
    except (OSError, RuntimeError, ValueError, KeyError):
        return None
    if "half" not in col:
        return None
    val_key = "F" if "F" in col else ("I" if "I" in col else None)
    if val_key is None:
        return None
    half = col["half"].astype(int)
    ok = (d > d_min) & np.isfinite(col[val_key])
    first = {
        tuple(h): float(f)
        for h, f in zip(hkl[ok & (half == 0)].tolist(), col[val_key][ok & (half == 0)])
    }
    second = {
        tuple(h): float(f)
        for h, f in zip(hkl[ok & (half == 1)].tolist(), col[val_key][ok & (half == 1)])
    }
    common = [k for k in first if k in second]
    if len(common) < 30:
        return None
    return float(
        np.corrcoef([first[k] for k in common], [second[k] for k in common])[0, 1]
    )


def _serialize_laue_rows(
    rows: list[dict[str, Any]], metric_kind: str
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        sp = float(r.get("spread", float("nan")))
        out.append(
            {
                "name": str(r.get("name", "")),
                "matrix": np.asarray(r["matrix"], dtype=int).tolist()
                if "matrix" in r
                else None,
                "pairs": int(r.get("pairs", 0)),
                "strong": int(r.get("strong", r.get("pairs", 0))),
                "metric": round(sp, 4) if np.isfinite(sp) else None,
                "metric_kind": metric_kind,
                "verdict": str(r.get("verdict", "")),
            }
        )
    return out


def _clean_sg_symbol(label: str) -> str:
    """Strip '(axes ...)' annotation from a candidate label to get a pure HM symbol."""
    return re.sub(r"\s*\(axes\s+[^)]+\)\s*$", "", str(label or "").strip()).strip()


def detect_symmetry_report(
    *,
    work_dir: str | os.PathLike[str] | None = None,
    images_h5: str | os.PathLike[str] | None = None,
    solve_h5: str | os.PathLike[str] | None = None,
    integrated_h5: str | os.PathLike[str] | None = None,
    merged_mtz: str | os.PathLike[str] | None = None,
    xval_mtz: str | os.PathLike[str] | None = None,
    predictions_mtz: str | os.PathLike[str] | None = None,
    instrument: str | None = None,
    d_min: float = 2.0,
    sohncke: bool = True,
    pixel_positions: Any = None,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Detect crystal point group and rank space-group candidates for the active workspace.

    Automatically selects:
    - **TOF mode** when raw event times-of-flight exist on ``images_h5`` and
      ``integrated_h5`` is available (exact scale-free presence test + raw-event
      systematic absences, no Careless merge required).
    - **Quasi-Laue mode** when Careless ``merged.mtz`` exists in ``work_dir``
      (merged-amplitude correlation + scaled-observation cross-check + merged
      systematic-absence hypotheses).
    - **Lattice-only preview** when only ``solve.h5`` is available so far,
      reporting metric centring, lattice holohedry, and compatible space groups
      while guiding the user to run symmetry-free ``p1_symbol`` integration next.
    """
    wdir = Path(work_dir) if work_dir else None
    if solve_h5 is None and wdir is not None and (wdir / "solve.h5").is_file():
        solve_h5 = str(wdir / "solve.h5")
    if (
        integrated_h5 is None
        and wdir is not None
        and (wdir / "integrated.h5").is_file()
    ):
        integrated_h5 = str(wdir / "integrated.h5")
    if images_h5 is None and wdir is not None:
        for cand_im in ("aligned_merged.h5", "merged.h5"):
            if (wdir / cand_im).is_file():
                images_h5 = str(wdir / cand_im)
                break

    bmeta = read_blind_metadata(integrated_h5, solve_h5, images_h5) or {}
    if bmeta.get("aligned_images_h5") and os.path.isfile(
        str(bmeta["aligned_images_h5"])
    ):
        images_h5 = str(bmeta["aligned_images_h5"])

    ref_h5 = str(solve_h5 or integrated_h5 or "")
    if not ref_h5 or not os.path.isfile(ref_h5):
        raise FileNotFoundError(
            "Symmetry detection requires a solved lattice (solve.h5 or integrated.h5)."
        )

    with h5py.File(ref_h5, "r") as rf:
        U = (
            np.asarray(rf["sample/U"][()], dtype=float)
            if "sample/U" in rf
            else np.eye(3, dtype=float)
        )
        if "sample/B" in rf:
            B = np.asarray(rf["sample/B"][()], dtype=float)
            ub = U @ B
            basis = np.linalg.inv(ub).T
            cell = list(cell_of(basis))
        else:
            cell = [
                float(rf[f"sample/{k}"][()])
                for k in ("a", "b", "c", "alpha", "beta", "gamma")
            ]
            gemmi_c = gemmi.UnitCell(*cell)
            basis = U @ np.asarray(gemmi_c.orth.mat.tolist(), dtype=float)
        frames_R = (
            np.asarray(rf["goniometer/R"][()], dtype=float)
            if "goniometer/R" in rf
            else None
        )
        cur_sg = (
            _decode_h5_scalar(rf["sample/space_group"][()], "P 1")
            if "sample/space_group" in rf
            else "P 1"
        )
        if not instrument:
            instrument = _decode_h5_scalar(rf.attrs.get("instrument"), "") or "CG4D"

    setting_ops: list[np.ndarray] | None = None
    with (
        contextlib.suppress(OSError, RuntimeError, ValueError, KeyError),
        h5py.File(ref_h5, "r") as rf_ops,
    ):
        if "blind/setting_operations" in rf_ops:
            arr_ops = np.asarray(rf_ops["blind/setting_operations"][()], dtype=int)
            if arr_ops.ndim == 3 and arr_ops.shape[1:] == (3, 3):
                setting_ops = [arr_ops[i] for i in range(arr_ops.shape[0])]

    if setting_ops is None:
        setting_ops, inferred_group = lattice_operations(tuple(cell))
    else:
        _, inferred_group = lattice_operations(tuple(cell))

    centring = str(bmeta.get("centring") or "")
    p1_symbol = str(bmeta.get("p1_symbol") or "")
    lattice_group = str(bmeta.get("lattice_group") or inferred_group or "P 1")
    multiplicity = int(bmeta.get("multiplicity") or 1)
    if not centring or not p1_symbol:
        lat_desc = describe_lattice(basis)
        centring = centring or str(lat_desc["centring"])
        p1_symbol = p1_symbol or str(lat_desc["p1_symbol"])
        lattice_group = str(bmeta.get("lattice_group") or lat_desc["lattice_group"])
        multiplicity = int(lat_desc["multiplicity"])

    tof_available = bool(
        images_h5 and os.path.isfile(images_h5) and has_events(images_h5)
    )
    int_available = bool(integrated_h5 and os.path.isfile(integrated_h5))
    merged_mtz_path = (
        str(merged_mtz)
        if merged_mtz and os.path.isfile(merged_mtz)
        else (
            str(wdir / "merged.mtz")
            if wdir is not None and (wdir / "merged.mtz").is_file()
            else None
        )
    )
    xval_mtz_path = (
        str(xval_mtz)
        if xval_mtz and os.path.isfile(xval_mtz)
        else (
            str(wdir / "xval.mtz")
            if wdir is not None and (wdir / "xval.mtz").is_file()
            else None
        )
    )
    predictions_mtz_path = (
        str(predictions_mtz)
        if predictions_mtz and os.path.isfile(predictions_mtz)
        else (
            str(wdir / "predictions.mtz")
            if wdir is not None and (wdir / "predictions.mtz").is_file()
            else None
        )
    )

    warnings_list: list[str] = []
    test_d_min = max(0.6, float(d_min or 2.0))

    # Reuse a GPU-precomputed TOF symmetry report when running on a CPU-only UI host
    # unless the user changed (d_min, sohncke), Careless merged.mtz arrived, or force_recompute=True.
    if (
        not force_recompute
        and int_available
        and merged_mtz_path is None
        and isinstance(bmeta.get("symmetry_report"), dict)
    ):
        cached_rep = bmeta["symmetry_report"]
        if (
            cached_rep.get("status") == "ok"
            and cached_rep.get("mode") == "tof"
            and bool(cached_rep.get("sohncke")) == bool(sohncke)
            and abs(float(cached_rep.get("d_min") or 0.0) - round(test_d_min, 3)) < 1e-3
        ):
            on_cpu_only = os.environ.get("JAX_PLATFORMS", "").strip().lower() == "cpu"
            if not on_cpu_only:
                with contextlib.suppress(Exception):
                    import jax

                    on_cpu_only = jax.default_backend() == "cpu"
            if on_cpu_only:
                return dict(cached_rep)

    # 1. TOF / unmerged P1 integration symmetry determination
    if int_available and merged_mtz_path is None:
        assert integrated_h5 is not None
        metric_kind = "absent_fraction"
        try:
            laue_res = laue_class_presence(
                Observations.from_file(integrated_h5, d_min=test_d_min, match=None),
                setting_ops,
            )
        except ValueError as pres_exc:
            warnings_list.append(
                f"Presence test inconclusive ({pres_exc}); fell back to matched-wavelength intensity test."
            )
            laue_res = laue_class(
                Observations.from_file(integrated_h5, d_min=test_d_min),
                setting_ops,
            )
            metric_kind = "z_spread"
        crosscheck_summary: dict[str, Any] | None = None
        try:
            chk = laue_class(
                Observations.from_file(integrated_h5, d_min=test_d_min),
                setting_ops,
            )
            # Too few pairs for an operation is no verdict on it: the two
            # tests disagree only where one found a symmetry and the other
            # found none.
            disputed, decided = contradictions(laue_res, chk)
            agree = not disputed
            crosscheck_summary = {
                "point_group": chk.point_group,
                "laue_class": chk.laue,
                "same": round(float(chk.same), 3),
                "unrelated": round(float(chk.unrelated), 3),
                "agrees": bool(agree),
                "operations_decided": int(decided),
                "disputed": disputed,
            }
            if not agree:
                warnings_list.append(
                    "Matched-wavelength cross-check contradicts the presence test on "
                    + ", ".join(disputed)
                    + f" (it gave point group {chk.point_group}, the presence test "
                    f"{laue_res.point_group})."
                )
        except ValueError as exc:
            crosscheck_summary = {"agrees": None, "note": str(exc)}

        if laue_res.conflicts:
            warnings_list.append(
                "Rejected operations implied by accepted ones: "
                + ", ".join(str(c) for c in laue_res.conflicts)
            )

        node_basis = basis
        node_rots = laue_res.rotations
        if centring != "P" and p1_symbol == "P 1":
            node_basis, T_conv, multiplicity = conventional_basis(basis)
            node_rots = operations_in_basis(node_rots, T_conv)

        cands: list[dict[str, Any]] = []
        top_cands: list[dict[str, Any]] = []
        if tof_available and images_h5 is not None:
            if frames_R is None:
                with h5py.File(images_h5, "r") as imf:
                    from subhkl.instrument.goniometer import Goniometer

                    frames_R = np.asarray(
                        Goniometer.from_h5_file(imf).rotation, dtype=float
                    )

            nodes = event_node_counts(
                images_h5,
                str(instrument or "MANDI"),
                node_basis,
                frames_R,
                test_d_min,
                pixel_positions=pixel_positions,
            )
            # Where the blind cell search established the lattice, only
            # space groups with its centring are candidates.  A centring
            # merely assumed (no blind metadata, a cell typed in) restricts
            # nothing.
            lattice_established = bool(bmeta.get("centring")) and bool(
                bmeta.get("blind_cell")
            )
            cands = space_group_candidates(
                nodes,
                rotations=node_rots,
                sohncke=bool(sohncke),
                centring=str(centring) if lattice_established else None,
            )
            top_cands = best_candidates(cands)
        else:
            warnings_list.append(
                "Raw TOF event table (aligned_merged.h5 / merged.h5) not loaded; "
                "point group & Laue class were determined from P 1 observations, "
                "while systematic absence scoring requires raw TOF events or a P 1 Careless merge."
            )

        recommended_sg = (
            _clean_sg_symbol(top_cands[0]["space_groups"][0])
            if top_cands and top_cands[0].get("space_groups")
            else laue_res.symmorphic
        )
        best_sgs = (
            [sg for r in top_cands for sg in r.get("space_groups", [])]
            if top_cands
            else [laue_res.symmorphic]
        )
        report = {
            "status": "ok",
            "mode": "tof" if tof_available else "integrated_only",
            "mode_label": (
                "TOF Presence + Raw-Event Systematic Absences"
                if tof_available
                else "Unmerged P 1 Presence + Matched-Wavelength Point Group"
            ),
            "experimental": False,
            "sohncke": bool(sohncke),
            "d_min": round(test_d_min, 3),
            "current_space_group": cur_sg,
            "centring": centring,
            "multiplicity": int(multiplicity),
            "lattice_group": lattice_group,
            "p1_symbol": p1_symbol,
            "cell": [round(float(x), 4) for x in cell_of(node_basis)],
            "point_group": laue_res.point_group,
            "laue_class": laue_res.laue,
            "symmorphic_space_group": laue_res.symmorphic,
            "accepted_rotations": len(laue_res.rotations),
            "total_lattice_rotations": len(setting_ops),
            "yardsticks": {
                "metric_kind": metric_kind,
                "same": round(float(laue_res.same), 4),
                "unrelated": round(float(laue_res.unrelated), 4),
                "cut": round(float(laue_res.cut), 4),
                "friedel": (
                    round(float(laue_res.friedel), 4)
                    if getattr(laue_res, "friedel", None) is not None
                    and np.isfinite(laue_res.friedel)
                    else None
                ),
            },
            "crosscheck": crosscheck_summary,
            "operations": _serialize_laue_rows(laue_res.rows, metric_kind),
            "candidates": cands,
            "best_space_groups": best_sgs,
            "recommended_space_groups": best_sgs,
            "recommended_space_group": recommended_sg,
            "warnings": warnings_list,
        }
        stamp_blind_metadata(ref_h5, symmetry_report=report)
        if integrated_h5 and os.path.abspath(integrated_h5) != os.path.abspath(ref_h5):
            stamp_blind_metadata(integrated_h5, symmetry_report=report)
        return report

    # 2. Quasi-Laue symmetry hypothesis testing (requires P1 Careless merge MTZ)
    if merged_mtz_path is not None:
        mtz_obj, col, hkl, d_arr = _mtz_columns(merged_mtz_path)
        mtz_sg = mtz_obj.spacegroup.xhm() if mtz_obj.spacegroup else "P 1"
        mtz_sg_obj = gemmi.find_spacegroup_by_name(mtz_sg)
        if mtz_sg_obj is not None and len(mtz_sg_obj.operations().sym_ops) > 1:
            warnings_list.append(
                f"merged.mtz was merged in '{mtz_sg}' rather than '{p1_symbol}'. "
                f"For unbiased blind Laue symmetry testing, integrate and run Careless in '{p1_symbol}' first."
            )
        mtz_cell = list(mtz_obj.cell.parameters)
        mats_mtz, grp_mtz = lattice_operations(tuple(mtz_cell))
        cc_half = _half_dataset_cc(xval_mtz_path, test_d_min) if xval_mtz_path else None
        amp_key = "F" if "F" in col else ("I" if "I" in col else None)
        if amp_key is None:
            raise ValueError(
                "merged.mtz has neither F nor I columns for symmetry testing."
            )
        sig_key = "SigF" if amp_key == "F" else "SigI"

        laue_m = laue_class_merged(
            hkl,
            col[amp_key],
            d_arr,
            mats_mtz,
            cc_half=cc_half,
            d_min=test_d_min,
        )
        if laue_m.conflicts:
            warnings_list.append(
                "Merged-amplitude rotation test has internal conflicts: "
                + ", ".join(str(c) for c in laue_m.conflicts)
            )

        scaled_summary: dict[str, Any] | None = None
        if predictions_mtz_path is not None:
            try:
                _pmtz, pcol, phkl, pd = _mtz_columns(predictions_mtz_path)
                z_obs = pcol["Iobs"] / np.maximum(pcol["SigIobs"], 1e-12)
                weak_med = (
                    float(np.median(pcol["Scale"][z_obs < 1]))
                    if np.any(z_obs < 1)
                    else float("nan")
                )
                strong_med = (
                    float(np.median(pcol["Scale"][z_obs > 5]))
                    if np.any(z_obs > 5)
                    else float("nan")
                )
                scale_follows_obs = bool(
                    np.isfinite(weak_med)
                    and np.isfinite(strong_med)
                    and strong_med > 5.0 * abs(weak_med)
                )
                if scale_follows_obs:
                    warnings_list.append(
                        f"Careless per-observation scale tracks signal strength "
                        f"(median scale <1σ: {weak_med:.3g}, >5σ: {strong_med:.3g}); "
                        f"scaled-observation check is not independent of merged amplitudes."
                    )
                obs_sc = Observations.scaled(
                    phkl,
                    pcol["Iobs"],
                    pcol["SigIobs"],
                    pcol["Scale"],
                    pd,
                    pcol["image_id"].astype(int),
                    d_min=test_d_min,
                )
                chk_sc = laue_class(obs_sc, mats_mtz)
                agree_sc = {tuple(m.ravel()) for m in chk_sc.rotations} == {
                    tuple(m.ravel()) for m in laue_m.rotations
                }
                scaled_summary = {
                    "point_group": chk_sc.point_group,
                    "laue_class": chk_sc.laue,
                    "same": round(float(chk_sc.same), 3),
                    "unrelated": round(float(chk_sc.unrelated), 3),
                    "agrees": bool(agree_sc),
                    "scale_follows_observations": scale_follows_obs,
                }
                if not agree_sc:
                    warnings_list.append(
                        f"Scaled-observation check gave {chk_sc.point_group} while merged amplitudes gave {laue_m.point_group} (INCONCLUSIVE)."
                    )
            except (ValueError, KeyError) as exc:
                scaled_summary = {"agrees": None, "note": str(exc)}

        warnings_list.insert(
            0,
            "Experimental (quasi-Laue): symmetry hypotheses come from a P 1 Careless merge and depend on learned wavelength/harmonic scales.",
        )

        mtz_basis = np.asarray(mtz_obj.cell.orth.mat.tolist(), dtype=float)
        if amp_key == "F" and sig_key in col:
            inten = col["F"] ** 2
            sig_inten = 2.0 * np.abs(col["F"]) * col[sig_key]
        else:
            inten = col[amp_key]
            sig_inten = col.get(sig_key, np.ones_like(inten))
        nodes_m = merged_node_counts(hkl, inten, sig_inten, mtz_basis, test_d_min)
        cands_m = space_group_candidates(
            nodes_m, rotations=laue_m.rotations, sohncke=bool(sohncke), rel_res=0.0
        )
        top_m = best_candidates(cands_m)
        recommended_sg = (
            _clean_sg_symbol(top_m[0]["space_groups"][0])
            if top_m and top_m[0].get("space_groups")
            else laue_m.symmorphic
        )
        report = {
            "status": "ok",
            "mode": "quasi_laue",
            "mode_label": "Quasi-Laue Merged Symmetry Hypothesis (Experimental)",
            "experimental": True,
            "sohncke": bool(sohncke),
            "d_min": round(test_d_min, 3),
            "cc_half": round(float(cc_half), 4) if cc_half is not None else None,
            "current_space_group": cur_sg,
            "centring": centring,
            "multiplicity": int(multiplicity),
            "lattice_group": grp_mtz or lattice_group,
            "p1_symbol": p1_symbol,
            "cell": [round(float(x), 4) for x in mtz_cell],
            "point_group": laue_m.point_group,
            "laue_class": laue_m.laue,
            "symmorphic_space_group": laue_m.symmorphic,
            "accepted_rotations": len(laue_m.rotations),
            "total_lattice_rotations": len(mats_mtz),
            "yardsticks": {
                "metric_kind": "cc",
                "same": round(float(laue_m.same), 4),
                "unrelated": round(float(laue_m.unrelated), 4),
                "cut": round(float(laue_m.cut), 4),
                "friedel": None,
            },
            "crosscheck": scaled_summary,
            "operations": _serialize_laue_rows(laue_m.rows, "cc"),
            "candidates": cands_m,
            "best_space_groups": [
                sg for r in top_m for sg in r.get("space_groups", [])
            ],
            "recommended_space_groups": [
                sg for r in top_m for sg in r.get("space_groups", [])
            ],
            "recommended_space_group": recommended_sg,
            "warnings": warnings_list,
        }
        stamp_blind_metadata(ref_h5, symmetry_report=report)
        if integrated_h5 and os.path.abspath(integrated_h5) != os.path.abspath(ref_h5):
            stamp_blind_metadata(integrated_h5, symmetry_report=report)
        return report

    # 3. Pre-integration / pre-merge metric lattice preview
    sg_obj_lat = gemmi.find_spacegroup_by_name(lattice_group)
    laue_str = sg_obj_lat.laue_str() if sg_obj_lat else "-1"
    pg_str = sg_obj_lat.point_group_hm() if sg_obj_lat else "1"
    next_step_msg = (
        f"Metric lattice gives holohedry {lattice_group} (centring {centring}). "
        f"Run Step 3 (Predict & Integrate in '{p1_symbol}') "
        + (
            "and click Detect Symmetry to test rotations & systematic absences on raw TOF events."
            if tof_available
            else "followed by Step 4 (Careless Merge in P 1) to test quasi-Laue symmetry hypotheses."
        )
    )
    return {
        "status": "preview",
        "mode": "lattice_only",
        "mode_label": "Metric Lattice Symmetry Preview (Awaiting P1 Integration)",
        "experimental": False,
        "sohncke": bool(sohncke),
        "d_min": round(test_d_min, 3),
        "current_space_group": cur_sg,
        "centring": centring,
        "multiplicity": int(multiplicity),
        "lattice_group": lattice_group,
        "p1_symbol": p1_symbol,
        "cell": [round(float(x), 4) for x in cell],
        "point_group": pg_str,
        "laue_class": laue_str,
        "symmorphic_space_group": lattice_group,
        "accepted_rotations": len(setting_ops),
        "total_lattice_rotations": len(setting_ops),
        "yardsticks": None,
        "crosscheck": None,
        "operations": [
            {
                "name": "lattice metric operation",
                "matrix": np.asarray(m, dtype=int).tolist(),
                "pairs": 0,
                "strong": 0,
                "metric": None,
                "metric_kind": "none",
                "verdict": "untested (metric only)",
            }
            for m in setting_ops
            if not np.array_equal(m, np.eye(3, dtype=int))
        ],
        "candidates": [],
        "best_space_groups": [lattice_group],
        "recommended_space_group": p1_symbol,
        "warnings": [next_step_msg],
    }


def tof_wavelength_range(
    images_h5: str | os.PathLike[str] | None,
    instrument: str | None,
    requested: Any,
    tol: float = 0.15,
) -> tuple[tuple[float, float] | None, str | None]:
    """The wavelength band to use for time-of-flight data, checked against the events.

    The events of a run say which wavelengths were measured.  A requested
    band that reaches beyond them (an instrument default left in place
    while the chopper was set otherwise) predicts reflections where there
    are no neutrons: they integrate to nothing, a strong reflection's
    symmetry mates look absent, and the point group collapses to 1.

    A requested band inside the measured one is a deliberate narrowing and
    is kept.  One that is not replaces nothing silently: the measured band
    is returned together with a note to show.

    Returns:
        (band, note): the band to use (``requested`` if there are no
        events or nothing to correct) and a note if it was replaced
    """
    asked = (
        (float(requested[0]), float(requested[1]))
        if requested is not None and len(requested) >= 2
        else None
    )
    if not images_h5 or not instrument or not os.path.isfile(str(images_h5)):
        return asked, None
    try:
        if not has_events(str(images_h5)):
            return asked, None
        from subhkl.search.blind_cell import wavelength_band

        measured = wavelength_band(str(images_h5), str(instrument))
    except (OSError, KeyError, ValueError):
        return asked, None
    if asked is None:
        return measured, (
            f"wavelength band {measured[0]:.1f}-{measured[1]:.1f} A read from the events"
        )
    if asked[0] >= measured[0] - tol and asked[1] <= measured[1] + tol:
        return asked, None
    return measured, (
        f"WAVELENGTH BAND CORRECTED: {asked[0]:.2f}-{asked[1]:.2f} A was requested, but the "
        f"events of {os.path.basename(str(images_h5))} cover {measured[0]:.1f}-{measured[1]:.1f} A. "
        f"Using {measured[0]:.1f}-{measured[1]:.1f} A."
    )


def apply_detected_space_group(
    space_group: str,
    *,
    work_dir: str | os.PathLike[str] | None = None,
    solve_h5: str | os.PathLike[str] | None = None,
    integrated_h5: str | os.PathLike[str] | None = None,
    predictor_h5: str | os.PathLike[str] | None = None,
    reflections_mtz: str | os.PathLike[str] | None = None,
    mtz_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Apply a user-selected space group to active SubHKL HDF5/MTZ artifacts.

    Updates ``sample/space_group`` in ``solve.h5`` / ``integrated.h5`` /
    ``predictor.h5``, marks ``blind/blind_symmetry = False`` so subsequent
    stages use the chosen space group, and re-exports ``reflections.mtz``
    when ``integrated.h5`` is already present so Step 4 (Careless Merge) can
    run immediately in the selected crystal symmetry.
    """
    clean_sg = _clean_sg_symbol(space_group)
    sg_obj = gemmi.find_spacegroup_by_name(clean_sg)
    if sg_obj is None:
        raise ValueError(f"Unrecognized crystallographic space group: '{space_group}'")
    canonical_sg = sg_obj.xhm()

    wdir = Path(work_dir) if work_dir else None
    if solve_h5 is None and wdir is not None and (wdir / "solve.h5").is_file():
        solve_h5 = str(wdir / "solve.h5")
    if (
        integrated_h5 is None
        and wdir is not None
        and (wdir / "integrated.h5").is_file()
    ):
        integrated_h5 = str(wdir / "integrated.h5")
    if predictor_h5 is None and wdir is not None and (wdir / "predictor.h5").is_file():
        predictor_h5 = str(wdir / "predictor.h5")
    if reflections_mtz is None and mtz_path is not None:
        reflections_mtz = mtz_path
    if (
        reflections_mtz is None
        and wdir is not None
        and (wdir / "reflections.mtz").is_file()
    ):
        reflections_mtz = str(wdir / "reflections.mtz")

    updated_files: list[str] = []
    for target in (solve_h5, integrated_h5, predictor_h5):
        if not target or not os.path.isfile(target):
            continue
        with h5py.File(target, "r+") as hf:
            sgrp = hf.require_group("sample")
            if "space_group" in sgrp:
                del sgrp["space_group"]
            sgrp["space_group"] = np.bytes_(canonical_sg)
            if "space_group" in hf:
                del hf["space_group"]
            for prov_attr in ("galaxy_dataset_id", "galaxy_file_size"):
                if prov_attr in hf.attrs:
                    del hf.attrs[prov_attr]
            hf.flush()
        stamp_blind_metadata(
            target, blind_symmetry=False, applied_space_group=canonical_sg
        )
        updated_files.append(str(target))

    out_mtz: str | None = None
    reexported_mtz = False
    if integrated_h5 and os.path.isfile(integrated_h5):
        out_mtz = str(
            reflections_mtz
            or os.path.join(
                os.path.dirname(os.path.abspath(integrated_h5)), "reflections.mtz"
            )
        )
        from subhkl.commands import run_mtz_exporter

        run_mtz_exporter(
            str(integrated_h5),
            out_mtz,
            canonical_sg,
            predictions_file=str(predictor_h5)
            if predictor_h5 and os.path.isfile(predictor_h5)
            else None,
            corrections_file=str(solve_h5)
            if solve_h5 and os.path.isfile(solve_h5)
            else None,
        )
        reexported_mtz = os.path.isfile(out_mtz)
        if reexported_mtz:
            updated_files.append(out_mtz)

    return {
        "status": "ok",
        "space_group": canonical_sg,
        "point_group": sg_obj.point_group_hm(),
        "laue_class": sg_obj.laue_str(),
        "mtz_path": out_mtz if reexported_mtz else None,
        "updated_files": updated_files,
        "reexported_mtz": reexported_mtz,
    }


def run_blind_solve_stage(
    *,
    frames_h5: str,
    output_h5: str,
    instrument: str,
    wavelength_min: float | None,
    wavelength_max: float | None,
    d_min: float,
    border_width: int = 4,
    refine_modes: str | None = None,
    binning: int | None = None,
    blind_cell: bool = True,
    blind_symmetry: bool = True,
    cell: list[float] | None = None,
    space_group: str | None = None,
    cell_volume: float | None = None,
    cell_length: float | None = None,
    geometry_from_h5: str | None = None,
    aligned_out_h5: str | None = None,
    runs: list[int] | None = None,
    stable_runs: list[int] | None = None,
    n_zones: int = 400,
    maxiter: int = 600,
    min_deviance: float = 100.0,
    pixel_polish: bool = False,
    finder: str | None = None,
    static_mask_file: str | None = None,
    search_samples: int = 16384,
    search_seed: int = 0,
    search_candidates: int = 4,
    global_rot_axis: str | None = "0,1,0",
    assignment_wavelength: tuple[float | None, float | None] = (None, None),
) -> dict[str, Any]:
    """Execute Step 2 (`solve`) with blind unit-cell and/or blind symmetry discovery."""
    from subhkl.config import reduction_settings
    from subhkl.scan_refine import run_scan_refinement

    def_wl = reduction_settings.get(str(instrument), {}).get(
        "WavelengthBand", [1.0, 4.5]
    )
    wl: tuple[float, float] = (
        float(def_wl[0] if wavelength_min is None else wavelength_min),
        float(def_wl[1] if wavelength_max is None else wavelength_max),
    )
    checked, band_note = tof_wavelength_range(frames_h5, instrument, wl)
    if band_note and checked is not None:
        print(f"[blind-solve] {band_note}", flush=True)
        wl = checked
    modes_list = (
        [
            m.strip()
            for m in refine_modes.split(",")
            if m.strip() and m.strip().lower() != "none"
        ]
        if refine_modes is not None
        else None
    )
    tof_events = has_events(frames_h5)
    found_info: BlindCell | dict[str, Any] | None = None
    solve_frames = frames_h5
    bootstrap_h5: str | None = None
    seed_tmp: str | None = None
    tmp_stripped_frames: str | None = None
    tmp_aligned_frames: str | None = None
    common_band_kwargs: dict[str, Any] = {
        "finder": finder,
        "assignment_wavelength": assignment_wavelength,
        "runs": runs,
        "stable_runs": stable_runs,
        "n_zones": int(n_zones),
        "maxiter": int(maxiter),
        "min_deviance": float(min_deviance),
        "pixel_polish": bool(pixel_polish),
        "static_mask_file": static_mask_file,
        "search_samples": int(search_samples),
        "search_seed": int(search_seed),
        "search_candidates": int(search_candidates),
        "global_rot_axis": global_rot_axis,
    }

    try:
        if blind_cell and tof_events:
            print(
                f"[blind-cell] TOF events detected in {os.path.basename(frames_h5)} — "
                f"running per-run goniometer alignment + 3D FFT cell discovery..."
            )
            cell_d_min = max(1.5, float(d_min))
            runs_aligned = align_runs(
                frames_h5,
                instrument,
                d_min=cell_d_min,
                log=lambda m: print(f"  [align-runs] {m}"),
            )
            align_target = aligned_out_h5
            if not align_target:
                tmp_aligned_frames = f"{output_h5}.aligned_frames.h5"
                align_target = tmp_aligned_frames
            miss = write_aligned_images(frames_h5, runs_aligned.rotations, align_target)
            if aligned_out_h5:
                print(
                    f"  [align-runs] Wrote aligned goniometers -> {aligned_out_h5} "
                    f"(residual {miss:.4f} deg)"
                )
            else:
                print(
                    f"  [align-runs] Aligned per-run goniometers (residual {miss:.4f} deg)"
                )
            solve_frames = align_target
            found = find_cell(
                solve_frames,
                instrument,
                d_min=cell_d_min,
                volume=cell_volume,
                length=cell_length,
                log=lambda m: print(f"  [find-cell] {m}"),
            )
            seed_tmp = f"{output_h5}.blind_seed.h5"
            write_seed(found, solve_frames, instrument, seed_tmp)
            bootstrap_h5 = seed_tmp
            found_info = found
            use_cell: list[float] | None = [float(x) for x in found.setting_cell]
            use_sg: str | None = (
                found.setting_group
                if blind_symmetry or not space_group
                else str(space_group)
            )
            print(
                f"[blind-cell] Discovered {found.centring} lattice ({found.setting_group}), "
                f"setting cell = {[round(x, 3) for x in use_cell]}, P1 symbol = '{found.p1_symbol}'"
            )
            res = run_scan_refinement(
                solve_frames,
                output_h5,
                instrument=instrument,
                cell=use_cell,
                space_group=use_sg,
                bootstrap=bootstrap_h5,
                wavelength=wl,
                d_min=float(d_min),
                modes=modes_list,
                binning=binning,
                border_width=int(border_width),
                geometry_from=geometry_from_h5,
                **common_band_kwargs,
            )
        elif blind_cell:
            print(
                f"[blind-cell] Laue / image-mode blind cell discovery on {os.path.basename(frames_h5)}..."
            )
            # If frames_h5 still carries a legacy sample/a dataset from an earlier non-blind
            # merge, stage a lightweight HDF5 with external links to images so _blind_cell runs.
            with h5py.File(frames_h5, "r") as chk_f:
                has_legacy_cell = "sample/a" in chk_f
            if has_legacy_cell:
                tmp_stripped_frames = f"{output_h5}.cellfree_frames.h5"
                src_abs = os.path.abspath(frames_h5)
                with (
                    h5py.File(frames_h5, "r") as sf,
                    h5py.File(tmp_stripped_frames, "w") as df,
                ):
                    for ak, av in sf.attrs.items():
                        df.attrs[ak] = av
                    for k in sf:
                        if k == "sample":
                            continue
                        df[k] = h5py.ExternalLink(src_abs, f"/{k}")
                solve_frames = tmp_stripped_frames

            use_sg = (
                None if blind_symmetry else (str(space_group) if space_group else None)
            )
            res = run_scan_refinement(
                solve_frames,
                output_h5,
                instrument=instrument,
                cell=None,
                space_group=use_sg,
                wavelength=wl,
                d_min=float(d_min),
                modes=modes_list,
                binning=binning,
                border_width=int(border_width),
                geometry_from=geometry_from_h5,
                blind_cell_volume=cell_volume,
                blind_cell_length=cell_length,
                **common_band_kwargs,
            )
        else:
            assert cell is not None and len(cell) == 6
            lat_info = lattice_info_for_cell(
                cell, space_group_hint=None if blind_symmetry else space_group
            )
            found_info = lat_info
            use_sg = (
                str(lat_info["setting_group"])
                if blind_symmetry or not space_group
                else str(space_group)
            )
            print(
                f"[blind-symmetry] Known cell with unknown crystal symmetry: "
                f"constraining solve to metric lattice group '{use_sg}' "
                f"(integration symbol '{lat_info['p1_symbol']}')"
            )
            res = run_scan_refinement(
                solve_frames,
                output_h5,
                instrument=instrument,
                cell=[float(x) for x in cell],
                space_group=use_sg,
                wavelength=wl,
                d_min=float(d_min),
                modes=modes_list,
                binning=binning,
                border_width=int(border_width),
                geometry_from=geometry_from_h5,
                **common_band_kwargs,
            )

        if os.path.isfile(output_h5):
            stamp_blind_metadata(
                output_h5,
                found_info,
                blind_cell=blind_cell,
                blind_symmetry=blind_symmetry,
                aligned_images_h5=(
                    aligned_out_h5
                    if aligned_out_h5 and os.path.isfile(aligned_out_h5)
                    else None
                ),
            )
        return res
    finally:
        for p_clean in (seed_tmp, tmp_stripped_frames, tmp_aligned_frames):
            if p_clean and os.path.isfile(p_clean):
                with contextlib.suppress(OSError):
                    os.remove(p_clean)


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m subhkl.viz.blind_workflow",
        description="Execute blind cell / blind symmetry stages for the SubHKL UI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_strip = sub.add_parser("strip-cell", help="Strip placeholder cell from merged.h5")
    p_strip.add_argument("merged_h5")
    p_strip.add_argument("--blind-cell", action="store_true")
    p_strip.add_argument("--blind-symmetry", action="store_true")

    p_solve = sub.add_parser("solve", help="Run blind cell / blind symmetry solve")
    p_solve.add_argument("frames_h5")
    p_solve.add_argument("output_h5")
    p_solve.add_argument("--instrument", required=True)
    p_solve.add_argument("--wavelength-min", type=float, required=True)
    p_solve.add_argument("--wavelength-max", type=float, required=True)
    p_solve.add_argument("--d-min", type=float, required=True)
    p_solve.add_argument("--border-width", type=int, default=4)
    p_solve.add_argument("--refine-modes", default=None)
    p_solve.add_argument("--binning", type=int, default=None)
    p_solve.add_argument("--blind-cell", action="store_true")
    p_solve.add_argument("--blind-symmetry", action="store_true")
    p_solve.add_argument("--cell", default=None)
    p_solve.add_argument("--space-group", default=None)
    p_solve.add_argument("--cell-volume", type=float, default=None)
    p_solve.add_argument("--cell-length", type=float, default=None)
    p_solve.add_argument("--geometry-from-h5", default=None)
    p_solve.add_argument("--aligned-out-h5", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "strip-cell":
        strip_placeholder_cell_from_merged(
            args.merged_h5,
            blind_cell=bool(args.blind_cell),
            blind_symmetry=bool(args.blind_symmetry),
        )
        return 0
    if args.cmd == "solve":
        parsed_cell = (
            [float(x) for x in args.cell.split(",")]
            if args.cell and str(args.cell).strip()
            else None
        )
        run_blind_solve_stage(
            frames_h5=args.frames_h5,
            output_h5=args.output_h5,
            instrument=args.instrument,
            wavelength_min=args.wavelength_min,
            wavelength_max=args.wavelength_max,
            d_min=args.d_min,
            border_width=args.border_width,
            refine_modes=args.refine_modes,
            binning=args.binning,
            blind_cell=bool(args.blind_cell),
            blind_symmetry=bool(args.blind_symmetry),
            cell=parsed_cell,
            space_group=args.space_group,
            cell_volume=args.cell_volume,
            cell_length=args.cell_length,
            geometry_from_h5=args.geometry_from_h5,
            aligned_out_h5=args.aligned_out_h5,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
