"""Zonal error and zone share of an indexing solution, from solve to viewer."""

import copy
import json
import re
import shutil
import subprocess

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from subhkl.config import beamlines
from subhkl.search import zonal
from subhkl.search.zonal import (
    calibrated_detectors,
    read_zonal,
    solution_zones,
    solve_zonal_errors,
    write_zonal,
)
from tests.test_blind_laue_chain import (  # noqa: F401  (fixtures)
    BAND,
    D_MIN,
    _write_images,
    instrument,
    lattice,
)


def _solve_file(path, basis, rotations, n_runs, space_group="P 1", extra_turn=None):
    """A solve result holding the lattice ``basis`` (direct, columns)."""
    UB = np.linalg.inv(basis).T
    U, B = np.linalg.qr(UB)
    sign = np.sign(np.diag(B))
    U, B = U * sign, (B.T * sign).T
    if extra_turn is not None:
        U = extra_turn @ U
    n = len(rotations) // n_runs
    with h5py.File(path, "w") as f:
        f["sample/U"], f["sample/B"] = U, B
        f["sample/space_group"] = space_group
        f["goniometer/R"] = rotations
        f["file_offsets"] = np.arange(n_runs) * n
        f["scan_refinement/band_wavelength"] = np.array(BAND)
        f["scan_refinement/runs"] = np.arange(n_runs)


def test_zonal_error_tells_a_solution_from_a_wrong_one(instrument, lattice, tmp_path):  # noqa: F811
    """The true lattice and rotations: most predicted zone axes are observed,
    within a fraction of a degree.  The same lattice five degrees off: hardly
    any."""
    frames = tmp_path / "laue.h5"
    true = _write_images(frames, instrument, lattice, [(0, 0, 0)] * 2)
    good, bad = tmp_path / "good.h5", tmp_path / "bad.h5"
    _solve_file(good, lattice, true, 2)
    _solve_file(
        bad,
        lattice,
        true,
        2,
        extra_turn=Rotation.from_rotvec(np.radians([3, -3, 2.5])).as_matrix(),
    )
    res = solve_zonal_errors(frames, good, instrument=instrument, d_min=D_MIN)
    assert res["observed"].shape == (2, zonal.ZONES) == res["delta_deg"].shape
    assert res["uvw"].shape == (zonal.ZONES, 3)
    assert res["zone_share"].min() > 0.5
    assert np.nanmax(res["median_deg"]) < 0.25
    assert np.all(np.isnan(res["delta_deg"]) == ~res["observed"])
    assert np.nanmax(res["delta_deg"]) <= zonal.RIM_DEG + 0.2
    assert np.array_equal(res["n_observed"], res["observed"].sum(axis=1))
    assert res["zone_share_all"] == pytest.approx(res["observed"].mean())

    wrong = solve_zonal_errors(frames, bad, instrument=instrument, d_min=D_MIN)
    assert wrong["zone_share"].max() < 0.2
    assert res["zone_share_all"] > 3 * wrong["zone_share_all"]

    # one run only, and the round trip through the solve file
    one = solve_zonal_errors(frames, good, instrument=instrument, d_min=D_MIN, runs=[1])
    assert one["runs"].tolist() == [1]
    assert np.array_equal(one["observed"][0], res["observed"][1])
    write_zonal(good, res)
    write_zonal(good, res)  # replaces
    back = read_zonal(good)
    assert np.allclose(back["zone_share"], res["zone_share"])
    assert np.array_equal(back["observed"], res["observed"])
    assert back["zone_share_all"] == pytest.approx(res["zone_share_all"])
    assert back["zones"] == zonal.ZONES
    assert read_zonal(bad) is None


def test_solution_zones_are_the_indexers_zone_axes(lattice):  # noqa: F811
    UB = np.linalg.inv(lattice).T
    U, B = np.linalg.qr(UB)
    dirs, lengths, uvw = solution_zones(U, B, "P 1", n_zones=12)
    assert np.all(np.diff(lengths) >= -1e-9)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    # each is the direct-lattice vector A.uvw in the sample frame
    assert np.allclose(dirs * lengths[:, None], uvw @ lattice.T, atol=1e-6)
    # a body-centred lattice has zone axes at half the conventional diagonal
    _d, _l, cen = solution_zones(np.eye(3), np.eye(3) / 50.0, "I 2 3", n_zones=8)
    assert np.any(np.all(np.isclose(np.abs(cen), 0.5), axis=1))


def test_calibrated_detectors_applies_and_restores(instrument, tmp_path):  # noqa: F811
    before = copy.deepcopy(beamlines[instrument])
    solve = tmp_path / "solve.h5"
    moved = (np.array(before["5"]["center"]) + [0.01, 0.0, -0.02]).tolist()
    with h5py.File(solve, "w") as f:
        g = f.create_group("detector_calibration/bank_5")
        g["center"], g["uhat"], g["vhat"] = (
            moved,
            before["5"]["uhat"],
            before["5"]["vhat"],
        )
        g["width"], g["height"] = 0.121, 0.119
        f.create_group("detector_calibration/bank_999")["center"] = [0.0, 0.0, 1.0]
    with calibrated_detectors(instrument, solve):
        assert beamlines[instrument]["5"]["center"] == pytest.approx(moved)
        assert beamlines[instrument]["5"]["width"] == 0.121
        assert beamlines[instrument]["6"] == before["6"]
    assert beamlines[instrument] == before
    plain = tmp_path / "plain.h5"
    with h5py.File(plain, "w") as f:
        f["sample/a"] = 1.0
    with calibrated_detectors(instrument, plain):
        assert beamlines[instrument] == before


def test_solve_stamps_the_zonal_error(instrument, lattice, tmp_path, capsys):  # noqa: F811
    from subhkl.scan_refine import _stamp_zonal

    frames = tmp_path / "laue.h5"
    true = _write_images(frames, instrument, lattice, [(0, 0, 0)])
    out = tmp_path / "solve.h5"
    _solve_file(out, lattice, true, 1)
    result = {"status": "converged"}
    _stamp_zonal(frames, out, instrument, result)
    stored = read_zonal(out)
    assert stored is not None and stored["zone_share"].shape == (1,)
    assert result["zone_share"] == pytest.approx(stored["zone_share_all"])
    assert result["zone_share"] > 0.5
    assert result["zonal_error_deg"] < 0.3
    assert "of predicted zone axes observed" in capsys.readouterr().out
    # nothing to work on: no file, or a file without a solution
    _stamp_zonal(frames, tmp_path / "missing.h5", instrument, {})
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w") as f:
        f["sample/a"] = 1.0
    _stamp_zonal(frames, empty, instrument, {})
    assert read_zonal(empty) is None


def _zonal_result():
    return {
        "runs": np.array([0, 2]),
        "zone_share": np.array([0.5, 0.25]),
        "median_deg": np.array([0.21, np.nan]),
        "rms_deg": np.array([0.25, np.nan]),
        "n_observed": np.array([2, 1]),
        "uvw": np.array(
            [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, -1.0, 1.0], [1.0, 1.0, 0.0]]
        ),
        "length": np.array([40.0, 45.0, 60.0, 70.0]),
        "observed": np.array([[True, True, False, False], [False, False, True, False]]),
        "delta_deg": np.array(
            [[0.2, 0.22, np.nan, np.nan], [np.nan, np.nan, 0.4, np.nan]]
        ),
        "significance": np.ones((2, 4)),
        "zone_share_all": 0.375,
        "median_deg_all": 0.22,
    }


def test_viewer_payload_carries_the_zonal_error(tmp_path):
    from subhkl.viz.rainbow_zones import _zonal_payload, _zone_direction_key

    assert _zone_direction_key([0.5, 0.5, 0.5]) == "1,1,1"
    assert _zone_direction_key([0, -1, 1]) == "0,1,-1"
    assert _zone_direction_key([-2, 0, 4]) == "1,0,-2"
    assert _zonal_payload(None) == {"available": False}
    solve = tmp_path / "solve.h5"
    with h5py.File(solve, "w") as f:
        f["sample/a"] = 1.0
    assert _zonal_payload(solve) == {"available": False}
    write_zonal(solve, _zonal_result())
    payload = _zonal_payload(solve)
    json.dumps(payload)  # nothing a browser cannot take (no NaN objects, no arrays)
    assert payload["available"] and payload["n_zones"] == 4
    assert payload["runs"]["0"] == {
        "zone_share": 0.5,
        "median_deg": 0.21,
        "rms_deg": 0.25,
        "n_observed": 2,
        "n_zones": 4,
    }
    assert payload["runs"]["2"]["median_deg"] is None
    assert payload["by_zone"]["1,1,1"] == {"0": 0.22, "2": None}
    assert payload["by_zone"]["0,1,-1"] == {"0": None, "2": 0.4}
    assert "1" not in payload["runs"]


@pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node to run the viewer's script"
)
def test_viewer_shows_zonal_error_and_share_when_solve_stored_them(tmp_path):
    from subhkl.viz.rainbow_zones import _zonal_payload, render_rainbow_html

    solve = tmp_path / "solve.h5"
    with h5py.File(solve, "w") as f:
        f["sample/a"] = 1.0
    write_zonal(solve, _zonal_result())
    html = render_rainbow_html({"zonal": _zonal_payload(solve)})
    js = re.findall(r"<script>([\s\S]*?)</script>", html)[-1]
    fns = []
    for fn in ("setElementTooltip", "syncTopBarTooltips", "zonalForZone", "updateHUD"):
        m = re.search(rf"function {fn}\b[\s\S]*?\n  \}}(?=\n)", js)
        assert m is not None, f"missing viewer function {fn}"
        fns.append(m.group(0))
    script = """
let _uiTipActiveEl = null, _uiTipStashedEls = [], _uiTipVisible = false;
const uiHoverTooltip = null;
const els = {};
globalThis.document = {
  getElementById: (id) => (els[id] = els[id] || { textContent: "", title: "", dataset: {}, options: [], selectedIndex: 0 }),
  querySelector: () => null,
};
const DATA = { frames: [{}, {}, {}], frame_index: 0, zonal: ZONAL };
const state = { peakSource: "predicted", lamMin: 3.0, lamMax: 4.3, dMin: 2.0, activeZones: new Set([1]),
                maxZoneOrder: 1, showZoneArcs: true, heatmapStyle: "magma", showStereo: true };
const PEAKS = [{ indexed: true, peak_source: "predicted", angular_error_deg: 0.08, has_angular_error: true, zone_ids: [1] }];
function isPeakVisible() { return true; }
function isPeakCapturedByActiveZone(p) { return (p.zone_ids || []).length > 0; }
function drawHistogram() {}
function fitHorizontalBars() {}
FUNCTIONS
const out = {};
for (const f of [0, 2, 1]) {
  DATA.frame_index = f;
  updateHUD();
  out["run" + f] = { text: els["val-rms"].textContent, tip: els["hud-rms-pill"].title || els["hud-rms-pill"].dataset.uiTip || "" };
}
DATA.frame_index = 0;
out.zones = [[1, 0, 0], [2, 2, 2], [0, 1, -1], [-1, -1, 0], [3, 1, 0]].map(uvw => zonalForZone({ uvw }));
DATA.zonal = { available: false };
out.none = zonalForZone({ uvw: [1, 0, 0] });
console.log(JSON.stringify(out));
""".replace("ZONAL", json.dumps(_zonal_payload(solve))).replace(
        "FUNCTIONS", "\n".join(fns)
    )
    res = json.loads(
        subprocess.run(
            ["node", "-e", script], check=True, capture_output=True, text=True
        ).stdout
    )
    # the run's zonal error and share take the place of the spot-centroid RMS
    assert res["run0"]["text"] == "0.21° · 50%"
    assert "2 of 4 predicted zone axes observed" in res["run0"]["tip"]
    assert "no spot centroids" in res["run0"]["tip"]
    assert res["run2"]["text"] == "— · 25%"
    # a run the solve did not cover falls back to the spot centroids
    assert res["run1"]["text"] == "0.080°"
    assert "matched detector spots" in res["run1"]["tip"]
    assert res["zones"][0] == {"observed": True, "delta_deg": 0.2}
    assert res["zones"][1] == {
        "observed": True,
        "delta_deg": 0.22,
    }  # [222] is the [111] axis
    assert res["zones"][2] == {"observed": False, "delta_deg": None}
    assert res["zones"][3] == {
        "observed": False,
        "delta_deg": None,
    }  # [-1 -1 0] is [1 1 0]
    assert res["zones"][4] is None and res["none"] is None


def test_symmetry_dialog_reads_the_fields_the_candidates_carry():
    """The "Detect SG" table shows forbidden and tested node counts and the
    worst class from the names ``space_group_candidates`` returns."""
    from subhkl.search.space_group import NodeCounts, space_group_candidates
    from subhkl.viz.rainbow_zones import render_rainbow_html

    rng = np.random.default_rng(3)
    hmax = np.array([6, 6, 6])
    shape = tuple(2 * hmax + 1)
    nodes = NodeCounts(
        hmax,
        rng.uniform(50.0, 100.0, shape),
        np.full(shape, 5.0),
        np.ones(shape, bool),
        np.diag([30.0, 30.0, 30.0]),
        4.0,
        10_000,
    )
    row = space_group_candidates(nodes, laue="m-3", sohncke=True)[0]
    html = render_rainbow_html({})
    for name in (
        "forbidden_nodes",
        "tested_nodes",
        "untestable_nodes",
        "worst_class_fraction",
    ):
        assert name in row
        assert f"c.{name}" in html
    assert "Forbidden / Tested" in html
    # detection no longer makes the page wait for a payload it does not use
    assert "doc.payload" in html  # apply uses the payload it is given


@pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node to run the viewer's script"
)
def test_symmetry_dialog_shows_that_it_is_working():
    """Detecting and applying take seconds: while either runs the dialog
    says so, dims its results, and its buttons do not start a second
    request; afterwards everything is restored."""
    from subhkl.viz.rainbow_zones import render_rainbow_html

    js = re.findall(r"<script>([\s\S]*?)</script>", render_rainbow_html({}))[-1]
    fns = []
    for fn in (
        "setSymmetryBusy",
        "runSymmetryDetection",
        "applyDetectedSpaceGroup",
        "openSymmetryModal",
    ):
        m = re.search(rf"function {fn}\b[\s\S]*?\n  \}}(?=\n)", js)
        assert m is not None, f"missing viewer function {fn}"
        fns.append(("async " if f"async function {fn}" in js else "") + m.group(0))
    script = r"""
const els = {};
function el(id) {
  if (!els[id]) {
    const kids = [];
    els[id] = { id, style: {}, textContent: "", innerHTML: "", disabled: false, _kids: kids,
      querySelectorAll: () => kids,
      parentNode: { insertBefore: (n) => { els[n.id] = n; } } };
  }
  return els[id];
}
globalThis.document = { getElementById: (id) => els[id] || (id === "sym-busy-line" ? null : el(id)),
                        createElement: () => ({ style: {}, textContent: "" }) };
const applyBtn = { textContent: "Apply I a -3 d", disabled: false, style: {} };
el("sym-cands-tbody")._kids.push(applyBtn);
el("sym-ops-tbody");
el("sym-warnings-box");
const btnSymRun = { textContent: "Run Symmetry Test", disabled: false, style: {} };
const btnDetectSymmetry = { disabled: false, style: {} };
const chkSymSohncke = { checked: false, disabled: false };
const inpSymDmin = { value: "1.5" };
const modalSymmetry = { style: { display: "none" } };
const state = { dMin: 1.5, selectedFrameIndex: 0 };
const DATA = {};
const log = [];
let symBusyTimer = null;
function renderSymmetryReportModal(r) { log.push("render:" + (r ? r.point_group : "empty")); }
function syncBlindModeUI() {}
function applyUnitCellSymmetryConstraints() {}
function recomputeBoundsAndReload() { log.push("reload"); }
function getRenderBinningQuery() { return ""; }
function escTxt(t) { return String(t); }
function setStatusLine(tag) { log.push(tag); }
let pending = [];
globalThis.fetch = (url) => new Promise(resolve => pending.push({ url, resolve }));
const answer = (doc) => pending.shift().resolve({ ok: true, json: async () => doc });
const tick = () => new Promise(r => setImmediate(r));
const snap = () => ({
  busy: Boolean(state.symmetryBusy),
  line: els["sym-busy-line"] ? els["sym-busy-line"].style.display + "|" + els["sym-busy-line"].textContent : null,
  run: btnSymRun.disabled, runText: btnSymRun.textContent,
  toolbarDisabled: btnDetectSymmetry.disabled, toolbarOpacity: btnDetectSymmetry.style.opacity || "",
  apply: applyBtn.disabled, applyText: applyBtn.textContent,
  dim: els["sym-cands-tbody"].style.opacity || "", modal: modalSymmetry.style.display, requests: pending.length,
});
FUNCTIONS
(async () => {
  const out = {};
  openSymmetryModal();                       // first opening: the test starts
  await tick();
  out.detecting = snap();
  openSymmetryModal(); runSymmetryDetection(); // pressed again while it runs
  await tick();
  out.pressedAgain = snap();
  answer({ status: "ok", point_group: "432" });
  await tick(); await tick();
  out.detected = snap();
  openSymmetryModal();                       // a report is at hand: nothing runs
  await tick();
  out.reopened = snap();
  applyDetectedSpaceGroup("I a -3 d", applyBtn);
  await tick();
  out.applying = snap();
  applyDetectedSpaceGroup("I 4 3 2", applyBtn); // a second press does nothing
  await tick();
  out.applyingAgain = snap();
  answer({ status: "ok", space_group: "I a -3 d", payload: { a: 1 } });
  await tick(); await tick();
  out.applied = snap();
  out.log = log;
  console.log(JSON.stringify(out));
  process.exit(0);
})();
""".replace("FUNCTIONS", "\n".join(fns))
    res = json.loads(
        subprocess.run(
            ["node", "-e", script], check=True, capture_output=True, text=True
        ).stdout
    )
    d = res["detecting"]
    assert d["busy"] and d["modal"] == "flex" and d["requests"] == 1
    assert (
        d["line"].startswith("block|")
        and "first run can take up to a minute" in d["line"]
    )
    assert d["run"] and d["runText"] == "Testing…" and d["apply"] and d["dim"] == "0.45"
    # the toolbar button is dimmed but still opens the dialog
    assert d["toolbarOpacity"] == "0.55" and not d["toolbarDisabled"]
    assert res["pressedAgain"]["requests"] == 1  # no second request behind the first
    done = res["detected"]
    assert not done["busy"] and done["line"].startswith("none|") and not done["run"]
    assert (
        done["runText"] == "Run Symmetry Test"
        and done["dim"] == ""
        and done["toolbarOpacity"] == ""
    )
    assert res["reopened"]["requests"] == 0  # the report at hand is shown
    a = res["applying"]
    assert (
        a["busy"]
        and a["applyText"] == "Applying I a -3 d…"
        and a["apply"]
        and a["requests"] == 1
    )
    assert "Applying I a -3 d" in a["line"] and a["modal"] == "flex"
    assert (
        res["applyingAgain"]["requests"] == 1
        and res["applyingAgain"]["applyText"] == "Applying I a -3 d…"
    )
    end = res["applied"]
    assert not end["busy"] and end["applyText"] == "Apply I a -3 d" and not end["apply"]
    assert end["modal"] == "none"  # closed only once the view was rebuilt
    log = res["log"]
    assert (
        log.index("[APPLYING SPACE GROUP]")
        < log.index("reload")
        < log.index("[SPACE GROUP APPLIED]")
    )
    assert log.count("render:432") == 2 and log.count("reload") == 1
