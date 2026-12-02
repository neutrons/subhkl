"""A small cell with pseudo-symmetry (garnet): the lattice, the point group
and the space group are decided by what is absent, with few reflections."""

import numpy as np

from subhkl.search.blind_cell import (
    cell_of,
    describe_lattice,
    finest_lattice,
    node_excess,
    reduce_basis,
)
from subhkl.search.space_group import (
    LaueResult,
    NodeCounts,
    Observations,
    contradictions,
    laue_class_presence,
    space_group_candidates,
)

A_CUBIC = 12.0


def _density(allowed, weight, n=160, q_max=0.34):
    """Excess counts on a reciprocal grid at the nodes of a cubic cell of
    edge ``A_CUBIC`` that ``allowed(h, k, l)`` keeps."""
    grid = np.zeros((n, n, n), dtype=np.float32)
    dq = 2.0 * q_max / n
    r = range(-4, 5)
    for h in r:
        for k in r:
            for l in r:
                q = np.array([h, k, l]) / A_CUBIC
                if (h, k, l) == (0, 0, 0) or np.linalg.norm(q) > 0.95 * q_max:
                    continue
                if allowed(h, k, l):
                    i = np.rint((q + q_max) / dq - 0.5).astype(int)
                    grid[tuple(i)] += weight(h, k, l)
    return grid, q_max


def test_centring_is_found_by_extinction_and_a_pseudo_translation_is_not():
    """Body-centred, with a sublattice of heavy atoms of half the edge: the
    reflections with odd indices are weak but there.  From the conventional
    cell the body centring is found (its forbidden reflections are empty),
    the half cell is not (its forbidden reflections are merely weak)."""

    def body_centred(h, k, l):
        return (h + k + l) % 2 == 0

    def weight(h, k, l):
        return 100.0 if (h % 2, k % 2, l % 2) == (0, 0, 0) else 8.0

    density, q_max = _density(body_centred, weight)
    cubic = np.eye(3) * A_CUBIC
    hkl, excess = node_excess(cubic, density, q_max)
    assert (excess[hkl.sum(axis=1) % 2 == 1] == 0).all()
    assert (excess[hkl.sum(axis=1) % 2 == 0] > 0).all()

    basis, index, shares = finest_lattice(cubic, density, q_max)
    assert index == 2 and shares == [0.0]
    info = describe_lattice(basis)
    assert info["centring"] == "I"
    assert np.allclose(info["conventional_cell"][:3], A_CUBIC, atol=1e-6)
    assert np.allclose(
        sorted(cell_of(reduce_basis(basis))[:3]), A_CUBIC * np.sqrt(3) / 2
    )

    # already the lattice: nothing inside the cell, and the basis is untouched
    again, index, shares = finest_lattice(basis, density, q_max)
    assert index == 1 and shares == [] and again is not None
    assert np.array_equal(again, basis)
    # a doubled axis on top of the centring is undone as well
    doubled = cubic.copy()
    doubled[:, 2] *= 2.0
    basis2, index2, _ = finest_lattice(doubled, density, q_max)
    assert index2 == 4
    assert describe_lattice(basis2)["centring"] == "I"


def test_centring_needs_enough_reflections_to_be_believed():
    """Three reflections that happen to be allowed by a centring prove
    nothing: the basis is left alone."""

    def few(h, k, l):
        return (h, k, l) in {(2, 0, 0), (1, 1, 0), (0, 2, 2)}

    density, q_max = _density(few, lambda *_: 50.0)
    cubic = np.eye(3) * A_CUBIC
    basis, index, _ = finest_lattice(cubic, density, q_max)
    assert index == 1 and np.array_equal(basis, cubic)

    def primitive(h, k, l):
        return True

    density, q_max = _density(primitive, lambda *_: 50.0)
    assert finest_lattice(cubic, density, q_max)[1] == 1


def _observations(rng, n_reflections, repeats, symmetric):
    """A crystal with (or without) a 2-fold about c, every reflection and
    its mate measured ``repeats`` times at arbitrary wavelengths."""
    two_fold = np.diag([-1, -1, 1])
    hkl, inten, group = [], [], []
    seen = set()
    while len(seen) < n_reflections:
        h = tuple(int(v) for v in rng.integers(-6, 7, 3))
        if h[0] == 0 and h[1] == 0 or h in seen or tuple(two_fold @ h) in seen:
            continue
        seen.add(h)
        # intensities span two and a half decades, as real ones do
        strong = 10.0 ** rng.uniform(1.5, 4.0)
        mate = strong if symmetric else 10.0 ** rng.uniform(1.5, 4.0)
        for rep in range(repeats):
            for idx, value in ((h, strong), (tuple(two_fold @ h), mate)):
                hkl.append(idx)
                inten.append(value * rng.uniform(0.7, 1.4))  # spectrum, exposure
                group.append(len(group))
    inten = np.array(inten)
    sigma = np.sqrt(inten) + 5.0
    n = len(inten)
    return Observations(
        np.array(hkl),
        inten,
        sigma,
        rng.uniform(2.0, 4.0, n),
        np.full(n, 2.0),
        np.array(group),
        match=None,
    )


def test_presence_test_decides_with_few_reflections_but_not_with_few_distinct_ones():
    rng = np.random.default_rng(41)
    two_fold = np.diag([-1, -1, 1])
    other = np.diag([1, -1, -1])  # not a symmetry of these intensities
    ops = [np.eye(3, dtype=int), two_fold, other]

    yes = laue_class_presence(_observations(rng, 30, 4, True), ops, min_pairs=20)
    row = {tuple(r["matrix"].ravel()): r for r in yes.rows}
    assert row[tuple(two_fold.ravel())]["verdict"] == "symmetry"
    assert row[tuple(two_fold.ravel())]["reflections"] >= 25
    assert row[tuple(two_fold.ravel())]["pairs"] < 1000
    assert yes.point_group == "2"

    no = laue_class_presence(_observations(rng, 40, 4, False), ops, min_pairs=20)
    row = {tuple(r["matrix"].ravel()): r for r in no.rows}
    assert row[tuple(two_fold.ravel())]["verdict"] == "not a symmetry"
    assert no.point_group == "1"

    # the same many pairs from three reflections only: no verdict
    thin = laue_class_presence(_observations(rng, 3, 40, True), ops, min_pairs=20)
    row = {tuple(r["matrix"].ravel()): r for r in thin.rows}
    assert row[tuple(two_fold.ravel())]["pairs"] > 100  # a verdict, by pair count alone
    assert row[tuple(two_fold.ravel())]["reflections"] <= 6
    assert row[tuple(two_fold.ravel())]["verdict"] == "too few pairs"


def _rows(verdicts):
    mats = [np.diag(d) for d in ((-1, -1, 1), (1, -1, -1), (-1, 1, -1))]
    return [
        {
            "name": f"op {k}",
            "matrix": m,
            "verdict": v,
            "pairs": 10,
            "strong": 10,
            "spread": 0.0,
        }
        for k, (m, v) in enumerate(zip(mats, verdicts))
    ]


def _result(verdicts):
    return LaueResult(
        rows=_rows(verdicts),
        same=0.0,
        unrelated=0.5,
        cut=0.25,
        rotations=[],
        point_group="?",
        laue="?",
        symmorphic="?",
        conflicts=[],
    )


def test_two_symmetry_tests_disagree_only_on_opposite_verdicts():
    first = _result(["symmetry", "symmetry", "not a symmetry"])
    silent = _result(["too few pairs", "symmetry (implied)", "too few pairs"])
    assert contradictions(first, silent) == ([], 0)
    agrees = _result(["symmetry", "too few pairs", "not a symmetry"])
    assert contradictions(first, agrees) == ([], 2)
    disputes = _result(["not a symmetry", "symmetry", "symmetry"])
    assert contradictions(first, disputes) == (["op 0", "op 2"], 3)


def test_candidates_are_limited_to_the_lattice_found():
    """Body-centred nodes with a weak class that an F-centred group would
    forbid: without the lattice, the F group passes as most restrictive;
    with it, only I groups are considered."""
    rng = np.random.default_rng(7)
    hmax = np.array([6, 6, 6])
    shape = tuple(2 * hmax + 1)
    idx = np.stack(np.meshgrid(*[np.arange(-6, 7)] * 3, indexing="ij"), -1)
    even_sum = idx.sum(axis=-1) % 2 == 0
    all_same_parity = (idx % 2 == idx[..., :1] % 2).all(axis=-1)
    net = np.where(even_sum, np.where(all_same_parity, 100.0, 6.0), 0.0)
    net = net * rng.uniform(0.9, 1.1, shape)
    nodes = NodeCounts(
        hmax,
        net,
        np.full(shape, 2.0),
        np.ones(shape, bool),
        np.eye(3) * A_CUBIC,
        2.0,
        1,
    )
    nodes.covered[tuple(hmax)] = False

    free = space_group_candidates(nodes, laue="m-3m", rel_res=0.0)
    names = [n for r in free if r["consistent"] for n in r["space_groups"]]
    assert any(n.startswith("F ") for n in names)  # weak enough to pass as absent
    assert any(n.startswith("P ") for n in names)

    held = space_group_candidates(nodes, laue="m-3m", rel_res=0.0, centring="I")
    names = [n for r in held for n in r["space_groups"]]
    assert names and all(n.startswith("I ") for n in names)
    best = next(r for r in held if r["consistent"])
    assert all(n.startswith("I ") for n in best["space_groups"])
    # a centring that is not a known letter restricts nothing
    assert len(
        space_group_candidates(nodes, laue="m-3m", rel_res=0.0, centring="R(reverse)")
    ) == len(free)
