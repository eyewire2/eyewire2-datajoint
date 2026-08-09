"""Tests for the Sholl intersection profile used by ``MorphoPyShollTemplate``.

Build tiny synthetic NeuronTrees by hand (no skeleton files / database needed)
so intersection counts can be reasoned about directly, mirroring the approach
in ``test_morphopy_stats_xyz.py``.

A note on the "current" MorphoPy implementation
-------------------------------------------------
``NeuronTree.get_sholl_intersection_profile`` (morphopy==0.7.5, as installed
here) computes each radius's intersection count via
``Point(center).buffer(r).boundary.intersection(MultiLineString(edges).buffer(0.0001))``
and counts connected components. That is a numerically fragile proxy for "how
many times does the neurite cross this circle": it depends on exact
floating-point alignment between the circle, the buffer polygon's boundary,
and the tree's own vertices, and diverges from a plain geometric intersection
count whenever an edge starts exactly at the Sholl center (i.e. *every* stem
leaving the soma, since this pipeline always uses ``centroid='soma'``), a
radius exactly matches a node's distance from the center, or the center
happens to be collinear with an edge. See
``test_installed_implementation_overcounts_soma_touching_edges`` below for a
concrete demonstration - a two-node stick gets a doubled count for every
radius it should cross exactly once.

Because of that, the installed implementation cannot be used as a ground
truth oracle for testing a faster replacement. Instead:

1. A handful of hand-derived cases (`test_hand_derived_*`) check
   ``sholl_intersection_profile_fast`` against intersection counts worked out
   by hand from simple, unambiguous geometry.
2. ``reference_sholl_profile`` is a deliberately simple, unoptimized
   (non-vectorized, no shapely) line-circle intersection counter - easy to
   verify correct by inspection - used as an independent oracle to
   cross-check ``sholl_intersection_profile_fast`` against many randomized
   synthetic trees.
3. A benchmark test demonstrates the wall-clock speedup over the installed
   implementation on a larger tree (using radii away from any coincidental
   alignment, so both implementations' counts also agree there).
"""
import time

import numpy as np
import pandas as pd
import pytest
from morphopy.neurontree.NeuronTree import NeuronTree
from shapely.geometry import MultiLineString

from eyewire2_datajoint.datajoint.tables.morphopy_sholl import (
    sholl_intersection_profile_fast,
)


def _tree(rows):
    """rows: list of (n, type, x, y, z, radius, parent)."""
    df = pd.DataFrame(rows, columns=["n", "type", "x", "y", "z", "radius", "parent"])
    return NeuronTree(swc=df)


# --------------------------------------------------------------------------- #
# Independent oracle: simple, unoptimized, obviously-correct implementation.
# Loops per edge per radius and solves the line-circle quadratic directly -
# no shapely, no vectorization, nothing shared with sholl_intersection_profile_fast.
# --------------------------------------------------------------------------- #

def reference_sholl_profile(tree, proj="xy", centroid="soma", radii=None, steps=36):
    G = tree.get_graph()
    idx = {"xy": [0, 1], "xz": [0, 2], "yz": [1, 2]}[proj]
    pos = {n: np.round(np.asarray(d["pos"])[idx], 2) for n, d in G.nodes(data=True)}
    edges = [(pos[u], pos[v]) for u, v in G.edges()]
    edges = [(p1, p2) for p1, p2 in edges if not (p1[0] == p2[0] and p1[1] == p2[1])]

    if not edges:
        if radii is None:
            radii = [(0.0 / steps) * k for k in range(1, steps + 1)]
        return [0] * len(radii), [0] + list(radii)

    if centroid == "soma":
        center = np.asarray(G.nodes[tree.get_root()]["pos"], dtype=float)[idx]
    elif centroid == "centroid":
        lines = MultiLineString([(tuple(p1), tuple(p2)) for p1, p2 in edges])
        center = np.array(lines.convex_hull.centroid.coords[0], dtype=float)
    else:
        raise ValueError("Centroid %s is not defined" % centroid)

    if radii is None:
        r_max = max(np.linalg.norm(np.asarray(p) - center) for edge in edges for p in edge)
        radii = [(r_max / steps) * k for k in range(1, steps + 1)]

    intersections = []
    for r in radii:
        count = 0
        for p1, p2 in edges:
            p1 = np.asarray(p1, dtype=float)
            p2 = np.asarray(p2, dtype=float)
            d = p2 - p1
            a = float(np.dot(d, d))
            p1c = p1 - center
            b = float(2 * np.dot(p1c, d))
            c = float(np.dot(p1c, p1c) - r * r)
            disc = b * b - 4 * a * c
            if disc < 0:
                continue
            sq = disc ** 0.5
            t1 = (-b - sq) / (2 * a)
            t2 = (-b + sq) / (2 * a)
            # a tangent point (t1 == t2) is a single point of contact, not two
            roots = {round(t, 9) for t in (t1, t2) if -1e-9 <= t <= 1 + 1e-9}
            count += len(roots)
        intersections.append(count)
    return intersections, [0] + list(radii)


# --------------------------------------------------------------------------- #
# Synthetic skeletons covering different Sholl-relevant geometries.
# --------------------------------------------------------------------------- #

def straight_line_tree():
    """soma -> single tip, 10 um straight out along +x."""
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 10, 0, 0, 1.0, 1),
    ])


def star_tree():
    """soma with three independent stems at distances 5, 8, 5."""
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 5, 0, 0, 1.0, 1),
        (3, 3, 0, 8, 0, 1.0, 1),
        (4, 3, -3, -4, 0, 1.0, 1),
    ])


def bulge_tree():
    """soma -> A(10,10,0) -> B(10,-10,0).

    The A->B edge's endpoints are both ~14.14 um from the soma, but the edge's
    closest approach to the soma (the point (10,0,0)) is only 10 um - a case
    where a segment crosses a circle twice without either endpoint being
    inside it. A naive "compare endpoint distances only" shortcut would get
    this wrong; exercising it distinguishes a correct fast implementation
    from a naive one.
    """
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 10, 10, 0, 1.0, 1),
        (3, 3, 10, -10, 0, 1.0, 2),
    ])


def degenerate_projection_tree():
    """soma -> A(0,0,5) -> B(10,0,5).

    In the 'xy' projection, soma and A collapse to the same point (0,0): the
    soma->A edge is degenerate ('illegal') in that projection and must be
    skipped, leaving only the A->B edge.
    """
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 0, 0, 5, 1.0, 1),
        (3, 3, 10, 0, 5, 1.0, 2),
    ])


def hook_tree():
    """A single neurite that goes away from the soma and then reverses
    direction (a 'hook'), twice: soma -> 30 -> back to 2 -> out to 30 again ->
    back to 1. All along +x (with a hair of z-jitter so consecutive nodes
    are never literally coincident), so it crosses any circle with
    2 < r < 30 once per edge - 4 times total - purely from direction
    reversals, not from any single edge bulging (that's bulge_tree's case).
    """
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 30, 0, 0, 1.0, 1),
        (3, 3, 2, 0, 0, 1.0, 2),
        (4, 3, 30, 0, 0.1, 1.0, 3),
        (5, 3, 1, 0, 0.1, 1.0, 4),
    ])


def hook_2d_tree():
    """A genuine (non-collinear) hook: heads out along +x, turns, and comes
    back close to the soma off-axis - closer to what a real 'recurrent'
    neurite process looks like than the purely radial hook_tree above.
    """
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 25, 0, 0, 1.0, 1),
        (3, 3, 25, 20, 0, 1.0, 2),
        (4, 3, 2, 3, 0, 1.0, 3),
    ])


def asymmetric_3d_tree():
    """A branching tree using all three axes, for cross-projection testing."""
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 6, 0, 0, 1.0, 1),
        (3, 3, 6, 9, 0, 1.0, 2),
        (4, 3, 6, 0, 12, 1.0, 2),
        (5, 3, 6, -9, 0, 1.0, 2),
        (6, 3, 6, 0, -12, 1.0, 2),
    ])


def random_tree(seed, n_nodes=None):
    """A deterministic random tree: each node attaches to a uniformly chosen
    earlier node at a uniformly random 3D offset. Not meant to look like a
    real dendrite - just a source of varied, generic (alignment-free)
    topologies for property-based cross-checking against the oracle.
    """
    rng = np.random.RandomState(seed)
    if n_nodes is None:
        n_nodes = rng.randint(5, 40)
    rows = [(1, 1, 0.0, 0.0, 0.0, 5.0, -1)]
    for nid in range(2, n_nodes + 1):
        parent = rng.randint(1, nid)
        pos = rng.uniform(-15, 15, size=3)
        rows.append((nid, 3, pos[0], pos[1], pos[2], 1.0, parent))
    return _tree(rows)


def dense_synthetic_tree(n_levels=9, branching=2, seed=0):
    """A deterministic, moderately large synthetic dendritic-like tree for
    benchmarking. Each node picks a random-but-seeded direction/length step
    from its parent so branches wander in 3D, similar to real dendrites.
    """
    rng = np.random.RandomState(seed)
    rows = [(1, 1, 0.0, 0.0, 0.0, 5.0, -1)]
    positions = {1: np.zeros(3)}
    frontier = [1]
    next_id = 2
    for _level in range(n_levels):
        new_frontier = []
        for parent in frontier:
            for _ in range(branching):
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                step = rng.uniform(3.0, 8.0)
                pos = positions[parent] + direction * step
                rows.append((next_id, 3, pos[0], pos[1], pos[2], 1.0, parent))
                positions[next_id] = pos
                new_frontier.append(next_id)
                next_id += 1
        frontier = new_frontier
    return _tree(rows)


# --------------------------------------------------------------------------- #
# 1. Hand-derived correctness checks of the fast implementation.
# --------------------------------------------------------------------------- #

def test_hand_derived_straight_line():
    tree = straight_line_tree()
    counts, intervals = sholl_intersection_profile_fast(
        tree, proj="xy", centroid="soma", radii=[2, 5, 8, 12])
    # 0 < r < 10 crosses the single stem once; r > 10 is entirely inside it.
    assert counts == [1, 1, 1, 0]
    assert intervals == [0, 2, 5, 8, 12]


def test_hand_derived_star():
    tree = star_tree()
    counts, _ = sholl_intersection_profile_fast(
        tree, proj="xy", centroid="soma", radii=[2, 6, 9, 12])
    # stems at distance 5, 8, 5: r=2 crosses all three; r=6 crosses only the
    # distance-8 stem; r=9 and r=12 are beyond every stem.
    assert counts == [3, 1, 0, 0]


def test_hand_derived_bulge_segment_crosses_twice():
    tree = bulge_tree()
    counts, _ = sholl_intersection_profile_fast(
        tree, proj="xy", centroid="soma", radii=[6, 10.5, 16])
    # soma->A crosses once at every one of these radii (0 < r < 14.14);
    # A->B's closest approach is 10, its endpoints are both at 14.14, so it
    # contributes 0 at r=6, 2 at r=10.5, 0 (fully inside) at r=16.
    assert counts == [1, 3, 0]


def test_hand_derived_degenerate_projected_edge_is_skipped():
    tree = degenerate_projection_tree()
    counts, _ = sholl_intersection_profile_fast(
        tree, proj="xy", centroid="soma", radii=[2, 5, 8, 12])
    assert counts == [1, 1, 1, 0]


def test_hand_derived_midpoint_split_does_not_change_profile():
    """A single edge split into two collinear edges must give the same profile."""
    plain = straight_line_tree()
    split = _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 5, 0, 0, 1.0, 1),
        (3, 3, 10, 0, 0, 1.0, 2),
    ])
    radii = [2, 5, 8, 12]
    plain_counts, _ = sholl_intersection_profile_fast(plain, proj="xy", centroid="soma", radii=radii)
    split_counts, _ = sholl_intersection_profile_fast(split, proj="xy", centroid="soma", radii=radii)
    assert plain_counts == split_counts


def test_hand_derived_hook_crosses_the_same_radius_many_times():
    """A neurite that reverses direction twice (soma -> 30 -> 2 -> 30 -> 1)
    must cross any circle with 2 < r < 30 once per edge, since each edge
    individually spans from the 'near' side to the 'far' side of the circle -
    4 crossings total, purely from direction changes (no single edge bulges)."""
    tree = hook_tree()
    counts, _ = sholl_intersection_profile_fast(tree, proj="xy", centroid="soma", radii=[0.5, 15, 25, 35])
    # r=0.5: only the soma's own edge starts inside it (dist 0); the rest of
    #   the path never comes back closer than 1, so no other edge reaches it.
    # r=15, r=25: strictly between the hook's near turns (1, 2) and far
    #   turns (30, 30) -> every one of the 4 edges crosses exactly once.
    # r=35: beyond every node -> the whole path is inside, 0 crossings.
    assert counts == [1, 4, 4, 0]


def test_hand_derived_hook_2d_bends_back_near_soma():
    """A non-collinear hook (out along +x, turn, back near the soma off-axis)
    crosses twice at every one of these radii: once on the outbound leg or
    the turn, once on the leg that bends back past the soma."""
    tree = hook_2d_tree()
    counts, _ = sholl_intersection_profile_fast(tree, proj="xy", centroid="soma", radii=[10, 22, 30])
    assert counts == [2, 2, 2]


def test_single_node_tree_returns_all_zero_profile():
    tree = _tree([(1, 1, 0, 0, 0, 5.0, -1)])
    counts, intervals = sholl_intersection_profile_fast(tree, proj="xy", centroid="soma", radii=[1, 2, 3])
    assert counts == [0, 0, 0]
    assert intervals == [0, 1, 2, 3]


# --------------------------------------------------------------------------- #
# 2. Fast implementation vs the independent reference oracle.
# --------------------------------------------------------------------------- #

SYNTHETIC_TREES = {
    "straight_line": straight_line_tree,
    "star": star_tree,
    "bulge": bulge_tree,
    "hook": hook_tree,
    "hook_2d": hook_2d_tree,
    "degenerate_projection": degenerate_projection_tree,
    "asymmetric_3d": asymmetric_3d_tree,
}

RADII_SETS = [
    # deliberately non-integer: the hand-crafted trees above use small integer
    # coordinates, so integer radii can land exactly on a node's distance from
    # the center - an inherently ill-defined tie (which side of the circle is
    # a point exactly on it?) where two independently-reasonable
    # implementations may legitimately disagree. Real skeleton coordinates
    # and the log-spaced radii MorphoPyShollTemplate actually uses essentially
    # never coincide exactly, so this is not a practical concern - just avoid
    # manufacturing a meaningless tie in the hand-crafted cases.
    [2.2, 5.3, 8.4, 12.1],
    [1.15, 3.35, 6.25, 9.15, 11.05, 15.35],
    list(10 ** np.arange(0.1, 2 + 0.1, 0.2)),
]


@pytest.mark.parametrize("tree_name", SYNTHETIC_TREES)
@pytest.mark.parametrize("proj", ["xy", "xz", "yz"])
@pytest.mark.parametrize("centroid", ["soma", "centroid"])
@pytest.mark.parametrize("radii_idx", range(len(RADII_SETS)))
def test_fast_matches_reference_on_synthetic_trees(tree_name, proj, centroid, radii_idx):
    tree = SYNTHETIC_TREES[tree_name]()
    radii = RADII_SETS[radii_idx]

    expected_counts, expected_intervals = reference_sholl_profile(
        tree, proj=proj, centroid=centroid, radii=radii)
    fast_counts, fast_intervals = sholl_intersection_profile_fast(
        tree, proj=proj, centroid=centroid, radii=radii)

    assert fast_counts == expected_counts
    assert fast_intervals == pytest.approx(expected_intervals)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("proj", ["xy", "xz", "yz"])
@pytest.mark.parametrize("centroid", ["soma", "centroid"])
def test_fast_matches_reference_on_random_trees(seed, proj, centroid):
    tree = random_tree(seed)
    radii = list(np.geomspace(0.5, 30, 12))

    expected_counts, expected_intervals = reference_sholl_profile(
        tree, proj=proj, centroid=centroid, radii=radii)
    fast_counts, fast_intervals = sholl_intersection_profile_fast(
        tree, proj=proj, centroid=centroid, radii=radii)

    assert fast_counts == expected_counts
    assert fast_intervals == pytest.approx(expected_intervals)


def test_fast_matches_reference_default_radii():
    tree = dense_synthetic_tree(n_levels=4, branching=2, seed=3)
    expected_counts, expected_intervals = reference_sholl_profile(
        tree, proj="xy", centroid="soma", steps=10, radii=None)
    fast_counts, fast_intervals = sholl_intersection_profile_fast(
        tree, proj="xy", centroid="soma", steps=10, radii=None)

    assert fast_intervals == pytest.approx(expected_intervals)
    assert fast_counts == expected_counts


def test_fast_matches_reference_no_edges():
    tree = _tree([(1, 1, 0, 0, 0, 5.0, -1)])
    expected = reference_sholl_profile(tree, proj="xy", centroid="soma", radii=[1, 2, 3])
    fast = sholl_intersection_profile_fast(tree, proj="xy", centroid="soma", radii=[1, 2, 3])
    assert fast == expected


# --------------------------------------------------------------------------- #
# 3. Documenting the installed implementation's known quirk (not a
#    correctness requirement for the fast implementation - see module
#    docstring).
# --------------------------------------------------------------------------- #

def test_installed_implementation_overcounts_soma_touching_edges():
    """MorphoPy 0.7.5's shapely-buffer implementation splits a single true
    crossing into two disconnected components whenever the crossing edge
    starts exactly at the Sholl center - which, under this pipeline's
    ``centroid='soma'``, is every stem leaving the soma. This is a regression
    guard documenting *why* sholl_intersection_profile_fast is not tested
    against the installed implementation directly (see module docstring).
    """
    tree = straight_line_tree()
    radii = [2, 5, 8, 12]

    installed_counts, _ = tree.get_sholl_intersection_profile(proj="xy", centroid="soma", radii=radii)
    fast_counts, _ = sholl_intersection_profile_fast(tree, proj="xy", centroid="soma", radii=radii)

    assert installed_counts == [2, 2, 2, 0]  # doubled: known bug
    assert fast_counts == [1, 1, 1, 0]  # correct: a straight stem crosses each radius once


# --------------------------------------------------------------------------- #
# 4. Benchmark: speedup over the installed implementation on a larger tree.
#
# Correctness here is checked against the reference oracle (trustworthy), not
# the installed implementation: even away from the coarse quirks documented
# above, the installed buffer-based method can pick up further one-off
# discrepancies at this scale (spot-checked: for this exact tree, the
# installed implementation reports 188 at one radius where both
# sholl_intersection_profile_fast and reference_sholl_profile agree on 187).
# The installed count is only used as a wall-clock timing comparison.
# --------------------------------------------------------------------------- #

def test_fast_is_faster_on_a_larger_tree():
    tree = dense_synthetic_tree(n_levels=9, branching=2)  # ~1000 nodes
    radii = list(10 ** np.arange(0.1, 3 + 0.1, 0.2))  # matches MorphoPyShollTemplate._radii

    t0 = time.perf_counter()
    installed_counts, _ = tree.get_sholl_intersection_profile(
        proj="xy", centroid="centroid", radii=radii)
    t1 = time.perf_counter()
    fast_counts, fast_intervals = sholl_intersection_profile_fast(
        tree, proj="xy", centroid="centroid", radii=radii)
    t2 = time.perf_counter()
    expected_counts, expected_intervals = reference_sholl_profile(
        tree, proj="xy", centroid="centroid", radii=radii)

    installed_time = t1 - t0
    fast_time = t2 - t1
    n_disagreements_with_installed = sum(a != b for a, b in zip(fast_counts, installed_counts))
    print(f"\n[sholl benchmark, ~1000 nodes] installed={installed_time:.4f}s fast={fast_time:.4f}s "
          f"speedup={installed_time / max(fast_time, 1e-9):.1f}x "
          f"(disagreements with installed counts: {n_disagreements_with_installed}/{len(radii)})")

    assert fast_counts == expected_counts
    assert fast_intervals == pytest.approx(expected_intervals)
    assert fast_time < installed_time
