"""Tests for the xy_/z_ split of path_angle, branch_angle and excess path added
alongside the existing (unsplit) MorphoPyStatTemplate stats.

Build tiny synthetic NeuronTrees by hand (no skeleton files / database needed)
so the exact expected angles and excess path ratios can be derived and checked.
"""
import numpy as np
import pandas as pd
import pytest
from morphopy.neurontree.NeuronTree import NeuronTree

from eyewire2_datajoint.datajoint.tables.morphopy_stats import (
    compute_morphometric_statistics,
    _path_angles_xy_z,
    _branch_angles_xy_z,
    _excess_path_xy_z,
)


def _tree(rows):
    """rows: list of (n, type, x, y, z, radius, parent)."""
    df = pd.DataFrame(rows, columns=["n", "type", "x", "y", "z", "radius", "parent"])
    return NeuronTree(swc=df)


# --------------------------------------------------------------------------- #
# a soma -> wiggly intermediate segment -> branch point -> two tips
#
#   1 (soma, 0,0,0)
#   2 (0,0,5)
#   3 (2,0,8)              <- wiggles in x and z relative to the straight 1->4 axis
#   4 (0,0,10) branch point
#   5 (5,5,10) tip          <- pure xy motion from 4, no z change
#   6 (-5,5,20) tip         <- xy + z motion from 4
# --------------------------------------------------------------------------- #
def branching_tree():
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 0, 0, 5, 1.0, 1),
        (3, 3, 2, 0, 8, 1.0, 2),
        (4, 3, 0, 0, 10, 1.0, 3),
        (5, 3, 5, 5, 10, 1.0, 4),
        (6, 3, -5, 5, 20, 1.0, 4),
    ])


def test_path_angles_xy_z_matches_hand_computed_values():
    tree = branching_tree()
    xy_angle, z_angle = _path_angles_xy_z(tree)

    # node 2: edge (1,2)=(0,0,5) has no xy component -> xy turn is degenerate (0);
    # all of the 33.69 deg full-3D turn shows up as elevation change.
    assert xy_angle[2] == pytest.approx(0.0)
    assert z_angle[2] == pytest.approx(33.690068, abs=1e-4)

    # node 3: edge(2,3)=(2,0,3), edge(3,4)=(-2,0,2) -> xy components (2,0),(-2,0)
    # are antiparallel (180 deg); elevations are atan2(3,2)=56.31 and atan2(2,2)=45,
    # a difference of 11.31 deg.
    assert xy_angle[3] == pytest.approx(180.0)
    assert z_angle[3] == pytest.approx(11.309932, abs=1e-4)

    # full 3D angle_between should never be smaller than either projected component
    # is a coincidence of this geometry, not a general law - just check it ran and
    # produced angles in the valid [0, 180] range.
    for v in (2, 3):
        assert 0.0 <= xy_angle[v] <= 180.0
        assert 0.0 <= z_angle[v] <= 180.0


def test_branch_angles_xy_z_matches_hand_computed_values():
    tree = branching_tree()
    R = tree.get_topological_minor()
    xy_angle, z_angle = _branch_angles_xy_z(R)

    key = (4, 5, 6)
    assert set(xy_angle.keys()) == {key}
    assert set(z_angle.keys()) == {key}

    # v1 = (5,5,0), v2 = (-5,5,10) off the branch point (4).
    # xy components (5,5),(-5,5) are perpendicular -> 90 deg.
    # elevations: atan2(0,7.071)=0, atan2(10,7.071)=54.7356 -> diff 54.7356 deg.
    assert xy_angle[key] == pytest.approx(90.0)
    assert z_angle[key] == pytest.approx(54.735610, abs=1e-4)


def test_excess_path_xy_z_matches_hand_computed_values():
    tree = branching_tree()
    xy_excess, z_excess = _excess_path_xy_z(tree)

    # Both components are (path length - straight-line length) along their axis,
    # normalized by the same 3D euclidean distance, so a straight segment gives 0
    # for both regardless of its orientation.
    #
    # Merged edge 1->4 (via 2,3): 3D distance = 10. xy path = 0 + 2 + 2 = 4 with
    # xy_dist = 0 -> xy_excess = 4 / 10 = 0.4. z path = 5 + 3 + 2 = 10 with
    # |z_dist| = 10 (monotonic in z) -> z_excess = 0.
    #
    # Edge 4->5: straight single hop in the plane -> both 0.
    #
    # Edge 4->6: straight single hop with xy + z motion -> both 0 (the old
    # xy-normalized z_tortuosity would have given sqrt(2) purely from elevation).
    assert sorted(xy_excess) == pytest.approx(sorted([0.4, 0.0, 0.0]))
    assert sorted(z_excess) == pytest.approx([0.0, 0.0, 0.0])


def test_compute_morphometric_statistics_plain_unaffected_by_split_flag():
    """The default (split_xy_z=False) path must be byte-for-byte the same
    computation as before - no regression from adding the new branch."""
    tree = branching_tree()
    df = compute_morphometric_statistics(neurontree=tree, incl_no_radii=True, incl_radii=True)

    assert "path_angle_median" in df.columns
    assert "tortuosity_median" in df.columns
    assert "branch_angle_median" in df.columns
    assert "xy_path_angle_median" not in df.columns
    assert "z_excess_path_median" not in df.columns

    assert df["branch_angle_median"].iloc[0] == pytest.approx(90.0)
    assert df["tortuosity_median"].iloc[0] == pytest.approx(1.0)


def test_compute_morphometric_statistics_split_has_expected_columns_only():
    tree = branching_tree()
    df = compute_morphometric_statistics(neurontree=tree, incl_no_radii=True, incl_radii=True, split_xy_z=True)

    for base in ["path_angle", "branch_angle"]:
        for stat in ["median", "mean", "std", "q5", "q95"]:
            assert f"xy_{base}_{stat}" in df.columns
            assert f"z_{base}_{stat}" in df.columns
            # combined (unsplit) field must not be present
            assert f"{base}_{stat}" not in df.columns
    for stat in ["median", "mean", "std", "q5", "q95"]:
        assert f"xy_excess_path_{stat}" in df.columns
        assert f"z_excess_path_{stat}" in df.columns
        assert f"tortuosity_{stat}" not in df.columns

    # mean_soma_exit_angle is a genuinely nullable field (needs >=2 stems off the
    # soma to be defined); branching_tree() has a single stem, so it is NaN here.
    non_nullable = df.drop(columns=["mean_soma_exit_angle"])
    assert not non_nullable.isnull().any().any()


def test_compute_morphometric_statistics_split_matches_helper_output():
    tree = branching_tree()
    df = compute_morphometric_statistics(neurontree=tree, incl_no_radii=True, incl_radii=True, split_xy_z=True)

    R = tree.get_topological_minor()
    xy_angle, z_angle = _branch_angles_xy_z(R)
    assert df["xy_branch_angle_median"].iloc[0] == pytest.approx(np.median(list(xy_angle.values())))
    assert df["z_branch_angle_median"].iloc[0] == pytest.approx(np.median(list(z_angle.values())))


def test_degenerate_unbranched_tree_falls_back_to_dummies():
    """A simple two-node stick has no branch points, so branch_angle arrays are
    empty on both the plain and split paths and must fall back to the documented
    dummy (0.0 degrees), not NaN or an exception."""
    tree = _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 0, 0, 5, 1.0, 1),
    ])
    df = compute_morphometric_statistics(neurontree=tree, incl_no_radii=True, incl_radii=True, split_xy_z=True)

    assert df["xy_branch_angle_median"].iloc[0] == pytest.approx(0.0)
    assert df["z_branch_angle_median"].iloc[0] == pytest.approx(0.0)

    # mean_soma_exit_angle is nullable and undefined with a single stem off the soma.
    non_nullable = df.drop(columns=["mean_soma_exit_angle"])
    assert not non_nullable.isnull().any().any()
