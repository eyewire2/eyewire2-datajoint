"""Tests for ``_remove_tiny_neurites``, the terminal-branch trimming helper
backing ``MorphoPyStatTemplate._remove_tiny_neurites``.

Build tiny synthetic NeuronTrees by hand (no skeleton files / database needed)
and check how the tip count changes when short terminal branches are pruned.
"""
import numpy as np
import pandas as pd
import pytest
from morphopy.neurontree.NeuronTree import NeuronTree

from eyewire2_datajoint.datajoint.tables.morphopy_stats import (
    _remove_tiny_neurites,
    _tiny_neurite_nodes,
)


def _tree(rows):
    """rows: list of (n, type, x, y, z, radius, parent)."""
    df = pd.DataFrame(rows, columns=["n", "type", "x", "y", "z", "radius", "parent"])
    return NeuronTree(swc=df)


# --------------------------------------------------------------------------- #
#   1 (soma, 0,0,0)
#   2 (0,0,2) branch point
#   3 (0,0,12) tip  <- 10um branch off node 2, well above any threshold used below
#   4 (0,0,3) tip   <- 1um branch off node 2, should be trimmed at max_len_um=5
# --------------------------------------------------------------------------- #
def one_short_one_long_tip_tree():
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 0, 0, 2, 1.0, 1),
        (3, 3, 0, 0, 12, 1.0, 2),
        (4, 3, 0, 0, 3, 1.0, 2),
    ])


# --------------------------------------------------------------------------- #
#   1 (soma, 0,0,0)
#   2 (0,0,2) branch point
#   3 (0,0,12) tip           <- 10um branch, kept
#   4 (0,0,2.5) branch point <- 0.5um off node 2, itself branches into two tiny tips
#   5 (1,0,2.5) tip          <- 1um branch off node 4, trimmed
#   6 (0,1,2.5) tip          <- 1um branch off node 4, trimmed
# --------------------------------------------------------------------------- #
def multi_tip_tree():
    return _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 0, 0, 2, 1.0, 1),
        (3, 3, 0, 0, 12, 1.0, 2),
        (4, 3, 0, 0, 2.5, 1.0, 2),
        (5, 3, 1, 0, 2.5, 1.0, 4),
        (6, 3, 0, 1, 2.5, 1.0, 4),
    ])


def test_short_tip_is_removed_long_tip_is_kept():
    tree = one_short_one_long_tip_tree()
    assert sorted(tree.get_tips().tolist()) == [3, 4]

    pruned = _remove_tiny_neurites(tree, max_len_um=5)

    tips = sorted(pruned.get_tips().tolist())
    assert tips == [3]
    assert 4 not in pruned.get_graph().nodes()
    assert 3 in pruned.get_graph().nodes()


def test_multiple_short_tips_removed_in_one_pass():
    tree = multi_tip_tree()
    assert sorted(tree.get_tips().tolist()) == [3, 5, 6]
    assert 4 in tree.get_branchpoints().tolist()

    pruned = _remove_tiny_neurites(tree, max_len_um=5)

    # both short tips off node 4 are gone; node 4 itself becomes a dead end
    # (its two children were removed) and therefore turns into the new tip.
    tips = sorted(pruned.get_tips().tolist())
    assert tips == [3, 4]
    assert 5 not in pruned.get_graph().nodes()
    assert 6 not in pruned.get_graph().nodes()


def test_no_op_when_all_tips_are_long_enough():
    tree = one_short_one_long_tip_tree()
    pruned = _remove_tiny_neurites(tree, max_len_um=0.5)

    # nothing crosses the (very low) threshold, so tip count is unchanged
    assert sorted(pruned.get_tips().tolist()) == sorted(tree.get_tips().tolist())
    assert pruned is tree


def test_threshold_boundary_is_exclusive_of_removal():
    """A branch exactly at max_len_um is not shorter than it, so it is kept."""
    tree = one_short_one_long_tip_tree()
    pruned = _remove_tiny_neurites(tree, max_len_um=1.0)

    # the 1um branch (node 4) has length == max_len_um, not < max_len_um -> kept
    assert sorted(pruned.get_tips().tolist()) == [3, 4]


def test_tiny_neurite_nodes_matches_what_gets_removed():
    """``_tiny_neurite_nodes`` is also used by plot1 to highlight would-be-
    pruned tips without actually pruning the tree; it must identify exactly
    the nodes ``_remove_tiny_neurites`` drops."""
    tree = multi_tip_tree()

    flagged = _tiny_neurite_nodes(tree, max_len_um=5)
    assert flagged == {5, 6}

    pruned = _remove_tiny_neurites(tree, max_len_um=5)
    remaining = set(pruned.get_graph().nodes())
    assert flagged.isdisjoint(remaining)
    assert set(tree.get_graph().nodes()) - flagged == remaining


def test_degenerate_two_node_tree_is_left_untouched():
    """A tip whose parent is the root can't be trimmed away without deleting
    the whole neurite; with only two nodes the branch length still has to
    clear the threshold like any other."""
    tree = _tree([
        (1, 1, 0, 0, 0, 5.0, -1),
        (2, 3, 0, 0, 1, 1.0, 1),
    ])

    kept = _remove_tiny_neurites(tree, max_len_um=0.5)
    assert sorted(kept.get_tips().tolist()) == [2]

    removed = _remove_tiny_neurites(tree, max_len_um=5)
    # node 2 is trimmed away; the lone remaining root has no edges, so
    # get_tips() (nodes with no adjacency) reports it as the sole tip.
    assert sorted(removed.get_tips().tolist()) == [1]
    assert list(removed.get_graph().nodes()) == [1]
