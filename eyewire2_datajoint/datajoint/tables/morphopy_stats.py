from tabnanny import verbose
import time
import warnings
from abc import abstractmethod
from itertools import combinations

import datajoint as dj
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from morphopy.neurontree.NeuronTree import NeuronTree
from morphopy.neurontree.utils import angle_between

from eyewire2_datajoint.utils import load_skel, skel_to_morphopy_tree


def _branch_order(neurontree):
    """Iterative equivalent of ``NeuronTree.get_branch_order()``.

    The branch order of a node is the number of branch points crossed on the
    path back to the root. MorphoPy computes this recursively with one call per
    node (``NeuronTree._get_branch_order``), so on finely sampled skeletons a
    single long unbranched neurite can exceed Python's recursion limit; a cycle
    in the graph recurses forever. This walks the tree with an explicit stack
    and a visited set instead, matching MorphoPy's semantics exactly.

    :return: dict of the form {node: branch_order} for nodes reachable from the root.
    """
    G = neurontree.get_graph()
    root = neurontree.get_root()

    order = {}
    visited = set()
    stack = [(root, 0)]
    while stack:
        node, bo = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        order[node] = bo
        out_edges = list(G.edges(node))
        # branch order increases by one only when passing a branch point
        child_bo = bo + 1 if len(out_edges) > 1 else bo
        for _, child in out_edges:
            if child not in visited:
                stack.append((child, child_bo))
    return order


def _split_xy_z(vec):
    """Split a 3D direction vector into an xy-component and a (radial, z) component.

    ``xy`` is the vector projected onto the xy-plane (z dropped). ``rz`` pairs the
    xy-radial magnitude (always >= 0) with the z-component, so that feeding two
    such pairs into MorphoPy's ``angle_between`` yields exactly the difference
    between the two vectors' elevation angles off the xy-plane - i.e. the change
    in vertical tilt, independent of any turning within the xy-plane.

    Both are padded to 3 components (trailing zero) since ``np.cross`` (used by
    ``angle_between``) requires 3-dimensional vectors; the padding is a no-op
    mathematically.
    """
    xy = np.array([vec[0], vec[1], 0.0])
    rz = np.array([np.linalg.norm(vec[:2]), vec[2], 0.0])
    return xy, rz


def _path_angles_xy_z(neurontree):
    """xy/z counterpart of ``NeuronTree.get_path_angles()``.

    Mirrors its traversal exactly, but reports the turning angle within the
    xy-plane and the change in elevation angle separately instead of one
    combined 3D angle.
    """
    root = neurontree.get_root()
    branchpoints = list(neurontree.get_branchpoints())
    if root in branchpoints:
        branchpoints.remove(root)
    tips = neurontree.get_tips()
    successors = nx.dfs_successors(neurontree.get_graph(), root)
    nodes_data = neurontree.get_graph().nodes(data=True)

    xy_angle, z_angle = {}, {}
    for u, v in neurontree.edges():
        if v not in branchpoints and v not in tips:
            e1_xy, e1_rz = _split_xy_z(nodes_data[v]["pos"] - nodes_data[u]["pos"])
            for w in successors[v]:
                e2_xy, e2_rz = _split_xy_z(nodes_data[w]["pos"] - nodes_data[v]["pos"])
                xy_angle[v] = angle_between(e1_xy, e2_xy) * 180.0 / np.pi
                z_angle[v] = angle_between(e1_rz, e2_rz) * 180.0 / np.pi
    return xy_angle, z_angle


def _branch_angles_xy_z(neurontree):
    """xy/z counterpart of ``NeuronTree.get_branch_angles()``.

    Keeps the same (branchpoint, succ1, succ2) pairs get_branch_angles() would
    keep (the len(branches) - 1 smallest full 3D angles at each branch point),
    but reports their xy-plane turning angle and elevation-angle change
    separately instead of one combined 3D angle.
    """
    branchpoints = list(neurontree.get_branchpoints())
    soma = neurontree.get_root()
    if soma in branchpoints:
        branchpoints.remove(soma)

    xy_angle, z_angle = {}, {}
    for bp in branchpoints:
        successors = list(neurontree.get_graph().adj[bp].keys())
        pos_bp = neurontree.get_graph().nodes[bp]["pos"]
        branches = [
            (succ, *_split_xy_z(neurontree.get_graph().nodes[succ]["pos"] - pos_bp))
            for succ in successors
        ]

        full_angle, xy_pair, z_pair = {}, {}, {}
        for (s1, xy1, rz1), (s2, xy2, rz2) in combinations(branches, 2):
            key = (bp, s1, s2)
            full_angle[key] = angle_between(
                neurontree.get_graph().nodes[s1]["pos"] - pos_bp,
                neurontree.get_graph().nodes[s2]["pos"] - pos_bp,
            ) * 180.0 / np.pi
            xy_pair[key] = angle_between(xy1, xy2) * 180.0 / np.pi
            z_pair[key] = angle_between(rz1, rz2) * 180.0 / np.pi

        kept_keys = [k for k, _ in sorted(full_angle.items(), key=lambda item: item[1])[: len(branches) - 1]]
        for key in kept_keys:
            xy_angle[key] = xy_pair[key]
            z_angle[key] = z_pair[key]
    return xy_angle, z_angle


def _tortuosity_components_xy_z(neurontree):
    """xy/z counterpart of the path_length / euclidean_dist ratio behind tortuosity.

    Mirrors ``NeuronTree.get_topological_minor()``'s walk from each tip back to
    the nearest branch point/root, but accumulates the xy and z contributions to
    path_length and euclidean_dist separately instead of the full 3D versions.
    """
    root = neurontree.get_root()
    other_points = set(np.unique(np.append(neurontree.get_branchpoints(), root)).tolist())
    tips_raw = neurontree.get_tips()
    tips = set(tips_raw.tolist() if hasattr(tips_raw, "tolist") else tips_raw)
    G = neurontree.get_graph()
    nodes_data = G.nodes(data=True)

    def _xy_len(a, b):
        return float(np.linalg.norm(nodes_data[a]["pos"][:2] - nodes_data[b]["pos"][:2]))

    def _z_len(a, b):
        return float(abs(nodes_data[a]["pos"][2] - nodes_data[b]["pos"][2]))

    xy_tortuosity, z_tortuosity = [], []
    nodes = set(tips)
    while nodes:
        current_node = nodes.pop()
        if current_node == root:
            continue

        cn = current_node
        pred = next(iter(G.predecessors(current_node)))
        xy_path_len = _xy_len(cn, pred)
        z_path_len = _z_len(cn, pred)
        while pred not in other_points:
            cn = pred
            pred = next(iter(G.predecessors(pred)))
            xy_path_len += _xy_len(cn, pred)
            z_path_len += _z_len(cn, pred)

        xy_dist = _xy_len(current_node, pred)
        z_dist = _z_len(current_node, pred)
        if xy_dist > 0:
            xy_tortuosity.append(xy_path_len / xy_dist)
        if z_dist > 0:
            z_tortuosity.append(z_path_len / z_dist)

        nodes.add(pred)
    return xy_tortuosity, z_tortuosity


def plot_df_hists(df, ncols: int = 5):
    cols = df.columns
    nrows = int(np.ceil(len(cols) / ncols))
    
    fig, axs = plt.subplots(nrows, ncols, figsize=(12, 2*nrows))
    for i, col in enumerate(cols):
        ax = axs.flat[i]
        data = df.loc[df[col].notnull(), col]   
        sns.histplot(data, ax=ax)
        
    plt.tight_layout()


def _tiny_neurite_nodes(neurontree, max_len_um):
    """Return the set of node ids making up short terminal branches.

    A terminal branch is the run of nodes from a tip back to the nearest
    branch point or root (same traversal as ``_tortuosity_components_xy_z``).
    Every such branch whose summed ``path_length`` is below ``max_len_um`` is
    included. This is a single pass: branch points exposed by trimming one
    tip are not re-evaluated against the threshold within the same call.
    """
    root = neurontree.get_root()
    other_points = set(np.unique(np.append(neurontree.get_branchpoints(), root)).tolist())
    tips_raw = neurontree.get_tips()
    tips = tips_raw.tolist() if hasattr(tips_raw, "tolist") else list(tips_raw)
    G = neurontree.get_graph()

    to_remove = set()
    for tip in tips:
        if tip == root or tip in other_points:
            continue
        segment = [tip]
        node = tip
        pred = next(iter(G.predecessors(node)))
        length = G[pred][node]["path_length"]
        while pred not in other_points:
            segment.append(pred)
            node = pred
            pred = next(iter(G.predecessors(node)))
            length += G[pred][node]["path_length"]
        if length < max_len_um:
            to_remove.update(segment)

    return to_remove


def _drop_nodes(neurontree, nodes):
    """Return a copy of *neurontree* with *nodes* deleted."""
    G = neurontree.get_graph()
    keep_nodes = [n for n in G.nodes() if n not in nodes]
    return NeuronTree(graph=nx.subgraph(G, keep_nodes))


def _remove_tiny_neurites(neurontree, max_len_um, n_steps=5):
    """Return a copy of *neurontree* with short terminal branches trimmed.

    Removing a short branch can retroactively change a sibling branch off the
    same branch point: once its sibling is gone, that branch point may no
    longer branch at all, so what used to be "distance to the (now vanished)
    branch point" becomes distance to whatever real branch point/root sits
    further upstream - often well above ``max_len_um`` even though the
    sibling looked short too. Judging every tip against ``max_len_um`` in one
    pass (``_tiny_neurite_nodes`` on its own) misses this and can remove a
    branch that should have survived.

    The exact fix - drop the single shortest candidate, recompute tips/branch
    points, repeat - means rebuilding the tree (and its O(N^2) branch point
    lookup, see ``NeuronTree.get_branchpoints``) once per removed node, which
    is too slow for trees with many short tips. Instead we ramp the threshold
    up over ``n_steps`` passes, recomputing tips/branch points from scratch
    between each: branches dropped in an early, low-threshold pass expose the
    true (merged) topology in time for later, higher-threshold passes to
    judge their former siblings correctly.
    """
    tree = neurontree
    for threshold in np.linspace(max_len_um / n_steps, max_len_um, n_steps):
        to_remove = _tiny_neurite_nodes(tree, threshold)
        if to_remove:
            tree = _drop_nodes(tree, to_remove)
    return tree


class MorphoPyStatTemplate(dj.Computed):
    database = ""
    _zlim = None
    _rlim = None
    _r_center = 'soma'
    _radius_metric = 'calibrated'
    _remove_tiny_neurites: bool = False
    _tiny_neurite_max_len_um: float = 20
    _tiny_neurite_prune_steps: int = 5

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            post_has_axon : bool  # Has Axon?
            ---
            branch_points : int32
            width : float32
            depth : float32
            height : float32
            stems : int32
            tips : int32
            total_length : float32
            total_surface : float32
            total_volume : float32
            max_branch_order : int32
            tree_asymmetry : float32
            max_segment_path_length : float32
            median_intermediate_segment_pl : float32
            median_terminal_segment_pl : float32
            path_angle_median : float32
            path_angle_mean : float32
            path_angle_std : float32
            path_angle_q5 : float32
            path_angle_q95 : float32
            tortuosity_median : float32
            tortuosity_mean : float32
            tortuosity_std : float32
            tortuosity_q5 : float32
            tortuosity_q95 : float32
            branch_angle_median : float32
            branch_angle_mean : float32
            branch_angle_std : float32
            branch_angle_q5 : float32
            branch_angle_q95 : float32
            radius_median : float32
            radius_mean : float32
            radius_std : float32
            radius_q5 : float32
            radius_q95 : float32
            max_path_dist_to_soma = NULL : float32
            mean_soma_exit_angle = NULL : float32
            """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>3").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False, dry_run=False, timeit=False):
        t0 = time.time()

        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        skel = load_skel(swc_file, target_unit='um',
                         zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, verbose=verbose)
        morph = skel_to_morphopy_tree(skel, center='soma', radius_metric=self._radius_metric, kind='all')
        if self._remove_tiny_neurites:
            morph = _remove_tiny_neurites(morph, self._tiny_neurite_max_len_um, n_steps=self._tiny_neurite_prune_steps)

        t1 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            morph_stats = dict(compute_morphometric_statistics(
                neurontree=morph, incl_no_radii=True, incl_radii=True).iloc[0])

        t2 = time.time()

        row = dict(**key, post_has_axon=post_has_axon, **morph_stats)
        if not dry_run:
            self.insert1(row)

        t3 = time.time()
        if timeit:
            print(f"[make] load took {t1 - t0:.2f} seconds")
            print(f"[make] compute_morphometric_statistics took {t2 - t1:.2f} seconds")
            print(f"[make] insert1 took {t3 - t2:.2f} seconds")
            print(f"[make] Total time: {t3 - t0:.2f} seconds")


    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        stats = (self & key).fetch1()
        
        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        skel = load_skel(swc_file, target_unit='um',
                         zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, verbose=verbose)
        tree = skel_to_morphopy_tree(skel, center='soma', radius_metric=self._radius_metric, kind='all')

        draw_kwargs = {}
        if self._remove_tiny_neurites:
            # relabel would-be-pruned tips as type 4 (apical dendrite) so
            # draw_2D renders them in a distinct color; not a real type.
            pruned = _remove_tiny_neurites(tree, self._tiny_neurite_max_len_um, n_steps=self._tiny_neurite_prune_steps)
            removed_nodes = set(tree.get_graph().nodes()) - set(pruned.get_graph().nodes())
            G = tree.get_graph()
            for node in removed_nodes:
                G.nodes[node]["type"] = 4
            draw_kwargs["apical_dendrite_color"] = "orange"

        soma_xyz = skel.soma.center
        non_axon = skel.ntype != 2
        xlim = (skel.nodes[non_axon, 0].min() - soma_xyz[0] - 10, skel.nodes[non_axon, 0].max() - soma_xyz[0] + 10)
        ylim = (skel.nodes[non_axon, 1].min() - soma_xyz[1] - 10, skel.nodes[non_axon, 1].max() - soma_xyz[1] + 10)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        print(stats)
        tree.draw_2D(fig, projection='xy', **draw_kwargs)
        ax.set_aspect('equal', 'box')
        ax.plot(0, 0, marker='o', color='red', markersize=8, label='soma')
        ax.set(xlim=xlim, ylim=ylim)
        plt.show()

    def plot(self, restriction=None, ncols=5):
        if restriction is None:
            restriction = dict()
        plot_df_hists(df=(self & restriction).to_pandas(), ncols=ncols)
        


class MorphoPyStatXYZTemplate(dj.Computed):
    """Copy of ``MorphoPyStatTemplate`` with ``path_angle``, ``tortuosity`` and
    ``branch_angle`` each split into an ``xy_`` component (within the xy-plane,
    x and y not split further) and a ``z_`` component (change in elevation off
    the xy-plane, resp. vertical excursion), instead of one combined 3D value.
    """

    database = ""
    _zlim = None
    _rlim = None
    _r_center = 'soma'

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            post_has_axon : bool  # Has Axon?
            ---
            xy_path_angle_median : float32
            xy_path_angle_mean : float32
            xy_path_angle_std : float32
            xy_path_angle_q5 : float32
            xy_path_angle_q95 : float32
            z_path_angle_median : float32
            z_path_angle_mean : float32
            z_path_angle_std : float32
            z_path_angle_q5 : float32
            z_path_angle_q95 : float32
            xy_tortuosity_median : float32
            xy_tortuosity_mean : float32
            xy_tortuosity_std : float32
            xy_tortuosity_q5 : float32
            xy_tortuosity_q95 : float32
            z_tortuosity_median : float32
            z_tortuosity_mean : float32
            z_tortuosity_std : float32
            z_tortuosity_q5 : float32
            z_tortuosity_q95 : float32
            xy_branch_angle_median : float32
            xy_branch_angle_mean : float32
            xy_branch_angle_std : float32
            xy_branch_angle_q5 : float32
            xy_branch_angle_q95 : float32
            z_branch_angle_median : float32
            z_branch_angle_mean : float32
            z_branch_angle_std : float32
            z_branch_angle_q5 : float32
            z_branch_angle_q95 : float32
            """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>3").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False, dry_run=False, timeit=False):
        t0 = time.time()

        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        skel = load_skel(swc_file, target_unit='um',
                         zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, verbose=verbose)
        morph = skel_to_morphopy_tree(skel, center='soma', kind='all')

        t1 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            morph_stats = dict(compute_morphometric_statistics(
                neurontree=morph, incl_no_radii=True, incl_radii=False, split_xy_z=True, incl_extra=False).iloc[0])

        t2 = time.time()

        row = dict(**key, post_has_axon=post_has_axon, **morph_stats)
        if not dry_run:
            self.insert1(row)

        t3 = time.time()
        if timeit:
            print(f"[make] load took {t1 - t0:.2f} seconds")
            print(f"[make] compute_morphometric_statistics took {t2 - t1:.2f} seconds")
            print(f"[make] insert1 took {t3 - t2:.2f} seconds")
            print(f"[make] Total time: {t3 - t0:.2f} seconds")


    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        stats = (self & key).fetch1()

        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        skel = load_skel(swc_file, target_unit='um',
                         zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, verbose=verbose)
        tree = skel_to_morphopy_tree(skel, center='soma', kind='all')

        soma_xyz = skel.soma.center
        non_axon = skel.ntype != 2
        xlim = (skel.nodes[non_axon, 0].min() - soma_xyz[0] - 10, skel.nodes[non_axon, 0].max() - soma_xyz[0] + 10)
        ylim = (skel.nodes[non_axon, 1].min() - soma_xyz[1] - 10, skel.nodes[non_axon, 1].max() - soma_xyz[1] + 10)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        print(stats)
        tree.draw_2D(fig, projection='xy')
        ax.set_aspect('equal', 'box')
        ax.plot(0, 0, marker='o', color='red', markersize=8, label='soma')
        ax.set(xlim=xlim, ylim=ylim)
        plt.show()

    def plot(self, restriction=None, ncols=5):
        if restriction is None:
            restriction = dict()
        plot_df_hists(df=(self & restriction).to_pandas(), ncols=ncols)


class MorphoPyStatRadiiTemplate(dj.Computed):
    database = ""
    _zlim = None
    _rlim = None
    _r_center = 'soma'
    _radius_metric = 'calibrated'

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            post_has_axon : bool  # Has Axon? 1 = True, 0 = False
            ---
            total_surface : float32
            total_volume : float32
            radius_median : float32
            radius_mean : float32
            radius_std : float32
            radius_q5 : float32
            radius_q95 : float32
            """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>3").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False, dry_run=False, timeit=False):
        t0 = time.time()

        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        skel = load_skel(swc_file, target_unit='um',
                         zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, verbose=verbose)
        morph = skel_to_morphopy_tree(skel, center='soma', radius_metric=self._radius_metric, kind='all')

        t1 = time.time()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            morph_stats = dict(compute_morphometric_statistics(
                neurontree=morph, incl_no_radii=False, incl_radii=True).iloc[0])

        t2 = time.time()

        row = dict(**key, post_has_axon=post_has_axon, **morph_stats)
        if not dry_run:
            self.insert1(row)

        t3 = time.time()
        if timeit:
            print(f"[make] load took {t1 - t0:.2f} seconds")
            print(f"[make] compute_morphometric_statistics took {t2 - t1:.2f} seconds")
            print(f"[make] insert1 took {t3 - t2:.2f} seconds")
            print(f"[make] Total time: {t3 - t0:.2f} seconds")

    def plot(self, restriction=None, ncols=5):
        if restriction is None:
            restriction = dict()
        plot_df_hists(df=(self & restriction).to_pandas(), ncols=ncols)



class MorphoPyStatAxonTemplate(dj.Computed):
    database = ""
    _zlim = None
    _rlim = None
    _r_center = 'soma'
    _radius_metric = 'calibrated'

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            post_has_axon : bool  # Has Axon?
            ---
            branch_points : int32
            total_length : float32
            path_angle_median : float32
            path_angle_mean : float32
            path_angle_std : float32
            path_angle_q5 : float32
            path_angle_q95 : float32
            max_path_dist_to_soma = NULL : float32
            """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>3 AND post_has_axon=1").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False, dry_run=False, timeit=False):
        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = False if post_has_axon is None else bool(post_has_axon)

        t0 = time.time()
        skel = load_skel(swc_file, target_unit='um',
                         zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, verbose=verbose)
        axon_tree = skel_to_morphopy_tree(skel, center='soma', radius_metric=self._radius_metric, kind='axon')

        t1 = time.time()

        def _safe_arr(x):
            a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float)
            return a

        def _stat(arr, kind):
            arr = _safe_arr(arr)
            if arr.size == 0:
                return 0.0
            return float({"mean": np.mean, "median": np.median, "std": np.std,
                          "q5": lambda a: np.percentile(a, 5),
                          "q95": lambda a: np.percentile(a, 95)}[kind](arr))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)

            try:
                branch_points = int(axon_tree.get_branchpoints().size)
            except Exception:
                branch_points = 0

            try:
                lengths = list(axon_tree.get_edge_attributes("path_length").values())
                total_length = float(np.sum(lengths)) if lengths else 0.0
            except Exception:
                total_length = 0.0

            try:
                path_angles = list(axon_tree.get_path_angles().values())
            except Exception:
                path_angles = []

            try:
                pl = list(axon_tree.get_path_length().values())
                max_path_dist_to_soma = float(np.max(pl)) if pl else None
            except Exception:
                max_path_dist_to_soma = None

        t2 = time.time()

        row = dict(
            **key,
            post_has_axon=post_has_axon,
            branch_points=branch_points,
            total_length=total_length,
            path_angle_median=_stat(path_angles, "median"),
            path_angle_mean=_stat(path_angles, "mean"),
            path_angle_std=_stat(path_angles, "std"),
            path_angle_q5=_stat(path_angles, "q5"),
            path_angle_q95=_stat(path_angles, "q95"),
            max_path_dist_to_soma=max_path_dist_to_soma,
        )
        if not dry_run:
            self.insert1(row)

        t3 = time.time()
        if timeit:
            print(f"[make] load took {t1 - t0:.2f} seconds")
            print(f"[make] compute axon stats took {t2 - t1:.2f} seconds")
            print(f"[make] insert1 took {t3 - t2:.2f} seconds")
            print(f"[make] Total time: {t3 - t0:.2f} seconds")

    def plot(self, restriction=None, ncols=5):
        if restriction is None:
            restriction = dict()
        plot_df_hists(df=(self & restriction).to_pandas(), ncols=ncols)


def compute_morphometric_statistics(neurontree=None, incl_no_radii=True, incl_radii=True, format="wide", verbose=False,
                                     split_xy_z=False, incl_extra=True):
    """
    Compute various morphometric statistics of a NeuronTree.

    Robust to degenerate / tiny trees: empty arrays are replaced by
    sensible dummy values so all non-nullable schema fields get filled.

    :param split_xy_z: if True, report ``path_angle``, ``branch_angle`` and
        ``tortuosity`` as separate ``xy_`` (within the xy-plane) and ``z_``
        (change in elevation off the xy-plane, resp. vertical excursion) fields
        instead of one combined 3D field each.
    :param incl_extra: if False, skip the extent/tips/stems/branch_points/
        total_length/max_branch_order/segment-length/tree_asymmetry fields
        (only meaningful together with ``incl_no_radii=True``) - useful when a
        caller only wants the path_angle/tortuosity/branch_angle stats and would
        otherwise discard these.
    """
    if neurontree is None:
        return None

    # Per-statistic dummy values used when the underlying array is empty.
    # Chosen so downstream stats are not misleading: zero for counts/lengths,
    # zero for angles/asymmetry, 1.0 for tortuosity (a straight segment),
    # 0.0 for radii.
    EMPTY_DUMMY = {
        "radius":       0.0,
        "path_angle":   0.0,
        "tortuosity":   1.0,
        "branch_angle": 0.0,
    }

    def _safe_arr(x):
        a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float)
        return a

    def _get_stats(arr, kind, dummy=0.0):
        arr = _safe_arr(arr)
        if arr.size == 0:
            # Return the dummy for every stat kind so the field is never NaN.
            return float(dummy)
        if kind == "mean":
            return float(np.mean(arr))
        if kind == "median":
            return float(np.median(arr))
        if kind == "std":
            return float(np.std(arr))
        if kind == "q5":
            return float(np.percentile(arr, 5))
        if kind == "q95":
            return float(np.percentile(arr, 95))
        raise NotImplementedError(f"Statistic {kind} not implemented")

    def _safe_max(values, default=0.0):
        values = list(values)
        return float(np.max(values)) if len(values) > 0 else float(default)

    def _safe_sum(values, default=0.0):
        values = list(values)
        return float(np.sum(values)) if len(values) > 0 else float(default)

    def _safe_median(values, default=0.0):
        values = list(values)
        return float(np.median(values)) if len(values) > 0 else float(default)

    def _safe_mean_or_none(values):
        values = list(values)
        return float(np.mean(values)) if len(values) > 0 else None

    # --- assemble output -----------------------------------------------------
    root = neurontree.get_root()
    z = dict()

    if incl_no_radii:
        # --- gather raw quantities defensively -----------------------------------
        if split_xy_z:
            try:
                xy_path_angles, z_path_angles = _path_angles_xy_z(neurontree)
                xy_path_angles = list(xy_path_angles.values())
                z_path_angles = list(z_path_angles.values())
            except (ValueError, IndexError) as e:
                print(f"[morphopy] path_angles (xy/z) failed: {e}")
                xy_path_angles, z_path_angles = [], []
        else:
            try:
                path_angles = list(neurontree.get_path_angles().values())
            except (ValueError, IndexError) as e:
                print(f"[morphopy] path_angles failed: {e}")
                path_angles = []

        # topological minor — may fail on degenerate trees
        try:
            R = neurontree.get_topological_minor()
        except (ValueError, IndexError) as e:
            print(f"[morphopy] get_topological_minor failed: {e}")
            R = None

        if R is not None:
            if split_xy_z:
                try:
                    xy_tortuosity, z_tortuosity = _tortuosity_components_xy_z(neurontree)
                except (ValueError, IndexError) as e:
                    print(f"[morphopy] tortuosity (xy/z) failed: {e}")
                    xy_tortuosity, z_tortuosity = [], []

                try:
                    xy_branch_angles, z_branch_angles = _branch_angles_xy_z(R)
                    xy_branch_angles = list(xy_branch_angles.values())
                    z_branch_angles = list(z_branch_angles.values())
                except (ValueError, IndexError) as e:
                    print(f"[morphopy] branch_angles (xy/z) failed: {e}")
                    xy_branch_angles, z_branch_angles = [], []
            else:
                try:
                    tortuosity = [
                        e[2]["path_length"] / e[2]["euclidean_dist"]
                        for e in R.edges(data=True)
                        if e[2].get("euclidean_dist", 0) > 0
                    ]
                except (ValueError, IndexError) as e:
                    print(f"[morphopy] tortuosity failed: {e}")
                    tortuosity = []

                try:
                    branch_angles = list(R.get_branch_angles().values())
                except (ValueError, IndexError) as e:
                    print(f"[morphopy] branch_angles failed: {e}")
                    branch_angles = []
        else:
            if split_xy_z:
                xy_tortuosity, z_tortuosity = [], []
                xy_branch_angles, z_branch_angles = [], []
            else:
                tortuosity = []
                branch_angles = []

        if incl_extra:
            tips = neurontree.get_tips()

            if R is not None:
                try:
                    segment_length = R.get_segment_length()
                except (ValueError, IndexError) as e:
                    print(f"[morphopy] segment_length failed: {e}")
                    segment_length = {}
                terminal_segment_pl = [v for k, v in segment_length.items() if k[1] in tips]
                intermediate_segment_pl = [v for k, v in segment_length.items() if k[1] not in tips]
            else:
                segment_length = {}
                terminal_segment_pl = []
                intermediate_segment_pl = []

            extent = neurontree.get_extent()
            z["width"] = extent[0]
            z["depth"] = extent[1]
            z["height"] = extent[2]

            z["tips"] = int(tips.size) if hasattr(tips, "size") else len(tips)
            z["stems"] = len(neurontree.edges(root))

            try:
                z["branch_points"] = int(neurontree.get_branchpoints().size)
            except (ValueError, IndexError) as e:
                print(f"[morphopy] branch_points failed: {e}")
                z["branch_points"] = 0
            try:
                z["total_length"] = _safe_sum(neurontree.get_edge_attributes("path_length").values())
            except (ValueError, IndexError) as e:
                print(f"[morphopy] total_length failed: {e}")
                z["total_length"] = 0.0

            # nullable in schema -> use None when unavailable
            try:
                z["max_path_dist_to_soma"] = _safe_mean_or_none([np.max(list(neurontree.get_path_length().values()))])
            except (ValueError, IndexError) as e:
                print(f"[morphopy] max_path_dist_to_soma failed: {e}")
                z["max_path_dist_to_soma"] = None
            try:
                z["mean_soma_exit_angle"] = _safe_mean_or_none(neurontree.get_soma_angles())
            except (ValueError, IndexError) as e:
                print(f"[morphopy] mean_soma_exit_angle failed: {e}")
                z["mean_soma_exit_angle"] = None

            try:
                z["max_branch_order"] = int(_safe_max(_branch_order(neurontree).values(), default=0))
            except (ValueError, IndexError) as e:
                print(f"[morphopy] max_branch_order failed: {e}")
                z["max_branch_order"] = 0

            z["max_segment_path_length"] = _safe_max(segment_length.values(), default=0.0)
            # original used [0] + intermediate; keep that semantics, just safely
            z["median_intermediate_segment_pl"] = _safe_median([0.0] + list(intermediate_segment_pl), default=0.0)
            z["median_terminal_segment_pl"] = _safe_median(terminal_segment_pl, default=0.0)

        for stat in ["median", "mean", "std", "q5", "q95"]:
            if split_xy_z:
                z[f"xy_path_angle_{stat}"]   = _get_stats(xy_path_angles,   stat, dummy=EMPTY_DUMMY["path_angle"])
                z[f"z_path_angle_{stat}"]    = _get_stats(z_path_angles,    stat, dummy=EMPTY_DUMMY["path_angle"])
                z[f"xy_tortuosity_{stat}"]   = _get_stats(xy_tortuosity,    stat, dummy=EMPTY_DUMMY["tortuosity"])
                z[f"z_tortuosity_{stat}"]    = _get_stats(z_tortuosity,     stat, dummy=EMPTY_DUMMY["tortuosity"])
                z[f"xy_branch_angle_{stat}"] = _get_stats(xy_branch_angles, stat, dummy=EMPTY_DUMMY["branch_angle"])
                z[f"z_branch_angle_{stat}"]  = _get_stats(z_branch_angles,  stat, dummy=EMPTY_DUMMY["branch_angle"])
            else:
                z[f"path_angle_{stat}"]   = _get_stats(path_angles,   stat, dummy=EMPTY_DUMMY["path_angle"])
                z[f"tortuosity_{stat}"]   = _get_stats(tortuosity,    stat, dummy=EMPTY_DUMMY["tortuosity"])
                z[f"branch_angle_{stat}"] = _get_stats(branch_angles, stat, dummy=EMPTY_DUMMY["branch_angle"])

        if incl_extra:
            # tree asymmetry
            try:
                if R is not None:
                    weights, psad = R.get_psad()
                    wsum = float(np.sum(list(weights.values()))) if len(weights) else 0.0
                    if wsum != 0:
                        z["tree_asymmetry"] = float(
                            np.sum([weights[k] * psad[k] for k in psad.keys()]) / wsum
                        )
                    else:
                        z["tree_asymmetry"] = 0.0
                else:
                    z["tree_asymmetry"] = 0.0
            except (ValueError, IndexError) as e:
                print(f"[morphopy] tree_asymmetry failed: {e}")
                z["tree_asymmetry"] = 0.0

    if incl_radii:
        # radii (excluding soma)
        try:
            radii = neurontree.get_node_attributes("radius")
            if root in radii:
                radii.pop(root)
            radii = np.array(list(radii.values()), dtype=float)
        except (ValueError, IndexError) as e:
            print(f"[morphopy] radii failed: {e}")
            radii = np.array([], dtype=float)

        for stat in ["median", "mean", "std", "q5", "q95"]:
            z[f"radius_{stat}"] = _get_stats(radii, stat, dummy=EMPTY_DUMMY["radius"])

        try:
            z["total_surface"] = _safe_sum(neurontree.get_surface().values())
        except (ValueError, IndexError) as e:
            print(f"[morphopy] total_surface failed: {e}")
            z["total_surface"] = 0.0
        try:
            z["total_volume"] = _safe_sum(neurontree.get_volume().values())
        except (ValueError, IndexError) as e:
            print(f"[morphopy] total_volume failed: {e}")
            z["total_volume"] = 0.0

    morph = pd.DataFrame.from_dict(z, orient="index").T
    if format == "long":
        morph = morph.T.reset_index().rename(columns={0: "value", "index": "statistic"})
    return morph
