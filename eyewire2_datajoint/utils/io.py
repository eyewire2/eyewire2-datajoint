import gzip
import os
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import List, Set

import numpy as np
import pandas as pd
import yaml
from trimesh import Trimesh

import skeliner as sk
from skeliner.post import _refresh_igraph, _rebuild_keep_subset

from eyewire2_datajoint.utils.skel import get_skel_center
from morphopy.neurontree.NeuronTree import NeuronTree


def load_config(config_path):
    """Load a YAML config file into a dict."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def latest_pickle(directory) -> Path:
    """Return the most recent .pickle file in *directory*.

    Export filenames embed an hour-resolution timestamp, so the lexicographically
    last file is the newest one. Raises FileNotFoundError if the directory holds
    no pickles.
    """
    directory = Path(directory)
    files = sorted(p for p in directory.iterdir() if p.suffix == '.pickle')
    if not files:
        raise FileNotFoundError(f"No .pickle files found in {directory}")
    return files[-1]


def _bfs_parents(edges: np.ndarray, n_nodes: int, *, root: int = 0) -> List[int]:
    # Copied from skeliner
    """Return parent[] array of BFS tree from *root* given an undirected edge list."""
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    for a, b in edges:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    parent = [-1] * n_nodes
    q = deque([root])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v != root and parent[v] == -1:
                parent[v] = u
                q.append(v)
    return parent


def skel_to_df(
        skel: sk.Skeleton,
        *,
        include_meta: bool = False,
        scale: float = 1.0,
        radius_metric: str | None = None,
        center: str | tuple[float, float] = 'soma',
        axis_order: tuple[int, int, int] | str = (0, 1, 2),
):
    """
    Convert a skeliner Skeleton into a pandas DataFrame compatible with morphopy.

    Parameters
    ----------
    skel : sk.Skeleton
        Input skel object.
    include_meta : bool
        If True, metadata is included in DataFrame.attrs["meta"].
    scale : float
        Scaling factor applied to coordinates and radii.
    radius_metric : str or None
        Key for skel.radii[...] if alternative radius estimator is used.
    axis_order : tuple or 'xyz' string
        Permutation of coordinate axes.

    Returns
    -------
    pandas.DataFrame
        A dataframe with columns:
        ['n', 'type', 'x', 'y', 'z', 'radius', 'parent']
    """

    # --- normalize axis_order ---
    if isinstance(axis_order, str):
        axis_map = {"x": 0, "y": 1, "z": 2}
        try:
            axis_order = tuple(axis_map[c.lower()] for c in axis_order)
        except KeyError:
            raise ValueError("axis_order string must be a permutation of 'xyz'")
    axis_order = tuple(map(int, axis_order))
    if sorted(axis_order) != [0, 1, 2]:
        raise ValueError("axis_order must be a permutation of (0,1,2)")

    # --- BFS parents (same logic as to_swc) ---
    parent = np.asarray(_bfs_parents(skel.edges, len(skel.nodes), root=0), dtype=int)

    # --- choose radii ---
    if radius_metric is None:
        radii = skel.r
    else:
        if radius_metric not in skel.radii:
            raise ValueError(f"Unknown radius estimator '{radius_metric}'")
        radii = skel.radii[radius_metric]

    # --- node types ---
    if skel.ntype is not None:
        ntype = skel.ntype.astype(int, copy=False)
    else:
        ntype = np.full(len(skel.nodes), 0, dtype=int)
        if len(ntype) > 0:
            ntype[0] = -1  # root

    # --- coordinates, reordered + scaled ---
    coords = skel.nodes[:, axis_order] * scale
    radii = radii * scale

    # --- construct dataframe ---
    n = np.arange(1, len(coords) + 1)
    parent_adj = np.where(parent == -1, -1, parent + 1)  # 1-based parent

    center = get_skel_center(center=center, skel=skel)

    df = pd.DataFrame({
        "n": n,
        "type": ntype,
        "x": coords[:, 0] - center[0] * scale,
        "y": coords[:, 1] - center[1] * scale,
        "z": coords[:, 2],
        "radius": radii,
        "parent": parent_adj,
    })

    # attach metadata if needed
    if include_meta and skel.meta:
        df.attrs["meta"] = skel.meta

    return df


def load_skel(
        path,
        target_unit='um',
        drop_axon=False,
        drop_dendrites=False,
        zlim=None,
        rlim=None,
        r_center='soma',
        verbose=False
    ):
    """Load a skeleton from an .npz or .swc file with optional pruning.

    Parameters
    ----------
    path : str or Path
        Path to .npz or .swc skeleton file.
    target_unit : str
        Unit to convert to after loading (e.g. 'um', 'nm').
    drop_axon : bool
        Remove nodes with ntype==2 (axon).
    drop_dendrites : bool
        Remove nodes with ntype in {3, 4} (basal/apical dendrites).
    zlim : tuple of (float, float) or None
        If given, remove nodes outside [zmin, zmax] in the current unit.
    rlim : tuple of (float, float) or None
        If given, remove nodes outside [rmin, rmax] radial distance from center.
    r_center : str or tuple of (float, float)
        Center for radial distance calculation. If 'soma', use the soma position. If a tuple, use that as (x, y) center.
    verbose : bool
        If True, print debug information.
    """
    path = Path(path)
    if path.suffix == '.swc':
        skel = sk.io.load_swc(path)
    else:
        skel = sk.io.load_npz(path)

    if skel.meta.get("unit", None) is None:
        skel.meta["unit"] = 'nm'  # default to nanometers if not specified

    skel.convert_unit(target_unit=target_unit)

    soma_candidates = np.where(skel.ntype == 1)[0]
    if len(soma_candidates) == 0:
        soma_candidates = np.where(skel.ntype == -1)[0]
    soma_node = int(soma_candidates[0]) if len(soma_candidates) else 0

    nodes_to_remove = np.array([], dtype=int)
    if drop_axon:
        nodes_to_remove_axon = np.where(skel.ntype == 2)[0]
        nodes_to_remove = np.union1d(nodes_to_remove, nodes_to_remove_axon)
    if drop_dendrites:        
        nodes_to_remove_dendrites = np.where((skel.ntype == 3) | (skel.ntype == 4))[0]
        nodes_to_remove = np.union1d(nodes_to_remove, nodes_to_remove_dendrites)

    if zlim is not None:
        zmin, zmax = zlim
        nodes_to_remove_z = np.where((skel.nodes[:, 2] < zmin) | (skel.nodes[:, 2] > zmax))[0]
        if verbose:
            print(f"[load_skel] Removing {len(nodes_to_remove_z)} nodes outside of zlim [{zmin}, {zmax}]")
            print(f"[load_skel] Nodes to remove: {nodes_to_remove_z}")
        nodes_to_remove = np.union1d(nodes_to_remove, nodes_to_remove_z)
    else:
        nodes_to_remove_z = np.array([], dtype=int)

    if rlim is not None:
        center = get_skel_center(center=r_center, skel=skel)
        dxs = skel.nodes[:, 0] - center[0]
        dys = skel.nodes[:, 1] - center[1]
        rs = np.sqrt(dxs ** 2 + dys ** 2)

        rmin, rmax = rlim
        nodes_to_remove_r = np.where((rs < rmin) | (rs > rmax))[0]
        if verbose:
            print(f"[load_skel] Removing {len(nodes_to_remove_r)} nodes outside of rlim [{rmin}, {rmax}]")
            print(f"[load_skel] Nodes to remove: {nodes_to_remove_r}")
        nodes_to_remove = np.union1d(nodes_to_remove, nodes_to_remove_r)
    else:
        nodes_to_remove_r = np.array([], dtype=int)

    if len(nodes_to_remove) > 0:
        soma_removed = soma_node in nodes_to_remove
        skel.node2verts = None
        sk.post.prune(skel=skel, kind="nodes", nodes=nodes_to_remove)

        if soma_removed:
            if verbose:
                print(
                    "[load_skel] Soma was removed by pruning. Rerooting to new soma candidate with max z value.")
            skel = sk.post.reroot(skel, axis='z', mode='max', verbose=verbose)

        if not skel.check_connectivity():
            if verbose:
                print("[load_skel] Remove orphans from skeleton ...")

            # Set to something in the center, to not lose main branches, then reroot later again
            center_node_id = np.argmin(np.linalg.norm(skel.nodes - np.median(skel.nodes, 0), axis=1))
            skel = sk.post.reroot(skel, node_id=center_node_id, verbose=verbose)

            # Build connectivity mask from soma (0)
            g = _refresh_igraph(skel)
            order, _, _ = g.bfs(0, mode="ALL")
            reachable: Set[int] = {v for v in order if v != -1}
            if len(reachable) == len(skel.nodes):
                pass
            else:
                _rebuild_keep_subset(skel, reachable)

            # Reroot again to ensure the root is the node with max z value (after pruning)
            skel = sk.post.reroot(skel, axis='z', mode='max', verbose=verbose)

    return skel



def skel_to_morphopy_tree(
        skel: sk.Skeleton,
        *,
        radius_metric: str | None = None,
        center: str | tuple[float, float] = 'soma',
        kind: str = 'all',
        min_dendrite_nodes: int = 0,
        min_branchpoints: int = 0,
):
    """Convert a skeliner Skeleton into a morphopy NeuronTree.

    Parameters
    ----------
    skel : sk.Skeleton
        Input skeleton (as returned by ``load_skel``).
    radius_metric : str or None
        Key for ``skel.radii[...]`` if an alternative radius estimator is used.
    center : str or tuple of (float, float)
        Center used to shift the (x, y) coordinates (see ``get_skel_center``).
    kind : str
        Which part of the tree to return: 'all', 'dendrites', or 'axon'.
    min_dendrite_nodes, min_branchpoints : int
        Minimum-size guard applied to the returned tree. If it has fewer than
        ``min_dendrite_nodes`` dendrite nodes or fewer than ``min_branchpoints``
        branch points, return ``None`` (too small / degenerate to analyse).
        Both default to 0, i.e. no guard.

    Returns
    -------
    morphopy NeuronTree or None
    """
    df_skel = skel_to_df(skel=skel, include_meta=True, scale=1.0, radius_metric=radius_metric, axis_order='xyz', center=center)
    tree = NeuronTree(swc=df_skel)

    if kind == 'dendrites':
        tree = tree.get_dendritic_tree()
    elif kind == 'axon':
        tree = tree.get_axonal_tree()
    elif kind == 'all':
        pass
    else:
        raise ValueError(f"Unknown kind '{kind}'. Must be one of 'all', 'dendrites', or 'axon'.")

    if len(tree.get_dendrite_nodes()) < min_dendrite_nodes or len(tree.get_branchpoints()) < min_branchpoints:
        return None

    return tree


def load_mesh(mesh_file: str | os.PathLike) -> Trimesh:
    """
    Load mesh from .obj or .obj.gz file, handling decompression if necessary.
    """
    mesh_file = str(mesh_file)

    if mesh_file.endswith('.obj') and os.path.isfile(mesh_file):
        # Uncompressed file exists, load directly
        pass
    elif mesh_file.endswith('.obj') and os.path.isfile(mesh_file + '.gz'):
        # Database has .obj path but file is compressed
        # Decompress to temporary file
        temp_fd, temp_path = tempfile.mkstemp(suffix='.obj')
        fd_owned = False
        try:
            with gzip.open(mesh_file + '.gz', 'rb') as f_in:
                with os.fdopen(temp_fd, 'wb') as f_out:
                    fd_owned = True
                    shutil.copyfileobj(f_in, f_out)
            mesh_file = temp_path
        except:
            if not fd_owned:
                os.close(temp_fd)
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise
    elif mesh_file.endswith('.gz') and os.path.isfile(mesh_file):
        # Database has .gz path, decompress to temporary file
        temp_fd, temp_path = tempfile.mkstemp(suffix='.obj')
        fd_owned = False
        try:
            with gzip.open(mesh_file, 'rb') as f_in:
                with os.fdopen(temp_fd, 'wb') as f_out:
                    fd_owned = True
                    shutil.copyfileobj(f_in, f_out)
            mesh_file = temp_path
        except:
            if not fd_owned:
                os.close(temp_fd)
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise
    else:
        raise FileNotFoundError(f"Mesh file {mesh_file} does not exist.")

    mesh = sk.io.load_mesh(mesh_file)

    # Clean up temporary file if created
    if mesh_file.endswith('.obj') and mesh_file.startswith(tempfile.gettempdir()):
        try:
            os.remove(mesh_file)
        except FileNotFoundError:
            pass

    return mesh
