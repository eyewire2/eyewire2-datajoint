import gzip
import os
import pickle
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import List, Set

from eyewire2_datajoint.utils.skel import get_skel_center
import numpy as np
import pandas as pd
import skeliner as sk
from skeliner.post import _refresh_igraph, _rebuild_keep_subset

from morphopy.computation.file_manager import check_neurontree
from morphopy.neurontree.NeuronTree import NeuronTree
from morphopy.neurontree.utils import get_standardized_swc
from trimesh import Trimesh


def read_swc(swc_file, contains_zraw=False):
    f = lambda x: float(x.replace(",", "."))

    col_names = ["n", "type", "x", "y", "z", "radius", "parent"]
    if contains_zraw:
        col_names.append("zraw")

    return pd.read_csv(swc_file, comment="#", sep=r"\s+",
                       converters={"x": f, "y": f, "z": f, "radius": f},
                       names=col_names, index_col=False)


def reconstruct_warped_arbor(swc_file):
    df = read_swc(swc_file, contains_zraw=True)

    # Read first two line for metadata
    with open(swc_file, 'r') as f:
        lines = f.readlines()
        if len(lines) < 2 or not lines[0].startswith("# medVZmin:") or not lines[1].startswith("# medVZmax:"):
            raise ValueError(f"SWC file does not contain expected metadata lines: {lines[:5]}")

        # Extract metadata
        med_vzmin = float(lines[0].split(":")[1].strip())
        med_vzmax = float(lines[1].split(":")[1].strip())

    # Extract edges from "n" and "parent" columns
    edges = df[["n", "parent"]].to_numpy()

    # Extract nodes from "x", "y", "z" columns
    nodes = df[["x", "y", "zraw"]].to_numpy()

    # Extract radii from the "radius" column
    radii = df["radius"].to_numpy()

    # Reconstruct the dictionary
    warped_arbor_normed = {
        "edges": edges,
        "nodes": nodes,
        "radii": radii,
        "medVZmin": med_vzmin,
        "medVZmax": med_vzmax,
    }

    return warped_arbor_normed


def load_morph(
        path,
        target_unit='um',
        zlim=None,
        rlim=None,
        r_center : str | tuple[float, float] | None='soma',
        drop_axon: bool = False,
        to_morphopy=False,
        morphopy_soma_center=True,
        morphopy_radius_metric='auto',        
        verbose=False
    ):
    skel = sk.io.load_npz(path)
    skel.convert_unit(target_unit=target_unit)

    if zlim is not None or rlim is not None or drop_axon:
        if zlim is not None:
            zmin, zmax = zlim
            nodes_to_remove_z = np.where((skel.nodes[:, 2] < zmin) | (skel.nodes[:, 2] > zmax))[0]
            if verbose:
                print(f"[load_morph] Removing {len(nodes_to_remove_z)} nodes outside of zlim [{zmin}, {zmax}]")
                print(f"[load_morph] Nodes to remove: {nodes_to_remove_z}")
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
                print(f"[load_morph] Removing {len(nodes_to_remove_r)} nodes outside of rlim [{rmin}, {rmax}]")
                print(f"[load_morph] Nodes to remove: {nodes_to_remove_r}")
        else:
            nodes_to_remove_r = np.array([], dtype=int)

        if drop_axon:
            nodes_to_remove_axon = np.where(skel.ntype == 2)[0]
            if verbose:
                print(f"[load_morph] Removing {len(nodes_to_remove_axon)} axon nodes")
                print(f"[load_morph] Nodes to remove: {nodes_to_remove_axon}")
        else:
            nodes_to_remove_axon = np.array([], dtype=int)

        nodes_to_remove = np.union1d(nodes_to_remove_z, nodes_to_remove_r)
        nodes_to_remove = np.union1d(nodes_to_remove, nodes_to_remove_axon)

        if verbose:
            print(f"[load_morph] Total nodes to remove: {len(nodes_to_remove)}")
            print(f"[load_morph] Nodes to remove: {nodes_to_remove}")

        sk.post.prune(
            skel=skel,
            kind="nodes",
            nodes=nodes_to_remove
        )

        if 0 in nodes_to_remove:
            if verbose:
                print(
                    "[load_morph] Soma was removed by zlim pruning. Rerooting to new soma candidate with max z value.")
            skel = sk.post.reroot(skel, axis='z', mode='max', verbose=verbose)

        if not skel.check_connectivity():
            if verbose:
                print("[load_morph] Remove orphans from skeleton ...")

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

    if to_morphopy:
        skel.ntype[0] = 1  # Set root to soma
        morph = skel_to_morphopy(skel=skel, soma_center=morphopy_soma_center,
                                 radius_metric=morphopy_radius_metric)
        return morph
    else:
        return skel


def skel_to_morphopy(skel: sk.Skeleton, soma_center: bool = True, radius_metric: str | None = 'auto') -> NeuronTree:
    """Convert sk.Skeleton to morphopy.NeuronTree"""
    if radius_metric == 'auto':
        radius_metric = 'calibrated' if 'calibrated' in skel.radii.keys() else None
    if radius_metric is not None and radius_metric not in skel.radii:
        raise ValueError(f"Requested radius_metric '{radius_metric}' not found in skeleton radii: {list(skel.radii.keys())}")

    df_swc = skel_to_df(skel=skel, include_meta=False, scale=1.0, radius_metric=radius_metric)
    df_swc = get_standardized_swc(swc=df_swc, scaling=1.0, soma_radius=None, soma_center=soma_center, pca_rot=False)
    morph = NeuronTree(swc=df_swc)
    check_neurontree(morph)
    return morph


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

    df = pd.DataFrame({
        "n": n,
        "type": ntype,
        "x": coords[:, 0],
        "y": coords[:, 1],
        "z": coords[:, 2],
        "radius": radii,
        "parent": parent_adj,
    })

    # attach metadata if needed
    if include_meta and skel.meta:
        df.attrs["meta"] = skel.meta

    return df


def load_skel(path, target_unit='um', drop_axon=False, drop_dendrites=False, zlim=None):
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
    """
    path = Path(path)
    if path.suffix == '.swc':
        skel = sk.io.load_swc(path)
    else:
        skel = sk.io.load_npz(path)
    skel.convert_unit(target_unit=target_unit)

    nodes_to_remove = np.array([], dtype=int)
    if drop_axon:
        nodes_to_remove = np.union1d(nodes_to_remove, np.where(skel.ntype == 2)[0])
    if drop_dendrites:
        nodes_to_remove = np.union1d(
            nodes_to_remove, np.where((skel.ntype == 3) | (skel.ntype == 4))[0])
    if zlim is not None:
        zmin, zmax = zlim
        nodes_to_remove = np.union1d(
            nodes_to_remove,
            np.where((skel.nodes[:, 2] < zmin) | (skel.nodes[:, 2] > zmax))[0])
    if len(nodes_to_remove) > 0:
        skel.node2verts = None
        sk.post.prune(skel=skel, kind="nodes", nodes=nodes_to_remove)
    return skel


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
        try:
            with gzip.open(mesh_file + '.gz', 'rb') as f_in:
                with os.fdopen(temp_fd, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            mesh_file = temp_path
        except:
            os.close(temp_fd)
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise
    elif mesh_file.endswith('.gz') and os.path.isfile(mesh_file):
        # Database has .gz path, decompress to temporary file
        temp_fd, temp_path = tempfile.mkstemp(suffix='.obj')
        try:
            with gzip.open(mesh_file, 'rb') as f_in:
                with os.fdopen(temp_fd, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            mesh_file = temp_path
        except:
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


def save_skel_to_npz(
        skeleton: sk.Skeleton,
        path: str | Path,
        *,
        compress: bool = True,
        cache_kdtree: bool = True,
) -> None:
    """
    Write the skeleton to a compressed `.npz` archive.

    Parameters
    ----------
    compress
        When *True* use :func:`numpy.savez_compressed`.
    cache_kdtree
        When *True* (default) ensure the node KD-tree and adjacency caches are
        built and embedded in the archive for fast reloads.
    """
    path = Path(path)

    # add .npz to the path if not present
    if not path.suffix:
        path = path.with_suffix(".npz")

    if cache_kdtree:
        skeleton._ensure_nodes_kdtree()
        skeleton._ensure_node_neighbors()

    # radii_<name>  : one array per estimator
    radii_flat = {f"r_{k}": v for k, v in skeleton.radii.items()}

    # ragged node2verts  → index + offset
    if skeleton.node2verts is not None:
        n2v_idx = np.concatenate(skeleton.node2verts)
        n2v_off = np.cumsum([0, *map(len, skeleton.node2verts)])

        # Determine smallest dtype for n2v_idx
        if len(n2v_idx) > 0:
            idx_min, idx_max = n2v_idx.min(), n2v_idx.max()
            if idx_min >= 0 and idx_max <= np.iinfo(np.uint16).max:
                n2v_idx = n2v_idx.astype(np.uint16)
            elif idx_min < 0 and idx_min >= np.iinfo(np.int16).min and idx_max <= np.iinfo(np.int16).max:
                n2v_idx = n2v_idx.astype(np.int16)
            elif idx_min >= 0 and idx_max <= np.iinfo(np.uint32).max:
                n2v_idx = n2v_idx.astype(np.uint32)
            elif idx_min < 0 and idx_min >= np.iinfo(np.int32).min and idx_max <= np.iinfo(np.int32).max:
                n2v_idx = n2v_idx.astype(np.int32)
            else:
                n2v_idx = n2v_idx.astype(np.int64)
        else:
            n2v_idx = n2v_idx.astype(np.uint16)

        # Determine smallest dtype for n2v_off
        off_min, off_max = n2v_off.min(), n2v_off.max()
        if off_min >= 0 and off_max <= np.iinfo(np.uint16).max:
            n2v_off = n2v_off.astype(np.uint16)
        elif off_min < 0 and off_min >= np.iinfo(np.int16).min and off_max <= np.iinfo(np.int16).max:
            n2v_off = n2v_off.astype(np.int16)
        elif off_min >= 0 and off_max <= np.iinfo(np.uint32).max:
            n2v_off = n2v_off.astype(np.uint32)
        elif off_min < 0 and off_min >= np.iinfo(np.int32).min and off_max <= np.iinfo(np.int32).max:
            n2v_off = n2v_off.astype(np.int32)
        else:
            n2v_off = n2v_off.astype(np.int64)
    else:
        n2v_idx = np.array([], dtype=np.uint16)
        n2v_off = np.array([0], dtype=np.uint16)
    # ----------- NEW: persist the metadata dict -------------------------
    # We wrap it in a 0-D object array because np.savez can only store
    # ndarrays — this keeps the archive a single *.npz* with no sidecars.
    extra = {"extra": np.array(skeleton.extra, dtype=object)}
    meta = {"meta": np.array(skeleton.meta, dtype=object)} if skeleton.meta else {}
    tree_payload = {}
    if skeleton._nodes_kdtree is not None:
        tree_payload["kdtree_nodes"] = np.array(
            pickle.dumps(skeleton._nodes_kdtree), dtype=object
        )
    if skeleton._node_neighbors is not None:
        lengths = np.fromiter(
            (len(nbrs) for nbrs in skeleton._node_neighbors),
            dtype=np.int64,
            count=len(skeleton._node_neighbors),
        )
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        data = (
            np.concatenate(skeleton._node_neighbors)
            if offsets[-1]
            else np.empty(0, dtype=np.int64)
        )
        tree_payload["neighbors_idx"] = data.astype(np.int64, copy=False)
        tree_payload["neighbors_off"] = offsets.astype(np.int64, copy=False)

    save_fun = np.savez_compressed if compress else np.savez

    save_fun(
        path,
        nodes=skeleton.nodes,
        edges=skeleton.edges,
        ntype=skeleton.ntype
        if skeleton.ntype is not None
        else np.array([], dtype=np.int8),
        soma_centre=skeleton.nodes[0],
        soma_axes=skeleton.soma.axes,
        soma_R=skeleton.soma.R,
        soma_verts=skeleton.soma.verts
        if skeleton.soma.verts is not None
        else np.array([], dtype=np.int64),
        node2verts_idx=n2v_idx,
        node2verts_off=n2v_off,
        **radii_flat,
        **extra,
        **meta,
        **tree_payload,
    )
