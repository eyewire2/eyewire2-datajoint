import time
from copy import deepcopy
from warnings import warn

import igraph as ig
import numpy as np
import skeliner as sk
import trimesh
from matplotlib import pyplot as plt
from pywarper.warpers import warp_nodes, normalize_nodes
from scipy.spatial import QhullError
from skeliner import Skeleton
from skeliner.dataclass import Soma

from eyewire2_datajoint.utils.skel import compute_convex_hull_features


def merge_near_soma_nodes_until_stable(
        skel: Skeleton,
        *,
        mesh_vertices: np.ndarray | None = None,
        inside_tol: float = 0.0,
        near_factor: float = 1.2,
        fat_factor: float = 0.20,
        verbose: bool = False,
) -> Skeleton:
    """Repeatedly collapse near-soma nodes into node 0 until a pass merges nothing new.

    merge_near_soma_nodes() tests neighbors against the *current* soma radius, which
    starts out too small for broad/irregular somas (bootstrapped from a single node's
    radius). Each merge refits a bigger soma, so a single pass can leave real soma
    nodes stranded outside the first pass's too-small radius -- repeat until nothing
    new merges instead.
    """
    n_nodes_prev = None
    while n_nodes_prev != skel.nodes.shape[0]:
        n_nodes_prev = skel.nodes.shape[0]
        skel = skel.merge_near_soma_nodes(
            mesh_vertices=mesh_vertices,
            inside_tol=inside_tol,
            near_factor=near_factor,
            fat_factor=fat_factor,
            verbose=verbose,
        )
    return skel


def detect_soma_and_connect_skeleton(
        skel: Skeleton,
        mesh: trimesh.Trimesh,
        *,
        soma_seed_point: np.ndarray | None = None,
        soma_shift_warn_factor: float = 5.0,
        soma_seed_reroot_factor: float = 5.0,
        soma_radius_percentile_threshold=99.9,
        soma_radius_distance_factor=4.0,
        soma_min_nodes=3,
        inside_tol=0.0,
        near_factor=1.2,
        fat_factor=0.20,
        tip_extent_factor=1.2,
        stem_extent_factor=3.0,
        verbose=False,
) -> tuple[Skeleton, dict]:
    """Post-process the skeleton based on cell type and other info."""
    post_info = dict()

    mesh_vertices = np.asarray(mesh.vertices, dtype=np.float64)
    skel.ntype[:] = 3

    # Always run detect_soma() first: it fits the soma from the fattest node(s)
    # and the surrounding mesh vertices, giving a realistic soma radius. Rerooting
    # directly to a seed point instead (the old behaviour) bootstrapped the soma
    # from a single node's cross-section radius, which is far smaller than the true
    # soma. merge_near_soma_nodes() below is gated by that radius (near/fat tests),
    # so a too-small seed radius stalls the merge and leaves the soma too small.
    skel = skel.detect_soma(
        soma_radius_percentile_threshold=soma_radius_percentile_threshold,
        soma_radius_distance_factor=soma_radius_distance_factor,
        soma_min_nodes=soma_min_nodes,
        mesh_vertices=mesh_vertices,
        verbose=verbose,
    )

    if soma_seed_point is not None:
        # The seed point is a known-good soma location (manual annotation). Use it
        # to validate detect_soma(): measure how far the detected soma landed from
        # the annotation, relative to the detected soma radius.
        seed_point = np.asarray(soma_seed_point, dtype=np.float64)
        det_center = skel.soma.center
        det_radius = float(skel.soma.spherical_radius)
        shift = float(np.linalg.norm(det_center - seed_point))
        post_info["soma_seed_shift"] = shift
        post_info["soma_seed_shift_factor"] = shift / det_radius if det_radius > 0 else float("inf")

        if det_radius > 0 and shift > soma_shift_warn_factor * det_radius:
            warn(
                f"detected soma is {shift:.1f} away from soma_seed_point "
                f"({shift / det_radius:.1f}x the detected soma radius of {det_radius:.1f}) "
                "-- verify soma_seed_point matches this mesh/skeleton before trusting the result.",
                stacklevel=2,
            )

        # Only override detect_soma() when it clearly disagrees with the
        # annotation (wrong node/cluster picked). Reroot to the seed node, but keep
        # detect_soma()'s radius estimate as the soma bootstrap so the merge loop
        # still collapses the right nodes instead of stalling on a single node.
        if det_radius > 0 and shift > soma_seed_reroot_factor * det_radius:
            seed_node = int(np.argmin(np.linalg.norm(skel.nodes - seed_point, axis=1)))
            skel = skel.reroot(node_id=seed_node, set_soma_ntype=True, verbose=verbose)
            # skel.reroot() no-ops (incl. skipping the ntype update) when seed_node
            # is already node 0. Mark it explicitly so it isn't left as whatever
            # `skel.ntype[:] = 3` set above.
            skel.ntype[0] = 1
            skel.soma = Soma.from_sphere(skel.nodes[0], det_radius, verts=None)
            post_info["soma_seed_rerooted"] = True
        else:
            post_info["soma_seed_rerooted"] = False

    skel = merge_near_soma_nodes_until_stable(
        skel,
        mesh_vertices=mesh_vertices,
        inside_tol=inside_tol,
        near_factor=near_factor,
        fat_factor=fat_factor,
        verbose=verbose,
    )

    skel.bridge_gaps(
        bridge_max_factor=None,
        bridge_recalc_after=None,
        rebuild_mst=False,
        verbose=verbose,
    )

    if skel.nodes.shape[0] > 1:
        skel = skel.rebuild_mst(verbose=verbose)
        skel = skel.prune_neurites(
            mesh_vertices=mesh_vertices,
            tip_extent_factor=tip_extent_factor,
            stem_extent_factor=stem_extent_factor,
            drop_single_node_branches=True,
            verbose=verbose,
        )

    return skel, post_info


def _soma_radius_to_reconnect(skel: Skeleton) -> float:
    """Smallest soma radius that brings every disconnected component's nearest
    node within reach of merge_near_soma_nodes' `near_factor * r_soma` test."""
    g = ig.Graph(n=len(skel.nodes), edges=[tuple(map(int, e)) for e in skel.edges], directed=False)
    membership = np.asarray(g.components().membership)
    soma_cid = membership[0]
    other_cids = set(membership.tolist()) - {soma_cid}
    if not other_cids:
        return float(skel.soma.spherical_radius) or 1.0

    d2c = np.linalg.norm(skel.nodes - np.asarray(skel.soma.center), axis=1)
    return float(max(d2c[membership == cid].min() for cid in other_cids))


def connect_skeleton_without_mesh(
        skel: Skeleton,
        *,
        soma_radius_nm: float | None = None,
        soma_radius_margin: float = 1.05,
        near_factor: float = 1.2,
        fat_factor: float = 0.20,
        bridge_max_factor: float | None = None,
        bridge_recalc_after: int | None = None,
        verbose: bool = False,
) -> tuple[Skeleton, dict]:
    """Mesh-free counterpart to detect_soma_and_connect_skeleton(), for a
    skeleton with no mesh at all (e.g. an externally supplied SWC skeleton).

    An SWC-derived soma is often just a point (radius ~ 0, from a missing or
    unreliable SWC radius column). merge_near_soma_nodes()'s near/fat test is
    gated on `near_factor * r_soma`, so a ~0 soma radius means it never
    triggers -- primary neurites that were traced as separate root branches
    (not graph-linked to the soma node in the source file) stay disconnected.

    This gives the soma a physically plausible radius first -- `soma_radius_nm`
    if given, else the largest soma-to-nearest-node gap across all
    currently-disconnected components (so every one of them is guaranteed to
    fall inside the merge radius) -- then runs the same merge_near_soma_nodes /
    bridge_gaps / rebuild_mst sequence the mesh-based pipeline uses, minus
    detect_soma() and prune_neurites() (which need mesh vertices / node2verts
    that don't exist here). A no-op if the skeleton is already connected.
    """
    post_info = {'ran': False}
    if skel.check_connectivity():
        return skel, post_info
    post_info['ran'] = True

    if soma_radius_nm is None:
        soma_radius_nm = _soma_radius_to_reconnect(skel) * soma_radius_margin
    post_info['soma_radius_nm'] = float(soma_radius_nm)
    skel.soma = Soma.from_sphere(skel.soma.center, soma_radius_nm, verts=None)

    skel = merge_near_soma_nodes_until_stable(
        skel,
        mesh_vertices=None,
        near_factor=near_factor,
        fat_factor=fat_factor,
        verbose=verbose,
    )

    skel.bridge_gaps(
        bridge_max_factor=bridge_max_factor,
        bridge_recalc_after=bridge_recalc_after,
        rebuild_mst=False,
        verbose=verbose,
    )

    if skel.nodes.shape[0] > 1:
        skel = skel.rebuild_mst(verbose=verbose)

    post_info['connected'] = bool(skel.check_connectivity())
    if not post_info['connected']:
        warn(f"connect_skeleton_without_mesh: skeleton still disconnected after "
             f"merge+bridge (soma_radius_nm={soma_radius_nm:.1f})", stacklevel=2)

    return skel, post_info


def warp_skeleton(
        skel: Skeleton,
        surface_mapping: dict,
        *,
        voxel_resolution: float | list[float | int] = [1.0, 1.0, 1.0],
        on_sac_pos: float = 0.0,
        off_sac_pos: float = 12.0,
        skeleton_nodes_scale: float = 1.0,
        conformal_jump: int | None = None,
        backward_compatible: bool = False,
        verbose: bool = False,
) -> tuple[Skeleton, dict]:
    """
    Flatten skeleton using global mapping.
    See pywarper.warp_skeleton for details.
    """
    post_info = dict()

    nodes = (
            skel.nodes.astype(float) * skeleton_nodes_scale
    )  # scale to the surface unit, which is often μm

    if verbose:
        print("[pywarper] Warping skeleton...")
        start_time = time.time()

    warped_nodes, med_z_on, med_z_off = warp_nodes(
        nodes,
        surface_mapping,
        conformal_jump=conformal_jump,
        backward_compatible=backward_compatible,
    )

    normalized_nodes = normalize_nodes(
        warped_nodes,
        med_z_on=med_z_on,
        med_z_off=med_z_off,
        on_sac_pos=on_sac_pos,
        off_sac_pos=off_sac_pos,
    )

    normalized_nodes /= skeleton_nodes_scale

    if verbose:
        print(f"    done in {time.time() - start_time:.2f} seconds.")

    normalized_soma = deepcopy(skel.soma)
    normalized_soma.center = (
            normalized_nodes[0] * voxel_resolution
    )  # soma is at the first node

    skel_norm = Skeleton(
        soma=normalized_soma,
        nodes=normalized_nodes * voxel_resolution,
        edges=skel.edges,
        radii=skel.radii,
        ntype=skel.ntype,
        node2verts=skel.node2verts,
        vert2node=skel.vert2node,
        meta=skel.meta.copy(),
    )

    skel_norm.extra['nodes_raw'] = nodes

    return skel_norm, post_info


def reroot_if_soma_in_ipl(skel: Skeleton, z_min: float = -5.0, z_max: float = 22.0) -> Skeleton:
    """Reject a soma detection that landed inside the IPL -- real somas never
    sit there, so this indicates a bad detection (e.g. a truncated mesh).
    Rerooting to the most-vitread (min-z) leaf gives a better-placed root than
    keeping the implausible one; the new root is not marked as a soma.

    Assumes `skel` has already been through `warp_skeleton` (z = IPL depth,
    0 = ON-SAC, 12 = OFF-SAC).
    """
    if z_min <= skel.soma.center[2] <= z_max:
        skel = skel.reroot(axis="z", mode="min", prefer_leaves=True, rebuild_mst=True, verbose=False)
        skel.ntype[skel.ntype == 1] = 3
        skel.ntype[0] = -1
    return skel


def postprocess_axon(
        skel: Skeleton,
        *,
        ais_xyz_um: tuple[float, float, float] | None,
        vanishing_point_xy: np.ndarray | None = None,
        drop_proximal_um: float = 150.0,
        max_angle_deg: float = 45.0,
        max_meanz_axon: float = -15,
        max_ais_dist_um: float | None = None,
        max_ais_dz_um: float | None = None,
        min_field_diameter_um: float | None = None,
        max_field_diameter_um: float | None = None,
        cone_halfangle_deg: float = 40.0,
        max_axon_cone_crowding: float | None = None,
        axon_deep_z: float | None = None,
        min_axon_deep_nodes: int = 10,
        min_axon_main_path_frac: float | None = None,
        rescue_isolated_axon: bool = False,
        min_axon_z_drop_um: float = 5.0,
        min_rescue_distal_nodes: int = 5,
        max_subtree_eval_um: float = 250.0,
        reset_axon_ntypes: bool = True,
        verbose: bool = False,
        plot: bool = False,
):
    post_info = {}
    if ais_xyz_um is not None:
        post_info['input_ais'] = ais_xyz_um

    detected_axon, ais, status, metrics = detect_axon(
        skel=skel,
        ais_xyz_um=ais_xyz_um,
        vanishing_point_xy=vanishing_point_xy,
        drop_proximal_um=drop_proximal_um,
        max_angle_deg=max_angle_deg,
        max_meanz_axon=max_meanz_axon,
        max_ais_dist_um=max_ais_dist_um,
        max_ais_dz_um=max_ais_dz_um,
        min_field_diameter_um=min_field_diameter_um,
        max_field_diameter_um=max_field_diameter_um,
        cone_halfangle_deg=cone_halfangle_deg,
        max_axon_cone_crowding=max_axon_cone_crowding,
        axon_deep_z=axon_deep_z,
        min_axon_deep_nodes=min_axon_deep_nodes,
        min_axon_main_path_frac=min_axon_main_path_frac,
        rescue_isolated_axon=rescue_isolated_axon,
        min_axon_z_drop_um=min_axon_z_drop_um,
        min_rescue_distal_nodes=min_rescue_distal_nodes,
        max_subtree_eval_um=max_subtree_eval_um,
        reset_axon_ntypes=reset_axon_ntypes,
        plot_edgecases=plot,
        plot_normal_outcomes=plot,
        verbose=verbose,
    )
    post_info['detected_axon'] = detected_axon
    post_info['detected_axon_status'] = status
    post_info['detected_axon_ais'] = ais
    post_info.update(metrics)

    return skel, post_info


def _pick_soma_node(skel: Skeleton) -> int:
    """Return the index of the soma node (ntype==1).
    When multiple soma nodes exist, return the one closest to the cell's
    XY centroid (mean XY of all nodes)."""
    soma_nodes = np.where(skel.ntype == 1)[0]
    if len(soma_nodes) == 0:
        raise ValueError('No soma node found!')
    if len(soma_nodes) > 1:
        cell_center_xy = skel.nodes[:, :2].mean(axis=0)
        dists_xy = np.linalg.norm(skel.nodes[soma_nodes, :2] - cell_center_xy, axis=1)
        return int(soma_nodes[np.argmin(dists_xy)])
    return int(soma_nodes[0])


def order_branchpoints(
        skel: Skeleton,
) -> tuple[np.ndarray, np.ndarray]:
    """Find all branchpoints (degree >= 3) and get their on-graph distance
    to the soma. Returns branchpoints and (unitless) distances."""
    all_nodes = np.arange(len(skel.nodes))

    # exclude all degree=1 and =2 nodes from the subtree
    deg1_nodes = skel.nodes_of_degree(k=1)
    deg2_nodes = skel.nodes_of_degree(k=2)
    nonbranching_nodes = np.concatenate((deg1_nodes, deg2_nodes))
    branchpoints = all_nodes[~np.isin(all_nodes, nonbranching_nodes)]

    # order branchpoints by graph distance to soma
    skelgraph = skel._igraph()
    soma_node = _pick_soma_node(skel)
    dists_soma_to_branchpoints = np.array(skelgraph.distances(source=soma_node, target=branchpoints)[0])

    return branchpoints, dists_soma_to_branchpoints


def filter_backward_neighbors(
        skel: Skeleton,
        neighbors: np.ndarray,
        branchpoint: np.ndarray,
):
    """For the neighbors of a branchpoint, remove those that are closer
    to the soma than the branchpoint itself (to avoid walking backwards
    on the skeleton)"""
    skelgraph = skel._igraph()
    soma_node = _pick_soma_node(skel)

    dist_branchpoint_to_soma = skelgraph.distances(source=soma_node, target=branchpoint)[0][0]
    dist_neighbors_to_soma = np.array(skelgraph.distances(source=soma_node, target=neighbors)[0])
    neighbors = neighbors[dist_neighbors_to_soma > dist_branchpoint_to_soma]

    return neighbors


def plot_skel_highlight_nodes(
        skel: Skeleton,
        *,
        highlight_nodes: list[int] | np.ndarray,
        label: str | None = None,
        max_meanz_axon: float | None = None,
):
    """Plots YZ view of the skeleton, with selected nodes highlighted
    and the meanz threshold for axon detection as a hline"""
    _, ax = plt.subplots(1, 1, figsize=(10, 5))

    sk.plot2d(skel=skel, plane='yz', ax=ax)

    highlight_nodes_yz = skel.nodes[highlight_nodes, 1:]
    ax.scatter(*highlight_nodes_yz.T, s=10, lw=2, c='tab:blue', label=label)

    allnodes_y = skel.nodes[:, 1]
    if max_meanz_axon is not None:
        ax.hlines(y=max_meanz_axon, xmin=min(allnodes_y), xmax=max(allnodes_y), colors='k')

    ax.legend(loc=(1, 0.2))
    plt.show()


def _distal_centroids(
        soma_xys: list[np.ndarray],
        axon_xys: list[np.ndarray],
        drop_proximal_um: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (soma_xys, distal_centroids, valid_indices) arrays.
    Entries with fewer than 5 distal nodes are dropped; valid_indices maps
    rows of the returned arrays back to the original input positions."""
    valid_soma, valid_distal, valid_indices = [], [], []
    for i, (soma_xy, axon_xy) in enumerate(zip(soma_xys, axon_xys)):
        axon_xy = np.asarray(axon_xy)
        if axon_xy.shape[1] > 2:
            axon_xy = axon_xy[:, :2]
        dists = np.linalg.norm(axon_xy - soma_xy[:2], axis=1)
        distal = axon_xy[dists >= drop_proximal_um]
        if len(distal) < 5:
            continue
        valid_soma.append(soma_xy[:2])
        valid_distal.append(distal.mean(axis=0))
        valid_indices.append(i)
    return np.array(valid_soma), np.array(valid_distal), np.array(valid_indices, dtype=int)


def _rotate_xy(vectors: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate (N, 2) direction vectors by `angle_deg` degrees in-plane."""
    theta = np.radians(angle_deg)
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])
    return vectors @ R.T


def estimate_axon_vanishing_point(
        soma_xys: list[np.ndarray],
        axon_xys: list[np.ndarray],
        *,
        drop_proximal_um: float = 150.0,
        plot_n: int = 0,
) -> np.ndarray | None:
    """Estimate the XY vanishing point toward which all axons converge.

    Parameters
    ----------
    soma_xys:
        Soma XY (or XYZ) position for each cell, one entry per cell.
    axon_xys:
        Axon node positions for each cell ((N, 2) or (N, 3) arrays).
        Only XY is used.
    drop_proximal_um:
        Axon nodes within this distance (µm) from the soma are ignored
        when computing the distal direction.
    plot_n:
        Number of axons to include in a diagnostic plot.  0 disables plotting.

    Returns
    -------
    vanishing_point_xy as a (2,) array in µm, or None if fewer than 2 valid
    axons were found.
    """
    soma_arr, distal_arr, _ = _distal_centroids(soma_xys, axon_xys, drop_proximal_um)

    if len(soma_arr) < 2:
        warn('estimate_axon_vanishing_point: fewer than 2 valid axons found.')
        return None

    # Least-squares vanishing point: minimise sum of squared perpendicular
    # distances from point x to each ray (soma -> distal centroid).
    I2 = np.eye(2)
    A = np.zeros((2, 2))
    b = np.zeros(2)
    for s, d in zip(soma_arr, distal_arr):
        direction = d - s
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            continue
        d_hat = direction / norm
        M = I2 - np.outer(d_hat, d_hat)
        A += M
        b += M @ s

    vanishing_point_xy = np.linalg.solve(A, b)
    print(f'Estimated vanishing point (XY, µm): {vanishing_point_xy}')
    print(f'  (from {len(soma_arr)} axons, drop_proximal_um={drop_proximal_um})')

    if plot_n > 0:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(soma_arr), size=min(plot_n, len(soma_arr)), replace=False)

        fig, ax = plt.subplots(figsize=(8, 10))
        for i in idx:
            s, d = soma_arr[i], distal_arr[i]
            ray_end = s + 5.0 * (d - s)
            ax.plot([s[0], ray_end[0]], [s[1], ray_end[1]], alpha=0.35, lw=0.9)

        ax.scatter(distal_arr[idx, 0], distal_arr[idx, 1], s=12, c='red', zorder=5, label='distal centroids')
        ax.scatter(soma_arr[idx, 0], soma_arr[idx, 1], s=12, c='blue', zorder=5, label='somata')
        ax.scatter(*vanishing_point_xy, s=250, c='green', marker='*', zorder=10, label='vanishing point')
        ax.set_aspect('equal')
        ax.set_title(f'Axon rays — vanishing point estimate (n={len(soma_arr)}, showing {len(idx)})')
        ax.legend()
        plt.tight_layout()
        plt.show()

    return vanishing_point_xy


def test_axon_angle_filter(
        soma_xys: list[np.ndarray],
        axon_xys: list[np.ndarray],
        vanishing_point_xy: np.ndarray,
        *,
        drop_proximal_um: float = 150.0,
        max_angle_deg: float = 45.0,
        augment_angle: float = 0.0,
        plot_n: int = 0,
) -> dict:
    """Report how many axons pass the vanishing-point angle filter.

    Parameters
    ----------
    soma_xys, axon_xys:
        Same as for `estimate_axon_vanishing_point`.
    vanishing_point_xy:
        The estimated or manually set target point in XY (µm).
    drop_proximal_um, max_angle_deg:
        Filter parameters (same as in `detect_axon`).
    augment_angle:
        Rotate every distal direction by this many degrees before testing.
        Set to e.g. 90 or 180 to see how the filter behaves on deliberately
        wrong directions — a useful sanity check that the filter is
        discriminating.
    plot_n:
        Number of axons to include in a diagnostic plot.  0 disables plotting.

    Returns
    -------
    dict with keys ``n_total``, ``n_valid`` (enough distal nodes),
    ``n_pass``, ``n_fail``, ``pass_rate``, ``angles_deg``.
    """
    soma_arr, distal_arr, valid_indices = _distal_centroids(soma_xys, axon_xys, drop_proximal_um)

    directions = distal_arr - soma_arr  # (N, 2)
    if augment_angle != 0.0:
        directions = _rotate_xy(directions, augment_angle)

    dir_to_vp = vanishing_point_xy - soma_arr  # (N, 2)

    norms_d = np.linalg.norm(directions, axis=1)
    norms_v = np.linalg.norm(dir_to_vp, axis=1)
    valid = (norms_d >= 1e-6) & (norms_v >= 1e-6)

    angles = np.full(len(soma_arr), np.nan)
    cos_a = np.einsum('ij,ij->i', directions[valid], dir_to_vp[valid]) / (norms_d[valid] * norms_v[valid])
    angles[valid] = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

    passes = valid & (angles <= max_angle_deg)
    n_valid = valid.sum()
    n_pass = passes.sum()

    label = f'augment={augment_angle}°' if augment_angle != 0.0 else 'real'
    print(f'[{label}]  valid={n_valid}  pass={n_pass}/{n_valid}  '
          f'({100 * n_pass / n_valid:.1f}%)  '
          f'mean_angle={np.nanmean(angles):.1f}°  '
          f'(drop_proximal={drop_proximal_um} µm, max_angle={max_angle_deg}°)')

    if plot_n > 0:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(soma_arr), size=min(plot_n, len(soma_arr)), replace=False)

        fig, ax = plt.subplots(figsize=(8, 10))
        for i in idx:
            s = soma_arr[i]
            d_end = s + 5.0 * directions[i]
            color = 'tab:green' if passes[i] else 'tab:red'
            ax.plot([s[0], d_end[0]], [s[1], d_end[1]], alpha=0.5, lw=0.9, c=color)

        ax.scatter(*vanishing_point_xy, s=250, c='black', marker='*', zorder=10, label='vanishing point')
        # legend proxies
        ax.plot([], [], c='tab:green', label=f'pass (≤{max_angle_deg}°)')
        ax.plot([], [], c='tab:red', label=f'fail (>{max_angle_deg}°)')
        ax.set_aspect('equal')
        ax.set_title(f'Angle filter — {label}  ({n_pass}/{n_valid} pass)')
        ax.legend()
        plt.tight_layout()
        plt.show()

    has_passed = np.full(len(soma_xys), -1, dtype=int)
    has_passed[valid_indices[passes]] = 1
    has_passed[valid_indices[valid & ~passes]] = 0

    return dict(
        n_total=len(soma_xys),
        n_valid=int(n_valid),
        n_pass=int(n_pass),
        n_fail=int(n_valid - n_pass),
        pass_rate=float(n_pass / n_valid) if n_valid > 0 else float('nan'),
        angles_deg=angles,
        has_passed=has_passed,
    )


def _angle_to_vanishing_point_deg(
        subtree_xy: np.ndarray,
        ais_xy: np.ndarray,
        vanishing_point_xy: np.ndarray,
        drop_proximal_um: float,
) -> float | None:
    """Return the angle (degrees) between the distal subtree direction and the
    direction toward `vanishing_point_xy`, both measured from `ais_xy`.
    Returns None when too few distal nodes survive the proximal drop."""
    dists = np.linalg.norm(subtree_xy - ais_xy, axis=1)
    distal_xy = subtree_xy[dists >= drop_proximal_um]
    if len(distal_xy) < 5:
        return None
    distal_centroid = distal_xy.mean(axis=0)
    dir_distal = distal_centroid - ais_xy
    dir_target = vanishing_point_xy - ais_xy
    norm_d = np.linalg.norm(dir_distal)
    norm_t = np.linalg.norm(dir_target)
    if norm_d < 1e-6 or norm_t < 1e-6:
        return None
    cos_a = np.clip(np.dot(dir_distal, dir_target) / (norm_d * norm_t), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def find_deepest_subtree(
        skel: Skeleton,
        *,
        branchpoints: list[int] | np.ndarray,
        dists_soma_to_branchpoints: list[int] | np.ndarray,
        processed_branchpoints: list[int] | None = None,
        minnodes_axon: int = 10,
        max_meanz_axon: float = -15,
        vanishing_point_xy: np.ndarray | None = None,
        drop_proximal_um: float = 150.0,
        max_angle_deg: float = 45.0,
        max_subtree_eval_um: float = 250.0,
        verbose: bool = False,
        plot_normal_outcomes: bool = False,
        plot_edgecases: bool = False,
) -> tuple[int | list[int] | None, list[int] | list[list[int]] | None, str]:
    """Starting from the soma, iterates over the branchpoints of a skeleton and
    looks for the first subtrees that lies below `max_meanz_axon` on average.
    Short branches are ignored, multiple axon-like subtrees are returned
    with a warning.

    When `vanishing_point_xy` is provided the distal direction of each candidate
    axon subtree (nodes further than `drop_proximal_um` µm from the AIS) is
    checked against the direction toward that point.  Candidates whose distal
    direction deviates by more than `max_angle_deg` are rejected as false
    positives.

    `max_subtree_eval_um` limits the portion of each subtree used for the Z and
    angle checks to the first N µm from the AIS, ignoring unreliable distal
    segments."""

    if processed_branchpoints is None:
        processed_branchpoints = []

    # select branchpoint closest to soma on graph for processing in this call
    sort_idx = np.argsort(dists_soma_to_branchpoints)
    branchpoint = branchpoints[sort_idx][0]
    neighbors = np.array(skel.neighbors(branchpoint))
    neighbors = filter_backward_neighbors(
        skel=skel,
        neighbors=neighbors,
        branchpoint=branchpoint)

    # check all subtrees starting at the branchpoint's neighbors
    if verbose:
        print(f'Looking for axon around branchpoint {branchpoint} '
              f'(remaining branchpoint list length: {len(branchpoints)})')
    subtree_nodes_not_promising = []
    subtrees_axon = []
    rootnodes_axon = []
    for neighbor in neighbors:
        if verbose:
            print(f'--- subtree for neighbor {neighbor}', end='')

        subtree = skel.extract_neurites(root=neighbor)

        # restrict evaluation to the first max_subtree_eval_um µm from the AIS
        ais_pos = skel.nodes[neighbor]
        dists_from_ais = np.linalg.norm(skel.nodes[subtree] - ais_pos, axis=1)
        subtree_eval = np.array(subtree)[dists_from_ais <= max_subtree_eval_um]
        if len(subtree_eval) == 0:
            subtree_eval = np.array(subtree)

        subtree_z = skel.nodes[subtree_eval, 2]
        subtree_meanz = np.mean(subtree_z)

        ## all promising subtrees (with at least some deep-lying nodes) will be processed
        ispromising = sum(subtree_z < max_meanz_axon) >= 10
        ## axon subtrees will be returned immediately
        isaxon = (len(subtree_eval) >= 10) and (subtree_meanz < max_meanz_axon)

        if verbose:
            print(f' - z={subtree_meanz:.2f} n={len(subtree_eval)}/{len(subtree)}- ', end='')

        if isaxon and vanishing_point_xy is not None:
            ais_xy = ais_pos[:2]
            subtree_xy = skel.nodes[subtree_eval, :2]
            angle = _angle_to_vanishing_point_deg(
                subtree_xy=subtree_xy,
                ais_xy=ais_xy,
                vanishing_point_xy=vanishing_point_xy,
                drop_proximal_um=drop_proximal_um,
            )
            if angle is not None and angle > max_angle_deg:
                isaxon = False
                if verbose:
                    print(f' - angle filter rejected (angle={angle:.1f}°) - ', end='')

        if ispromising:
            if verbose:
                print('..is promising')
        else:
            subtree_nodes_not_promising += subtree
            if verbose:
                print('..is NOT promising')

        if isaxon:
            subtrees_axon.append(subtree)
            rootnodes_axon.append(neighbor)

    processed_branchpoints.append(branchpoint)

    # if exactly one axon found, return
    if len(subtrees_axon) == 1:
        if verbose:
            print('Axon found!')

        axon = subtrees_axon[0]
        ais = rootnodes_axon[0]

        if plot_normal_outcomes:
            plot_skel_highlight_nodes(
                skel=skel,
                highlight_nodes=axon,
                label='axon',
                max_meanz_axon=max_meanz_axon)

        return axon, ais, 'Axon found'

    # multiple axon-subtrees: warn
    elif len(subtrees_axon) > 1:
        if plot_edgecases:
            for i, axon in enumerate(subtrees_axon):
                plot_skel_highlight_nodes(
                    skel=skel,
                    highlight_nodes=axon,
                    label=f'axon {i}',
                    max_meanz_axon=max_meanz_axon)
        if verbose:
            warn('Multiple or branching axon found... --- returning both')
        return subtrees_axon, rootnodes_axon, 'Multiple axons found'

    # no axons yet: continue with the next-closest branchpoint that is on a promising subtree
    else:
        ## remove the processed branchpoint and all non-promising subtrees from branchpoint list
        nodes_to_remove = subtree_nodes_not_promising + [branchpoint]
        branchpoints_to_remove = np.isin(branchpoints, nodes_to_remove)
        branchpoints = branchpoints[~branchpoints_to_remove]
        dists_soma_to_branchpoints = dists_soma_to_branchpoints[~branchpoints_to_remove]

        # if no promising branchpoints left, call it a day
        if len(branchpoints) == 0:
            if verbose:
                print('No more promising branches left - probably no axon on this cell?')

            if plot_normal_outcomes:
                plot_skel_highlight_nodes(
                    skel=skel,
                    highlight_nodes=processed_branchpoints,
                    label='processed branchpoints',
                    max_meanz_axon=max_meanz_axon)

            return None, None, 'No Axon found'


        # otherwise, got to next branchpoint
        else:
            return find_deepest_subtree(
                skel=skel,
                branchpoints=branchpoints,
                processed_branchpoints=processed_branchpoints,
                dists_soma_to_branchpoints=dists_soma_to_branchpoints,
                minnodes_axon=minnodes_axon,
                max_meanz_axon=max_meanz_axon,
                vanishing_point_xy=vanishing_point_xy,
                drop_proximal_um=drop_proximal_um,
                max_angle_deg=max_angle_deg,
                max_subtree_eval_um=max_subtree_eval_um,
                verbose=verbose,
                plot_normal_outcomes=plot_normal_outcomes,
                plot_edgecases=plot_edgecases)


def _dendritic_field_diameter_um(
        skel: Skeleton,
        exclude_node_idx: np.ndarray | list[int],
) -> tuple[float, int, bool]:
    """XY convex-hull equivalent-circle diameter (µm) of the dendritic field.

    The soma node(s) (ntype==1) and the given node indices (the candidate
    axon subtree(s)) are excluded, so the diameter reflects the dendritic
    arbor only. Returns (diameter_um, n_points, degenerate); diameter is 0.0
    when fewer than 3 points remain or the hull is degenerate (collinear)."""
    keep = np.ones(len(skel.nodes), dtype=bool)
    keep[skel.ntype == 1] = False
    exclude_node_idx = np.asarray(exclude_node_idx, dtype=int)
    if exclude_node_idx.size:
        keep[exclude_node_idx] = False

    pts = skel.nodes[keep, :2]
    n_points = int(pts.shape[0])
    if n_points < 3:
        return 0.0, n_points, False
    try:
        hull = compute_convex_hull_features(pts)
    except QhullError:
        return 0.0, n_points, True
    return float(hull['hull_diameter']), n_points, False


def _cone_crowding_fraction(
        skel: Skeleton,
        soma_xyz: np.ndarray,
        axon_node_idx: np.ndarray | list[int],
        *,
        drop_proximal_um: float,
        cone_halfangle_deg: float,
        min_axon_z_drop_um: float,
        crowd_min_dist_um: float = 20.0,
) -> tuple[float, np.ndarray, int, int]:
    """Fraction of the dendritic arbor that shares the candidate axon's path: same
    XY heading from the soma AND descending like the axon. A low value means the
    axon heads off on its own (isolated, like an RGC axon diving toward the optic
    nerve while dendrites spread outward in-plane); a high value means many
    neurites go the same way and depth (bushy AC clutter).

    The direction test is in XY only, with a separate depth test, because the
    warped space is anisotropic (z is in IPL units, xy in µm): a full 3D cone
    around a shallow-pitched axon would wrongly count in-plane dendrites that merely
    share its XY heading. `min_axon_z_drop_um` defines "descending" (z at least this
    far below the soma). The axon's XY heading is taken from its nodes beyond
    `drop_proximal_um`; dendrite nodes within `crowd_min_dist_um` of the soma are
    ignored (noisy direction / soma blob). Returns
    (crowding, axon_xy_dir, n_dend_crowding, n_dend_total); crowding is 0.0 when
    there are no dendrite nodes to compare against."""
    axon_node_idx = np.asarray(axon_node_idx, dtype=int)
    soma_z = float(soma_xyz[2])

    # axon XY heading: soma -> mean of the candidate's distal nodes (XY only)
    axon_pts = skel.nodes[axon_node_idx]
    axon_far = np.linalg.norm(axon_pts - soma_xyz, axis=1) > drop_proximal_um
    ref_pts = axon_pts[axon_far] if np.any(axon_far) else axon_pts
    axon_dir = ref_pts[:, :2].mean(axis=0) - soma_xyz[:2]
    norm = float(np.linalg.norm(axon_dir))
    if norm < 1e-9:
        return 0.0, np.zeros(2), 0, 0
    axon_dir = axon_dir / norm

    # dendrite nodes: everything except soma and the candidate, beyond a small radius
    keep = np.ones(len(skel.nodes), dtype=bool)
    keep[skel.ntype == 1] = False
    if axon_node_idx.size:
        keep[axon_node_idx] = False
    dend = skel.nodes[keep]
    dend = dend[np.linalg.norm(dend - soma_xyz, axis=1) > crowd_min_dist_um]
    n_total = int(dend.shape[0])
    if n_total == 0:
        return 0.0, axon_dir, 0, 0

    dend_xy = dend[:, :2] - soma_xyz[:2]
    dend_xy_dir = dend_xy / np.linalg.norm(dend_xy, axis=1, keepdims=True)
    in_cone = (dend_xy_dir @ axon_dir) >= np.cos(np.radians(cone_halfangle_deg))
    descending = dend[:, 2] <= soma_z - min_axon_z_drop_um
    n_crowd = int((in_cone & descending).sum())
    return n_crowd / n_total, axon_dir, n_crowd, n_total


def _isolated_primary_neurite_candidates(
        skel: Skeleton,
        soma_xyz: np.ndarray,
        *,
        drop_proximal_um: float,
        vanishing_point_xy: np.ndarray | None,
        max_angle_deg: float,
        min_axon_z_drop_um: float,
        min_distal_nodes: int,
) -> list[tuple[list[int], int]]:
    """Rescue generator for short/shallow axons that the deep-z branchpoint walk
    misses. Enumerates the primary neurites hanging directly off the soma (node 0)
    and keeps those that (a) descend below the soma by at least `min_axon_z_drop_um`
    and (b) point toward the vanishing point (when provided). Isolation is not
    tested here -- that is the caller's cone-crowding gate.

    Returns (axon_nodes, ais_node) candidates, where ais_node is the soma neighbour."""
    soma_z = float(soma_xyz[2])
    candidates: list[tuple[list[int], int]] = []
    for nb in skel.neighbors(0):
        nodes_arr = np.asarray(skel.extract_neurites(root=int(nb)), dtype=int)
        dist = np.linalg.norm(skel.nodes[nodes_arr] - soma_xyz, axis=1)
        distal = nodes_arr[dist > drop_proximal_um]
        if distal.size < min_distal_nodes:
            continue
        # must descend below the soma (axons head vitread toward the fibre layer)
        if float(skel.nodes[distal, 2].mean()) > soma_z - min_axon_z_drop_um:
            continue
        # must point toward the vanishing point, if one is provided
        if vanishing_point_xy is not None:
            angle = _angle_to_vanishing_point_deg(
                subtree_xy=skel.nodes[distal, :2],
                ais_xy=soma_xyz[:2],
                vanishing_point_xy=np.asarray(vanishing_point_xy, dtype=float),
                drop_proximal_um=drop_proximal_um,
            )
            if angle is not None and angle > max_angle_deg:
                continue
        candidates.append((list(nodes_arr), int(nb)))
    return candidates


def _axon_shape_stats(
        skel: Skeleton,
        axon_node_idx: np.ndarray | list[int],
        ais_node: int,
        *,
        axon_deep_z: float,
) -> tuple[int, float]:
    """Shape descriptors for a candidate axon subtree.

    - ``n_deep``: number of candidate nodes below ``axon_deep_z``. Real axons
      eventually reach genuine axon depth even if they start shallow / point the
      wrong way near the soma; dendritic false positives never get that deep.
    - ``main_path_frac``: length of the longest AIS->tip path over the candidate's
      total path length. A real axon is dominated by a single neurite (~1.0, with
      only small collaterals); a heavily-branching dendritic tree is well below 1.

    Returns ``(n_deep, main_path_frac)``; ``main_path_frac`` is 1.0 for a
    single-node or zero-length candidate."""
    axon_node_idx = np.asarray(axon_node_idx, dtype=int)
    n_deep = int((skel.nodes[axon_node_idx, 2] < axon_deep_z).sum())

    node_set = {int(i) for i in axon_node_idx}
    ids = sorted(node_set)
    remap = {n: i for i, n in enumerate(ids)}
    edges, weights = [], []
    for a, b in skel.edges:
        a, b = int(a), int(b)
        if a in node_set and b in node_set:
            edges.append((remap[a], remap[b]))
            weights.append(float(np.linalg.norm(skel.nodes[a] - skel.nodes[b])))

    total_len = float(sum(weights))
    if total_len <= 0.0 or int(ais_node) not in remap:
        return n_deep, 1.0

    g = ig.Graph(n=len(ids), edges=edges)
    g.es['weight'] = weights
    dists = np.asarray(g.distances(source=remap[int(ais_node)], weights='weight')[0], dtype=float)
    dists[~np.isfinite(dists)] = 0.0
    return n_deep, float(dists.max()) / total_len


def detect_axon(
        skel: Skeleton,
        *,
        ais_xyz_um: tuple[float, float, float] | None = None,
        minnodes_axon: int = 10,
        max_meanz_axon: float = -15,
        vanishing_point_xy: np.ndarray | None = None,
        drop_proximal_um: float = 200.0,
        max_angle_deg: float = 45.0,
        max_ais_dist_um: float | None = None,
        max_ais_dz_um: float | None = None,
        min_field_diameter_um: float | None = None,
        max_field_diameter_um: float | None = None,
        cone_halfangle_deg: float = 40.0,
        max_axon_cone_crowding: float | None = None,
        axon_deep_z: float | None = None,
        min_axon_deep_nodes: int = 10,
        min_axon_main_path_frac: float | None = None,
        rescue_isolated_axon: bool = False,
        min_axon_z_drop_um: float = 5.0,
        min_rescue_distal_nodes: int = 5,
        max_subtree_eval_um: float = 250.0,
        reset_axon_ntypes: bool = True,
        verbose: bool = False,
        plot_normal_outcomes: bool = False,
        plot_edgecases: bool = False,
) -> tuple[bool, list, str, dict]:
    """Detect axon in the skeleton and set the types of the axon nodes accordingly.

    Returns ``(detected_axon, ais, status, metrics)``. ``metrics`` is a flat dict
    of measured quantities (field diameter, AIS distances, ...) recorded on every
    path so thresholds can be calibrated from population distributions.

    `vanishing_point_xy`, `drop_proximal_um`, and `max_angle_deg` together
    define an optional direction filter: candidate axon subtrees whose distal
    direction (beyond `drop_proximal_um` µm from the AIS) deviates from the
    vanishing point by more than `max_angle_deg` are rejected as false
    positives.  Pass `vanishing_point_xy=None` to disable the filter.

    RGC-specific gates (each disabled when its threshold is None):
    - `max_ais_dist_um`: reject a candidate whose AIS is further than this
      (µm, Euclidean) from the soma center.
    - `max_ais_dz_um`: reject a candidate whose AIS z differs from the soma z by
      more than this (µm). Axons originate near the soma, especially in z.
    - `min_field_diameter_um` / `max_field_diameter_um`: only keep axons when the
      XY dendritic-field diameter (convex-hull equivalent circle, EXCLUDING the
      candidate axon nodes and soma) lies within this band. Below the band the
      cell is too small to be an RGC (AC/BC/glia); above it, it is a wide-field
      AC. The band is measured after AIS filtering so AIS-rejected subtrees count
      as dendrites.
    - `max_axon_cone_crowding` (+ `cone_halfangle_deg`): isolation gate. Reject a
      candidate when too much of the dendritic arbor shares its direction from the
      soma (see `_cone_crowding_fraction`). An RGC axon heads off on its own
      (crowding ~0); a bushy AC's low-z neurite sits in a crowd (high crowding).
    - `axon_deep_z` (+ `min_axon_deep_nodes`): depth gate. `max_meanz_axon` lets an
      axon start shallow, but a real axon must *eventually* reach genuine depth, so
      require at least `min_axon_deep_nodes` candidate nodes below `axon_deep_z`.
    - `min_axon_main_path_frac`: branchiness gate. A real axon is dominated by a
      single neurite (longest-path length is ~all of its length, with only small
      collaterals); reject candidates whose main-path fraction is below this, i.e.
      heavily-branching dendritic trees.

    Short/shallow axon rescue (`rescue_isolated_axon`): when the deep-z branchpoint
    walk finds nothing, primary neurites off the soma that descend by at least
    `min_axon_z_drop_um` (and point toward the vanishing point) are proposed as
    candidates and then subjected to the same AIS / isolation / field gates. This
    catches clearly-isolated short axons that never reach `max_meanz_axon`.

    When several candidates survive every gate, the single most isolated (lowest
    crowding) is chosen -- RGCs have one axon; polyaxonal-AC multi-axon output is
    intentionally not produced."""

    metrics = {
        'field_diameter_um': None,
        'field_n_points': None,
        'field_degenerate': False,
        'ais_dist_um': None,
        'ais_dz_um': None,
        'axon_cone_crowding': None,
        'axon_cone_crowding_all': None,
        'n_dend_in_cone': None,
        'n_dend_total': None,
        'axon_n_deep_nodes': None,
        'axon_n_deep_nodes_all': None,
        'axon_main_path_frac': None,
        'axon_main_path_frac_all': None,
        'axon_rescued': False,
        'n_candidates_pre_ais_gate': 0,
        'n_candidates_post_ais_gate': 0,
        'axon_reject_reason': None,
    }

    if ais_xyz_um is not None:
        raise NotImplementedError("Manual annotation of AIS not implemented yet.")

    if len(skel.nodes) < 20:
        if verbose:
            warn('Aborting axon detection: Skeleton has too few nodes.')
        metrics['axon_reject_reason'] = 'too few nodes'
        return False, [], "ERR1", metrics

    if 1 not in skel.ntype:
        if verbose:
            warn('Aborting axon detection: Skeleton has no soma node.')
        metrics['axon_reject_reason'] = 'no soma'
        return False, [], "ERR2", metrics

    if reset_axon_ntypes:
        dendrite_type = 3 if np.any(skel.ntype == 3) else 0
        sk.post.set_ntype(skel, node_ids=np.where(skel.ntype == 2)[0], code=dendrite_type)

    soma_xyz = np.array(skel.soma.center)
    soma_z = float(soma_xyz[2])

    branchpoints, dists_soma_to_branchpoints = order_branchpoints(skel)
    axon, ais, status = find_deepest_subtree(
        skel=skel,
        branchpoints=branchpoints,
        dists_soma_to_branchpoints=dists_soma_to_branchpoints,
        minnodes_axon=minnodes_axon,
        max_meanz_axon=max_meanz_axon,
        vanishing_point_xy=vanishing_point_xy,
        drop_proximal_um=drop_proximal_um,
        max_angle_deg=max_angle_deg,
        max_subtree_eval_um=max_subtree_eval_um,
        verbose=verbose,
        plot_normal_outcomes=plot_normal_outcomes,
        plot_edgecases=plot_edgecases)

    # Normalize single/multiple results into one list of (axon_nodes, ais) candidates.
    if status == 'Axon found':
        candidates = [(list(axon), int(ais))]
    elif status == 'Multiple axons found':
        candidates = [(list(a), int(r)) for a, r in zip(axon, ais)]
    else:  # 'No Axon found', 'INL cell?', or anything unexpected
        candidates = []

    # --- Rescue: if the deep-z walk found nothing, look for a short/shallow but
    # clearly isolated axon among the primary neurites off the soma.
    rescued = False
    if not candidates and rescue_isolated_axon:
        candidates = _isolated_primary_neurite_candidates(
            skel,
            soma_xyz,
            drop_proximal_um=drop_proximal_um,
            vanishing_point_xy=vanishing_point_xy,
            max_angle_deg=max_angle_deg,
            min_axon_z_drop_um=min_axon_z_drop_um,
            min_distal_nodes=min_rescue_distal_nodes,
        )
        rescued = len(candidates) > 0

    if not candidates:
        metrics['axon_reject_reason'] = 'no candidate'
        return False, [], status, metrics

    metrics['n_candidates_pre_ais_gate'] = len(candidates)

    # --- AIS gates (per candidate): Euclidean distance and z-difference to soma.
    ais_dxys = [float(np.linalg.norm(skel.nodes[r, :2] - soma_xyz[:2])) for _, r in candidates]
    ais_dzs = [abs(float(skel.nodes[r][2]) - soma_z) for _, r in candidates]
    metrics['ais_dist_um'] = ais_dxys[0] if len(ais_dxys) == 1 else ais_dxys
    metrics['ais_dz_um'] = ais_dzs[0] if len(ais_dzs) == 1 else ais_dzs

    survivors = [
        (a, r) for (a, r), d, dz in zip(candidates, ais_dxys, ais_dzs)
        if (max_ais_dist_um is None or d <= max_ais_dist_um)
        and (max_ais_dz_um is None or dz <= max_ais_dz_um)
    ]
    metrics['n_candidates_post_ais_gate'] = len(survivors)

    if not survivors:
        if verbose:
            warn('Rejecting axon(s): AIS gate (distance/z) failed for all candidates.')
        metrics['axon_reject_reason'] = 'AIS gate'
        return False, [], 'AIS too far from soma', metrics

    # --- Axon-shape gates: a real axon must eventually reach genuine depth (even if
    # it starts shallow) AND be dominated by a single neurite -- not a
    # heavily-branching dendritic tree that merely dips low and points the right way.
    shapes = [
        _axon_shape_stats(
            skel, np.asarray(a, dtype=int), r,
            axon_deep_z=(axon_deep_z if axon_deep_z is not None else -np.inf),
        )
        for a, r in survivors
    ]
    metrics['axon_n_deep_nodes_all'] = [nd for nd, _ in shapes]
    metrics['axon_main_path_frac_all'] = [mf for _, mf in shapes]

    kept = [
        (sr, sh) for sr, sh in zip(survivors, shapes)
        if (axon_deep_z is None or sh[0] >= min_axon_deep_nodes)
        and (min_axon_main_path_frac is None or sh[1] >= min_axon_main_path_frac)
    ]
    if not kept:
        best_deep = max(nd for nd, _ in shapes)
        best_frac = max(mf for _, mf in shapes)
        metrics['axon_n_deep_nodes'] = best_deep
        metrics['axon_main_path_frac'] = best_frac
        if axon_deep_z is not None and best_deep < min_axon_deep_nodes:
            reason, status_txt = 'too shallow', 'Axon too shallow'
        else:
            reason, status_txt = 'too branchy', 'Axon too branchy'
        if verbose:
            warn(f'Rejecting axon(s): {reason} '
                 f'(deep_nodes={best_deep}, main_path_frac={best_frac:.2f}).')
        metrics['axon_reject_reason'] = reason
        return False, [], status_txt, metrics
    survivors = [sr for sr, _ in kept]
    shapes = [sh for _, sh in kept]

    # --- Isolation gate: how much of the dendritic arbor shares each candidate's
    # direction from the soma. A lone RGC axon has near-zero crowding; a bushy AC's
    # low-z neurite sits in a crowd. This is what rejects the MF-AC false positives.
    crowdings = [
        _cone_crowding_fraction(
            skel, soma_xyz, np.asarray(a, dtype=int),
            drop_proximal_um=drop_proximal_um,
            cone_halfangle_deg=cone_halfangle_deg,
            min_axon_z_drop_um=min_axon_z_drop_um,
        )
        for a, _ in survivors
    ]
    metrics['axon_cone_crowding_all'] = [c for c, _, _, _ in crowdings]

    if max_axon_cone_crowding is not None:
        kept = [
            (sr, cr, sh) for sr, cr, sh in zip(survivors, crowdings, shapes)
            if cr[0] <= max_axon_cone_crowding
        ]
        if not kept:
            metrics['axon_cone_crowding'] = min(c for c, _, _, _ in crowdings)
            if verbose:
                warn(f'Rejecting axon(s): not isolated (min crowding '
                     f'{metrics["axon_cone_crowding"]:.2f} > {max_axon_cone_crowding}).')
            metrics['axon_reject_reason'] = 'not isolated'
            return False, [], 'Axon not isolated', metrics
        survivors = [sr for sr, _, _ in kept]
        crowdings = [cr for _, cr, _ in kept]
        shapes = [sh for _, _, sh in kept]

    # --- Select the single most isolated candidate (RGCs have one axon).
    best = int(np.argmin([c for c, _, _, _ in crowdings]))
    survivors = [survivors[best]]
    sel_crowding, _, sel_in, sel_total = crowdings[best]
    metrics['axon_cone_crowding'] = sel_crowding
    metrics['n_dend_in_cone'] = sel_in
    metrics['n_dend_total'] = sel_total
    metrics['axon_n_deep_nodes'] = shapes[best][0]
    metrics['axon_main_path_frac'] = shapes[best][1]
    metrics['axon_rescued'] = rescued

    # --- Field-size gate: measure the XY dendritic field EXCLUDING the selected
    # axon + soma, so wide-field ACs (too large) and small ACs/BCs/glia (too small)
    # are vetoed even after passing the z / direction / isolation tests.
    exclude = np.asarray(survivors[0][0], dtype=int)
    field_diameter, field_n, field_degenerate = _dendritic_field_diameter_um(skel, exclude)
    metrics['field_diameter_um'] = field_diameter
    metrics['field_n_points'] = field_n
    metrics['field_degenerate'] = field_degenerate

    in_band = (
        (min_field_diameter_um is None or field_diameter >= min_field_diameter_um)
        and (max_field_diameter_um is None or field_diameter <= max_field_diameter_um)
    )
    if not in_band:
        if verbose:
            warn(f'Rejecting axon(s): dendritic field diameter {field_diameter:.1f} µm '
                 f'outside RGC band [{min_field_diameter_um}, {max_field_diameter_um}].')
        metrics['axon_reject_reason'] = 'field size'
        return False, [], 'Field size out of RGC band', metrics

    # --- Label the selected axon.
    ais_node = survivors[0][1]
    sk.post.set_ntype(skel, root=ais_node, code=2)
    return True, [ais_node], 'Axon found', metrics


def apply_manual_axon(skel, *, has_axon: bool, ais_um_list=None) -> list[int]:
    """Relabel a skeleton's axon(s) from a manual annotation, in place.

    Resets any existing axon (ntype 2 -> dendrite). If ``has_axon`` and
    ``ais_um_list`` is given, labels the subtree rooted at the node nearest each
    point in ``ais_um_list`` (xyz in the skeleton's current units) as axon (ntype
    2) -- most cells have one entry, but a polyaxonal/two-axon RGC can have more.
    Returns the chosen AIS node indices (possibly empty).
    """
    axon_idx = np.where(skel.ntype == 2)[0]
    if axon_idx.size:
        dendrite_type = 3 if np.any(skel.ntype == 3) else 0
        sk.post.set_ntype(skel, node_ids=axon_idx, code=dendrite_type)
    ais_nodes = []
    if has_axon and ais_um_list:
        for ais_um in ais_um_list:
            ais_node = int(np.argmin(np.linalg.norm(skel.nodes - np.asarray(ais_um, dtype=float), axis=1)))
            sk.post.set_ntype(skel, root=ais_node, code=2)
            ais_nodes.append(ais_node)
    return ais_nodes


def calibrate_radii(skel, mesh, verbose: bool = False):
    skel.convert_unit(target_unit='nm')
    sk.post.calibrate_radii(
        skel=skel,
        mesh=mesh,
        store_key="calibrated",
        verbose=verbose,
        aggregate="trim",
        min_n_outer=20,
        min_frac_outer=0.33,
        min_verts_q_outer=90.,
        rays_num_outer=30,
        rays_thresh_outer=0.2,
    )

def reanchor_soma(
    skel,
    soma_seed_point,
    *,
    verbose: bool = True,
):
    """Reroot skel to the node closest to soma_seed_point."""
    seed_point = np.asarray(soma_seed_point, dtype=np.float64)
    seed_node = int(np.argmin(np.linalg.norm(skel.nodes - seed_point, axis=1)))
    skel = skel.reroot(node_id=seed_node, set_soma_ntype=True, verbose=verbose)
    return skel


def finalize_skel(
        skel: Skeleton,
        mesh: trimesh.Trimesh,
        *,
        global_map: dict,
        soma_seed_point_nm: np.ndarray | None = None,
        soma_ipl_exclusion_zbounds: tuple[float, float] | None = None,
        vanishing_point_xy: np.ndarray | None = None,
        drop_proximal_um: float = 150.0,
        max_angle_deg: float = 45.0,
        max_meanz_axon: float = -15,
        max_ais_dist_um: float | None = None,
        max_ais_dz_um: float | None = None,
        min_field_diameter_um: float | None = None,
        max_field_diameter_um: float | None = None,
        cone_halfangle_deg: float = 40.0,
        max_axon_cone_crowding: float | None = None,
        axon_deep_z: float | None = None,
        min_axon_deep_nodes: int = 10,
        min_axon_main_path_frac: float | None = None,
        rescue_isolated_axon: bool = False,
        min_axon_z_drop_um: float = 5.0,
        min_rescue_distal_nodes: int = 5,
        max_subtree_eval_um: float = 250.0,
        run_stage_soma: bool = True,
        run_stage_warp: bool = True,
        run_stage_axon: bool = True,
        verbose: bool = False,
) -> tuple[Skeleton, dict]:
    post_info = {}

    if run_stage_soma:
        if verbose:
            print("[finalize_skel] Finalizing skeleton - detect_soma_and_connect_skeleton...")

        skel.convert_unit(target_unit='nm')
        skel, post_info_soma = detect_soma_and_connect_skeleton(
            skel=skel,
            mesh=mesh,
            soma_seed_point=soma_seed_point_nm,
            verbose=verbose,
        )
        post_info['soma'] = post_info_soma

    if run_stage_warp:
        if verbose:
            print("[finalize_skel] Finalizing skeleton - warp_skeleton...")

        skel.convert_unit(target_unit='um')
        skel, post_info_warp = warp_skeleton(
            skel=skel,
            surface_mapping=global_map,
            verbose=verbose,
        )
        post_info['warp'] = post_info_warp

    if soma_ipl_exclusion_zbounds is not None:
        if verbose:
            print("[finalize_skel] Finalizing skeleton - rejecting implausible in-IPL soma...")
        skel.convert_unit(target_unit='um')
        skel = reroot_if_soma_in_ipl(skel, *soma_ipl_exclusion_zbounds)

    if run_stage_axon:
        if verbose:
            print("[finalize_skel] Finalizing skeleton - postprocess_axon...")
        skel.convert_unit(target_unit='um')
        skel, post_info_axon = postprocess_axon(
            skel=skel,
            ais_xyz_um=None,
            vanishing_point_xy=vanishing_point_xy,
            drop_proximal_um=drop_proximal_um,
            max_angle_deg=max_angle_deg,
            max_meanz_axon=max_meanz_axon,
            max_ais_dist_um=max_ais_dist_um,
            max_ais_dz_um=max_ais_dz_um,
            min_field_diameter_um=min_field_diameter_um,
            max_field_diameter_um=max_field_diameter_um,
            cone_halfangle_deg=cone_halfangle_deg,
            max_axon_cone_crowding=max_axon_cone_crowding,
            axon_deep_z=axon_deep_z,
            min_axon_deep_nodes=min_axon_deep_nodes,
            min_axon_main_path_frac=min_axon_main_path_frac,
            rescue_isolated_axon=rescue_isolated_axon,
            min_axon_z_drop_um=min_axon_z_drop_um,
            min_rescue_distal_nodes=min_rescue_distal_nodes,
            max_subtree_eval_um=max_subtree_eval_um,
            verbose=verbose,
        )
        post_info['class'] = post_info_axon

    skel.convert_unit(target_unit='um')
    return skel, post_info