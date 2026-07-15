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

    # merge_near_soma_nodes tests neighbors against the *current* soma radius,
    # which starts out too small for broad/irregular somas (bootstrapped from a
    # single node's radius). Each merge refits a bigger soma, so repeat until
    # a pass merges nothing new, instead of leaving real soma nodes stranded
    # outside the first pass's too-small radius.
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


def _axon_shape_stats(
        skel: Skeleton,
        axon_node_idx: np.ndarray | list[int],
        ais_node: int,
        *,
        axon_deep_z: float,
) -> tuple[int, float, np.ndarray]:
    """Shape descriptors for a candidate axon subtree.

    - ``n_deep``: number of candidate nodes below ``axon_deep_z``. Real axons
      eventually reach genuine axon depth even if they start shallow / point the
      wrong way near the soma; dendritic false positives never get that deep.
    - ``main_path_frac``: length of the longest AIS->tip path over the candidate's
      total path length. A real axon is dominated by a single neurite (~1.0, with
      only small collaterals); a heavily-branching dendritic tree is well below 1.
    - ``main_path``: ordered node indices of that longest AIS->tip path (the axon
      shaft), used for the vanishing-point direction check.

    Returns ``(n_deep, main_path_frac, main_path)``; ``main_path_frac`` is 1.0 and
    ``main_path`` is just the AIS for a single-node / zero-length candidate."""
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
        return n_deep, 1.0, np.asarray([int(ais_node)], dtype=int)

    g = ig.Graph(n=len(ids), edges=edges)
    g.es['weight'] = weights
    src = remap[int(ais_node)]
    dists = np.asarray(g.distances(source=src, weights='weight')[0], dtype=float)
    dists[~np.isfinite(dists)] = 0.0
    far = int(np.argmax(dists))
    main_path_frac = float(dists[far]) / total_len
    path = g.get_shortest_paths(src, to=far, weights='weight')[0]
    main_path = np.asarray([ids[i] for i in path], dtype=int)
    return n_deep, main_path_frac, main_path


def _main_path_vp_angle(
        skel: Skeleton,
        main_path: np.ndarray,
        soma_xyz: np.ndarray,
        vanishing_point_xy: np.ndarray,
        *,
        drop_proximal_um: float,
        min_distal_nodes: int,
) -> float | None:
    """Angle (deg) between the distal direction of the axon's main path and the
    direction from the soma to the vanishing point. Real RGC axons head toward the
    optic disc (small angle); AC neurites that merely dip deep point elsewhere
    (large angle). Uses main-path nodes beyond `drop_proximal_um` from the soma;
    returns None when too few distal nodes exist to judge the direction."""
    pts = skel.nodes[np.asarray(main_path, dtype=int)]
    distal = pts[np.linalg.norm(pts[:, :2] - soma_xyz[:2], axis=1) > drop_proximal_um]
    if distal.shape[0] < min_distal_nodes:
        return None
    d = distal[:, :2].mean(axis=0) - soma_xyz[:2]
    t = np.asarray(vanishing_point_xy, dtype=float) - soma_xyz[:2]
    nd, nt = np.linalg.norm(d), np.linalg.norm(t)
    if nd < 1e-6 or nt < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(d @ t / (nd * nt), -1.0, 1.0))))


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
        'axon_vp_angle': None,
        'axon_vp_angle_all': None,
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

    # Candidates = the primary neurites hanging directly off the soma. The axon
    # originates at the soma, so evaluating whole primary neurites (rather than the
    # deep branchpoint sub-trees the old walk returned) keeps the vanishing-point
    # direction measurable over the full shaft and avoids false positives from deep
    # dendritic sub-branches. The gates below filter these down to the axon (if any).
    candidates = [
        (np.asarray(skel.extract_neurites(root=int(nb)), dtype=int), int(nb))
        for nb in skel.neighbors(0)
    ]
    rescued = False
    status = 'No Axon found'

    if not candidates:
        metrics['axon_reject_reason'] = 'no candidate'
        return False, [], status, metrics

    metrics['n_candidates_pre_ais_gate'] = len(candidates)

    # Map every non-soma node to the primary neurite (soma neighbour) it hangs off.
    # The branchpoint walk may root a candidate deep along the axon shaft, far from
    # the soma; the AIS gate should measure distance to the axon's ORIGIN (the soma
    # neighbour), not to that deep branchpoint. We only relocate the AIS for the
    # distance check -- the candidate subtree itself is left intact (so buried axons
    # off a single stem are still evaluated on their own sub-branch, not the whole
    # neurite).
    node_to_origin: dict[int, int] = {}
    for nb in skel.neighbors(0):
        for x in skel.extract_neurites(root=int(nb)):
            node_to_origin[int(x)] = int(nb)
    origins = [node_to_origin.get(int(r), int(r)) for _, r in candidates]

    # --- AIS gate: XY distance and z-difference of the axon ORIGIN to the soma.
    ais_dxys = [float(np.linalg.norm(skel.nodes[o, :2] - soma_xyz[:2])) for o in origins]
    ais_dzs = [abs(float(skel.nodes[o][2]) - soma_z) for o in origins]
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

    # --- Per-candidate shape: depth, branchiness, main path, and the distal
    # main-path direction toward the vanishing point.
    shapes = [
        _axon_shape_stats(
            skel, np.asarray(a, dtype=int), r,
            axon_deep_z=(axon_deep_z if axon_deep_z is not None else -np.inf),
        )
        for a, r in survivors
    ]
    # The direction is judged on the full primary-neurite main path (soma origin ->
    # farthest tip), not the (possibly deep, partial) branchpoint-walk subtree: RGC
    # axons run toward the optic disc (small angle) while AC neurites that merely dip
    # deep point elsewhere (large angle), and that separation is only clean over the
    # full shaft from the soma.
    vp_angles = []
    for (a, r) in survivors:
        if vanishing_point_xy is None:
            vp_angles.append(None)
            continue
        origin = node_to_origin.get(int(r), int(r))
        prim_nodes = np.asarray(skel.extract_neurites(root=origin), dtype=int)
        _, _, prim_main = _axon_shape_stats(skel, prim_nodes, origin, axon_deep_z=-np.inf)
        vp_angles.append(_main_path_vp_angle(
            skel, prim_main, soma_xyz, vanishing_point_xy,
            drop_proximal_um=drop_proximal_um, min_distal_nodes=min_rescue_distal_nodes,
        ))
    metrics['axon_n_deep_nodes_all'] = [sh[0] for sh in shapes]
    metrics['axon_main_path_frac_all'] = [sh[1] for sh in shapes]
    metrics['axon_vp_angle_all'] = vp_angles

    # --- Depth + direction gates. Depth: the axon must eventually reach genuine
    # depth (>= min_axon_deep_nodes below axon_deep_z), even if it starts shallow.
    # Direction: when the axon has a distal main path, it must head toward the
    # vanishing point (angle <= max_angle_deg) -- the strongest RGC/AC separator, as
    # AC neurites that merely dip deep point elsewhere. For short axons with no
    # distal path, fall back to requiring a single dominant neurite (branchiness).
    kept = []
    for (a, r), sh, ang in zip(survivors, shapes, vp_angles):
        n_deep, main_frac, _mp = sh
        if axon_deep_z is not None and n_deep < min_axon_deep_nodes:
            continue
        if ang is not None:
            if ang > max_angle_deg:
                continue
        elif min_axon_main_path_frac is not None and main_frac < min_axon_main_path_frac:
            continue
        kept.append(((a, r), sh, ang))
    if not kept:
        best_deep = max(sh[0] for sh in shapes)
        metrics['axon_n_deep_nodes'] = best_deep
        if axon_deep_z is not None and best_deep < min_axon_deep_nodes:
            reason, status_txt = 'too shallow', 'Axon too shallow'
        else:
            reason, status_txt = 'wrong direction', 'Axon wrong direction / too branchy'
        if verbose:
            warn(f'Rejecting axon(s): {reason}.')
        metrics['axon_reject_reason'] = reason
        return False, [], status_txt, metrics
    survivors = [k[0] for k in kept]
    shapes = [k[1] for k in kept]
    vp_angles = [k[2] for k in kept]

    # --- Isolation gate: how much of the dendritic arbor shares each candidate's
    # direction from the soma. A lone RGC axon has near-zero crowding; a bushy AC's
    # low-z neurite sits in a crowd.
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
            (sr, cr, sh, ang) for sr, cr, sh, ang in zip(survivors, crowdings, shapes, vp_angles)
            if cr[0] <= max_axon_cone_crowding
        ]
        if not kept:
            metrics['axon_cone_crowding'] = min(c for c, _, _, _ in crowdings)
            if verbose:
                warn(f'Rejecting axon(s): not isolated (min crowding '
                     f'{metrics["axon_cone_crowding"]:.2f} > {max_axon_cone_crowding}).')
            metrics['axon_reject_reason'] = 'not isolated'
            return False, [], 'Axon not isolated', metrics
        survivors = [k[0] for k in kept]
        crowdings = [k[1] for k in kept]
        shapes = [k[2] for k in kept]
        vp_angles = [k[3] for k in kept]

    # --- Select the single most isolated candidate (RGCs have one axon).
    best = int(np.argmin([c for c, _, _, _ in crowdings]))
    survivors = [survivors[best]]
    sel_crowding, _, sel_in, sel_total = crowdings[best]
    metrics['axon_cone_crowding'] = sel_crowding
    metrics['n_dend_in_cone'] = sel_in
    metrics['n_dend_total'] = sel_total
    metrics['axon_n_deep_nodes'] = shapes[best][0]
    metrics['axon_main_path_frac'] = shapes[best][1]
    metrics['axon_vp_angle'] = vp_angles[best]
    metrics['axon_rescued'] = rescued

    # --- Field-size gate: measure the XY dendritic field EXCLUDING the axon's main
    # path (shaft) + soma, so a wide-field AC (too large) or a small AC/BC/glia (too
    # small) is vetoed. Excluding only the shaft (not the whole subtree) keeps the
    # dendritic branches of a mixed axon+dendrite stem in the field measurement.
    exclude = np.asarray(shapes[best][2], dtype=int)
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