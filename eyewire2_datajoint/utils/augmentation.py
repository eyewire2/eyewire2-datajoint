import numpy as np
from skeliner import Skeleton


def sample_from_2d_histogram(xy_prob, xmin, xmax, ymin, ymax, n_samples=1, seed=None):
    """
    Sample positions from a normalized 2D histogram.

    Parameters:
    -----------
    xy_prob : 2D array
        Normalized histogram (probabilities sum to 1)
    xmin, xmax : float
        X-axis extent
    ymin, ymax : float
        Y-axis extent
    n_samples : int
        Number of samples to generate

    Returns:
    --------
    samples : array of shape (n_samples, 2)
        Sampled (x, y) positions
    """
    ny, nx = xy_prob.shape

    # Flatten the histogram to 1D
    probs_flat = xy_prob.ravel()

    # Sample bin indices according to the probabilities
    np.random.seed(seed)
    bin_indices = np.random.choice(len(probs_flat), size=n_samples, p=probs_flat)

    # Convert flat indices to 2D indices
    bin_i = bin_indices // nx  # row indices
    bin_j = bin_indices % nx  # column indices

    # Calculate bin widths
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny

    # Sample uniformly within each selected bin
    x_samples = xmin + (bin_j + np.random.uniform(0, 1, n_samples)) * dx
    y_samples = ymin + (bin_i + np.random.uniform(0, 1, n_samples)) * dy

    return np.column_stack([x_samples, y_samples])


def augment_skel(skel, rotation_deg, xy_shift, xy_zmax, bounds, xy_grid_size, hflip, vflip):
    """
        Geometric augmentation in the XY plane with robust out-of-bounds pruning.

        This helper applies, in order, optional horizontal/vertical flips about the
        soma center, a rotation in the XY plane, and a translation in XY. After the
        transform, nodes that fall outside the provided XY bounds, or exceed a
        per-bin maximum Z value from an XY grid, are removed. Finally, only the
        component that remains connected to the soma is kept, which ensures neurites
        that leave the valid region and re-enter later are clipped completely (their
        distal re-entry parts are also discarded as disconnected from the soma).

        Parameters
        - skel: skeliner.core.Skeleton
            Input skeleton. Node 0 is assumed to be the soma centroid. The soma
            orientation matrix is rotated/flipped accordingly; the soma center is
            translated.
        - rotation_deg: float | None
            Counterclockwise rotation angle in degrees applied in the XY plane
            about the soma center. Use 0 or None for no rotation.
        - xy_shift: tuple[float, float]
            Translation (dx, dy) applied after rotation. Z is unchanged.
        - xy_zmax: np.ndarray | None
            2D array with shape (gy, gx) giving per-bin maximum allowed Z value.
            If provided, each node is mapped to a grid cell by its transformed (x, y)
            and is kept only if z <= xy_zmax[iy, ix]. If None, no Z clipping is used.
        - bounds: tuple[float, float, float, float]
            (xmin, xmax, ymin, ymax) inclusive XY limits, in the same units as
            the skeleton coordinates, applied after the transform.
        - xy_grid_size: float | None
            Size of a grid cell along X and Y for mapping into xy_zmax. Required
            when xy_zmax is provided. The grid is interpreted as covering the XY
            rectangle defined by bounds, with bins [xmin + k*gs, xmin + (k+1)*gs)
            in X and similarly for Y.
        - hflip: bool
            If True, reflect horizontally across the vertical axis passing through
            the soma center (x -> 2*x_soma - x) prior to rotation.
        - vflip: bool
            If True, reflect vertically across the horizontal axis passing through
            the soma center (y -> 2*y_soma - y) prior to rotation.

        Returns
        - (skel_aug, frac_removed): tuple[skeliner.core.Skeleton, float]
            skel_aug is the pruned, transformed skeleton containing only the soma-
            connected component. frac_removed is the fraction of original nodes that
            were removed, in [0, 1].

        Notes
        - The soma (node 0) is always retained and relabelled as type 1.
        - Mesh mappings (node2verts, vert2node) are dropped in the returned object
          because pruning can invalidate them.
        - The procedure is deterministic and does not modify the input object.

        Example
        >>> skel_aug, frac = augment_skel(
        ...     skel,
        ...     rotation_deg=30.0,
        ...     xy_shift=(100.0, -50.0),
        ...     xy_zmax=zmax,          # or None
        ...     bounds=(0, 1024, 0, 1024),
        ...     xy_grid_size=8.0,      # required when xy_zmax is not None
        ...     hflip=False,
        ...     vflip=True,
        ... )
        """

    nodes = np.asarray(skel.nodes, dtype=np.float64).copy()
    n0 = len(nodes)
    if n0 == 0:
        return skel, 0.0

    # Soma center
    soma_center = np.asarray(skel.soma.center if skel.soma is not None else nodes[0], dtype=np.float64).copy()

    # Build 3x3 transform in XY: optional flips around soma, then rotation around soma, then translation
    sx = -1.0 if hflip else 1.0
    sy = -1.0 if vflip else 1.0
    S = np.diag([sx, sy, 1.0])

    theta = np.deg2rad(rotation_deg if rotation_deg is not None else 0.0)
    c, s = np.cos(theta), np.sin(theta)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Apply flips and rotation around soma: x' = T * (x - c) + c
    T = Rz @ S
    nodes = (nodes - soma_center) @ T.T + soma_center

    # Translation in XY
    dx, dy = xy_shift
    nodes[:, 0] += dx
    nodes[:, 1] += dy

    # Update soma geometry: center translates; orientation rotates/flips
    if skel.soma is not None:
        new_center = soma_center.copy()
        new_center[0] += dx
        new_center[1] += dy
        # rotate/flip orientation matrix
        new_R = T @ skel.soma.R
        soma2 = skel.soma.__class__(new_center, skel.soma.axes.copy(), new_R, verts=skel.soma.verts)
    else:
        soma2 = skel.soma

    # Compute bounds keep mask
    xmin, xmax, ymin, ymax = bounds
    keep_mask = (
        (nodes[:, 0] >= xmin)
        & (nodes[:, 0] <= xmax)
        & (nodes[:, 1] >= ymin)
        & (nodes[:, 1] <= ymax)
    )

    # Apply z max mask from grid
    if xy_zmax is not None and xy_grid_size is not None:
        zmax_grid = np.asarray(xy_zmax)
        # Determine grid size
        gx = int(zmax_grid.shape[1])
        gy = int(zmax_grid.shape[0])
        gsize = float(xy_grid_size)
        # Map xy to indices
        ix = np.floor((nodes[:, 0] - xmin) / gsize).astype(np.int64)
        iy = np.floor((nodes[:, 1] - ymin) / gsize).astype(np.int64)
        # mark out-of-range as invalid by clipping but also set mask false if outside
        valid_xy = (ix >= 0) & (ix < gx) & (iy >= 0) & (iy < gy)
        ix_cl = np.clip(ix, 0, gx - 1, dtype=np.int64)
        iy_cl = np.clip(iy, 0, gy - 1, dtype=np.int64)
        zmax = zmax_grid[iy_cl, ix_cl]
        keep_mask &= valid_xy & (nodes[:, 2] <= zmax)

    # Track whether soma (index 0) survives clipping – no forced keep
    soma_kept = bool(keep_mask[0]) if n0 > 0 else False

    # If nothing to drop, still need to prune components possibly split by zmax
    if not keep_mask.any():
        # pathological: keep soma only
        keep_mask = np.zeros(n0, dtype=bool)
        keep_mask[0] = True

    # First pass: drop out-of-bounds nodes and rebuild edges
    remap1 = -np.ones(n0, dtype=np.int64)
    remap1[keep_mask] = np.arange(keep_mask.sum(), dtype=np.int64)
    nodes1 = nodes[keep_mask]
    # radii, ntype
    radii1 = {k: np.asarray(v)[keep_mask].copy() for k, v in skel.radii.items()}
    ntype1 = np.asarray(skel.ntype, dtype=np.int8)[keep_mask].copy() if skel.ntype is not None else None

    # edges subset
    edges_keep = []
    for a, b in skel.edges:
        if keep_mask[a] and keep_mask[b]:
            edges_keep.append([remap1[a], remap1[b]])
    edges1 = np.sort(np.asarray(edges_keep, dtype=np.int64), axis=1) if edges_keep else np.empty((0, 2), dtype=np.int64)

    # Connectivity: keep only component reachable from soma (which remains index 0 after remap1)
    n1 = len(nodes1)
    if n1 == 0:
        # create minimal skeleton with soma only
        nodes1 = nodes1.reshape(1, 3)
        radii1 = {k: np.asarray([v[0] if len(v) else 0.0], dtype=np.float64) for k, v in radii1.items()}
        ntype1 = np.asarray([1], dtype=np.int8)
        edges1 = np.empty((0, 2), dtype=np.int64)
        reachable_mask = np.ones(1, dtype=bool)
    else:
        # Choose root for reachability: soma if kept, else nearest kept node to transformed soma position
        if soma_kept:
            root_idx1 = int(remap1[0])
        else:
            # nearest kept node to transformed soma (nodes[0]) in nodes1
            d2 = np.sum((nodes1 - nodes[0]) ** 2, axis=1)
            root_idx1 = int(np.argmin(d2)) if len(d2) else 0
        # BFS
        nbrs = [[] for _ in range(n1)]
        for a, b in edges1:
            nbrs[a].append(b)
            nbrs[b].append(a)
        visited = np.zeros(n1, dtype=bool)
        q = [root_idx1]
        visited[root_idx1] = True
        for u in q:
            for v in nbrs[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        reachable_mask = visited
        chosen_root_idx1 = root_idx1

    # Final compact
    remap2 = -np.ones(len(reachable_mask), dtype=np.int64)
    remap2[reachable_mask] = np.arange(reachable_mask.sum(), dtype=np.int64)
    nodes2 = nodes1[reachable_mask]
    radii2 = {k: np.asarray(v)[reachable_mask].copy() for k, v in radii1.items()}
    ntype2 = ntype1[reachable_mask] if ntype1 is not None else None

    edges2_list = []
    for a, b in edges1:
        if reachable_mask[a] and reachable_mask[b]:
            edges2_list.append([remap2[a], remap2[b]])
    edges2 = np.sort(np.asarray(edges2_list, dtype=np.int64), axis=1) if edges2_list else np.empty((0, 2), dtype=np.int64)

    # Ensure soma is first and labelled correctly
    if len(nodes2) > 0:
        if ntype2 is None:
            ntype2 = np.full(len(nodes2), 3, dtype=np.int8)
        ntype2[0] = 1

    # Build new Skeleton (drop mesh mappings which may be invalid after pruning)
    skel_aug = Skeleton(
        soma=soma2,
        nodes=nodes2,
        radii=radii2,
        edges=edges2,
        ntype=ntype2,
        node2verts=None,
        vert2node=None,
        meta=dict(skel.meta) if hasattr(skel, "meta") and skel.meta is not None else {},
        extra={},
    )

    frac_removed = 1.0 - (len(nodes2) / max(1, n0))
    return skel_aug, float(frac_removed)