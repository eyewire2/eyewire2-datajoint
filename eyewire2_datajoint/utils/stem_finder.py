"""
axon_stem.py
------------
Find a coordinate in the axon stem of a bipolar cell.

Strategy:
  1. Find root node (ntype 1 or -1) — this is the soma or axon stem root.
  2. Walk k steps down the skeleton (toward lower z = axon terminal direction).
  3. In that z-range, slice the mesh at many z-levels.
  4. Find slices with exactly 1 contour (no mitochondria cross-sections).
  5. At the best (cleanest) z, find the point inside the contour that is
     furthest from all boundaries — the maximum inscribed point.
  6. Return as integer nm coordinate.

Dependencies: trimesh, networkx, shapely, numpy
"""

import networkx as nx
import numpy as np
import trimesh
from shapely.geometry import LineString, Point
from shapely.ops import polygonize


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_graph(skel):
    G = nx.Graph()
    G.add_nodes_from(range(len(skel.nodes)))
    G.add_edges_from(skel.edges)
    return G


def _find_root(skel, verbose=False):
    root_mask = np.isin(skel.ntype, [1, -1])
    root_candidates = np.where(root_mask)[0]
    if len(root_candidates) == 0:
        root_idx = int(np.argmax(skel.nodes[:, 2]))
        if verbose:
            print("[axon_stem] No root node found by ntype — falling back to highest-z node")
    else:
        root_idx = int(root_candidates[0])
    if verbose:
        print(f"[axon_stem] Root node: idx={root_idx}, z={skel.nodes[root_idx, 2]:.1f} nm")
    return root_idx


def _walk_toward_axon(skel, G, root_idx, k_steps=4, verbose=False):
    """Walk k steps from root toward lower z (axon terminal direction)."""
    visited = {root_idx}
    current = root_idx
    path = [root_idx]
    for step in range(k_steps):
        neighbors = [n for n in G.neighbors(current) if n not in visited]
        if not neighbors:
            if verbose:
                print(f"[axon_stem] Ran out of unvisited neighbors at step {step}")
            break
        next_node = min(neighbors, key=lambda n: skel.nodes[n, 2])
        visited.add(next_node)
        path.append(next_node)
        current = next_node
    if verbose:
        print(f"[axon_stem] Skeleton path (root→stem): {path}")
        print(f"[axon_stem] Z values: {[f'{skel.nodes[n, 2]:.1f}' for n in path]}")
    return path


def _slice_mesh(mesh, z_levels, verbose=False):
    """
    Slice mesh at each z level. Returns list of (z, n_contours) tuples
    for slices that produced valid contours.
    """
    plane_normal = np.array([0, 0, 1])
    results = []
    for z in z_levels:
        plane_origin = np.array([0.0, 0.0, float(z)])
        try:
            lines = trimesh.intersections.mesh_plane(
                mesh,
                plane_normal=plane_normal,
                plane_origin=plane_origin,
            )
        except Exception:
            continue
        if lines is None or len(lines) == 0:
            continue
        try:
            path2d = trimesh.load_path(lines)
            n_contours = len(path2d.entities)
        except Exception:
            continue
        results.append((float(z), int(n_contours)))

    if verbose:
        if not results:
            print("[axon_stem] WARNING: No valid slices found!")
            print(f"[axon_stem] Mesh z bounds: {mesh.bounds[:, 2]}")
        else:
            counts = [r[1] for r in results]
            print(f"[axon_stem] Sliced {len(results)} z-levels. Contour count distribution:")
            for n in sorted(set(counts)):
                frac = counts.count(n) / len(counts)
                print(f"  n_contours={n}: {counts.count(n)} slices ({frac * 100:.1f}%)")
    return results


def _max_inscribed_point(path2d, z, n_samples=2000, seed=42, verbose=False):
    """
    Within the largest contour of path2d, find the point that maximises
    distance to the boundary (maximum inscribed circle centre, sampled).
    This avoids centroids falling inside concave pockets or mitochondria.
    Returns an (x, y, z) coordinate as float array.
    """
    largest = max(path2d.entities, key=lambda e: len(e.points))
    pts = path2d.vertices[largest.points][:, :2]

    # Close the ring if needed
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])

    ring = LineString(pts)
    polys = list(polygonize(ring))

    if not polys:
        # Fallback: raw mean
        if verbose:
            print("[axon_stem] polygonize failed — falling back to contour mean")
        centroid = pts.mean(axis=0)
        return np.array([centroid[0], centroid[1], z])

    poly = max(polys, key=lambda p: p.area)

    minx, miny, maxx, maxy = poly.bounds
    rng = np.random.default_rng(seed)
    candidates = rng.uniform(low=[minx, miny], high=[maxx, maxy], size=(n_samples, 2))

    best_point = None
    best_dist = -1.0
    for pt in candidates:
        p = Point(pt)
        if poly.contains(p):
            d = poly.boundary.distance(p)
            if d > best_dist:
                best_dist = d
                best_point = pt

    if best_point is None:
        if verbose:
            print("[axon_stem] No sampled point landed inside polygon — using centroid")
        c = poly.centroid
        best_point = np.array([c.x, c.y])
    elif verbose:
        print(f"[axon_stem] Max inscribed point distance to boundary: {best_dist:.1f} nm")

    return np.array([best_point[0], best_point[1], z])


def plot_contour_profile(results, highlight_z=None):
    """
    Plot number of cross-section contours vs z.
    Spikes indicate mitochondria; flat regions at n=1 are clean lumen.

    Parameters
    ----------
    results : list of (z, n_contours)
        Output from find_axon_stem_coordinate.
    highlight_z : float, optional
        Mark the chosen z level with a vertical line.
    """
    import matplotlib.pyplot as plt

    zs = [float(r[0]) for r in results]
    ns = [int(r[1]) for r in results]

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(zs, ns, "k.-", markersize=3)
    ax.axhline(1, color="green", linestyle="--", alpha=0.7, label="1 contour (clean)")
    if highlight_z is not None:
        ax.axvline(highlight_z, color="red", linestyle="--", alpha=0.8,
                   label=f"chosen z={highlight_z:.0f}")
    ax.set_xlabel("z (nm)")
    ax.set_ylabel("n contours")
    ax.set_title("Cross-section contour count vs z  —  spikes = mitochondria")
    ax.legend()
    fig.tight_layout()
    plt.show()


def _get_diverse_slice_coords(poly, z, n_points=3, min_dist_between=500, n_samples=2000, seed=42, verbose=False):
    """
    Finds multiple points within the polygon that are far from the boundary
    and far from each other.
    """
    minx, miny, maxx, maxy = poly.bounds
    rng = np.random.default_rng(seed)
    candidates = rng.uniform(low=[minx, miny], high=[maxx, maxy], size=(n_samples, 2))

    # Filter for points actually inside the polygon and calculate distances to boundary
    valid_points = []
    distances = []
    for pt in candidates:
        p = Point(pt)
        if poly.contains(p):
            valid_points.append(pt)
            distances.append(poly.boundary.distance(p))

    if not valid_points:
        c = poly.centroid
        return [np.array([c.x, c.y, z])]

    # Convert to numpy for easier manipulation
    valid_points = np.array(valid_points)
    distances = np.array(distances)

    # Sort by distance to boundary descending
    idx_sorted = np.argsort(distances)[::-1]
    valid_points = valid_points[idx_sorted]
    distances = distances[idx_sorted]

    selected_points = []

    # Greedy selection: pick the best point, then the next best that is far from existing selections
    for pt, dist in zip(valid_points, distances):
        if len(selected_points) == 0:
            selected_points.append(pt)
        else:
            # Check distance to all already selected points
            dists_to_selected = np.linalg.norm(selected_points - pt, axis=1)
            if np.all(dists_to_selected > min_dist_between):
                selected_points.append(pt)

        if len(selected_points) >= n_points:
            break

    if verbose:
        print(f"[axon_stem] Found {len(selected_points)} diverse points in slice z={z:.1f}")

    return [np.array([p[0], p[1], z]) for p in selected_points]


def _get_shell_proximal_points(poly, z, target_depth=300, n_points=3, seed=42):
    """
    Finds points at a specific 'target_depth' from the outer mesh.
    This avoids the very center (nucleus/organelle) and the very edge (membrane).
    """
    # 1. Create a 'safe zone' by buffering inward.
    # We want points that are at least 'target_depth' nm from the boundary.
    inner_poly = poly.buffer(-target_depth)

    # If the axon is too thin for the target_depth, fall back to the centroid
    if inner_poly.is_empty or inner_poly.area < 1:
        return [np.array([poly.centroid.x, poly.centroid.y, z])]

    # 2. We want points on the BOUNDARY of this inner polygon.
    # These are exactly 'target_depth' away from the outer shell.
    boundary = inner_poly.boundary

    # Sample points along the perimeter of this inner boundary
    distances = np.linspace(0, boundary.length, n_points + 1)[:-1]
    coords = []
    for d in distances:
        pt = boundary.interpolate(d)
        coords.append(np.array([pt.x, pt.y, z]))

    return coords


def _estimate_local_radius(mesh, center_nm, probe_half_height=200):
    """
    Estimate mesh radius in x/y around a given 3D point by taking a thin
    axial slab and measuring the bounding-box diagonal of vertices inside it.
    Used to auto-size the z search window.
    """
    z = center_nm[2]
    verts = mesh.vertices
    mask = (verts[:, 2] > z - probe_half_height) & (verts[:, 2] < z + probe_half_height)
    if mask.sum() < 10:
        # fall back to global xy extent / 4
        xy_extent = mesh.bounds[1, :2] - mesh.bounds[0, :2]
        return float(np.linalg.norm(xy_extent) / 4)
    slab = verts[mask, :2]
    # distance from root xy to slab vertices, take a high percentile
    d = np.linalg.norm(slab - center_nm[:2], axis=1)
    return float(np.percentile(d, 90))


def _slice_mesh_with_area(mesh, z_levels, verbose=False):
    """
    Slice mesh at each z and return (z, n_contours, largest_area, largest_poly).
    largest_poly is the polygonized largest contour (or None on failure).
    """
    plane_normal = np.array([0, 0, 1])
    results = []
    for z in z_levels:
        plane_origin = np.array([0.0, 0.0, float(z)])
        try:
            lines = trimesh.intersections.mesh_plane(
                mesh, plane_normal=plane_normal, plane_origin=plane_origin
            )
        except Exception:
            continue
        if lines is None or len(lines) == 0:
            continue
        try:
            path2d = trimesh.load_path(lines)
            n_contours = len(path2d.entities)
        except Exception:
            continue

        # Polygonize the largest contour to get area
        largest_area = 0.0
        largest_poly = None
        try:
            largest = max(path2d.entities, key=lambda e: len(e.points))
            pts = path2d.vertices[largest.points][:, :2]
            if not np.allclose(pts[0], pts[-1]):
                pts = np.vstack([pts, pts[0]])
            polys = list(polygonize(LineString(pts)))
            if polys:
                largest_poly = max(polys, key=lambda p: p.area)
                largest_area = float(largest_poly.area)
        except Exception:
            pass

        results.append((float(z), int(n_contours), largest_area, largest_poly))

    if verbose and results:
        areas = [r[2] for r in results]
        print(f"[soma] Sliced {len(results)} z-levels. "
              f"Area range: {min(areas):.0f}–{max(areas):.0f} nm²")
    elif verbose:
        print("[soma] WARNING: No valid slices found!")
    return results


def find_soma_coordinate(
        mesh,
        skel,
        axon_direction="auto",
        z_step=150,
        z_buffer=None,  # auto-sized if None
        n_candidates=30,
        points_per_slice=3,
        target_depth=300,  # base target depth; scaled down for thin slices
        verbose=False,
):
    """
    Find integer coordinates inside a stable, proofreading-resistant region
    of a neuron — ideally the soma, falling back to the thickest region near
    the skeleton root when the soma is clipped (e.g., BCs in some volumes).

    Strategy
    --------
    1. Find root node from skeleton (ntype ∈ {1, -1}).
    2. Auto-size a z search window around the root based on local mesh radius.
    3. Slice the mesh axially across that window.
    4. Rank slices by the area of their largest contour (dominant = soma or
       the thickest near-root region if soma is absent). Contour count is
       ignored for ranking — somata contain nuclei + mitochondria and almost
       never slice as a single clean contour.
    5. For the top-ranked slices, sample diverse interior points at a depth
       proportional to the slice radius.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    skel : skeleton with .nodes, .edges, .ntype
    axon_direction : {"auto", "up", "down"}
        Which side of the root to bias the search toward.
          - "down" (BC-like): soma above, axon arbor below the root.
          - "up" (RGC-like):  soma below, arbor above.
          - "auto": symmetric window around root; ranking picks the thickest side.
    z_step : float
        Z spacing (nm) between slices.
    z_buffer : float or None
        Half-height of z search window (nm). If None, auto-sized from local
        mesh radius around the root (~3× local radius, min 3000 nm).
    n_candidates : int
        Max candidates to return.
    points_per_slice : int
        Diverse interior points per slice.
    target_depth : float
        Desired distance (nm) from the membrane for sampled points. Reduced
        automatically for slices too thin to support it.
    verbose : bool

    Returns
    -------
    candidates : list of (np.ndarray shape (3,) dtype int, int)
        Ranked (coord_nm_int, n_contours) pairs. n_contours is the literal
        contour count of the source slice (diagnostic only; not used for
        ranking).
    results : list of (z, n_contours) tuples
        All evaluated slices — for plotting / debugging. Matches the return
        shape of find_axon_stem_coordinate.
    """
    # 1. Root
    root_idx = _find_root(skel, verbose=verbose)
    root_xyz = skel.nodes[root_idx].astype(float)

    # 2. Auto-size z window
    local_r = _estimate_local_radius(mesh, root_xyz)
    if z_buffer is None:
        z_buffer = max(3000.0, 3.0 * local_r)
    if verbose:
        print(f"[soma] Root z={root_xyz[2]:.1f} nm, local radius≈{local_r:.0f} nm, "
              f"z_buffer={z_buffer:.0f} nm")

    # 3. Build z range based on direction
    if axon_direction == "down":
        # Axon goes down → soma is at/above root
        z_min = root_xyz[2] - 0.25 * z_buffer
        z_max = root_xyz[2] + z_buffer
    elif axon_direction == "up":
        # Axon goes up → soma is at/below root
        z_min = root_xyz[2] - z_buffer
        z_max = root_xyz[2] + 0.25 * z_buffer
    elif axon_direction == "auto":
        z_min = root_xyz[2] - z_buffer
        z_max = root_xyz[2] + z_buffer
    else:
        raise ValueError(f"axon_direction must be 'up', 'down', or 'auto'; got {axon_direction!r}")

    # Clip to mesh bounds
    mesh_zmin, mesh_zmax = mesh.bounds[:, 2]
    z_min = max(z_min, mesh_zmin + z_step)
    z_max = min(z_max, mesh_zmax - z_step)
    z_levels = np.arange(z_min, z_max, z_step)

    if verbose:
        print(f"[soma] Z search range: {z_min:.1f} – {z_max:.1f} nm "
              f"({len(z_levels)} slices, direction={axon_direction})")

    # 4. Slice and measure dominant-contour area
    slice_data = _slice_mesh_with_area(mesh, z_levels, verbose=verbose)

    # results in the public (z, n_contours) format for compatibility
    results = [(z, n) for (z, n, _area, _poly) in slice_data]

    if not slice_data:
        print("[soma] ERROR: No valid slices found. Returning empty candidates.")
        return [], results

    # 5. Rank by dominant area (desc), tie-break by proximity to root z
    root_z = root_xyz[2]
    slice_data_sorted = sorted(
        slice_data,
        key=lambda s: (-s[2], abs(s[0] - root_z)),
    )

    # 6. Sample candidates from top-ranked slices
    candidates = []
    for z, n_contours, area, poly in slice_data_sorted:
        if poly is None or area <= 0:
            continue

        # Scale target_depth to slice size: for a thin slice, shrink the depth
        # so buffer(-depth) doesn't collapse. Use equivalent-circle radius.
        eq_radius = np.sqrt(area / np.pi)
        adaptive_depth = float(min(target_depth, 0.35 * eq_radius))
        adaptive_depth = max(adaptive_depth, 20.0)  # never zero

        try:
            rim_pts = _get_shell_proximal_points(
                poly, z,
                target_depth=adaptive_depth,
                n_points=points_per_slice,
            )
        except Exception as e:
            if verbose:
                print(f"[soma] Rim sampling failed at z={z}: {e}")
            continue

        for pt in rim_pts:
            candidates.append((np.round(pt).astype(int), n_contours))
            if len(candidates) >= n_candidates:
                break
        if len(candidates) >= n_candidates:
            break

    if verbose:
        print(f"[soma] Returning {len(candidates)} candidates "
              f"(from {len(slice_data_sorted)} ranked slices)")

    return candidates[:n_candidates], results
