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

import numpy as np
import trimesh
import networkx as nx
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
        print(f"[axon_stem] Z values: {[f'{skel.nodes[n,2]:.1f}' for n in path]}")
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
                print(f"  n_contours={n}: {counts.count(n)} slices ({frac*100:.1f}%)")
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


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def find_axon_stem_coordinate(
    mesh,
    skel,
    k_steps=10,
    z_step=100,
    z_buffer=500,
    n_samples=2000,
    n_candidates=30,
    points_per_slice=3,        # New parameter
    min_spacing=600,           # New parameter (nm)
    target_depth=150,
    verbose=False,
):
    """
    Find integer coordinates inside the axon stem of a bipolar cell.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The cell mesh (may contain welded mitochondria).
    skel : skeleton object
        Must have .nodes (N,3), .edges (M,2), .ntype (N,) arrays.
    k_steps : int
        Number of skeleton steps to walk from root toward axon terminals.
    z_step : float
        Z spacing (nm) between cross-section slices.
    z_buffer : float
        Extra z margin (nm) added around the stem node z-range.
    n_samples : int
        Number of random samples for maximum-inscribed-point search.
    n_candidates : int
        Number of ranked candidate coordinates to return.
    points_per_slice : int
        Number of diverse points to sample from each clean slice (n_contours=1).
    min_spacing : int
        Minimum distance (nm) between multiple points sampled from the same slice.
    verbose : bool
        Print progress and diagnostic information.

    Returns
    -------
    candidates : list of (np.ndarray shape (3,) dtype int, int) tuples
        Ranked list of (coordinate_nm, n_contours) pairs, best first.
        coordinate_nm is the integer (x, y, z) in nm inside the axon stem.
        n_contours is the cross-section contour count at that z level
        (1 = clean lumen, >1 = mitochondria present).
    results : list of (z, n_contours) tuples
        All slices evaluated — useful for plotting / debugging.
    """
    # 1. Build graph and find root
    G = _build_graph(skel)
    root_idx = _find_root(skel, verbose=verbose)

    # 2. Walk k steps toward lower z
    path = _walk_toward_axon(skel, G, root_idx, k_steps=k_steps, verbose=verbose)

    # 3. Define z search range from stem nodes (skip root = may be soma)
    stem_nodes = path[1:]
    z_vals = skel.nodes[stem_nodes, 2]
    z_min = float(z_vals.min()) - z_buffer
    z_max = float(z_vals.max()) + z_buffer
    z_levels = np.arange(z_min, z_max, z_step)

    if verbose:
        print(f"[axon_stem] Z search range: {z_min:.1f} – {z_max:.1f} nm "
              f"({len(z_levels)} slices)")

    # 4. Slice mesh and count contours
    results = _slice_mesh(mesh, z_levels, verbose=verbose)

    if not results:
        print("[axon_stem] ERROR: No valid slices found. Returning empty candidates.")
        return [], results

    # 5. Rank ALL slices: single-contour first
    z_mid = (z_min + z_max) / 2
    sorted_results = sorted(results, key=lambda x: (x[1], abs(x[0] - z_mid)))

    # 6. Build candidate list — allowing multiple points per z level
    candidates = []
    seen_z = set()

    for z, n in sorted_results:
        if z in seen_z: continue
        seen_z.add(z)
        try:
            lines = trimesh.intersections.mesh_plane(
                mesh, plane_normal=[0, 0, 1], plane_origin=[0, 0, z]
            )
            path2d = trimesh.load_path(lines)

            # Get the largest contour polygon
            largest = max(path2d.entities, key=lambda e: len(e.points))
            pts = path2d.vertices[largest.points][:, :2]
            if not np.allclose(pts[0], pts[-1]): pts = np.vstack([pts, pts[0]])
            poly = max(list(polygonize(LineString(pts))), key=lambda p: p.area)

            # # Strategy A: The traditional center (MIP)
            # center_pt = _max_inscribed_point(path2d, z)
            # candidates.append((np.round(center_pt).astype(int), n))

            # Strategy B: The "Goldilocks" Rim
            # This gets points exactly 'target_depth' nm from the wall
            rim_pts = _get_shell_proximal_points(poly, z, target_depth=target_depth, n_points=points_per_slice)
            for pt in rim_pts:
                candidates.append((np.round(pt).astype(int), n))

        except Exception as e:
            if verbose: print(f"[axon_stem] Error at z={z}: {e}")
            continue

        if len(candidates) >= n_candidates:
            break

    return candidates[:n_candidates], results


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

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