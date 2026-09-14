import numpy as np

try:
    from neuron_hulls import skeleton_coverage
except ImportError:
    skeleton_coverage = None
from pywarper.warpers import segment_lengths
from scipy.spatial import ConvexHull
from skeliner import Skeleton


def compute_convex_hull_features(points):
    """
    Compute convex hull features for a set of 2D points.

    Parameters:
        points (np.ndarray): Array of shape (n_points, 2)

    Returns:
        dict: Dictionary with hull vertices, area, perimeter, and equivalent diameter
    """
    assert points.ndim == 2, f"Expected 2D points, got {points.ndim}D"
    assert points.shape[1] == 2, f"Expected points with 2 coordinates, got {points.shape[1]}"

    hull = ConvexHull(points)

    perimeter = hull.area  # In 2D, 'area' attribute gives the perimeter
    area = hull.volume  # In 2D, 'volume' attribute gives the area
    hull_points = points[hull.vertices, :2]

    return {
        'hull_points': hull_points,
        'hull_area': area,
        'hull_perimeter': perimeter,
        'hull_diameter': np.sqrt(4 * area / np.pi) if area > 1e-20 else 0.0,
    }


def compute_tight_hull_features(nodes, edges, radii, mask, **coverage_kwargs):
    """
    Compute a "tight" hull for a subset of skeleton nodes: the area the
    thickened skeleton itself covers (via `neuron_hulls.skeleton_coverage`),
    rather than the convex hull of its points.

    Parameters:
        nodes (np.ndarray): (N, 2) node xy positions for the whole skeleton
        edges (np.ndarray): (E, 2) int, global node-index pairs (as in
            `skeliner.Skeleton.edges`)
        radii (np.ndarray): (N,) per-node radius for the whole skeleton
        mask (np.ndarray): (N,) bool, which nodes to include in the hull
        **coverage_kwargs: forwarded to `neuron_hulls.skeleton_coverage`
            (e.g. reach, radius_scale, fill_holes, max_hole_area, method,
            simplify, max_vertices)

    Returns:
        dict: hull_points, hull_area, hull_perimeter, hull_diameter -- same
        shape as `compute_convex_hull_features`.
    """
    new_index = np.full(len(mask), -1, dtype=np.int64)
    new_index[mask] = np.arange(int(mask.sum()))
    edge_mask = mask[edges[:, 0]] & mask[edges[:, 1]]
    sub_edges = new_index[edges[edge_mask]]

    coverage = skeleton_coverage(nodes[mask], sub_edges, radii[mask], **coverage_kwargs)

    polygon = coverage.polygon
    if polygon is None or polygon.is_empty:
        return {
            'hull_points': nodes[mask],
            'hull_area': 0.0,
            'hull_perimeter': 0.0,
            'hull_diameter': 0.0,
        }

    # A tight hull can come back as several disconnected parts (e.g. once the
    # HDR z-window splits the arbor); area/perimeter still cover all of them,
    # but only the largest part's ring is kept as `hull_points`, since the
    # schema stores a single outline (see e.g. `TightHullTemplate.plot1`).
    largest = max(polygon.geoms, key=lambda part: part.area) if hasattr(polygon, "geoms") else polygon

    return {
        'hull_points': np.asarray(largest.exterior.coords[:-1]),
        'hull_area': coverage.area,
        'hull_perimeter': polygon.length,
        'hull_diameter': np.sqrt(4 * coverage.area / np.pi) if coverage.area > 1e-20 else 0.0,
    }


def get_skel_center(
        center: str | tuple[float, float] | None,
        skel: Skeleton,
        density: np.ndarray | None = None,
        nodes: np.ndarray | None = None,
        ntype: np.ndarray | None = None,
        tree_ntypes: tuple[int] | None = (3,),
        z_bin_width: float = 4.0,
) -> tuple[float, float]:
    if center == 'none':
        return (0.0, 0.0)

    median_center = np.median(skel.nodes[:, :2], axis=0)
    median_center = (float(median_center[0]), float(median_center[1]))

    if center == 'median':
        return median_center

    if center == "soma":
        return (float(skel.soma.center[0]), float(skel.soma.center[1]))

    if density is None or nodes is None:
        density, nodes = segment_lengths(skel)

    assert density is not None and nodes is not None

    if isinstance(center, str):
        ntype_mask = (
            np.isin(ntype, tree_ntypes)
            if tree_ntypes is not None
            else np.ones(len(nodes), dtype=bool)
        )

        w = density[ntype_mask]
        pts = nodes[ntype_mask]

        if len(w) == 0:
            return median_center

        if center == "tree":
            xy = pts[:, :2]
            total_mass = w.sum()
            if total_mass == 0:
                return median_center
            
            x_cm = (xy[:, 0] * w).sum() / total_mass
            y_cm = (xy[:, 1] * w).sum() / total_mass
            center = (x_cm, y_cm)

        elif center == "main_layer":
            # find the z bin with peak density-weighted mass, then compute
            # the XY weighted centroid of nodes within that z bin
            z = pts[:, 2]
            z_bins = np.arange(z.min(), z.max() + z_bin_width, z_bin_width)
            counts, z_edges = np.histogram(z, bins=z_bins, weights=w)
            peak = np.argmax(counts)
            z_lo, z_hi = z_edges[peak], z_edges[peak + 1]
            layer_mask = (z >= z_lo) & (z <= z_hi)
            total_mass = w[layer_mask].sum()
            if total_mass == 0:
                return median_center
            x_cm = (pts[layer_mask, 0] * w[layer_mask]).sum() / total_mass
            y_cm = (pts[layer_mask, 1] * w[layer_mask]).sum() / total_mass
            center = (x_cm, y_cm)
        else:
            raise ValueError("center string must be one of {'soma','tree','median','main_layer'}")
    elif center is None:
        center = median_center
    else:
        center = (float(center[0]), float(center[1]))

    return center