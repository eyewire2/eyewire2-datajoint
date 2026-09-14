import numpy as np

try:
    import shapely
    from neuron_hulls import skeleton_coverage
except ImportError:
    shapely = None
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
    Compute "tight fit" features for a subset of skeleton nodes: the area the
    thickened skeleton itself covers (via `neuron_hulls.skeleton_coverage`),
    along with the holes left inside it and the convex hull around it.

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
        dict: fit_points, fit_area, fit_perimeter, fit_diameter (the
        thickened-skeleton outline, excluding holes); hull_points, hull_area,
        hull_perimeter, hull_diameter (the convex hull around the thickened
        skeleton); hole_points, hole_area, n_holes (the holes left inside the
        fit); fit_hull_ratio (fit_area / hull_area).
    """
    new_index = np.full(len(mask), -1, dtype=np.int64)
    new_index[mask] = np.arange(int(mask.sum()))
    edge_mask = mask[edges[:, 0]] & mask[edges[:, 1]]
    sub_edges = new_index[edges[edge_mask]]

    coverage = skeleton_coverage(nodes[mask], sub_edges, radii[mask], **coverage_kwargs)

    polygon = coverage.polygon
    if polygon is None or polygon.is_empty:
        empty_points = nodes[mask]
        return {
            'fit_points': empty_points,
            'fit_area': 0.0,
            'fit_perimeter': 0.0,
            'fit_diameter': 0.0,
            'hull_points': empty_points,
            'hull_area': 0.0,
            'hull_perimeter': 0.0,
            'hull_diameter': 0.0,
            'hole_points': [],
            'hole_area': 0.0,
            'n_holes': 0,
            'fit_hull_ratio': 0.0,
        }

    # A tight fit can come back as several disconnected parts (e.g. once the
    # HDR z-window splits the arbor); area/perimeter still cover all of them,
    # but only the largest part's ring is kept as `fit_points`, since the
    # schema stores a single outline (see e.g. `TightHullTemplate.plot1`).
    parts = list(polygon.geoms) if hasattr(polygon, "geoms") else [polygon]
    largest = max(parts, key=lambda part: part.area)

    holes = [np.asarray(ring.coords[:-1]) for part in parts for ring in part.interiors]
    hole_area = sum((shapely.Polygon(ring).area for part in parts for ring in part.interiors), 0.0)

    # The convex hull of the thickened cell: unaffected by holes, since their
    # points always lie inside the hull of the exterior rings.
    convex_hull = polygon.convex_hull
    hull_area = convex_hull.area

    fit_area = coverage.area

    return {
        'fit_points': np.asarray(largest.exterior.coords[:-1]),
        'fit_area': fit_area,
        'fit_perimeter': polygon.length,
        'fit_diameter': np.sqrt(4 * fit_area / np.pi) if fit_area > 1e-20 else 0.0,
        'hull_points': np.asarray(convex_hull.exterior.coords[:-1]),
        'hull_area': hull_area,
        'hull_perimeter': convex_hull.length,
        'hull_diameter': np.sqrt(4 * hull_area / np.pi) if hull_area > 1e-20 else 0.0,
        'hole_points': holes,
        'hole_area': float(hole_area),
        'n_holes': len(holes),
        'fit_hull_ratio': fit_area / hull_area if hull_area > 1e-20 else 0.0,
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