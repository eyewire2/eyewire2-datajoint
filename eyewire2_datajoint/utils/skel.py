import numpy as np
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