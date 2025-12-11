import numpy as np
from pywarper.warpers import segment_lengths, xy_column_volume
from scipy.ndimage import gaussian_filter
from skeliner import Skeleton


def get_xyz_profile(
        skel: "Skeleton",
        extent: list[float | int] | None = None,  # [xmin, xmax, ymin, ymax, zmin, zmax]
        edges: list | None = None,  # [x_edges, y_edges, z_edges]
        bin_size: float | int | list[float | int] = 1.0,
        smooth: float | int = 1.0,  # optional Gaussian smoothing
        *,
        edges_rel_to_soma: bool = False,
        measure: str = "length",  # {"length","volume"}
        radius_metric: str | None = None,
        voxel_size: float | None = None,
        include_soma: bool = False,
) -> dict:
    """
    Compute a 3D dendritic density histogram.

    Parameters
    ----------
    bin_size : float or [dx, dy, dz]
        Size of bins along each dimension. If a single number, applies to all axes.
    """

    # -------------------------------
    # 1) Compute densities at node positions
    # -------------------------------
    if measure == "length":
        density, nodes = segment_lengths(skel)
        unit = skel.meta.get("unit", "µm")
    elif measure == "volume":
        density, nodes = xy_column_volume(
            skel, voxel_size=voxel_size, include_soma=include_soma, radius_metric=radius_metric
        )
        unit = f"{skel.meta.get('unit', 'µm')}³"
    else:
        raise ValueError("measure must be one of {'length','volume'}")

    if edges is None:
        if edges_rel_to_soma:
            raise NotImplementedError("rel_to_soma=True without edges is not implemented yet.")
        # -------------------------------
        # 2) Normalize bin_size to 3D
        # -------------------------------
        if isinstance(bin_size, (int, float)):
            bin_size = [bin_size, bin_size, bin_size]
        elif len(bin_size) != 3:
            raise ValueError("bin_size must be a number or a list/tuple of three numbers [dx, dy, dz]")

        dx, dy, dz = bin_size

        # -------------------------------
        # 3) Determine extents
        # -------------------------------
        if extent is None:
            xmin, xmax = nodes[:, 0].min(), nodes[:, 0].max()
            ymin, ymax = nodes[:, 1].min(), nodes[:, 1].max()
            zmin, zmax = nodes[:, 2].min(), nodes[:, 2].max()

            xmin = np.floor(xmin / dx) * dx
            xmax = np.ceil(xmax / dx) * dx
            ymin = np.floor(ymin / dy) * dy
            ymax = np.ceil(ymax / dy) * dy
            zmin = np.floor(zmin / dz) * dz
            zmax = np.ceil(zmax / dz) * dz
        else:
            xmin, xmax, ymin, ymax, zmin, zmax = extent

        # -------------------------------
        # 4) Compute edges
        # -------------------------------
        def edges_from_bin(lo, hi, b):
            n = int(np.ceil((hi - lo) / b))
            edges = lo + np.arange(n + 1) * b
            edges[-1] = hi + np.finfo(float).eps
            return edges

        x_edges = edges_from_bin(xmin, xmax, dx)
        y_edges = edges_from_bin(ymin, ymax, dy)
        z_edges = edges_from_bin(zmin, zmax, dz)
    else:
        x_edges, y_edges, z_edges = edges

        if edges_rel_to_soma:
            x_edges = np.asarray(x_edges) + skel.soma.center[0]
            y_edges = np.asarray(y_edges) + skel.soma.center[1]

        xmin, xmax = x_edges[0], x_edges[-1]
        ymin, ymax = y_edges[0], y_edges[-1]
        zmin, zmax = z_edges[0], z_edges[-1]

    # -------------------------------
    # 5) 3D histogram
    # -------------------------------
    hist, _ = np.histogramdd(nodes, bins=[x_edges, y_edges, z_edges], weights=density)

    # 6) Optional Gaussian smoothing
    dist = gaussian_filter(hist, sigma=smooth, mode="nearest") if smooth > 0 else hist
    dist *= density.sum() / dist.sum()  # preserve total mass

    # 7) Bin centers
    x = 0.5 * (x_edges[:-1] + x_edges[1:])
    y = 0.5 * (y_edges[:-1] + y_edges[1:])
    z = 0.5 * (z_edges[:-1] + z_edges[1:])

    return {
        "x": x,
        "y": y,
        "z": z,
        "histogram": hist,
        "distribution": dist,
        "extents": [xmin, xmax, ymin, ymax, zmin, zmax],
        "n_bins": (len(x), len(y), len(z)),
        "bin_size": bin_size,
        "smooth": smooth,
        "measure": measure,
        "units": unit,
        "include_soma": include_soma,
        "voxel_size": voxel_size,
        "radius_metric": radius_metric,
    }
