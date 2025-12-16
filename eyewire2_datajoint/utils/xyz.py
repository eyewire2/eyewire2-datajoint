import numpy as np
from pywarper.warpers import segment_lengths, xy_column_volume
from scipy.ndimage import gaussian_filter
from skeliner import Skeleton


def get_xyz_profile(
        skel: "Skeleton",
        extent: tuple[float | int] | None = None,
        edges: list | None = None,
        bin_size: float | int | tuple[float | int] = 1.0,
        smooth: float | int = 1.0,
        *,
        edges_rel_to_soma: bool = False,
        measure: str = "length",
        radius_metric: str | None = None,
        voxel_size: float | None = None,
        include_soma: bool = False,
        coordinate_system: str = "cartesian",  # {"cartesian", "polar"}
        center: tuple[float] | None = None,  # [x0, y0] center for polar coords
) -> dict:
    """
    Compute a 3D dendritic density histogram:
    total dendritic length (or volume) per physical volume in each bin.
    """

    # -------------------------------
    # 1) Compute mass at node positions
    # -------------------------------
    if measure == "length":
        density, nodes = segment_lengths(skel)
        base_unit = skel.meta.get("unit", "µm")
        unit = f"{base_unit} / {base_unit}³"
    elif measure == "volume":
        density, nodes = xy_column_volume(
            skel,
            voxel_size=voxel_size,
            include_soma=include_soma,
            radius_metric=radius_metric
        )
        base_unit = skel.meta.get("unit", "µm")
        unit = f"{base_unit}³ / {base_unit}³"
    else:
        raise ValueError("measure must be one of {'length','volume'}")

    # -------------------------------
    # 2) Coordinate transform
    # -------------------------------
    if coordinate_system == "polar":
        if center is None:
            center = [skel.soma.center[0], skel.soma.center[1]]

        dx = nodes[:, 0] - center[0]
        dy = nodes[:, 1] - center[1]
        r = np.sqrt(dx ** 2 + dy ** 2)
        theta = np.arctan2(dy, dx)  # [-π, π]
        z = nodes[:, 2]

        nodes_transformed = np.column_stack([r, theta, z])
        coord_labels = ["r", "theta", "z"]

        # Polar smoothing is not physically meaningful
        smooth = 0

    elif coordinate_system == "cartesian":
        nodes_transformed = nodes
        coord_labels = ["x", "y", "z"]

    else:
        raise ValueError("coordinate_system must be 'cartesian' or 'polar'")

    # -------------------------------
    # 3) Bin size normalization
    # -------------------------------
    if isinstance(bin_size, (int, float)):
        bin_size = [bin_size, bin_size, bin_size]
    elif len(bin_size) != 3:
        raise ValueError("bin_size must be a scalar or length-3 list")

    d0, d1, d2 = bin_size

    # -------------------------------
    # 4) Compute edges
    # -------------------------------
    if edges is None:
        if extent is None:
            if coordinate_system == "polar":
                min0, max0 = 0.0, nodes_transformed[:, 0].max()
                min1, max1 = -np.pi, np.pi
                min2, max2 = nodes_transformed[:, 2].min(), nodes_transformed[:, 2].max()

                max0 = np.ceil(max0 / d0) * d0
                min2 = np.floor(min2 / d2) * d2
                max2 = np.ceil(max2 / d2) * d2
            else:
                min0, max0 = nodes_transformed[:, 0].min(), nodes_transformed[:, 0].max()
                min1, max1 = nodes_transformed[:, 1].min(), nodes_transformed[:, 1].max()
                min2, max2 = nodes_transformed[:, 2].min(), nodes_transformed[:, 2].max()

                min0 = np.floor(min0 / d0) * d0
                max0 = np.ceil(max0 / d0) * d0
                min1 = np.floor(min1 / d1) * d1
                max1 = np.ceil(max1 / d1) * d1
                min2 = np.floor(min2 / d2) * d2
                max2 = np.ceil(max2 / d2) * d2
        else:
            min0, max0, min1, max1, min2, max2 = extent

        def edges_from_bin(lo, hi, b):
            n = int(np.ceil((hi - lo) / b))
            edges = lo + np.arange(n + 1) * b
            edges[-1] = hi + np.finfo(float).eps
            return edges

        edges_0 = edges_from_bin(min0, max0, d0)
        edges_1 = edges_from_bin(min1, max1, d1)
        edges_2 = edges_from_bin(min2, max2, d2)

    else:
        edges_0, edges_1, edges_2 = edges

        if edges_rel_to_soma:
            if coordinate_system == "cartesian":
                edges_0 = np.asarray(edges_0) + skel.soma.center[0]
                edges_1 = np.asarray(edges_1) + skel.soma.center[1]
            else:
                raise ValueError(
                    "edges_rel_to_soma=True is incompatible with polar coordinates"
                )

        min0, max0 = edges_0[0], edges_0[-1]
        min1, max1 = edges_1[0], edges_1[-1]
        min2, max2 = edges_2[0], edges_2[-1]

    # -------------------------------
    # 5) Histogram (mass per bin)
    # -------------------------------
    hist, _ = np.histogramdd(
        nodes_transformed,
        bins=[edges_0, edges_1, edges_2],
        weights=density
    )

    # -------------------------------
    # 6) Optional smoothing (Cartesian only)
    # -------------------------------
    if smooth > 0:
        sigma_bins = [smooth / d for d in bin_size]
        dist = gaussian_filter(hist, sigma=sigma_bins, mode="nearest")

        # Preserve total mass
        dist *= density.sum() / (dist.sum() + 1e-12)
    else:
        dist = hist.copy()

    # -------------------------------
    # 7) Bin volumes
    # -------------------------------
    if coordinate_system == "cartesian":
        dx = edges_0[1:] - edges_0[:-1]
        dy = edges_1[1:] - edges_1[:-1]
        dz = edges_2[1:] - edges_2[:-1]

        bin_volume = (
                dx[:, None, None]
                * dy[None, :, None]
                * dz[None, None, :]
        )

    else:  # polar
        r_edges = edges_0
        theta_edges = edges_1
        z_edges = edges_2

        dr2 = 0.5 * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
        dtheta = theta_edges[1:] - theta_edges[:-1]
        dz = z_edges[1:] - z_edges[:-1]

        bin_volume = (
                dr2[:, None, None]
                * dtheta[None, :, None]
                * dz[None, None, :]
        )

    # -------------------------------
    # 8) Convert mass → density per volume
    # -------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        hist = np.where(bin_volume > 0, hist / bin_volume, 0.0)
        dist = np.where(bin_volume > 0, dist / bin_volume, 0.0)

    # -------------------------------
    # 9) Bin centers
    # -------------------------------
    coord_0 = 0.5 * (edges_0[:-1] + edges_0[1:])
    coord_1 = 0.5 * (edges_1[:-1] + edges_1[1:])
    coord_2 = 0.5 * (edges_2[:-1] + edges_2[1:])

    result = {
        coord_labels[0]: coord_0,
        coord_labels[1]: coord_1,
        coord_labels[2]: coord_2,
        "histogram": hist,
        "distribution": dist,
        "extents": [min0, max0, min1, max1, min2, max2],
        "n_bins": (len(coord_0), len(coord_1), len(coord_2)),
        "bin_size": bin_size,
        "smooth": smooth,
        "measure": measure,
        "units": unit,
        "include_soma": include_soma,
        "voxel_size": voxel_size,
        "radius_metric": radius_metric,
        "coordinate_system": coordinate_system,
    }

    if coordinate_system == "polar":
        result["center"] = center

    return result


def bin_centers(edges: np.ndarray) -> np.ndarray:
    """Return bin centers from bin edges."""
    edges = np.asarray(edges)
    return 0.5 * (edges[:-1] + edges[1:])


def skeleton_to_rz(skel, center):
    """
    Convert skeleton nodes to cylindrical (r, z) coordinates.
    """
    nodes = skel.nodes  # shape (N, 3)
    dx = nodes[:, 0] - center[0]
    dy = nodes[:, 1] - center[1]
    r = np.sqrt(dx ** 2 + dy ** 2)
    z = nodes[:, 2]
    return r, z


def plot_polar_r_theta(
        ax,
        polar_dens,
        r_edges,
        t_edges,
        *,
        cmap="viridis",
        r_scale="symlog",
        r_linthresh=10.0,
):
    """
    Plot r–θ polar density (summed over z).
    """
    r_centers = bin_centers(r_edges)
    t_centers = bin_centers(t_edges)

    r_theta = polar_dens.sum(axis=2)  # (r, theta)

    Theta, R = np.meshgrid(t_centers, r_centers)

    pcm = ax.pcolormesh(
        Theta,
        R,
        r_theta,
        shading="nearest",
        cmap=cmap,
    )

    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)

    if r_scale == "symlog":
        ax.set_rscale("symlog", linthresh=r_linthresh)

    return pcm


def plot_rz_density_with_skeleton(
        ax,
        polar_dens,
        r_edges,
        z_edges,
        skel,
        center,
        *,
        cmap="viridis",
        r_scale="symlog",
        r_linthresh=10.0,
        skel_alpha=0.3,
        skel_size=1.0,
):
    """
    Plot cylindrical r–z density with skeleton projected into (r, z).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to plot on
    polar_dens : ndarray
        Shape (Nr, Ntheta, Nz) - cylindrical density data
    r_edges : ndarray
        Shape (Nr + 1,) - radial bin edges
    z_edges : ndarray
        Shape (Nz + 1,) - z-axis bin edges
    skel : ndarray
        Skeleton coordinates
    center : tuple or ndarray
        Center point for cylindrical coordinate transformation
    cmap : str, optional
        Colormap name
    r_scale : str, optional
        Scale for r-axis ('linear' or 'symlog')
    r_linthresh : float, optional
        Linear threshold for symlog scale
    skel_alpha : float, optional
        Transparency of skeleton points
    skel_size : float, optional
        Size of skeleton points

    Returns
    -------
    im : matplotlib.collections.QuadMesh
        The pcolormesh image object
    """
    import numpy as np

    # Sum over theta → (Nr, Nz)
    r_z = polar_dens.sum(axis=1)
    assert r_z.shape == (len(r_edges) - 1, len(z_edges) - 1), \
        f"Expected shape {(len(r_edges) - 1, len(z_edges) - 1)}, got {r_z.shape}"

    # pcolormesh expects C.shape == (len(z_edges)-1, len(r_edges)-1)
    # so we must transpose (Nr, Nz) → (Nz, Nr)
    im = ax.pcolormesh(
        r_edges,
        z_edges,
        r_z.T,
        shading="flat",  # Changed from "nearest" - "flat" is more standard
        cmap=cmap,
        rasterized=True,  # Better for large datasets
    )

    # Skeleton → cylindrical coordinates
    r_nodes, z_nodes = skeleton_to_rz(skel, center)

    # Only plot skeleton if there are valid nodes
    if len(r_nodes) > 0 and len(z_nodes) > 0:
        ax.scatter(
            r_nodes,
            z_nodes,
            s=skel_size,
            c="k",
            alpha=skel_alpha,
            linewidths=0,
            label="Skeleton",
            zorder=10,  # Ensure skeleton is on top
        )

    ax.set_xlabel("r [µm]")
    ax.set_ylabel("z [µm]")
    ax.set_title("Cylindrical r–z Density")

    if r_scale == "symlog":
        ax.set_xscale("symlog", linthresh=r_linthresh)

    # Add colorbar label location for reference
    ax.grid(False)  # Often cleaner without grid for density plots

    return im
