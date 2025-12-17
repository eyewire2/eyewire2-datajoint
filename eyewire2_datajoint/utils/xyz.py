import numpy as np
from pywarper.warpers import segment_lengths, xy_column_volume
from scipy.ndimage import gaussian_filter
from skeliner import Skeleton


def get_xyz_profile(
        skel: "Skeleton",
        edges: list,
        *,
        coordinate_system: str = "cartesian",  # {"cartesian", "polar"}
        center: str | tuple[float, float] | None = 'soma',  # [x0, y0] center for polar coords, "tree" or "soma"
        measure: str = "length",
        radius_metric: str | None = None,
        blur_sigma: float | tuple[float, float, float] | None = 1.0,
        voxel_size: float | None = None,
        include_soma: bool = False,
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

    if isinstance(center, str):
        if center == "soma":
            center = [skel.soma.center[0], skel.soma.center[1]]
        elif center == "tree":
            # get weighted center of mass of xy positions
            total_mass = density.sum()
            if total_mass == 0:
                center = (0.0, 0.0)
            else:
                x_cm = (nodes[:, 0] * density).sum() / total_mass
                y_cm = (nodes[:, 1] * density).sum() / total_mass
                center = (x_cm, y_cm)
        else:
            raise ValueError("center string must be one of {'soma','tree'}")
    elif center is None:
        center = (0.0, 0.0)
    else:
        center = (float(center[0]), float(center[1]))

    # -------------------------------
    # 2) Coordinate transform
    # -------------------------------
    dxs = nodes[:, 0] - center[0]
    dys = nodes[:, 1] - center[1]
    zs = nodes[:, 2]

    if coordinate_system == "polar":
        rs = np.sqrt(dxs ** 2 + dys ** 2)
        thetas = np.arctan2(dys, dxs)  # [-π, π]
        nodes_transformed = np.column_stack([rs, thetas, zs])
        coord_labels = ["r", "theta", "z"]

    elif coordinate_system == "cartesian":
        nodes_transformed = np.column_stack([dxs, dys, zs])
        coord_labels = ["x", "y", "z"]
    else:
        raise ValueError("coordinate_system must be 'cartesian' or 'polar'")

    # -------------------------------
    # 4) Compute edges
    # -------------------------------
    edges_0, edges_1, edges_2 = edges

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
    if blur_sigma is not None:
        if coordinate_system == "polar":
            mode = ["nearest", "wrap", "nearest"]  # Wrap angle
        else:
            mode = ["nearest", "nearest", "nearest"]
        dist = gaussian_filter(hist, sigma=blur_sigma, mode=mode)
        dist *= density.sum() / (dist.sum() + 1e-12)  # Preserve total mass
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

    min0, max0 = edges_0[0], edges_0[-1]
    min1, max1 = edges_1[0], edges_1[-1]
    min2, max2 = edges_2[0], edges_2[-1]

    result = {
        coord_labels[0]: coord_0,
        coord_labels[1]: coord_1,
        coord_labels[2]: coord_2,
        "center": center,
        "histogram": hist,
        "distribution": dist,
        "extents": [min0, max0, min1, max1, min2, max2],
        "edges": [edges_0, edges_1, edges_2],
        "blur_sigma": blur_sigma,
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
    elif r_scale is not None:
        ax.set_rscale(r_scale)

    return pcm


def plot_rz_density(
        ax,
        polar_dens,
        r_edges,
        z_edges,
        *,
        cmap="viridis",
        r_scale="symlog",
        r_linthresh=10.0,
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
    cmap : str, optional
        Colormap name
    r_scale : str, optional
        Scale for r-axis ('linear' or 'symlog')
    r_linthresh : float, optional
        Linear threshold for symlog scale

    Returns
    -------
    im : matplotlib.collections.QuadMesh
        The pcolormesh image object
    """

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

    ax.set_xlabel("r [µm]")
    ax.set_ylabel("z [µm]")
    ax.set_title("Cylindrical r–z Density")

    if r_scale == "symlog":
        ax.set_xscale("symlog", linthresh=r_linthresh)
    elif r_scale is not None:
        ax.set_xscale(r_scale)

    # Add colorbar label location for reference
    ax.grid(False)  # Often cleaner without grid for density plots

    return im
