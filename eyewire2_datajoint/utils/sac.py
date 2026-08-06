"""
Utility functions for processing Starburst Amacrine Cells (SACs) and fitting SAC surfaces.
"""

import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial import KDTree


def read_sac_trace(swc_files, min_nodes=0):
    """
    Reads SWC files and extracts x, y, and z coordinate traces, returning them as
    NumPy arrays. Handles European decimal style by converting commas to dots.

    :param swc_files: List of file paths to SWC files.
    :type swc_files: list of str
    :return: Three NumPy arrays representing the x, y, and z coordinates extracted
        from the SWC files.
    :rtype: tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
    """
    xs, ys, zs = [], [], []

    for swc_file in swc_files:
        data = np.loadtxt(swc_file, comments="#", usecols=(2, 3, 4))
        if data.shape[0] < min_nodes:
            continue
        xs.append(data[:, 0] / 1000)
        ys.append(data[:, 1] / 1000)
        zs.append(data[:, 2] / 1000)
    return np.hstack(xs), np.hstack(ys), np.hstack(zs)


def sample_layer_median(x, y, z, xy_grid, radius):
    """
    Sample a SAC layer on a fixed XY grid (median-within-radius).

    :return: z_median (G,) array -- NaN where no point within *radius*.
    """
    tree = KDTree(np.c_[x, y])
    neighbours = tree.query_ball_point(xy_grid, r=radius)

    z_med = np.full(len(xy_grid), np.nan, dtype=float)
    for i, ids in enumerate(neighbours):  # ~80k iterations -> ~2-3 s
        if ids:
            z_med[i] = np.median(z[ids])
    return z_med


def idw_delta(query_xy, ref_xy, ref_val, k=6, eps=1e-6):
    """
    Local delta-z interpolator (IDW) used only for *missing* pixels.
    IDW estimate of values at *query_xy* from *ref_xy/ref_val* samples.
    """
    tree = KDTree(ref_xy)
    d, j = tree.query(query_xy, k=min(k, len(ref_xy)))
    w = 1.0 / (d + eps)
    return np.sum(w * ref_val[j], axis=-1) / np.sum(w, axis=-1)


def build_sac_layers(x_on, y_on, z_on, x_off, y_off, z_off, grid_spacing=5.0, k=8, verbose=True):
    """
    Build a common XY lattice for the ON/OFF SAC traces, sample a robust (median)
    z-depth for each layer, fill missing OFF pixels via IDW using the ON-OFF offset
    where both layers are present, and package the result for downstream surface fitting.

    :return: sac_on, sac_off dicts with 'x', 'y', 'z' grids (same shape).
    """
    radius = grid_spacing
    pad = grid_spacing

    xmin = min(x_on.min(), x_off.min()) - pad
    xmax = max(x_on.max(), x_off.max()) + pad
    ymin = min(y_on.min(), y_off.min()) - pad
    ymax = max(y_on.max(), y_off.max()) + pad

    x_grid = np.arange(xmin, xmax + grid_spacing, grid_spacing)
    y_grid = np.arange(ymin, ymax + grid_spacing, grid_spacing)
    xx, yy = np.meshgrid(x_grid, y_grid, indexing="xy")
    xy_grid = np.c_[xx.ravel(), yy.ravel()]  # (G,2)

    if verbose:
        print("sampling ON  ...", flush=True)
    z_on_med = sample_layer_median(x_on, y_on, z_on, xy_grid, radius)

    if verbose:
        print("sampling OFF ...", flush=True)
    z_off_med = sample_layer_median(x_off, y_off, z_off, xy_grid, radius)

    mask_on_ok = ~np.isnan(z_on_med)
    mask_off_ok = ~np.isnan(z_off_med)
    mask_both = mask_on_ok & mask_off_ok
    mask_off_mis = mask_on_ok & ~mask_off_ok  # ON present, OFF missing

    dz_samples_xy = xy_grid[mask_both]
    dz_samples = z_on_med[mask_both] - z_off_med[mask_both]

    if verbose:
        print(f"delta-z samples: {len(dz_samples)}", flush=True)

    if len(dz_samples):
        z_off_med[mask_off_mis] = (
                z_on_med[mask_off_mis] -
                idw_delta(xy_grid[mask_off_mis], dz_samples_xy, dz_samples, k=k)
        )

    sac_on = dict(x=xx, y=yy, z=z_on_med.reshape(xx.shape))
    sac_off = dict(x=xx, y=yy, z=z_off_med.reshape(xx.shape))

    return sac_on, sac_off


def plot_sac_points(sac_off, sac_on, bounds):
    """Plot ON/OFF SAC layer surfaces and their z-profile along x."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 6))
    ax[0].scatter(sac_off["x"], sac_off["y"], c=sac_off["z"].ravel(),
                  cmap="Blues", s=1)
    ax[1].scatter(sac_off["x"], sac_off["y"], c=sac_on["z"].ravel(),
                  cmap="Reds", s=1)

    ax[0].set_title("OFF  - filled & median-robust")
    ax[1].set_title("ON   - filled & median-robust")
    for a in ax:
        a.set_aspect("equal")

    for a in ax:
        a.axvline(bounds[0], color='black', lw=0.5, ls='--')
        a.axvline(bounds[1], color='black', lw=0.5, ls='--')
        a.axhline(bounds[2], color='black', lw=0.5, ls='--')
        a.axhline(bounds[3], color='black', lw=0.5, ls='--')

    plt.tight_layout()

    fig, ax = plt.subplots(1, 1, figsize=(10, 1))
    ax.scatter(sac_on["x"], sac_on["z"], c=sac_on["y"], cmap='Reds', s=0.5, alpha=1)
    ax.scatter(sac_off["x"], sac_off["z"], c=sac_off["y"], cmap="Blues", s=0.5, alpha=1)
    ax.axhline(10, color='black', lw=0.5, ls='--')
    ax.axhline(25, color='black', lw=0.5, ls='--')
    ax.axhline(75, color='black', lw=0.5, ls='--')
    ax.axhline(90, color='black', lw=0.5, ls='--')
    ax.axvline(0, color='black', lw=0.5, ls='--')
    ax.axvline(bounds[1], color='black', lw=0.5, ls='--')

    plt.show()
