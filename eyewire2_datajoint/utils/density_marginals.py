import numpy as np
from matplotlib import pyplot as plt


def decompose_3d(xyz, res_3d=True):
    """
    Decompose 3D histograms into marginals and residuals.

    Parameters:
    -----------
    xyz : array of shape (n_samples, nx, ny, nz)
        Collection of 3D histograms

    Returns:
    --------
    marginals : dict with keys 'x', 'y', 'z', 'xy', 'xz', 'yz', 'xy_res', 'xz_res', 'yz_res'
        Marginal distributions and 2D residuals for each sample
    residuals_1d : array of shape (n_samples, nx, ny, nz)
        3D residuals after removing 1D marginal structure only
    residuals_2d : array of shape (n_samples, nx, ny, nz)
        3D residuals after removing both 1D and 2D marginal structure
    """
    n_samples, nx, ny, nz = xyz.shape

    # Initialize storage
    marginals = {
        'x': np.zeros((n_samples, nx)),
        'y': np.zeros((n_samples, ny)),
        'z': np.zeros((n_samples, nz)),
        'xy': np.zeros((n_samples, nx, ny)),
        'xz': np.zeros((n_samples, nx, nz)),
        'yz': np.zeros((n_samples, ny, nz)),
        'xy_res': np.zeros((n_samples, nx, ny)),
        'xz_res': np.zeros((n_samples, nx, nz)),
        'yz_res': np.zeros((n_samples, ny, nz))
    }

    residuals = {
        '1d': np.zeros_like(xyz),
        '2d': np.zeros_like(xyz),
    }

    for i in range(n_samples):
        hist = xyz[i]
        total = hist.sum()

        if total > 0:
            # 1D marginals (normalized)
            mx = hist.sum(axis=(1, 2)) / total  # sum over y, z
            my = hist.sum(axis=(0, 2)) / total  # sum over x, z
            mz = hist.sum(axis=(0, 1)) / total  # sum over x, y

            marginals['x'][i] = mx
            marginals['y'][i] = my
            marginals['z'][i] = mz

            # 2D marginals (normalized)
            mxy = hist.sum(axis=2) / total  # sum over z
            mxz = hist.sum(axis=1) / total  # sum over y
            myz = hist.sum(axis=0) / total  # sum over x

            marginals['xy'][i] = mxy
            marginals['xz'][i] = mxz
            marginals['yz'][i] = myz

            # 2D residuals: remove 1D independence structure
            mxy_expected = mx[:, None] * my[None, :]
            mxz_expected = mx[:, None] * mz[None, :]
            myz_expected = my[:, None] * mz[None, :]

            marginals['xy_res'][i] = mxy - mxy_expected
            marginals['xz_res'][i] = mxz - mxz_expected
            marginals['yz_res'][i] = myz - myz_expected

            # 3D residuals (1D only): remove full 1D independence structure
            reconstructed_1d = mx[:, None, None] * my[None, :, None] * mz[None, None, :] * total
            residuals['1d'][i] = hist - reconstructed_1d

            # 3D residuals (1D + 2D): remove pairwise marginal structure
            # Use the inclusion-exclusion principle to avoid double-counting
            # E[xyz | xy, xz, yz] ≈ (mxy * mxz * myz) / (mx * my * mz) with proper normalization

            # Safer approach: normalize each 2D marginal by its 1D product, then combine
            # This captures pairwise structure while avoiding division issues
            reconstructed_2d = np.zeros((nx, ny, nz))
            if res_3d:
                for ix in range(nx):
                    for iy in range(ny):
                        for iz in range(nz):
                            # Expected value given all pairwise marginals
                            # Using geometric mean approach (more stable)
                            if mx[ix] > 0 and my[iy] > 0 and mz[iz] > 0:
                                reconstructed_2d[ix, iy, iz] = total * (
                                        (mxy[ix, iy] * mxz[ix, iz] * myz[iy, iz]) /
                                        (mx[ix] * my[iy] * mz[iz])
                                )

            residuals['2d'][i] = hist - reconstructed_2d
        else:
            # Leave everything as zeros
            residuals['1d'][i] = hist
            residuals['2d'][i] = hist

    return marginals, residuals


def norm_marginals(marginals: dict) -> dict:
    """
    Normalize marginals such that 1d marginals sum to 1.
    2D marginals have a sum of zero, so we normalize them by their L2 norm.
    Parameters:
    -----------
    marginals : dict
        Marginal distributions with keys 'x', 'y', 'z', 'xy', 'xz', 'yz', 'xy_res', 'xz_res', 'yz_res'

    Returns:
    --------
    marginals : dict

    """
    # 1D marginals
    marginals['x_sum'] = np.sum(marginals['x'], axis=1)
    marginals['x_norm'] = marginals['x'] / (marginals['x_sum'][:, None] + 1e-30)
    marginals['y_sum'] = np.sum(marginals['y'], axis=1)
    marginals['y_norm'] = marginals['y'] / (marginals['y_sum'][:, None] + 1e-30)
    marginals['z_sum'] = np.sum(marginals['z'], axis=1)
    marginals['z_norm'] = marginals['z'] / (marginals['z_sum'][:, None] + 1e-30)

    # 2D marginals
    marginals['xy_sum'] = np.sum(marginals['xy'], axis=(1, 2))
    marginals['xy_norm'] = marginals['xy'] / (marginals['xy_sum'][:, None, None] + 1e-30)
    marginals['xz_sum'] = np.sum(marginals['xz'], axis=(1, 2))
    marginals['xz_norm'] = marginals['xz'] / (marginals['xz_sum'][:, None, None] + 1e-30)
    marginals['yz_sum'] = np.sum(marginals['yz'], axis=(1, 2))
    marginals['yz_norm'] = marginals['yz'] / (marginals['yz_sum'][:, None, None] + 1e-30)

    # 2D marginal residuals - normalize by L2 norm or scale, NOT by sum
    # Residuals sum to ~0 by construction, so dividing by sum is undefined
    marginals['xy_res_scale'] = np.std(marginals['xy_res'], axis=(1, 2), keepdims=True)
    marginals['xy_res_norm'] = marginals['xy_res'] / (marginals['xy_res_scale'] + 1e-30)
    marginals['xz_res_scale'] = np.std(marginals['xz_res'], axis=(1, 2), keepdims=True)
    marginals['xz_res_norm'] = marginals['xz_res'] / (marginals['xz_res_scale'] + 1e-30)
    marginals['yz_res_scale'] = np.std(marginals['yz_res'], axis=(1, 2), keepdims=True)
    marginals['yz_res_norm'] = marginals['yz_res'] / (marginals['yz_res_scale'] + 1e-30)

    return marginals


def reconstruct(total_length, mr, mt, mz, mrt_res, mrz_res, mtz_res):
    """
    Reconstruct a 3D histogram from 1D marginals and 2D residuals.

    Recovers all pairwise structure; only 3-way interactions are lost.

    Parameters
    ----------
    total_length : float
    mr, mt, mz : 1D arrays summing to 1 — marginals along r, t, z axes
    mrt_res : (Nr, Nt) — 2D r-t residual (mrt - mr[:,None]*mt[None,:])
    mrz_res : (Nr, Nz) — 2D r-z residual
    mtz_res : (Nt, Nz) — 2D t-z residual

    Returns
    -------
    hist_approx : ndarray of shape (Nr, Nt, Nz)
    """
    return total_length * (
        mr[:, None, None] * mt[None, :, None] * mz[None, None, :]  # 1D term
        + mrt_res[:, :, None] * mz[None, None, :]                  # r-t correction spread over z
        + mrz_res[:, None, :] * mt[None, :, None]                  # r-z correction spread over t
        + mtz_res[None, :, :] * mr[:, None, None]                  # t-z correction spread over r
    )


def plot_1d_marginals(marginals, x_edges, y_edges, z_edges):
    fig, axs = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    cmap = plt.cm.viridis.copy()
    cmap.set_bad('white')

    for i, (ax, marg) in enumerate(zip(axs, 'xyz')):
        marg_dist = marginals[f'{marg}_norm']

        if marg == 'x':
            xlim = (x_edges[0], x_edges[-1])
        elif marg == 'y':
            xlim = (y_edges[0], y_edges[-1])
        else:
            xlim = (z_edges[0], z_edges[-1])

        data = marg_dist[np.argsort(np.argmax(marg_dist, axis=1)), :]
        data = np.ma.masked_less_equal(data, 0)

        ax.imshow(
            data,
            interpolation='none',
            aspect='auto',
            extent=(xlim[0], xlim[1], 0, marg_dist.shape[0]),
            cmap=cmap
        )
        ax.set_xlabel(marg)

    plt.tight_layout()