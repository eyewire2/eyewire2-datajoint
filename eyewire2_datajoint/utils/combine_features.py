import logging

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter1d

from sklearn.decomposition import PCA
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    normalize
)

from eyewire2_datajoint.utils.fda import (
    to_fpcs,
    plot_1d_fpca_components,
    plot_2d_fpca_components,
)

logger = logging.getLogger(__name__)


def add_log_features(df, log_scale_vars, inplace=False):
    """
    Add log-transformed columns for each variable in log_scale_vars.

    Automatically determines an additive offset to keep arguments positive:
    - min == 0:        offset = 1  (log(1 + x))
    - min in (-1, 0):  offset = 1 + min  (shifts minimum to 1)
    - min > 0:         offset = 0  (no shift needed)

    New columns are named 'log_{var}'.
    """
    if not inplace:
        df = df.copy()
        
    for var in log_scale_vars:
        col = df[var]
        vmin = np.nanmin(col)
        if vmin <= 1e-20 and vmin >= 0:
            offset = 1
        elif vmin <= 1e-20 and vmin < 0:
            offset = 1 + vmin
        else:
            offset = 0
        df[f'log_{var}'] = np.log(offset + col)
    return df


def plot_feature_dist(df, columns):
    X = df[columns].values

    fig, ax = plt.subplots(1, 1, figsize=(np.minimum(len(columns)*0.7, 12), 2))
    ax.boxplot(X)
    ax.axhline(0, color='gray', ls='--')
    ax.set_xticks(1 + np.arange(len(columns)))
    ax.set_xticklabels(columns, rotation=90)
    plt.show()


def _theta_alignment_shifts(theta_marginal, t_edges, smooth_sigma_bins=1.0):
    """
    Per-row integer bin shift that rotates each cell's dominant theta-density peak
    to (near) theta=0.

    Circularly smooths each row (Gaussian kernel, wrap-around boundary) and takes the
    argmax bin as the peak direction, rather than a density-weighted circular mean --
    the mean can cancel toward zero (and become noise-dominated) on a bimodal profile
    whose mass splits into two roughly opposite lobes. Since the only action taken
    with the result is an integer `np.roll`, the sub-bin precision a continuous
    circular mean would offer is wasted anyway.

    Rotating (rolling) rather than reflecting preserves any left/right asymmetry
    relative to the peak direction -- only the cell's absolute orientation is
    normalised away.

    Parameters
    ----------
    theta_marginal : (N, Nt) array
        Raw (un-rotated) theta density marginal, one row per cell.
    t_edges : (Nt+1,) array or None
        Bin edges used only to locate the bin index nearest theta=0. If None,
        the bins are assumed to evenly span the full circle (-pi, pi).
    smooth_sigma_bins : float
        Gaussian smoothing sigma, in bins, applied before taking the peak.

    Returns
    -------
    shifts : (N,) int array
        Per-row shift to pass to `_roll_rows`.
    """
    theta_marginal = np.asarray(theta_marginal, dtype=float)
    n = theta_marginal.shape[1]

    if t_edges is not None:
        t_edges = np.asarray(t_edges, dtype=float)
        centers = 0.5 * (t_edges[:-1] + t_edges[1:])
    else:
        bin_width = 2 * np.pi / n
        centers = -np.pi + (np.arange(n) + 0.5) * bin_width
    # With an even bin count symmetric about 0 (every current t_edges config), the two
    # central bins are equally close to theta=0 and argmin ties toward the lower
    # index -- every cell lands half a bin to the left of true zero, consistently.
    idx0 = int(np.argmin(np.abs(centers)))

    smoothed = gaussian_filter1d(theta_marginal, sigma=smooth_sigma_bins, axis=1, mode='wrap')
    peak_idx = np.argmax(smoothed, axis=1)

    has_mass = theta_marginal.sum(axis=1) > 0
    shifts = np.where(has_mass, (idx0 - peak_idx) % n, 0)
    return shifts.astype(int)


def _roll_rows(data, shifts, axis):
    """Circularly roll each sample (batch axis 0) of `data` along `axis` by its own shift."""
    rolled = np.empty_like(data)
    for i, s in enumerate(shifts):
        rolled[i] = np.roll(data[i], s, axis=axis - 1)
    return rolled


def compute_combined_features(
    df,
    polar_dens_id,
    *,
    # skfda basis objects — required only when the corresponding n_* > 0
    rad_basis=None,
    theta_basis=None,
    z_basis=None,
    z_2d_basis=None,
    # How many functional PCs to *extract* (FPCA fit)
    n_components_r=6,
    n_components_t=6,
    n_components_z=20,
    n_components_rt_res=20,
    n_components_rz_res=20,
    n_components_tz_res=20,
    # How many functional PCs to *include* in the feature matrix (0 = skip dimension)
    n_r=4,
    n_t=2,
    n_z=12,
    n_rt_res=0,
    n_rz_res=0,
    n_tz_res=0,
    # df column name for integer sample weights used when fitting FPCA
    weight_col=None,
    # Rotate each cell's theta profile (1d + t-containing 2d residuals) so that its
    # dominant density peak lands at theta=0, removing absolute orientation while
    # preserving (a)symmetry relative to that peak.
    align_theta=False,
    # Scalar features
    log_scale_vars=None,   # columns to log-transform first; adds 'log_{var}' to df
    add_features=None,     # final list of scalar column names to include
    add_features_weights=None,  # optional per-feature multipliers for the last N norm columns
    pca_add_features=False,     # run a standard PCA on add_features (after z-scoring)
    pca_add_n=None,             # int >= 1: number of PCs; float in (0, 1): min explained variance
    # Clipping after z-score normalisation
    clip_range_pc=(-20, 20),
    clip_range_scalar=(-20, 20),
    # Output
    prefix="",
    inplace=False,
    # Plots
    plot=False,
    bin_edges_r=None,   # 1-D array of bin edges for radius axis labels
    bin_edges_t=None,   # 1-D array of bin edges for theta axis labels
    bin_edges_z=None,   # 1-D array of bin edges for z axis labels
):
    """
    Compute a combined feature matrix from functional PCA on polar-density marginals
    and scalar morphological features, then attach the results to df.

    Columns added
    -------------
    ``{prefix}{name}``       — raw (un-normalised) feature values
    ``{prefix}norm-{name}``  — z-score normalised and clipped feature values

    where ``{name}`` follows the convention used across classifiers:
    ``r-PC0``, ``t-PC0``, ``z-PC0``, ``res(rt)-PC0``, ``res(rz)-PC0``, ``res(tz)-PC0``,
    followed by whatever is in ``add_features``.

    Parameters
    ----------
    df : pd.DataFrame
    polar_dens_id : int
        Selects the set of density columns, e.g. ``polar_dens_r_2``, ``polar_dens_z_2`` …
    rad_basis, theta_basis, z_basis, z_2d_basis : skfda basis
        Basis objects for FPCA.  Only those needed for non-zero ``n_*`` dimensions
        must be supplied.
    n_components_r/t/z/rt_res/rz_res/tz_res : int
        Number of functional PCs to extract during FPCA fitting.
    n_r/t/z/rt_res/rz_res/tz_res : int
        Number of those PCs to keep in the final feature matrix.  Set to 0 to skip
        a dimension entirely (no FPCA is run for that dimension).
    weight_col : str, optional
        Integer-valued column in df used as sampling weights when fitting FPCA.
    align_theta : bool
        If True, rotate (circularly roll) each cell's theta marginal and the two
        theta-containing 2D residuals (``rt_res``, ``tz_res``) so that the cell's
        dominant theta-density peak lands at theta=0, before FPCA. Removes each
        cell's absolute orientation while preserving asymmetry relative to that
        peak. Requires the ``polar_dens_t_{polar_dens_id}`` column regardless of
        ``n_t``. Default False (no behaviour change for existing callers).
    log_scale_vars : list of str, optional
        Columns to log-transform; ``log_{var}`` columns are added to df before the
        scalar features are read.
    add_features : list of str, optional
        Scalar columns to append to the feature matrix (after any log transforms).
    add_features_weights : array-like, optional
        Multipliers applied to the last ``len(add_features_weights)`` normalised
        scalar feature columns (useful for manual re-weighting).
    pca_add_features : bool
        If True, replace the ``add_features`` columns by the principal components of
        the z-scored (and clipped) scalars (standard PCA, not functional). Output
        columns are named ``add-PC{i}``.
    pca_add_n : int or float
        Only used if ``pca_add_features``. An int >= 1 keeps that many components; a
        float in (0, 1) keeps the smallest number of components whose cumulative
        explained variance reaches that fraction.
    clip_range_pc : (float, float)
        Clipping bounds applied after z-score normalising the PC features.
    clip_range_scalar : (float, float)
        Clipping bounds applied after z-score normalising the scalar features.
    prefix : str
        Prepended to every output column name.
    inplace : bool
        If True, add columns to ``df`` in place and return it.
        If False (default), work on a copy and return the extended copy.
    plot : bool
        Show FPCA explained-variance and component plots.
    bin_edges_r/t/z : array-like, optional
        Bin edges passed to the component-plot functions for axis labelling.

    Returns
    -------
    df : pd.DataFrame
    cols_raw : list of str
        Column names of the un-normalised features added to ``df``.
    cols_norm : list of str
        Column names of the z-score normalised features added to ``df``.
    """
    import skfda
    import skfda.representation.basis


    if not inplace:
        df = df.copy()

    # drop all columns that already have this prefix
    df = df[df.columns[~df.columns.str.startswith(prefix)]]

    # FPCA below vstacks these per-cell density arrays; a row missing its
    # DensityPolarMarginals entry shows up as a scalar NaN instead of a fixed-length
    # array, which crashes np.vstack rather than surfacing as a per-feature NaN.
    array_cols = [
        f"polar_dens_{suffix}_{polar_dens_id}"
        for dim, suffix in [(n_r, 'r'), (n_t, 't'), (n_z, 'z'),
                            (n_rt_res, 'rt_res'), (n_rz_res, 'rz_res'), (n_tz_res, 'tz_res')]
        if dim > 0
    ]
    if align_theta:
        # Read unconditionally below to derive shifts, even if n_t == 0.
        t_col_name = f"polar_dens_t_{polar_dens_id}"
        if t_col_name not in array_cols:
            array_cols.append(t_col_name)

    # Fail fast on missing inputs, before any expensive FPCA runs.
    log_cols = [f'log_{v}' for v in (log_scale_vars or [])]
    required = list(array_cols)
    required += list(log_scale_vars or [])
    # add_features may reference the log_* columns created below
    required += [c for c in (add_features or []) if c not in log_cols]
    if weight_col is not None:
        required.append(weight_col)
    missing_cols = sorted({c for c in required if c not in df.columns})
    if missing_cols:
        raise ValueError(f"Columns requested but not found in df: {missing_cols}")

    for n, basis_name, needed in [
        (n_r, 'rad_basis', rad_basis), (n_t, 'theta_basis', theta_basis),
        (n_z, 'z_basis', z_basis),
    ]:
        if n > 0 and needed is None:
            raise ValueError(f"{basis_name} is required when its n_* > 0")
    if n_rt_res > 0 and (rad_basis is None or theta_basis is None):
        raise ValueError("rad_basis and theta_basis are required when n_rt_res > 0")
    if n_rz_res > 0 and (rad_basis is None or z_2d_basis is None):
        raise ValueError("rad_basis and z_2d_basis are required when n_rz_res > 0")
    if n_tz_res > 0 and (theta_basis is None or z_2d_basis is None):
        raise ValueError("theta_basis and z_2d_basis are required when n_tz_res > 0")
    for n, n_comp, name in [
        (n_r, n_components_r, 'r'), (n_t, n_components_t, 't'), (n_z, n_components_z, 'z'),
        (n_rt_res, n_components_rt_res, 'rt_res'), (n_rz_res, n_components_rz_res, 'rz_res'),
        (n_tz_res, n_components_tz_res, 'tz_res'),
    ]:
        if n > n_comp:
            raise ValueError(f"n_{name}={n} exceeds n_components_{name}={n_comp}")
    add_list = list(add_features or [])
    dup_add = sorted({c for c in add_list if add_list.count(c) > 1})
    if dup_add:
        raise ValueError(f"Duplicate entries in add_features: {dup_add}")
    if pca_add_features and pca_add_n is None:
        raise ValueError("pca_add_n is required when pca_add_features=True")
    if add_features_weights is not None and add_features and not pca_add_features \
            and len(add_features_weights) > len(add_features):
        raise ValueError("add_features_weights is longer than add_features")

    missing_mask = pd.Series(False, index=df.index)
    for col in array_cols:
        missing_mask |= ~df[col].apply(lambda v: hasattr(v, '__len__'))
    n_missing = int(missing_mask.sum())
    if n_missing:
        logger.warning(
            f"Dropping {n_missing}/{len(df)} rows with missing/malformed density arrays in {array_cols}")
        print(df.loc[missing_mask].head(3))
        df = df[~missing_mask]

    n_samples = len(df)
    weight = df[weight_col] if weight_col is not None else None

    if log_scale_vars:
        add_log_features(df, log_scale_vars, inplace=True)

    t_shifts = None
    if align_theta:
        t_shifts = _theta_alignment_shifts(
            np.vstack(df[f'polar_dens_t_{polar_dens_id}']), bin_edges_t)

    pc_parts = []
    feat_names = []

    def _report_var(col, fpca, n_use):
        evr = np.asarray(fpca.explained_variance_ratio_)
        print(f"[{col}] explained variance: kept {min(n_use, len(evr))} PCs = "
              f"{evr[:n_use].sum():.1%} (all {len(evr)} extracted = {evr.sum():.1%})")

    def _fpca_1d(col, basis, n_comp, n_use, xlabel, bin_edges, roll_shifts=None):
        data = np.vstack(df[col])
        if roll_shifts is not None:
            data = _roll_rows(data, roll_shifts, axis=1)
        fd = skfda.FDataGrid(data)
        pcs, fpca = to_fpcs(
            fd, basis, n_components=n_comp, weight=weight,
            plot=plot, verbose=True, return_fpca=True,
        )
        if plot:
            plot_1d_fpca_components(
                fd_data_grid=fd, pca_features=pcs, fpca=fpca,
                n=min(n_use, n_comp),
                label_dict=dict(xlabel=xlabel),
                bin_edges=bin_edges,
            )
        _report_var(col, fpca, n_use)
        return pcs[:, :n_use]

    def _fpca_2d(col, basis, n_comp, n_use, bin_edges, roll_shifts=None, roll_axis=None):
        data = np.stack(df[col], axis=0)
        if roll_shifts is not None:
            data = _roll_rows(data, roll_shifts, axis=roll_axis)
        fd = skfda.FDataGrid(data)
        pcs, fpca = to_fpcs(
            fd, basis, n_components=n_comp, weight=weight,
            plot=plot, verbose=True, return_fpca=True,
        )
        if plot and bin_edges is not None:
            plot_2d_fpca_components(
                fd_data_grid=fd, pca_features=pcs, fpca=fpca,
                n=min(n_use, n_comp),
                bin_edges=bin_edges,
            )
        _report_var(col, fpca, n_use)
        return pcs[:, :n_use]

    if n_r > 0:
        if rad_basis is None:
            raise ValueError("rad_basis is required when n_r > 0")
        pc_parts.append(_fpca_1d(
            f'polar_dens_r_{polar_dens_id}', rad_basis,
            n_components_r, n_r, 'radius [µm]', bin_edges_r,
        ))
        feat_names += [f"r-PC{i}" for i in range(n_r)]

    if n_t > 0:
        if theta_basis is None:
            raise ValueError("theta_basis is required when n_t > 0")
        pc_parts.append(_fpca_1d(
            f'polar_dens_t_{polar_dens_id}', theta_basis,
            n_components_t, n_t, 'theta [°]', bin_edges_t,
            roll_shifts=t_shifts,
        ))
        feat_names += [f"t-PC{i}" for i in range(n_t)]

    if n_z > 0:
        if z_basis is None:
            raise ValueError("z_basis is required when n_z > 0")
        pc_parts.append(_fpca_1d(
            f'polar_dens_z_{polar_dens_id}', z_basis,
            n_components_z, n_z, 'z [µm]', bin_edges_z,
        ))
        feat_names += [f"z-PC{i}" for i in range(n_z)]

    if n_rt_res > 0:
        if rad_basis is None or theta_basis is None:
            raise ValueError("rad_basis and theta_basis are required when n_rt_res > 0")
        basis = skfda.representation.basis.TensorBasis([rad_basis, theta_basis])
        be = (bin_edges_r, bin_edges_t) if (bin_edges_r is not None and bin_edges_t is not None) else None
        pc_parts.append(_fpca_2d(
            f'polar_dens_rt_res_{polar_dens_id}', basis, n_components_rt_res, n_rt_res, be,
            roll_shifts=t_shifts, roll_axis=2,
        ))
        feat_names += [f"res(rt)-PC{i}" for i in range(n_rt_res)]

    if n_rz_res > 0:
        if rad_basis is None or z_2d_basis is None:
            raise ValueError("rad_basis and z_2d_basis are required when n_rz_res > 0")
        basis = skfda.representation.basis.TensorBasis([rad_basis, z_2d_basis])
        be = (bin_edges_r, bin_edges_z) if (bin_edges_r is not None and bin_edges_z is not None) else None
        pc_parts.append(_fpca_2d(
            f'polar_dens_rz_res_{polar_dens_id}', basis, n_components_rz_res, n_rz_res, be,
        ))
        feat_names += [f"res(rz)-PC{i}" for i in range(n_rz_res)]

    if n_tz_res > 0:
        if theta_basis is None or z_2d_basis is None:
            raise ValueError("theta_basis and z_2d_basis are required when n_tz_res > 0")
        basis = skfda.representation.basis.TensorBasis([theta_basis, z_2d_basis])
        be = (bin_edges_t, bin_edges_z) if (bin_edges_t is not None and bin_edges_z is not None) else None
        pc_parts.append(_fpca_2d(
            f'polar_dens_tz_res_{polar_dens_id}', basis, n_components_tz_res, n_tz_res, be,
            roll_shifts=t_shifts, roll_axis=1,
        ))
        feat_names += [f"res(tz)-PC{i}" for i in range(n_tz_res)]

    # --- Normalise PC features ---
    if pc_parts:
        pc_feats = np.concatenate(pc_parts, axis=1)
        pc_feats_norm = np.clip(apply_normalization(pc_feats, 'zscore'), *clip_range_pc)
    else:
        pc_feats = np.zeros((n_samples, 0))
        pc_feats_norm = np.zeros((n_samples, 0))

    # --- Scalar features ---
    if add_features:
        other_feats = df[add_features].values.astype(float)
        other_feats_norm = np.clip(apply_normalization(other_feats, 'zscore'), *clip_range_scalar)
        if pca_add_features:
            if pca_add_n is None:
                raise ValueError("pca_add_n is required when pca_add_features=True")
            # PCA on the z-scored (clipped) scalars so every feature enters with equal
            # variance; the resulting scores are z-scored again like the functional PCs.
            pca = PCA(n_components=pca_add_n, svd_solver='full')
            other_feats = pca.fit_transform(other_feats_norm)
            other_feats_norm = np.clip(apply_normalization(other_feats, 'zscore'), *clip_range_scalar)
            print(f"[add_features] PCA explained variance: kept {other_feats.shape[1]} PCs "
                  f"of {len(add_features)} features = {pca.explained_variance_ratio_.sum():.1%}")
            feat_names += [f"add-PC{i}" for i in range(other_feats.shape[1])]
        else:
            feat_names += list(add_features)
    else:
        other_feats = np.zeros((n_samples, 0))
        other_feats_norm = np.zeros((n_samples, 0))

    if pc_feats.shape[1] + other_feats.shape[1] != len(feat_names):
        raise RuntimeError(
            f"{pc_feats.shape[1] + other_feats.shape[1]} feature columns but "
            f"{len(feat_names)} names")
    all_feats = np.concatenate([pc_feats, other_feats], axis=1)
    all_feats_norm = np.concatenate([pc_feats_norm, other_feats_norm], axis=1)

    if add_features_weights is not None:
        n_w = len(add_features_weights)
        all_feats_norm[:, -n_w:] *= np.asarray(add_features_weights)

    # --- Attach to df ---
    cols_raw = [f"{prefix}{name}" for name in feat_names]
    cols_norm = [f"{prefix}norm-{name}" for name in feat_names]

    new_cols = pd.DataFrame(
        np.concatenate([all_feats, all_feats_norm], axis=1),
        index=df.index,
        columns=cols_raw + cols_norm,
    )
    df = pd.concat([df, new_cols], axis=1)

    nan_mask = df[cols_norm].isna().any(axis=1)
    n_dropped = int(nan_mask.sum())
    if n_dropped:
        nan_counts_by_col = df.loc[nan_mask, cols_norm].isna().sum()
        nan_counts_by_col = nan_counts_by_col[nan_counts_by_col > 0].sort_values(ascending=False)
        logger.warning(
            f"Dropping {n_dropped}/{len(df)} rows with remaining NaNs in classification features")
        logger.warning(f"NaN counts by column among dropped rows:\n{nan_counts_by_col}")
        print(df.loc[nan_mask].head(3))
        df = df[~nan_mask]

    if plot:
        plot_feature_dist(df, cols_raw)
        plot_feature_dist(df, cols_norm)

    return df, cols_raw, cols_norm


def clr_transform(X, pseudocount=1e-9):
    """Centered log-ratio transform for compositional data."""
    X = np.array(X, dtype=np.float64)
    Xp = X + pseudocount
    geometric_mean = np.exp(np.mean(np.log(Xp), axis=1, keepdims=True))
    return np.log(Xp / geometric_mean)


def apply_normalization(X, method):
    """Apply a selected normalization method to a feature group."""
    X = np.array(X, dtype=np.float64)

    if method == "none":
        return X

    elif method == "zscore":
        return StandardScaler().fit_transform(X)

    elif method == "minmax":
        return MinMaxScaler().fit_transform(X)

    elif method == 'robust-zscore':
        return RobustScaler().fit_transform(X)

    elif method == "log1p":
        return np.log1p(X)

    elif method == "l2":
        return normalize(X, norm='l2')

    elif method == "sum_to_one":
        row_sums = X.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return X / row_sums

    elif method == "clr":
        return clr_transform(X)

    elif method == "histogram_clr":
        # Step 1: convert counts to proportions
        row_sums = X.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        X_norm = X / row_sums

        # Step 2: CLR transform
        return clr_transform(X_norm)

    elif method == "histogram_clr_z":
        # Step 1 — normalize rows to sum to 1
        row_sums = X.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        X_norm = X / row_sums

        # Step 2 — CLR
        X_clr = clr_transform(X_norm)

        # Step 3 — Z-score per bin
        return StandardScaler().fit_transform(X_clr)
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def build_feature_matrix(feature_groups, normalizations):
    """
    Concatenate multiple feature groups with independent normalization.

    Parameters
    ----------
    feature_groups : list of    np.ndarray
        Each array shape: (n_samples, n_features_i).
    normalizations : list of str
        Normalization method for each group.
        Must match the length of feature_groups.

    Returns
    -------
    X : list of np.ndarray
        List of normalized feature groups.
    """
    if len(feature_groups) != len(normalizations):
        raise ValueError("feature_groups and normalizations must be the same length.")

    normalized_groups = []
    for X, norm in zip(feature_groups, normalizations):
        if not isinstance(X, np.ndarray):
            X = np.asarray(X)
        normalized_groups.append(apply_normalization(X, norm))

    return normalized_groups