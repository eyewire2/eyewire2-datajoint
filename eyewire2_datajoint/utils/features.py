import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, normalize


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
