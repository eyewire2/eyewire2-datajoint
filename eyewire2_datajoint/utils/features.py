import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_widths
from scipy.ndimage import gaussian_filter1d


def bimodality_coefficient_pdf(f, x=None):
    """BC from a density f sampled on grid x (need not be normalized).

    If x is omitted, a uniform grid from 0 to 1 matching len(f) is used.
    """
    f = np.asarray(f, dtype=float)
    if x is None:
        x = np.linspace(0.0, 1.0, f.size)
    x = np.asarray(x, dtype=float)

    # integrate with the trapezoidal rule; handles non-uniform x
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    norm = trapz(f, x)                      # total mass (need not be 1)
    mu   = trapz(x * f, x) / norm
    m2   = trapz((x - mu) ** 2 * f, x) / norm
    m3   = trapz((x - mu) ** 3 * f, x) / norm
    m4   = trapz((x - mu) ** 4 * f, x) / norm

    skew = m3 / m2 ** 1.5
    kurt = m4 / m2 ** 2                       # full kurtosis, normal = 3
    bc = (skew ** 2 + 1) / kurt
    return bc, skew, kurt


def _sum_of_gaussians(params, x):
    k = len(params) // 3
    a, m, s = params[:k], params[k:2 * k], params[2 * k:]
    return sum(a[j] * np.exp(-0.5 * ((x - m[j]) / s[j]) ** 2) for j in range(k))
 
 
def density_captured_by_modes(f, x=None, kmax=3, smooth_sigma=2.0):
    """Fraction of density captured by a k-bump fit, for k = 1..kmax.

    Non-parametric mode analysis for densities (smoothed histograms on a grid).

    Quantifies how many modes (1-3) a density has by asking what fraction of the
    total density area k localized bumps cover:
        coverage_k = sum(min(f_pred, f)) / sum(f)
    For two perfect equal Gaussians far apart: coverage_1 = 0.5, coverage_2 = 1.0.
    The elbow in coverage vs k is the number of modes.

    Design notes / why it's built this way:
    * min(f_pred, f) counts only area the model actually covers without rewarding
      overshoot; the result is always in [0, 1] and naturally non-decreasing in k.
    * Gaussians are used purely as a fitting BASIS (a universal approximator for
      "how many bumps does this shape need"), NOT as a distributional assumption
      about the data. Fitting is least-squares; only the scoring uses coverage.
    * Peak locations/widths are seeded from a SMOOTHED copy so single-sample
      ripples don't create spurious components; smoothing never touches the fit.
    * Fitting is TOP-DOWN (k=3 -> 2 -> 1): the well-seeded 3-component fit places
      every component on real mass, then lower-k fits are seeded from the refitted
      params of the previous step (not the original kmax fit). This guarantees
      coverage_k-1 >= coverage of the best single component from the k-mode fit.

    Parameters
    ----------
    f : array
        Density values on the grid (need not be normalized; may be a smoothed
        histogram).
    x : array, optional
        Grid locations. Defaults to a uniform grid on [0, 1] of len(f).
        Coverage is scale-invariant in x for uniform bins; pass real bin centers
        if your bins are non-uniform.
    kmax : int
        Maximum number of modes to test (default 3).
    smooth_sigma : float
        Gaussian smoothing width IN SAMPLES, applied only to the copy used to
        seed peak locations/widths. 2.0 kills single-sample ripples without
        merging real modes; set to 0 to disable.

    Returns
    -------
    dict {k: coverage_k} for k = 1..kmax. Values are in [0, 1] and non-decreasing
    in k. Read the elbow (smallest k after which coverage stops improving) as the
    mode count.
    """
    f = np.asarray(f, float)
    if x is None:
        x = np.linspace(0.0, 1.0, f.size)
    x = np.asarray(x, float)

    f_total = f.sum()
    if f_total == 0:                               # empty density: nothing to capture
        return {k: 1.0 for k in range(1, kmax + 1)}
    span = x.max() - x.min()
    dx = np.mean(np.diff(x))

    def coverage(p):
        f_pred = _sum_of_gaussians(p, x)
        return np.sum(np.minimum(f_pred, f)) / f_total

    # --- seed peak locations & widths from a smoothed copy (detection only) ---
    f_seed = gaussian_filter1d(f, smooth_sigma) if smooth_sigma else f
    peaks, props = find_peaks(f_seed, prominence=0.02 * (f_seed.max() - f_seed.min()))
    if peaks.size:
        order = np.argsort(props["prominences"])[::-1]
        peaks = peaks[order]
        seed_x = list(x[peaks])
        seed_s = list(peak_widths(f_seed, peaks, rel_height=0.5)[0] * dx / 2.355)
    else:
        seed_x = [x[np.argmax(f_seed)]]
        seed_s = [span / 8]
    # pad up to kmax with evenly spaced interior points (collapse harmlessly if unused)
    extra = np.linspace(x.min(), x.max(), kmax + 2)[1:-1]
    i = 0
    while len(seed_x) < kmax:
        seed_x.append(extra[i % len(extra)])
        seed_s.append(span / (4 * kmax))
        i += 1
    seed_x, seed_s = np.array(seed_x[:kmax]), np.array(seed_s[:kmax])

    def fit_k(a0, m0, s0):
        k = len(m0)
        p0 = np.concatenate([a0, m0, s0])
        lo = np.concatenate([np.zeros(k), np.full(k, x.min()), np.full(k, span * 1e-3)])
        hi = np.concatenate([np.full(k, 10 * f.max()), np.full(k, x.max()), np.full(k, span)])
        res = least_squares(lambda p: _sum_of_gaussians(p, x) - f, p0,
                            bounds=(lo, hi), max_nfev=5000)
        return res.x

    # --- full kmax fit, then peel components off top-down ---
    full = fit_k(np.interp(seed_x, x, f), seed_x, seed_s)
    comps = [(full[j], full[kmax + j], full[2 * kmax + j]) for j in range(kmax)]

    def comp_coverage(c):                          # density a single component captures alone
        g = c[0] * np.exp(-0.5 * ((x - c[1]) / c[2]) ** 2)
        return np.sum(np.minimum(g, f)) / f_total
    comps = sorted(comps, key=comp_coverage, reverse=True)

    out = {}
    cur_comps = comps
    for k in range(kmax, 0, -1):
        top = cur_comps[:k]
        a0 = np.array([c[0] for c in top])
        m0 = np.array([c[1] for c in top])
        s0 = np.array([c[2] for c in top])
        lower_bound = coverage(np.concatenate([a0, m0, s0]))
        p_opt = fit_k(a0, m0, s0)
        out[k] = max(coverage(p_opt), lower_bound)
        # seed the next smaller k from the refitted params, not the original kmax fit
        if k > 1:
            refitted = [(p_opt[j], p_opt[k + j], p_opt[2 * k + j]) for j in range(k)]
            cur_comps = sorted(refitted, key=comp_coverage, reverse=True)

    running = 0.0                                  # enforce monotone non-decreasing
    for k in range(1, kmax + 1):
        running = max(running, out[k])
        out[k] = running
    return out


def mode_coverage_tuple(f, kmax=3):
    """Coverage for k=1..kmax as a fixed-length tuple, for unpacking into df columns."""
    cov = density_captured_by_modes(f, kmax=kmax)
    return tuple(cov[k] for k in range(1, kmax + 1))


def n_modes_from_coverage(prefix, df, gain=0.03):
    """Mode count per row from coverage columns named '{prefix}_cov_1..3'.

    Counts 1 mode as the base, then adds one for each additional component whose
    MARGINAL coverage gain exceeds `gain`. Immune to the absolute level of cov_1.
    """
    cols = [f"{prefix}_cov_{k}" for k in range(1, 4)]
    cov = df[cols].values
    marginal = np.diff(cov, axis=1)                # gains 1->2, 2->3 only
    return 1 + (marginal > gain).sum(axis=1)
