"""Noise-robust dendrite waviness features.

The per-node path angles of ``MorphoPyStat*`` mostly measure skeleton node jitter and node spacing,
and the segment-wise tortuosity is computed between branch points, which small spurs cut into
pieces of a few um. Both pick up EM/segmentation quality differences across the volume. The
features here are instead measured on long dendrite paths, resampled and smoothed at fixed
arc-length scales:

- ``band_rms_xy``: RMS (um) of the xy curve smoothed at ``_smooth_sigma_um`` minus a copy smoothed
  at ``_band_sigma_hi_um``, i.e. the size of bends with wavelengths of roughly 6-30 um.
  ``band_rms_fine_xy`` is the same for a finer band, ``band_rms_z`` the z component of the 3D band.
- ``decorr``: 1 - C(long) / C(short), with C(L) the mean correlation of path directions L um apart
  (directions from a compass walk with ``_divider_step_um`` chords).
- ``excess_*``: extra path length of the smoothed 3D curve in windows of ``_excess_window_um``
  (arc / chord - 1).
"""
from abc import abstractmethod
from collections import deque

import datajoint as dj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from eyewire2_datajoint.utils import load_skel
from .morphopy_stats import plot_df_hists


def _long_paths(nodes, edges, ntype, root=0, dendrite_ntypes=(3,)):
    """Decompose the tree into long paths and return them as node-index arrays.

    At each branch point the path continues into the child with the most downstream cable, so
    spurs never cut a dendrite; the other children start new paths. Paths are then split into
    maximal runs of dendrite nodes (``dendrite_ntypes``) with at least 3 nodes. The root node itself
    is not part of any path.
    """
    n = len(nodes)
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    parent = np.full(n, -1)
    order = []
    seen = np.zeros(n, bool)
    seen[root] = True
    q = deque([root])
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                q.append(v)

    cable = np.zeros(n)
    for v in reversed(order):
        p = parent[v]
        if p >= 0:
            cable[p] += cable[v] + np.linalg.norm(nodes[v] - nodes[p])
    children = [[] for _ in range(n)]
    for v in order[1:]:
        children[parent[v]].append(v)
    heavy = np.full(n, -1)
    for u in range(n):
        if children[u]:
            heavy[u] = max(children[u], key=lambda c: cable[c])

    is_dendrite = np.isin(ntype, dendrite_ntypes)
    paths = []
    starts = list(children[root])
    while starts:
        s = starts.pop()
        p = [] if parent[s] == root else [parent[s]]
        v = s
        while v >= 0:
            p.append(v)
            starts.extend(c for c in children[v] if c != heavy[v])
            v = heavy[v]
        p = np.array(p)
        idx = np.flatnonzero(np.diff(np.r_[0, is_dendrite[p].astype(int), 0]))
        for a, b in zip(idx[::2], idx[1::2]):
            if b - a >= 3:
                paths.append(p[a:b])
    return paths


def _arclen(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def _resample(P, step):
    """Resample polyline ``P`` at a fixed arc-length ``step``; None if shorter than two steps."""
    s = _arclen(P)
    if s[-1] < 2 * step:
        return None
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.column_stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])])


def _smooth_curve(P, sigma, step):
    """Resample at ``step``, Gaussian-smooth with ``sigma`` (um along the path), resample again
    by the smoothed arc length."""
    R = _resample(P, step)
    if R is None or len(R) < 5:
        return None
    S = gaussian_filter1d(R, sigma / step, axis=0, mode='nearest')
    return _resample(S, step)


def _smooth_curve_reparam(P, sigma, step, n_iter=2):
    """Like ``_smooth_curve``, but the raw nodes are parametrized by the arc length of the smoothed
    curve (iterated), so node jitter does not inflate the parameter and shrink the effective
    smoothing."""
    t = _arclen(P)
    if t[-1] < 4 * step:
        return None
    for _ in range(n_iter):
        u = np.arange(0, t[-1] + 1e-9, step)
        R = np.column_stack([np.interp(u, t, P[:, k]) for k in range(P.shape[1])])
        S = gaussian_filter1d(R, sigma / step, axis=0, mode='nearest')
        t = np.interp(t, u, _arclen(S))
    return _resample(S, step)


def _band(C, sigma_hi, step, trim):
    """Band-passed curve: ``C`` minus a copy smoothed at ``sigma_hi``. Ends affected by the
    filter (``trim + 2 * sigma_hi``) are dropped."""
    B = C - gaussian_filter1d(C, sigma_hi / step, axis=0, mode='nearest')
    a = int(round((trim + 2 * sigma_hi) / step))
    return B[a:len(B) - a]


def _window_excess(C, window, step, trim):
    """Excess path length (arc / chord - 1) of curve ``C`` in windows of arc length ``window``,
    shifted by half a window."""
    a = int(round(trim / step))
    C = C[a:len(C) - a]
    n = int(round(window / step))
    if len(C) <= n:
        return np.array([])
    j = np.arange(0, len(C) - n, max(1, n // 2))
    chord = np.linalg.norm(C[j + n] - C[j], axis=1)
    return window / np.maximum(chord, 1e-6) - 1


def _divider(P, chord, h=0.05):
    """Compass walk with fixed ``chord`` along the polyline (resampled at ``h``)."""
    R = _resample(P, h)
    if R is None:
        return None
    pts = [R[0]]
    i = 0
    n = len(R)
    w = int(4 * chord / h) + 10
    while True:
        j_end = min(n, i + w)
        d = np.linalg.norm(R[i + 1:j_end] - R[i], axis=1)
        k = np.flatnonzero(d >= chord)
        if len(k) == 0:
            if j_end == n:
                break
            w *= 2
            continue
        i = i + 1 + k[0]
        pts.append(R[i])
    return np.array(pts) if len(pts) >= 3 else None


def _tangent_corr(D, lag):
    t = np.diff(D, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return (t[:-lag] * t[lag:]).sum(1)


def compute_waviness_stats(
        nodes, edges, ntype, root=0, dendrite_ntypes=(3,), step_um=0.25, smooth_sigma_um=1.0,
        trim_um=2.0, min_path_len_um=12.0, band_sigma_hi_um=5.0, fine_band_sigma_lo_um=0.5,
        fine_band_sigma_hi_um=2.0, excess_window_um=10.0, divider_step_um=2.0,
        decorr_short_um=4.0, decorr_long_um=10.0):
    """Per-cell waviness features of a skeleton (``nodes`` in um). See module docstring.

    Only long paths of at least ``min_path_len_um`` are used; pooled values are therefore
    weighted by cable length. Features are None if no path qualifies.
    """
    lag_short = int(round(decorr_short_um / divider_step_um))
    lag_long = int(round(decorr_long_um / divider_step_um))

    band_xy, band_fine_xy, band_z, excess, corr_short, corr_long = [], [], [], [], [], []
    cable, cable_long, n_paths = 0.0, 0.0, 0
    for path in _long_paths(nodes, edges, ntype, root=root, dendrite_ntypes=dendrite_ntypes):
        P = nodes[path]
        length = _arclen(P)[-1]
        cable += length
        if length < min_path_len_um:
            continue
        cable_long += length
        n_paths += 1

        C = _smooth_curve(P, smooth_sigma_um, step_um)
        if C is not None:
            band_z.append(_band(C, band_sigma_hi_um, step_um, trim_um)[:, 2] ** 2)
        Cxy = _smooth_curve(P[:, :2], smooth_sigma_um, step_um)
        if Cxy is not None:
            band_xy.append((_band(Cxy, band_sigma_hi_um, step_um, trim_um) ** 2).sum(1))
        Cxy_fine = _smooth_curve(P[:, :2], fine_band_sigma_lo_um, step_um)
        if Cxy_fine is not None:
            band_fine_xy.append((_band(Cxy_fine, fine_band_sigma_hi_um, step_um, trim_um) ** 2).sum(1))

        Cr = _smooth_curve_reparam(P, smooth_sigma_um, step_um)
        if Cr is not None:
            excess.append(_window_excess(Cr, excess_window_um, step_um, trim_um))

        D = _divider(P, divider_step_um)
        if D is not None and len(D) >= lag_long + 2:
            corr_short.append(_tangent_corr(D, lag_short))
            corr_long.append(_tangent_corr(D, lag_long))

    def _cat(x):
        return np.concatenate(x) if len(x) else np.array([])

    def _rms(x):
        x = _cat(x)
        return float(np.sqrt(np.mean(x))) if len(x) else None

    excess = _cat(excess)
    corr_short, corr_long = _cat(corr_short), _cat(corr_long)
    return dict(
        n_long_paths=n_paths,
        frac_cable_long=cable_long / cable if cable > 0 else None,
        band_rms_xy=_rms(band_xy),
        band_rms_fine_xy=_rms(band_fine_xy),
        band_rms_z=_rms(band_z),
        decorr=float(1 - np.mean(corr_long) / np.mean(corr_short)) if len(corr_long) else None,
        excess_mean=float(np.mean(excess)) if len(excess) else None,
        excess_median=float(np.median(excess)) if len(excess) else None,
        excess_q95=float(np.percentile(excess, 95)) if len(excess) else None,
    )


class DendriteWavinessTemplate(dj.Computed):
    """Noise-robust dendrite waviness features (see ``compute_waviness_stats``).

    The column names do not encode the scales; they are set by the class attributes below. The
    defaults are the ones evaluated against type separation, synthetic skeleton noise and the
    regional drift (``band_rms_xy``, ``decorr`` = decorr10, ``excess_mean`` = ex10tp_mean).
    """
    database = ""
    _zlim = None
    _rlim = None
    _r_center = 'soma'

    _dendrite_ntypes = (3,)
    _step_um = 0.25               # arc-length resampling step of all curves
    _smooth_sigma_um = 1.0        # Gaussian smoothing along the path, removes node jitter
    _trim_um = 2.0                # dropped next to tips and branch points
    _min_path_len_um = 12.0       # shorter paths are ignored
    _band_sigma_hi_um = 5.0       # band_rms_xy/z: sigma 1 -> 5 um, bends of ~6-30 um wavelength
    _fine_band_sigma_lo_um = 0.5  # band_rms_fine_xy: sigma 0.5 -> 2 um
    _fine_band_sigma_hi_um = 2.0
    _excess_window_um = 10.0      # window of excess_*
    _divider_step_um = 2.0        # compass chord for the path directions of decorr
    _decorr_short_um = 4.0        # decorr = 1 - C(long) / C(short)
    _decorr_long_um = 10.0

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            ---
            n_long_paths : int32               # dendrite paths >= _min_path_len_um
            frac_cable_long = NULL : float32   # fraction of dendrite cable in these paths
            band_rms_xy = NULL : float32       # um, RMS of xy band-passed path (sigma _smooth_sigma_um -> _band_sigma_hi_um)
            band_rms_fine_xy = NULL : float32  # um, same for the fine band (_fine_band_sigma_lo_um -> _fine_band_sigma_hi_um)
            band_rms_z = NULL : float32        # um, z component of the 3D band-passed path
            decorr = NULL : float32            # 1 - C(_decorr_long_um) / C(_decorr_short_um), path direction correlation
            excess_mean = NULL : float32       # arc / chord - 1 of the smoothed 3D path in _excess_window_um windows
            excess_median = NULL : float32
            excess_q95 = NULL : float32
            """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>3").proj()
        except (AttributeError, TypeError):
            pass

    def compute1(self, key, verbose=False):
        swc_file = (self.tab_skel_final & key).fetch1('swc_file').full_path
        skel = load_skel(swc_file, target_unit='um',
                         zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, verbose=verbose)
        return compute_waviness_stats(
            nodes=skel.nodes, edges=skel.edges, ntype=skel.ntype, root=0,
            dendrite_ntypes=self._dendrite_ntypes, step_um=self._step_um,
            smooth_sigma_um=self._smooth_sigma_um, trim_um=self._trim_um,
            min_path_len_um=self._min_path_len_um, band_sigma_hi_um=self._band_sigma_hi_um,
            fine_band_sigma_lo_um=self._fine_band_sigma_lo_um,
            fine_band_sigma_hi_um=self._fine_band_sigma_hi_um,
            excess_window_um=self._excess_window_um, divider_step_um=self._divider_step_um,
            decorr_short_um=self._decorr_short_um, decorr_long_um=self._decorr_long_um)

    def make(self, key, verbose=False, dry_run=False):
        row = dict(**key, **self.compute1(key, verbose=verbose))
        if dry_run:
            return row
        self.insert1(row)

    def plot(self, restriction=None, ncols=5):
        if restriction is None:
            restriction = dict()
        plot_df_hists(df=(self & restriction).to_pandas(), ncols=ncols)
