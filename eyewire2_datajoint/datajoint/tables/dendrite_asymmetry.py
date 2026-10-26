"""Angular asymmetry and orientation of the dendritic arbor around the soma.

Circular harmonics of the dendritic cable distribution over the polar angle theta (xy, soma at the
origin). Computed directly from skeleton cable (``pywarper.warpers.segment_lengths``, same mass and
filters as ``DensityPolarMarginals`` with ``measure: length``), so no binning or blur corrections
are needed:

- ``c1``: |first harmonic|, 0 = balanced, 1 = all cable in one direction. ``lean_angle_deg`` is
  the direction the arbor leans toward.
- ``c2``: |second harmonic|, axial elongation regardless of side. ``axis_angle_deg`` is the
  elongation axis (mod 180).
- ``bipolar = c2 * (1 - c1)``: elongated but not one-sided.

Angles are in volume xy coordinates (degrees, counter-clockwise from +x, as ``arctan2``), not
yet mapped to retinal directions. They are only meaningful when the matching ``c`` is clearly
above zero.

``n_eff`` is the effective number of independent samples (Kish), treating each unbranched segment
as one sample with weight = its cable. ``c*_debiased`` subtract the resulting noise floor
(``sqrt(c^2 - 1/n_eff)``), which matters for cells with few dendrites.
"""
from abc import abstractmethod
from collections import deque

import datajoint as dj
import numpy as np
from pywarper.warpers import segment_lengths

from eyewire2_datajoint.utils import load_skel
from eyewire2_datajoint.utils.xyz import soma_mass_mask
from .morphopy_stats import plot_df_hists


def _segment_ids(edges, n_nodes, root=0):
    """Id of the unbranched segment each node belongs to (node and the edge to its parent).

    A new segment starts at every child of the root or of a branch point.
    """
    adj = [[] for _ in range(n_nodes)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    parent = np.full(n_nodes, -1)
    n_children = np.zeros(n_nodes, int)
    order = []
    seen = np.zeros(n_nodes, bool)
    seen[root] = True
    q = deque([root])
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                n_children[u] += 1
                q.append(v)

    seg = np.full(n_nodes, -1)
    n_seg = 0
    for v in order[1:]:
        p = parent[v]
        if p == root or n_children[p] != 1:
            seg[v] = n_seg
            n_seg += 1
        else:
            seg[v] = seg[p]
    return seg


def compute_asymmetry_stats(skel, ntypes=(3, 4), z_range_um=(-15.25, 24.75), r_range_um=(0.0, 250.0),
                            exclude_soma=True):
    """Per-cell angular asymmetry features of a skeleton (in um). See module docstring.

    Cable is filtered like ``get_xyz_profile``: by node type (which excludes soma and axon), by z
    of the edge midpoint and by its xy distance r from the soma. With ``exclude_soma``, the edges
    from the soma node and cable inside the soma ellipsoid are dropped as well (``soma_mass_mask``,
    same as ``exclude_soma_cable`` of ``get_xyz_profile``). Features are None if no cable is left.
    """
    weights, mids = segment_lengths(skel)
    center = np.asarray(skel.soma.center[:2], dtype=float)
    dx, dy = mids[:, 0] - center[0], mids[:, 1] - center[1]
    r = np.hypot(dx, dy)

    mask = (weights > 0) & np.isin(skel.ntype, ntypes)
    if exclude_soma:
        mask &= ~soma_mass_mask(skel, mids)
    if z_range_um is not None:
        mask &= (mids[:, 2] >= z_range_um[0]) & (mids[:, 2] <= z_range_um[1])
    if r_range_um is not None:
        mask &= (r >= r_range_um[0]) & (r <= r_range_um[1])

    w = weights[mask]
    total = float(w.sum())
    if total <= 0:
        return dict(total_length_um=0.0, n_eff=None, c1=None, c2=None, bipolar=None,
                    c1_debiased=None, c2_debiased=None, lean_angle_deg=None, axis_angle_deg=None)

    theta = np.arctan2(dy[mask], dx[mask])
    z1 = np.sum(w * np.exp(1j * theta)) / total
    z2 = np.sum(w * np.exp(2j * theta)) / total
    c1, c2 = float(np.abs(z1)), float(np.abs(z2))

    seg = _segment_ids(skel.edges, len(skel.nodes))[mask]
    seg_w = np.bincount(seg, weights=w)
    n_eff = float(total ** 2 / np.sum(seg_w ** 2))

    return dict(
        total_length_um=total,
        n_eff=n_eff,
        c1=c1,
        c2=c2,
        bipolar=c2 * (1 - c1),
        c1_debiased=float(np.sqrt(max(c1 ** 2 - 1 / n_eff, 0.0))),
        c2_debiased=float(np.sqrt(max(c2 ** 2 - 1 / n_eff, 0.0))),
        lean_angle_deg=float(np.degrees(np.angle(z1))),
        axis_angle_deg=float(np.degrees(np.angle(z2)) / 2),
    )


class DendriteAsymmetryTemplate(dj.Computed):
    """Angular asymmetry and orientation of the dendritic arbor (see ``compute_asymmetry_stats``).

    Defaults match ``DensityPolarMarginals`` with ``polar_dens_id=1``, whose theta marginal the
    binned version of these features was computed from.
    """
    database = ""

    _ntypes = (3, 4)              # dendrites only (no soma, no axon); axon is also dropped on load
    _z_range_um = (-15.25, 24.75) # edge midpoint z, None = all
    _r_range_um = (0.0, 250.0)    # edge midpoint xy distance from soma, None = all
    _exclude_soma = True          # drop the edges from the soma node and cable inside the soma

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            ---
            total_length_um : float32         # cable used
            n_eff = NULL : float32            # effective number of independent samples (segments, Kish)
            c1 = NULL : float32               # |1st circular harmonic|: one-sided lean
            c2 = NULL : float32               # |2nd circular harmonic|: axial elongation
            bipolar = NULL : float32          # c2 * (1 - c1): elongated but not one-sided
            c1_debiased = NULL : float32      # sqrt(c1^2 - 1/n_eff)
            c2_debiased = NULL : float32      # sqrt(c2^2 - 1/n_eff)
            lean_angle_deg = NULL : float32   # direction of the lean, volume xy, ccw from +x, (-180, 180]
            axis_angle_deg = NULL : float32   # elongation axis, volume xy, ccw from +x, (-90, 90]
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
        skel = load_skel(swc_file, target_unit='um', drop_axon=True, verbose=verbose)
        return compute_asymmetry_stats(
            skel, ntypes=self._ntypes, z_range_um=self._z_range_um, r_range_um=self._r_range_um,
            exclude_soma=self._exclude_soma)

    def make(self, key, verbose=False, dry_run=False):
        row = dict(**key, **self.compute1(key, verbose=verbose))
        if dry_run:
            return row
        self.insert1(row)

    def plot(self, restriction=None, ncols=5):
        if restriction is None:
            restriction = dict()
        plot_df_hists(df=(self & restriction).to_pandas(), ncols=ncols)
