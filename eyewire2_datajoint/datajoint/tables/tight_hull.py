from abc import abstractmethod

try:
    import neuron_hulls as nh
except ImportError:
    nh = None
import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils import load_skel
from eyewire2_datajoint.utils.skel import compute_tight_hull_features
from pywarper.warpers import hdr


def _require_neuron_hulls():
    if nh is None:
        raise ImportError(
            "neuron_hulls is required for this operation but is not installed. "
            "It is an optional dependency; install it via "
            "`pip install eyewire2-datajoint[neuron-hulls]`."
        )


class TightHullTemplate(dj.Computed):
    database = ""
    _kind: str = 'dendrites'  # 'dendrites' or 'axon'
    _zlim: tuple[float, float] | None = None
    _z_marginal_col: str = "polar_dens_z"
    _dz_per_hdr : float | None = 3  # Buffer around High-Density-Regions (HDRs) in um to include in the tight hull computation
    _hdr_mass : float = 0.75  # Mass fraction to use for HDR computation
    _only_deepest_hdr : bool = False  # if True, only keep the HDR with the lowest values (typically negative, i.e. deepest)

    # neuron_hulls.skeleton_coverage parameters -- see its docstring for details
    _reach: float = 5.0  # extra buffer beyond each neurite's own radius, in um
    _radius_scale: float = 1.0  # multiplier on node radii before `_reach` is added
    _fill_holes: bool = False  # remove enclosed holes so the hull is a single outline
    _max_hole_area: float | None = 50  # if `_fill_holes` is False, only remove holes below this area (um^2)
    _hull_method: str = "raster"  # "auto", "exact", or "raster"
    _simplify: float | None = None  # Douglas-Peucker tolerance (um) applied to the hull outline
    _max_vertices: int | None = 8  # downsample the hull outline to at most this many points
    _max_area_error : float | None = 0.02 # Max error when downsampling

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        -> self.tab_z_marginal
        post_has_axon : bool  # Has Axon? 1 = True, 0 = False
        ---
        fit_perimeter : float32  # perimeter of the tight-fit outline (incl. hole boundaries) in um
        fit_area : float32  # area covered by the thickened skeleton, excluding holes, in um^2
        fit_diameter : float32  # diameter of a circle with the same area as fit_area
        hull_perimeter : float32  # perimeter of the convex hull around the thickened skeleton, in um
        hull_area : float32  # area of the convex hull around the thickened skeleton, in um^2
        hull_diameter : float32  # diameter of a circle with the same area as hull_area
        hole_area : float32  # total area enclosed by holes inside the fit, in um^2
        n_holes : int  # number of holes inside the fit
        fit_hull_ratio : float32  # solidity of the thickened cell: fit_area / hull_area
        hull_points : <blob>  # dict with 'fit', 'hull', 'holes', and 'zbands' point arrays
        """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    @abstractmethod
    def tab_z_marginal(self):
            pass

    @property
    @abstractmethod
    def tab_z_marginal_params(self):
            pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>0").proj() * self.tab_z_marginal.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key):
        _require_neuron_hulls()

        z_edges = (self.tab_z_marginal_params & key).fetch1("z_edges")
        z_marginal = (self.tab_z_marginal & key).fetch1(self._z_marginal_col)
        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        skel = load_skel(swc_file)

        if self._kind == 'dendrites':
            mask = (skel.ntype == 3) | (skel.ntype == 4)
        else:
            mask = skel.ntype == 2

        # Apply _zlim as a plain z mask instead of load_skel(zlim=...): cropping disconnects the arbor,
        # and load_skel would then keep only one connected fragment. Edges crossing the limit are dropped.
        if self._zlim is not None:
            mask &= (skel.nodes[:, 2] >= self._zlim[0]) & (skel.nodes[:, 2] <= self._zlim[1])

        zbands = None
        if self._dz_per_hdr is not None:
            # Compute high-density regions (HDRs) based on the z-marginal density and include a buffer around them
            z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
            intervals = hdr(z_centers, z_marginal, mass=self._hdr_mass)
            # add buffer around the HDRs, fuse regions that are close together, and clip to the z-limits
            intervals = sorted((lo - self._dz_per_hdr, hi + self._dz_per_hdr) for lo, hi in intervals)

            fused = []
            for lo, hi in intervals:
                if fused and lo <= fused[-1][1]:
                    fused[-1] = (fused[-1][0], max(fused[-1][1], hi))
                else:
                    fused.append((lo, hi))

            if self._only_deepest_hdr:
                # keep only the HDR with the lowest values (typically negative, i.e. deepest)
                fused = [min(fused, key=lambda iv: iv[0])]

            if self._zlim is not None:
                zmin, zmax = self._zlim
                fused = [
                    (max(lo, zmin), min(hi, zmax))
                    for lo, hi in fused
                    if hi >= zmin and lo <= zmax
                ]

            node_z = skel.nodes[:, 2]
            in_hdr = np.zeros(node_z.shape[0], dtype=bool)
            for lo, hi in fused:
                in_hdr |= (node_z >= lo) & (node_z <= hi)
            mask &= in_hdr

            zbands = fused

        hull_dict = compute_tight_hull_features(
            skel.nodes[:, :2], skel.edges, skel.r, mask,
            reach=self._reach,
            radius_scale=self._radius_scale,
            fill_holes=self._fill_holes,
            max_hole_area=self._max_hole_area,
            method=self._hull_method,
            simplify=self._simplify,
            max_vertices=self._max_vertices,
            max_area_error=self._max_area_error, 
        )
        row = dict(
            **key,
            post_has_axon=post_has_axon,
            fit_perimeter=hull_dict['fit_perimeter'],
            fit_area=hull_dict['fit_area'],
            fit_diameter=hull_dict['fit_diameter'],
            hull_perimeter=hull_dict['hull_perimeter'],
            hull_area=hull_dict['hull_area'],
            hull_diameter=hull_dict['hull_diameter'],
            hole_area=hull_dict['hole_area'],
            n_holes=hull_dict['n_holes'],
            fit_hull_ratio=hull_dict['fit_hull_ratio'],
            hull_points=dict(
                fit=hull_dict['fit_points'].astype(np.float32),
                hull=hull_dict['hull_points'].astype(np.float32),
                holes=[hole.astype(np.float32) for hole in hull_dict['hole_points']],
                zbands=np.asarray(zbands, dtype=np.float32) if zbands else np.zeros((0, 2), dtype=np.float32),
            ),
        )

        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file, swc_file = (self.tab_skel_final & key).fetch1('skel_file', 'swc_file')
        skel_file = skel_file.full_path if skel_file is not None else None
        swc_file = swc_file.full_path if swc_file is not None else None
        hull_points = (self & key).fetch1('hull_points')
        fit_points = hull_points['fit']
        convex_hull_points = hull_points['hull']
        hole_points = hull_points['holes']
        zbands = hull_points.get('zbands')
        skel = load_skel(swc_file or skel_file)

        fig, (ax, ax_xz) = plt.subplots(1, 2, figsize=(12, 6))
        ax.plot(np.append(convex_hull_points[:, 0], convex_hull_points[0, 0]),
                np.append(convex_hull_points[:, 1], convex_hull_points[0, 1]),
                color='gray', ls='--', lw=1.5, alpha=0.8, zorder=-2, clip_on=False, label='convex hull')
        ax.plot(np.append(fit_points[:, 0], fit_points[0, 0]),
                np.append(fit_points[:, 1], fit_points[0, 1]),
                color='darkblue', marker='o', ls='-', lw=2, alpha=0.8, zorder=-1, clip_on=False, label='fit')
        for i, hole in enumerate(hole_points):
            ax.fill(np.append(hole[:, 0], hole[0, 0]),
                    np.append(hole[:, 1], hole[0, 1]),
                    facecolor='white', edgecolor='cyan', hatch='//', lw=1.2, zorder=0,
                    label='holes' if i == 0 else None)
        projection(ax=ax, skel=skel, plane='xy', draw_edges=True)
        all_x = np.concatenate([convex_hull_points[:, 0], fit_points[:, 0]])
        all_y = np.concatenate([convex_hull_points[:, 1], fit_points[:, 1]])
        ax.set_xlim(all_x.min() - 30, all_x.max() + 30)
        ax.set_ylim(all_y.min() - 30, all_y.max() + 30)
        
        ax.legend(loc='best', fontsize=8)
        ax.set_aspect('equal', 'box')

        projection(ax=ax_xz, skel=skel, plane='xz', draw_edges=True)
        if zbands is not None and len(zbands) > 0:
            for i, (lo, hi) in enumerate(zbands):
                ax_xz.axhspan(lo, hi, facecolor='orange', alpha=0.2, zorder=-3,
                              label='z-band' if i == 0 else None)
        ax_xz.legend(loc='best', fontsize=8)
        ax_xz.set_aspect('equal', 'box')

        fig.suptitle(f'Tight Hull\nKey: {key}', fontsize=8, y=1.1)

        plt.show()