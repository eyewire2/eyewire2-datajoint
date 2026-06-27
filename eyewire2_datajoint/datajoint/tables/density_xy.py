from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from pywarper.warpers import get_xy_profile
from skeliner.plot import projection
from scipy.ndimage import gaussian_filter

from eyewire2_datajoint.utils import get_bounds


class DensityXYParamsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        xy_dens_id : tinyint unsigned
        ---
        xy_dens_kws: <blob>  # parameters for skeletonization
        """
        return definition

    def add1(self,
             xy_dens_kws: dict,
             xy_dens_id=1,
             ):
        self.insert1({'xy_dens_id': xy_dens_id, 'xy_dens_kws': xy_dens_kws})


class DensityXYTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_xy_dens_params
        -> self.tab_skel_final
        ---
        xy_dens : <blob>  # XY density features
        xmin : float32
        xmax : float32
        ymin : float32
        ymax : float32
        """
        return definition

    @property
    @abstractmethod
    def tab_xy_dens_params(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @staticmethod
    def load_skel(path, target_unit='um', drop_axon=True):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        if drop_axon:
            skel.node2verts = None
            sk.post.prune(
                skel=skel,
                kind="nodes",
                nodes=np.where(skel.ntype == 2)[0]
            )
        return skel

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj() * self.tab_xy_dens_params.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose: bool = False):
        xy_dens_kws = (self.tab_xy_dens_params & key).fetch1('xy_dens_kws')

        bin_size = xy_dens_kws.pop('bin_size', 10.)

        ds, skel_file = (self.tab_skel_final & key).fetch1('ds', 'skel_file')
        skel = self.load_skel(skel_file, target_unit='um', drop_axon=True)

        margin_bins = xy_dens_kws.pop('margin_bins', 1)
        blur_sigma = xy_dens_kws.pop('blur_sigma', 0)
        bounds = get_bounds(ds)[:4]

        xy_dens, xmin, xmax, ymin, ymax = compute_density_xy(
            skel=skel,
            bounds=bounds,
            bin_size=bin_size,
            margin_bins=margin_bins,
            blur_sigma=blur_sigma,
            **xy_dens_kws,
        )

        row = dict(
            **key,
            xy_dens=xy_dens, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        xy_dens, xmin, xmax, ymin, ymax = (self & key).fetch1('xy_dens', 'xmin', 'xmax', 'ymin', 'ymax')

        skel = self.load_skel(skel_file, target_unit='um', drop_axon=False)
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        im = ax.imshow(xy_dens.T, extent=(xmin, xmax, ymin, ymax), vmin=0, origin='lower', cmap='viridis')
        plt.colorbar(im, ax=ax)
        projection(ax=ax, skel=skel, plane='xy', draw_edges=True, color_by='ntype')
        ax.set_aspect('equal', 'box')
        ax.set(xlabel='x [µm]', ylabel='y [µm]')
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        plt.tight_layout()
        plt.show()

def compute_density_xy(
    skel: sk.Skeleton,
    *,
    bounds: tuple,
    bin_size: float = 10.,
    margin_bins: int = 1,
    blur_sigma: float = 0.,
    **kwargs,
):
    xmin, xmax = skel.nodes[:, 0].min(), skel.nodes[:, 0].max()
    ymin, ymax = skel.nodes[:, 1].min(), skel.nodes[:, 1].max()

    xmin = (np.floor(xmin / bin_size) - margin_bins) * bin_size
    xmax = (np.ceil(xmax / bin_size) + margin_bins) * bin_size
    ymin = (np.floor(ymin / bin_size) - margin_bins) * bin_size
    ymax = (np.ceil(ymax / bin_size) + margin_bins) * bin_size

    extents = [max(xmin, bounds[0]), min(xmax, bounds[1]),
               max(ymin, bounds[2]), min(ymax, bounds[3])]

    xy_profile_dict = get_xy_profile(skel=skel, extents=extents, bin_size=bin_size, **kwargs)
    xmin, xmax, ymin, ymax = xy_profile_dict['extents']
    xy_dens = xy_profile_dict['histogram'].astype(np.float32)

    if blur_sigma > 0:
        xy_dens = gaussian_filter(xy_dens, sigma=blur_sigma, mode='constant', cval=0.0)

    return xy_dens, xmin, xmax, ymin, ymax
