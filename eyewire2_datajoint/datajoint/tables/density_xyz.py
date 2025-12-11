from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner.plot import projection
from scipy.ndimage import gaussian_filter

from eyewire2_datajoint.utils.fda import get_xyz_profile


class DensityXYZParamsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        xyz_dens_id : tinyint unsigned
        ---
        xyz_dens_kws: longblob  # parameters for skeletonization
        """
        return definition

    def add1(self,
             xyz_dens_kws: dict,
             xyz_dens_id=1,
             ):
        self.insert1({'xyz_dens_id': xyz_dens_id, 'xyz_dens_kws': xyz_dens_kws})


class DensityXYZTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_xyz_dens_params
        -> self.tab_skel_final
        ---
        xyz_dens : blob  # XYZ density features
        xmin : float
        xmax : float
        ymin : float
        ymax : float
        zmin : float
        zmax : float
        """
        return definition

    @property
    @abstractmethod
    def tab_xyz_dens_params(self):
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
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj() * self.tab_xyz_dens_params.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose: bool = False):
        xyz_dens_kws = (self.tab_xyz_dens_params & key).fetch1('xyz_dens_kws')

        bin_size = xyz_dens_kws.pop('bin_size', 10.)

        ew, skel_file = (self.tab_skel_final & key).fetch1('ew', 'skel_file')
        skel = self.load_skel(skel_file, target_unit='um', drop_axon=True)

        blur_sigma = xyz_dens_kws.pop('blur_sigma', 0)
        edges = xyz_dens_kws.pop('edges')

        xyz_profile_dict = get_xyz_profile(
            skel=skel, edges=edges, bin_size=bin_size, **xyz_dens_kws)
        xmin, xmax, ymin, ymax, zmin, zmax = xyz_profile_dict['extents']
        xyz_dens = xyz_profile_dict['histogram'].astype(np.float32)

        if blur_sigma > 0:
            xyz_dens = gaussian_filter(xyz_dens, sigma=blur_sigma, mode='constant', cval=0.0)

        row = dict(
            **key,
            xyz_dens=xyz_dens, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax)
        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        xyz_dens, xmin, xmax, ymin, ymax, zmin, zmax = (self & key).fetch1(
            'xyz_dens', 'xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax')

        skel = self.load_skel(skel_file, target_unit='um', drop_axon=False)

        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        ax = axs[0]
        im = ax.imshow(np.sum(xyz_dens, axis=2).T, extent=(xmin, xmax, ymin, ymax), vmin=0, origin='lower', cmap='viridis')
        plt.colorbar(im, ax=ax)
        projection(ax=ax, skel=skel, plane='xy', draw_edges=True, color_by='ntype')
        ax.set_aspect('equal', 'box')
        ax.set(xlabel='x [µm]', ylabel='y [µm]')
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        ax = axs[1]
        im = ax.imshow(np.sum(xyz_dens, axis=1).T, extent=(xmin, xmax, zmin, zmax), vmin=0, origin='lower', cmap='viridis')
        plt.colorbar(im, ax=ax)
        projection(ax=ax, skel=skel, plane='xz', draw_edges=True, color_by='ntype')
        ax.set_aspect('auto')
        ax.set(xlabel='x [µm]', ylabel='z [µm]')
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(zmin, zmax)

        plt.tight_layout()
        plt.show()
