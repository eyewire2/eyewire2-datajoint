from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt
from skeliner.plot import projection
from scipy.ndimage import gaussian_filter

from eyewire2_datajoint.utils import load_skel
from eyewire2_datajoint.utils.xyz import get_xyz_profile


class DensityXYZParamsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        xyz_dens_id : tinyint
        ---
        xyz_dens_kws: <blob>  # parameters for skeletonization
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
        xyz_dens : <blob>  # XYZ density features
        xmin : float32
        xmax : float32
        ymin : float32
        ymax : float32
        zmin : float32
        zmax : float32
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

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj() * self.tab_xyz_dens_params.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose: bool = False):
        xyz_dens_kws = (self.tab_xyz_dens_params & key).fetch1('xyz_dens_kws')

        ds, skel_file, swc_file = (self.tab_skel_final & key).fetch1('ds', 'skel_file', 'swc_file')
        skel_file = skel_file.full_path
        swc_file = swc_file.full_path if swc_file is not None else None
        skel = load_skel(swc_file or skel_file, target_unit='um', drop_axon=True)

        edges = xyz_dens_kws.pop('edges')
        xyz_dens_kws.pop('include_soma', None)  # removed option, may be in stored params
        xyz_profile_dict = get_xyz_profile(
            skel=skel, edges=edges,
            center='soma', coordinate_system="cartesian", **xyz_dens_kws)

        xmin, xmax, ymin, ymax, zmin, zmax = xyz_profile_dict['extents']
        xyz_dens = xyz_profile_dict['histogram'].astype(np.float32)

        row = dict(
            **key,
            xyz_dens=xyz_dens, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax)
        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file, swc_file = (self.tab_skel_final & key).fetch1('skel_file', 'swc_file')
        skel_file = skel_file.full_path
        swc_file = swc_file.full_path if swc_file is not None else None
        xyz_dens, xmin, xmax, ymin, ymax, zmin, zmax = (self & key).fetch1(
            'xyz_dens', 'xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax')

        skel = load_skel(swc_file or skel_file, target_unit='um', drop_axon=False)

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
