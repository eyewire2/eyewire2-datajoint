from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from pywarper.warpers import get_z_profile
from skeliner.plot import projection

from eyewire2_datajoint.utils import load_skel


class DensityZParamsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        z_dens_id : int8
        ---
        z_dens_kws: <blob>  # parameters for skeletonization
        """
        return definition

    def add1(self,
             z_dens_kws: dict,
             z_dens_id=1,
             ):
        self.insert1({'z_dens_id': z_dens_id, 'z_dens_kws': z_dens_kws})


class DensityZTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_z_dens_params
        -> self.tab_skel_final
        ---
        z_dens : <blob>  # Z density features
        zmin : float32
        zmax : float32
        """
        return definition

    @property
    @abstractmethod
    def tab_z_dens_params(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj() * self.tab_z_dens_params.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose: bool = False):
        z_dens_kws = (self.tab_z_dens_params & key).fetch1('z_dens_kws')

        skel_file, swc_file = (self.tab_skel_final & key).fetch1('skel_file', 'swc_file')
        skel_file = skel_file.full_path
        swc_file = swc_file.full_path if swc_file is not None else None
        skel = load_skel(swc_file or skel_file, target_unit='um', drop_axon=True)
        z_dens, zmin, zmax = compute_density_z(skel=skel, **z_dens_kws)

        row = dict(**key, z_dens=z_dens, zmin=zmin, zmax=zmax)
        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file, swc_file = (self.tab_skel_final & key).fetch1('skel_file', 'swc_file')
        z_dens, zmin, zmax = (self & key).fetch1('z_dens', 'zmin', 'zmax')

        skel = load_skel(swc_file or skel_file, target_unit='um', drop_axon=False)
        fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharey='row', width_ratios=(5, 1))

        for ax in axs[:, 0]:
            projection(ax=ax, skel=skel, plane='xz', draw_edges=True, color_by='ntype')
            ax.set_aspect('auto')

        for ax in axs[:, 1]:
            ax.plot(z_dens, np.linspace(zmin, zmax, len(z_dens)), c='k')

        for ax in axs.flat:
            ax.axhline(0, c='blue', ls='--')
            ax.axhline(12, c='green', ls='--')
            ax.set(xlabel='x [µm]')
        for ax in axs[:, 0]:
            ax.set(ylabel='z [µm]')

        for ax in axs[1, :]:
            ax.set_ylim(zmin, zmax)

        axs[0, 0].set_title('Cell z-range')
        axs[1, 0].set_title('Full z-range')

        plt.tight_layout()
        plt.show()

def compute_density_z(
    skel: sk.Skeleton,
    **kwargs,
) -> tuple[np.ndarray, float, float]:
    z_profile_dict = get_z_profile(skel=skel, **kwargs)
    zmin, zmax = z_profile_dict['extent']
    z_dens = z_profile_dict['histogram'].astype(np.float32)
    return z_dens, zmin, zmax