from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils.xyz import get_xyz_profile, plot_polar_r_theta, plot_rz_density


class DensityPolarParamsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        polar_dens_id : tinyint unsigned
        ---
        r_edges : blob
        t_edges : blob
        z_edges : blob
        polar_dens_kws = NULL: longblob  # parameters for polar density computation
        """
        return definition

    def add1(self,
             r_edges,
             t_edges,
             z_edges,
             polar_dens_kws: dict | None = None,
             polar_dens_id=1,
             ):
        self.insert1({'polar_dens_id': polar_dens_id,
                      'r_edges': r_edges, 't_edges': t_edges, 'z_edges': z_edges, 
                      'polar_dens_kws': polar_dens_kws})


class DensityPolarTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_polar_dens_params
        -> self.tab_skel_final
        ---
        polar_dens : blob  # Polar (r, theta, z) density features
        polar_center_x_um : float # x coordinate of the center used for polar conversion
        polar_center_y_um : float # y coordinate of the center used for polar conversion
        """
        return definition

    @property
    @abstractmethod
    def tab_polar_dens_params(self):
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
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj() * self.tab_polar_dens_params.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose: bool = False):
        r_edges, t_edges, z_edges, polar_dens_kws = (self.tab_polar_dens_params & key).fetch1(
            'r_edges', 't_edges', 'z_edges', 'polar_dens_kws')

        if polar_dens_kws is None:
            polar_dens_kws = {}

        ew, skel_file = (self.tab_skel_final & key).fetch1('ew', 'skel_file')
        skel = self.load_skel(skel_file, target_unit='um', drop_axon=True)
        polar_profile_dict = get_xyz_profile(
            skel=skel, edges=[r_edges, t_edges, z_edges],
            coordinate_system="polar", **polar_dens_kws)

        row = dict(
            **key,
            polar_dens=polar_profile_dict['distribution'].astype(np.float32),
            polar_center_x_um=polar_profile_dict['center'][0],
            polar_center_y_um=polar_profile_dict['center'][1],

        )
        self.insert1(row)

    def plot1(self, key=None, r_scale='auto'):
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        skel_file = (self.tab_skel_final & key).fetch1("skel_file")
        polar_dens, polar_center_x_um, polar_center_y_um = (self & key).fetch1(
            "polar_dens", "polar_center_x_um", "polar_center_y_um")

        r_edges, t_edges, z_edges, polar_dens_kws = (
                self.tab_polar_dens_params & key
        ).fetch1("r_edges", "t_edges", "z_edges", "polar_dens_kws")

        skel = self.load_skel(skel_file, target_unit="um", drop_axon=False)

        if r_scale == "auto":
            r_diffs = np.diff(r_edges)
            if (r_diffs.max() - r_diffs.min()) / r_diffs.max() < 1e-3:
                r_scale = "linear"
            elif r_edges[0] > 0:
                r_scale = "log"
            else:
                r_scale = "symlog"

        fig = plt.figure(figsize=(15, 5))

        ax1 = plt.subplot(141)
        projection(ax=ax1, skel=skel, plane="xy", draw_edges=True, color_by="ntype")
        ax1.scatter(polar_center_x_um, polar_center_y_um, c="red", s=100, marker="x", linewidths=3, label="Center")
        ax1.set_aspect("equal", "box")
        ax1.set(
            xlabel="x [µm]",
            ylabel="y [µm]",
        )
        ax1.legend()

        ax2 = plt.subplot(142, projection="polar")
        pcm = plot_polar_r_theta(
            ax2,
            polar_dens,
            r_edges,
            t_edges,
            r_scale=r_scale,
            r_linthresh=r_edges[1],
        )
        plt.colorbar(pcm, ax=ax2)
        ax2.set_title("Density, r–θ", pad=20)

        ax3 = plt.subplot(143)
        projection(ax=ax3, skel=skel, plane="xz", draw_edges=True, color_by="ntype")
        ax3.set_aspect("auto", "box")
        ax3.set_ylim(z_edges[0], z_edges[-1])
        ax3.axvline(polar_center_x_um, color="red", ls="--")

        ax4 = plt.subplot(144)
        im = plot_rz_density(
            ax4,
            polar_dens,
            r_edges,
            z_edges,
            r_scale=r_scale,
            r_linthresh=r_edges[1],
        )
        ax4.set_title("Density, r–z", pad=20)
        plt.colorbar(im, ax=ax4)

        plt.tight_layout()
        plt.show()
