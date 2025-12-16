from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner.plot import projection
from scipy.ndimage import gaussian_filter

from eyewire2_datajoint.utils.xyz import get_xyz_profile, plot_polar_r_theta, plot_rz_density_with_skeleton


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

        edges = (r_edges, t_edges, z_edges)

        polar_profile_dict = get_xyz_profile(
            skel=skel, edges=edges, coordinate_system="polar",
            center=(skel.soma.center[0], skel.soma.center[1]), **polar_dens_kws)
        
        #rmin, rmax, theta_min, theta_max, zmin, zmax = polar_profile_dict['extents']
        #center_used = polar_profile_dict['center']
        polar_dens = polar_profile_dict['histogram'].astype(np.float32)

        row = dict(
            **key,
            polar_dens=polar_dens)
        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        skel_file = (self.tab_skel_final & key).fetch1("skel_file")
        polar_dens = (self & key).fetch1("polar_dens")

        r_edges, t_edges, z_edges, polar_dens_kws = (
                self.tab_polar_dens_params & key
        ).fetch1("r_edges", "t_edges", "z_edges", "polar_dens_kws")

        skel = self.load_skel(skel_file, target_unit="um", drop_axon=False)

        center = polar_dens_kws.get("center", None)
        if center is None:
            center = [skel.soma.center[0], skel.soma.center[1]]

        cx, cy = center

        fig = plt.figure(figsize=(15, 5))

        # --------------------------------------------------
        # Panel 1: XY morphology
        # --------------------------------------------------
        ax1 = plt.subplot(131)
        projection(ax=ax1, skel=skel, plane="xy", draw_edges=True, color_by="ntype")
        ax1.scatter(cx, cy, c="red", s=100, marker="x", linewidths=3, label="Center")
        ax1.set_aspect("equal", "box")
        ax1.set(
            xlabel="x [µm]",
            ylabel="y [µm]",
            title="XY Morphology",
        )
        ax1.legend()

        # --------------------------------------------------
        # Panel 2: Polar r–θ density
        # --------------------------------------------------
        ax2 = plt.subplot(132, projection="polar")
        pcm = plot_polar_r_theta(
            ax2,
            polar_dens,
            r_edges,
            t_edges,
            r_linthresh=10.0,
        )
        plt.colorbar(pcm, ax=ax2, label="Density")
        ax2.set_title("Polar Density (r–θ)", pad=20)

        # --------------------------------------------------
        # Panel 3: Cylindrical r–z density + skeleton
        # --------------------------------------------------
        ax3 = plt.subplot(133)
        im = plot_rz_density_with_skeleton(
            ax3,
            polar_dens,
            r_edges,
            z_edges,
            skel,
            center,
            r_linthresh=10.0,
        )
        plt.colorbar(im, ax=ax3, label="Density")

        plt.tight_layout()
        plt.show()
