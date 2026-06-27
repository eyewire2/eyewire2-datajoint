from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils.density_marginals import decompose_3d, reconstruct
from eyewire2_datajoint.utils.xyz import get_xyz_profile, plot_polar_r_theta, plot_rz_density


class DensityPolarParamsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        polar_dens_id : tinyint unsigned
        ---
        r_edges : <blob>
        t_edges : <blob>
        z_edges : <blob>
        polar_dens_kws = NULL: <blob>  # parameters for polar density computation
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
        polar_dens : <blob>  # Polar (r, theta, z) density features
        polar_center_x_um : float32 # x coordinate of the center used for polar conversion
        polar_center_y_um : float32 # y coordinate of the center used for polar conversion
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
    def load_skel(path, target_unit='um', drop_axon=True, drop_dendrites=False):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        if drop_axon or drop_dendrites:
            ntype_to_drop = []
            if drop_axon:
                ntype_to_drop.append(2)
            if drop_dendrites:
                ntype_to_drop.append(3)
                ntype_to_drop.append(4)
            sk.post.prune(
                skel=skel,
                kind="nodes",
                nodes=np.where(np.isin(skel.ntype, ntype_to_drop))[0]
            )
            skel.node2verts = None
        return skel

    @staticmethod
    def _infer_r_scale(r_edges):
        r_diffs = np.diff(r_edges)
        if (r_diffs.max() - r_diffs.min()) / r_diffs.max() < 1e-3:
            return "linear"
        elif r_edges[0] > 0:
            return "log"
        else:
            return "symlog"

    @staticmethod
    def _plot_skel_xy(ax, skel, center_x, center_y):
        projection(ax=ax, skel=skel, plane="xy", draw_edges=True, color_by="ntype")
        ax.scatter(center_x, center_y, c="red", s=100, marker="x", linewidths=3, label="Center")
        ax.set_aspect("equal", "box")
        ax.set(xlabel="x [µm]", ylabel="y [µm]")
        ax.legend()

    @staticmethod
    def _plot_skel_xz(ax, skel, center_x, z_edges, polar_dens_kws=None):
        projection(ax=ax, skel=skel, plane="xz", draw_edges=True, color_by="ntype")
        ax.set_aspect("auto", "box")
        if not (polar_dens_kws or {}).get('auto_center_z', False):
            ax.set_ylim(z_edges[0], z_edges[-1])
        ax.axvline(center_x, color="red", ls="--")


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

        drop_axon = polar_dens_kws.pop('drop_axon', True)
        drop_dendrites = polar_dens_kws.pop('drop_dendrites', False)
        
        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        skel = self.load_skel(skel_file, target_unit='um', drop_axon=drop_axon, drop_dendrites=drop_dendrites)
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
            r_scale = self._infer_r_scale(r_edges)

        theta_marginal = np.sum(polar_dens, axis=(0, 2))
        r_marginal = np.sum(polar_dens, axis=(1, 2))
        z_marginal = np.sum(polar_dens, axis=(0, 1))

        fig = plt.figure(figsize=(18, 5), layout='constrained')
        gs = fig.add_gridspec(2, 5, height_ratios=[1, 4], width_ratios=[3, 2, 0.5, 3, 3])

        ax1 = fig.add_subplot(gs[:, 0])
        self._plot_skel_xy(ax1, skel, polar_center_x_um, polar_center_y_um)

        ax_theta_marg = fig.add_subplot(gs[0, 1])
        _plot_theta_marginal(ax_theta_marg, t_edges, theta_marginal)

        ax2 = fig.add_subplot(gs[1, 1], projection="polar")
        pcm = plot_polar_r_theta(
            ax2, polar_dens, r_edges, t_edges,
            r_scale=r_scale, r_linthresh=r_edges[1],
        )
        plt.colorbar(pcm, ax=ax2, cax=fig.add_subplot(gs[1, 2]))

        ax3 = fig.add_subplot(gs[:, 3])
        self._plot_skel_xz(ax3, skel, polar_center_x_um, z_edges, polar_dens_kws)

        gs_rz = gs[1, 4].subgridspec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4])

        ax_r_marg = fig.add_subplot(gs_rz[0, 0])
        self._plot_r_marginal(ax_r_marg, r_edges, r_marginal, r_scale, r_edges[1])

        ax4 = fig.add_subplot(gs_rz[1, 0])
        im = plot_rz_density(
            ax4, polar_dens, r_edges, z_edges,
            r_scale=r_scale, r_linthresh=r_edges[1],
        )
        ax4.set_title("")

        ax_z_marg = fig.add_subplot(gs_rz[1, 1])
        _plot_z_marginal(ax_z_marg, z_edges, z_marginal)
        plt.colorbar(im, ax=ax_z_marg)

        plt.show()


class DensityPolarMarginalsTemplate(DensityPolarTemplate):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_polar_dens_params
        -> self.tab_skel_final
        ---
        total_length : float32  # Total dendritic length within the bounding box
        polar_dens_r : <blob>  # 1d r-density (=normalized length per z-bin)
        polar_dens_t : <blob>  # 1d t-density (=normalized length per z-bin)
        polar_dens_z : <blob>  # 1d z-density (=normalized length per z-bin)
        polar_dens_rt_res : <blob>  # 2d (r, t) density, as residuals from 1d marginals
        polar_dens_rz_res : <blob>  # 2d (r, z) density, as residuals from 1d marginals
        polar_dens_tz_res : <blob>  # 2d (t, z) density, as residuals from 1d marginals
        var_expl_z1d : float32  # R² of 3D histogram explained by z marginal alone (uniform in r, t)
        var_expl_1d : float32  # R² of 3D histogram explained by 1D marginals alone
        var_expl_2d : float32  # R² of 3D histogram explained by 1D + 2D marginals
        polar_center_x_um : float32 # x coordinate of the center used for polar conversion
        polar_center_y_um : float32 # y coordinate of the center used for polar conversion
        """
        return definition
    
    def make(self, key, verbose: bool = False):
        r_edges, t_edges, z_edges, polar_dens_kws = (self.tab_polar_dens_params & key).fetch1(
            'r_edges', 't_edges', 'z_edges', 'polar_dens_kws')

        if polar_dens_kws is None:
            polar_dens_kws = {}

        drop_axon = polar_dens_kws.pop('drop_axon', True)
        drop_dendrites = polar_dens_kws.pop('drop_dendrites', False)
        
        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        skel = self.load_skel(skel_file, target_unit='um', drop_axon=drop_axon, drop_dendrites=drop_dendrites)

        polar_profile_dict = get_xyz_profile(
            skel=skel, edges=[r_edges, t_edges, z_edges],
            coordinate_system="polar", **polar_dens_kws)

        histogram = polar_profile_dict['histogram']  # (Nr, Nt, Nz), raw mass per bin
        total_length = float(histogram.sum())
        center = polar_profile_dict['center']

        marginals, _ = decompose_3d(histogram[None, ...], res_3d=False)

        mr = marginals['x'][0]
        mt = marginals['y'][0]
        mz = marginals['z'][0]
        mrt_res = marginals['xy_res'][0]
        mrz_res = marginals['xz_res'][0]
        mtz_res = marginals['yz_res'][0]

        ss_total = np.sum((histogram - histogram.mean()) ** 2)
        nr, nt = histogram.shape[0], histogram.shape[1]
        if ss_total > 0:
            hist_z1d = total_length * mz[None, None, :] / (nr * nt)
            var_expl_z1d = float(1 - np.sum((histogram - hist_z1d) ** 2) / ss_total)
            hist_1d = total_length * mr[:, None, None] * mt[None, :, None] * mz[None, None, :]
            var_expl_1d = float(1 - np.sum((histogram - hist_1d) ** 2) / ss_total)
            hist_2d = reconstruct(total_length, mr, mt, mz, mrt_res, mrz_res, mtz_res)
            var_expl_2d = float(1 - np.sum((histogram - hist_2d) ** 2) / ss_total)
        else:
            var_expl_z1d = 0
            var_expl_1d = 0
            var_expl_2d = 0

        row = dict(
            **key,
            total_length=total_length,
            polar_dens_r=marginals['x'][0].astype(np.float32),
            polar_dens_t=marginals['y'][0].astype(np.float32),
            polar_dens_z=marginals['z'][0].astype(np.float32),
            polar_dens_rt_res=marginals['xy_res'][0].astype(np.float32),
            polar_dens_rz_res=marginals['xz_res'][0].astype(np.float32),
            polar_dens_tz_res=marginals['yz_res'][0].astype(np.float32),
            var_expl_z1d=var_expl_z1d,
            var_expl_1d=var_expl_1d,
            var_expl_2d=var_expl_2d,
            polar_center_x_um=float(center[0]),
            polar_center_y_um=float(center[1]),
        )
        self.insert1(row)


    def plot1(self, key=None, r_scale='auto'):
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        skel_file = (self.tab_skel_final & key).fetch1("skel_file")
        (polar_dens_r, polar_dens_t, polar_dens_z,
         polar_dens_rt_res, polar_dens_rz_res, polar_dens_tz_res,
         polar_center_x_um, polar_center_y_um,
         var_expl_z1d, var_expl_1d, var_expl_2d) = (self & key).fetch1(
            "polar_dens_r", "polar_dens_t", "polar_dens_z",
            "polar_dens_rt_res", "polar_dens_rz_res", "polar_dens_tz_res",
            "polar_center_x_um", "polar_center_y_um",
            "var_expl_z1d", "var_expl_1d", "var_expl_2d")

        r_edges, t_edges, z_edges, polar_dens_kws = (
            self.tab_polar_dens_params & key
        ).fetch1("r_edges", "t_edges", "z_edges", "polar_dens_kws")

        skel = self.load_skel(skel_file, target_unit="um", drop_axon=True)

        if r_scale == "auto":
            r_scale = self._infer_r_scale(r_edges)

        # 5 columns: XY skel | t | r | z | XZ skel
        # 3 rows:    1D marginals | 2D reconstructions | 2D residuals
        fig = plt.figure(figsize=(14, 8), layout='tight')
        gs = fig.add_gridspec(3, 4,
                              height_ratios=[1.5, 4, 4],
                              width_ratios=[3, 3, 3, 3])

        ax_xz = fig.add_subplot(gs[1, 3])
        self._plot_skel_xz(ax_xz, skel, polar_center_x_um, z_edges, polar_dens_kws)

        ax_xy = fig.add_subplot(gs[2, 3])
        self._plot_skel_xy(ax_xy, skel, polar_center_x_um, polar_center_y_um)

        fig.suptitle(
            f"R² z-1D={var_expl_z1d:.3f}   R² 1D={var_expl_1d:.3f}   R² 2D={var_expl_2d:.3f}",
            fontsize=10, family='monospace')

        if var_expl_z1d == 0 and var_expl_1d == 0 and var_expl_2d == 0:
            for col in [1, 2, 3]:
                for row in range(3):
                    fig.add_subplot(gs[row, col]).axis('off')
            plt.show()
            return

        r_centers = (r_edges[:-1] + r_edges[1:]) / 2
        t_xticks = [t_edges[0], 0, t_edges[-1]]
        t_xticklabels = [f"{int(np.degrees(v))}°" for v in t_xticks]

        # --- Row 0: 1D marginals ---
        ax_z1d = fig.add_subplot(gs[0, 0])
        _plot_z_marginal(ax_z1d, z_edges, polar_dens_z)
    
        ax_r1d = fig.add_subplot(gs[0, 1])
        _plot_r_marginal(ax_r1d, r_edges, polar_dens_r, r_scale=r_scale, linthresh=r_edges[1])

        ax_t1d = fig.add_subplot(gs[0, 2])
        _plot_theta_marginal(ax_t1d, t_edges, polar_dens_t)

        # --- Row 1: 2D reconstructions ---
        mrt = polar_dens_rt_res + polar_dens_r[:, None] * polar_dens_t[None, :]  # (Nr, Nt)
        mrz = polar_dens_rz_res + polar_dens_r[:, None] * polar_dens_z[None, :]  # (Nr, Nz)
        mtz = polar_dens_tz_res + polar_dens_t[:, None] * polar_dens_z[None, :]  # (Nt, Nz)

        # plot_polar_r_theta sums axis=2, so pass (Nr, Nt, 1)
        ax_rt_recon = fig.add_subplot(gs[1, 0], projection="polar")
        pcm_rt = plot_polar_r_theta(
            ax_rt_recon, mrt[:, :, None], r_edges, t_edges,
            r_scale=r_scale, r_linthresh=r_edges[1])
        ax_rt_recon.set_title("r-θ reconstruction")
        plt.colorbar(pcm_rt, ax=ax_rt_recon)

        # plot_rz_density sums axis=1, so pass (Nr, 1, Nz)
        ax_rz_recon = fig.add_subplot(gs[1, 1])
        im_rz = plot_rz_density(
            ax_rz_recon, mrz[:, None, :], r_edges, z_edges,
            r_scale=r_scale, r_linthresh=r_edges[1])
        ax_rz_recon.set_title("r-z reconstruction")
        plt.colorbar(im_rz, ax=ax_rz_recon)

        ax_tz_recon = fig.add_subplot(gs[1, 2])
        im_tz = ax_tz_recon.pcolormesh(
            t_edges, z_edges, mtz.T, shading="flat", cmap="viridis")
        ax_tz_recon.set_xticks(t_xticks)
        ax_tz_recon.set_xticklabels(t_xticklabels)
        ax_tz_recon.set_xlabel("θ")
        ax_tz_recon.set_ylabel("z [µm]")
        ax_tz_recon.set_title("t-z reconstruction")
        plt.colorbar(im_tz, ax=ax_tz_recon)

        # --- Row 2: 2D residuals ---
        t_centers = (t_edges[:-1] + t_edges[1:]) / 2

        ax_rt_res = fig.add_subplot(gs[2, 0], projection="polar")
        vmax_rt = np.abs(polar_dens_rt_res).max() or 1.0
        Theta, R = np.meshgrid(t_centers, r_centers)
        pcm_rt_res = ax_rt_res.pcolormesh(
            Theta, R, polar_dens_rt_res,
            shading="nearest", cmap="RdBu_r", vmin=-vmax_rt, vmax=vmax_rt)
        ax_rt_res.set_theta_zero_location("E")
        ax_rt_res.set_theta_direction(1)
        if r_scale == "symlog":
            ax_rt_res.set_rscale("symlog", linthresh=r_edges[1])
        elif r_scale is not None:
            ax_rt_res.set_rscale(r_scale)
        ax_rt_res.set_title("r-θ residual")
        plt.colorbar(pcm_rt_res, ax=ax_rt_res)

        ax_rz_res = fig.add_subplot(gs[2, 1])
        vmax_rz = np.abs(polar_dens_rz_res).max() or 1.0
        im_rz_res = ax_rz_res.pcolormesh(
            r_edges, z_edges, polar_dens_rz_res.T,
            shading="flat", cmap="RdBu_r", vmin=-vmax_rz, vmax=vmax_rz)
        if r_scale == "symlog":
            ax_rz_res.set_xscale("symlog", linthresh=r_edges[1])
        elif r_scale == "log":
            ax_rz_res.set_xscale("log")
        ax_rz_res.set_xlabel("r [µm]")
        ax_rz_res.set_ylabel("z [µm]")
        ax_rz_res.set_title("r-z residual")
        plt.colorbar(im_rz_res, ax=ax_rz_res)

        ax_tz_res = fig.add_subplot(gs[2, 2])
        vmax_tz = np.abs(polar_dens_tz_res).max() or 1.0
        im_tz_res = ax_tz_res.pcolormesh(
            t_edges, z_edges, polar_dens_tz_res.T,
            shading="flat", cmap="RdBu_r", vmin=-vmax_tz, vmax=vmax_tz)
        ax_tz_res.set_xticks(t_xticks)
        ax_tz_res.set_xticklabels(t_xticklabels)
        ax_tz_res.set_xlabel("θ")
        ax_tz_res.set_ylabel("z [µm]")
        ax_tz_res.set_title("t-z residual")
        plt.colorbar(im_tz_res, ax=ax_tz_res)

        plt.tight_layout()
        return fig

    
def _plot_1d_marginal(ax, edges, marginal):
    marginal = np.asarray(marginal)
    centers = (edges[:-1] + edges[1:]) / 2
    if len(marginal) == 1:
        ax.fill_between(edges, 0, marginal, alpha=0.5, lw=2)
    else:    
        ax.fill_between(centers, 0, marginal, alpha=0.5, lw=2)
    ax.set_ylabel('Density')
    ax.set_ylim(0, marginal.max() * 1.1)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(edges[0], edges[-1])

def _plot_theta_marginal(ax, t_edges, theta_marginal):
    _plot_1d_marginal(ax, t_edges, theta_marginal)
    ax.set_xlim(t_edges[0], t_edges[-1])
    xticks = [t_edges[0], 0, t_edges[-1]]
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{int(np.degrees(tick))}°" for tick in xticks])
    ax.set_title("θ marginal")
    ax.set_xlabel("θ")

def _plot_r_marginal(ax, r_edges, r_marginal, r_scale, linthresh=None):
    _plot_1d_marginal(ax, r_edges, r_marginal)
    if r_scale == "log":
        ax.set_xscale("log")
    elif r_scale == "symlog":
        ax.set_xscale("symlog", linthresh=linthresh if linthresh is not None else r_edges[1])
    ax.set_title("r marginal")
    ax.set_xlabel("r [µm]")

def _plot_z_marginal(ax, z_edges, z_marginal):
    _plot_1d_marginal(ax, z_edges, z_marginal)
    ax.set_xlim(z_edges[0], z_edges[-1])
    ax.set_title("z marginal")
    ax.set_xlabel("z [µm]")