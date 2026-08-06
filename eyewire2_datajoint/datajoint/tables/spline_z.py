from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt
from scipy.interpolate import make_lsq_spline

from eyewire2_datajoint.utils import compute_explained_var


class SplineZTemplate(dj.Computed):
    database = ""
    _dz = 2.0  # spacing between internal knots
    _order = 4  # order=4: cubic

    @property
    def definition(self):
        definition = f"""
        -> self.tab_z_dens
        ---
        z_spline_coef : <blob>  # parameters of the fitted B-spline
        z_spline_reconstr : <blob>  # reconstructed Z density from the B-spline fit
        z_spline_qi : float32  # quality index of the B-spline fit
        """
        return definition

    @property
    @abstractmethod
    def tab_z_dens(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_z_dens.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, plot_init=False, plot_fit=False, verbose: bool = False):
        z_dens, zmin, zmax = (self.tab_z_dens & key).fetch1(
            "z_dens", "zmin", "zmax"
        )

        z_spline_coef, z_spline_reconstr, z_spline_qi, z_grid = fit_spline(
            z_dens=z_dens,
            order=self._order,
            zmin=zmin,
            zmax=zmax,
            dz=self._dz,
        )

        row = dict(
            **key,
            z_spline_coef=z_spline_coef.c.astype(np.float32).squeeze(),
            z_spline_reconstr=z_spline_reconstr.astype(np.float32).squeeze(),
            z_spline_qi=z_spline_qi,
        )

        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        z_spline_coef, z_spline_reconstr, z_spline_qi = (self & key).fetch1(
            "z_spline_coef", "z_spline_reconstr", "z_spline_qi"
        )
        z_dens, zmin, zmax = (self.tab_z_dens & key).fetch1(
            "z_dens", "zmin", "zmax"
        )
        z_grid = np.linspace(zmin, zmax, z_dens.shape[0])

        # Plot
        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
        ax.set_title(f"Z Density: qi={z_spline_qi:.2f}")
        ax.plot(z_grid, z_dens, label="data", color="C0")

        ax.plot(
            z_grid,
            z_spline_reconstr,
            label="Fit",
            color="C1",
        )
        ax.set_xlabel("Z (um)")
        ax.set_ylabel("Density (a.u.)")

        ax.legend()
        plt.show()


def create_constrained_bspline_knots(zmin, zmax, dz, on_sac=0.0, off_sac=12.0):
    """
    Create B-spline basis with knots at ON-SAC-z (default 0) and OFF-SAC-z (default 12), rest evenly spaced by dz.
    Returns unique knots only - boundary repetition handled by BSplineBasis.

    Parameters:
    -----------
    zmin, zmax : float
        Range of your density profile
    dz : float
        Spacing between internal knots
    """
    knots_before = (
        np.arange(-1, np.floor((zmin - on_sac) / dz) - 1, -1)[::-1] * dz + on_sac
    )
    knots_between = np.arange(1, np.ceil((off_sac - on_sac) / dz)) * dz
    knots_after = np.arange(1, np.ceil((zmax - off_sac) / dz) + 1, +1) * dz + off_sac

    knots = np.concatenate(
        [knots_before, [on_sac], knots_between, [off_sac], knots_after]
    )

    knots = np.unique(np.clip(knots, zmin, zmax))
    return knots


def fit_spline(z_dens: np.ndarray, order: int, zmin: float, zmax: float, dz: float):
    """
    Fit a constrained B-spline to the density profile.
    """
    z_grid = np.linspace(zmin, zmax, z_dens.shape[0])
    knots = create_constrained_bspline_knots(zmin, zmax, dz=dz)
    k = order - 1  # scipy uses degree, skfda used order (degree+1)

    # Build full knot vector with k+1 repeated boundary knots
    interior = knots[(knots > zmin) & (knots < zmax)]
    t = np.concatenate([np.repeat(zmin, k + 1), interior, np.repeat(zmax, k + 1)])

    z_spline_coef = make_lsq_spline(z_grid, z_dens, t, k=k)
    z_spline_reconstr = z_spline_coef(z_grid)
    z_spline_qi = compute_explained_var(dist=z_dens, dist_fit=z_spline_reconstr)

    return z_spline_coef, z_spline_reconstr, z_spline_qi, z_grid
