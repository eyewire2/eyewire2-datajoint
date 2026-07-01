from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt

from eyewire2_datajoint.utils import fit_gauss2d_model, plot_dist2d_comparison, compute_gauss2d_size, \
    compute_gauss2d_log_axis_ratio


class GaussXYTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_xy_dens
        ---
        xy_gauss_fit : <blob>
        xy_gauss_qi : float32  # quality index of the Gaussian fit
        xy_gauss_area_um2 : float32  # area of the Gaussian fit in um^2
        xy_gauss_diameter_um : float32  # diameter of the Gaussian fit in um
        xy_gauss_log_axis_ratio : float32  # log of the axis ratio of the Gaussian fit
        """
        return definition

    @property
    @abstractmethod
    def tab_xy_dens(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_xy_dens.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, plot_init=False, plot_fit=False, verbose: bool = False):
        xy_dens, xmin, xmax, ymin, ymax = (self.tab_xy_dens & key).fetch1('xy_dens', 'xmin', 'xmax', 'ymin', 'ymax')

        if not np.any(xy_dens > 0):
            if verbose:
                print(f'Skipping key {key} because xy_dens is all zeros')
            return
        elif np.any(xy_dens < 0):
            if verbose:
                print(f'Skipping key {key} because xy_dens has negative values')
            return

        xy_gauss = compute_features_xy_gauss(
            xy_dens.T, (xmin, xmax, ymin, ymax), plot_init=plot_init, plot_fit=plot_fit)

        row = dict(
            **key,
            xy_gauss_fit=xy_gauss['model_params'],
            xy_gauss_qi=xy_gauss['qi'],
            xy_gauss_area_um2=xy_gauss['area_um2'],
            xy_gauss_diameter_um=xy_gauss['diameter_um'],
            xy_gauss_log_axis_ratio=xy_gauss['log_axis_ratio'],
        )
        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        xy_dens, xmin, xmax, ymin, ymax = (self.tab_xy_dens & key).fetch1('xy_dens', 'xmin', 'xmax', 'ymin', 'ymax')
        xy_gauss_fit, xy_gauss_qi = (self & key).fetch1('xy_gauss_fit', 'xy_gauss_qi')
        skel = sk.io.load_npz((self.tab_skel_final & key).fetch1('skel_file').full_path)

        plot_dist2d_comparison(
            skel=skel,
            dist2d=xy_dens.T,
            dist2d_fit=xy_dens.T,
            dist2d_params=xy_gauss_fit,
            qi=xy_gauss_qi,
            dist2d_extent=(xmin, xmax, ymin, ymax),
        )


def compute_features_xy_gauss(dist2d, ext, plot_init=False, plot_fit=False):
    model, model_params, dist2d_fit, qi = fit_gauss2d_model(
        dist2d=dist2d, n_tries=10, early_stopping=0.9, plot_init=plot_init)

    # Get real coordinates of the fitted model
    model_params['x_mean_um'] = ((model_params['x_mean'] + 0.5) * (ext[1] - ext[0]) / dist2d.shape[1]) + ext[0]
    model_params['y_mean_um'] = ((model_params['y_mean'] + 0.5) * (ext[3] - ext[2]) / dist2d.shape[0]) + ext[2]
    model_params['x_stddev_um'] = model_params['x_stddev'] * (ext[1] - ext[0]) / dist2d.shape[1]
    model_params['y_stddev_um'] = model_params['y_stddev'] * (ext[3] - ext[2]) / dist2d.shape[0]

    r1 = model_params['x_stddev_um'] / model_params['y_stddev_um']
    r2 = model_params['x_stddev'] / model_params['y_stddev']

    assert np.isclose(r1, r2, rtol=1e-2, atol=1e-2), f"{r1} {r2} {dist2d.shape} {ext}"

    if plot_fit:
        plot_dist2d_comparison(dist2d, dist2d_fit, model_params, qi, ext)
        plt.show()

    xy_gauss = dict()
    xy_gauss['model'] = model
    xy_gauss['model_params'] = model_params
    xy_gauss['dist2d'] = dist2d
    xy_gauss['dist2d_fit'] = dist2d_fit
    xy_gauss['extents'] = ext
    xy_gauss['qi'] = qi

    xy_gauss['area_um2'], xy_gauss['diameter_um'] = compute_gauss2d_size(
        a=model_params['x_stddev_um'] * 2,
        b=model_params['y_stddev_um'] * 2)

    xy_gauss['log_axis_ratio'] = compute_gauss2d_log_axis_ratio(
        a=model_params['x_stddev_um'],
        b=model_params['y_stddev_um'])

    return xy_gauss
