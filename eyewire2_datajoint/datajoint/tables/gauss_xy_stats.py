from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner import Skeleton


class GaussXYStatsTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_gauss_xy
        ---
        xy_gauss_soma_d_um : float32  # offset of the Gaussian center from soma in um
        xy_gauss_soma_dx_um : float32  # x offset of the Gaussian center from soma in um
        xy_gauss_soma_dy_um : float32  # y offset of the Gaussian center from soma in um
        xy_gauss_soma_angle_deg : float32  # angle of the vector from soma to Gaussian center
        xy_gauss_proj_width : float32  # width of the gauss in um orthogonal to the vector from soma to Gaussian center
        xy_gauss_proj_length : float32  # length of the gauss in um along the vector from soma to Gaussian center
        """
        return definition

    @property
    @abstractmethod
    def tab_gauss_xy(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_gauss_xy.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, plot_init=False, plot_fit=False, verbose: bool = False):
        model_params = (self.tab_gauss_xy & key).fetch1('xy_gauss_fit')
        xy_soma = (self.tab_skel_final.Soma & key).fetch1('soma_x_um', 'soma_y_um')
        xy_gauss_mean = np.array([model_params['x_mean_um'], model_params['y_mean_um']])
        xy_gauss_std = np.array([model_params['x_stddev_um'], model_params['y_stddev_um']])
        xy_gauss_theta = model_params[
            'theta']  # In radians (Astropy Gaussian2D uses counter-clockwise / anti-clockwise theta)

        results = compute_gauss_xy_stats(
            xy_soma=np.array(xy_soma),
            xy_gauss_mean=xy_gauss_mean,
            xy_gauss_std=xy_gauss_std,
            xy_gauss_theta=xy_gauss_theta
        )

        self.insert1({**key, **results})

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file = (self.tab_skel_final & key).fetch1('skel_file').full_path
        skel = sk.io.load_npz(skel_file)

        model_params = (self.tab_gauss_xy & key).fetch1('xy_gauss_fit')
        xy_soma = (self.tab_skel_final.Soma & key).fetch1('soma_x_um', 'soma_y_um')
        xy_gauss_mean = model_params['x_mean_um'], model_params['y_mean_um']
        xy_gauss_std = model_params['x_stddev_um'], model_params['y_stddev_um']
        xy_gauss_theta = model_params['theta']

        xy_dens, xmin, xmax, ymin, ymax = (self.tab_gauss_xy.tab_xy_dens & key).fetch1('xy_dens', 'xmin', 'xmax',
                                                                                       'ymin', 'ymax')

        xy_gauss_soma_dx_um, xy_gauss_soma_dy_um, xy_gauss_soma_angle_deg, xy_gauss_proj_width, xy_gauss_proj_length = (
                self & key).fetch1(
            'xy_gauss_soma_dx_um',
            'xy_gauss_soma_dy_um',
            'xy_gauss_soma_angle_deg',
            'xy_gauss_proj_width',
            'xy_gauss_proj_length',
        )

        plot_gauss_xy_stats(
            skel=skel,
            xy_dens=xy_dens,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            xy_soma=xy_soma,
            xy_gauss_mean=xy_gauss_mean,
            xy_gauss_std=xy_gauss_std,
            xy_gauss_theta=xy_gauss_theta,
            xy_gauss_soma_angle_deg=xy_gauss_soma_angle_deg,
            xy_gauss_proj_width=xy_gauss_proj_width,
            xy_gauss_proj_length=xy_gauss_proj_length,
        )


def compute_gauss_xy_stats(xy_soma, xy_gauss_mean, xy_gauss_std, xy_gauss_theta):
    # 1. Get the direction vector from soma to mean
    direction = xy_gauss_mean - xy_soma
    direction_norm = direction / np.linalg.norm(direction)

    xy_gauss_soma_angle_deg = np.rad2deg(np.arctan2(direction[1], direction[0])) % 360

    # 2. Get the perpendicular direction (rotate by 90 degrees)
    perpendicular_norm = np.array([-direction_norm[1], direction_norm[0]])

    # 3. Transform the perpendicular direction to the ellipse's coordinate system
    # The ellipse is defined by a rotation angle xy_gauss_theta
    cos_theta = np.cos(xy_gauss_theta)
    sin_theta = np.sin(xy_gauss_theta)
    rotation_matrix = np.array([[cos_theta, -sin_theta],
                                [sin_theta, cos_theta]])

    # Transform perpendicular direction to ellipse coordinates
    perp_in_ellipse = rotation_matrix.T @ perpendicular_norm
    dir_in_ellipse = rotation_matrix.T @ direction_norm

    # 4. Calculate the extent along the perpendicular direction
    # In the ellipse's coordinate system, the semi-axes are xy_gauss_std
    # The extent in any direction (u, v) is: 1/sqrt((u/a)^2 + (v/b)^2)
    a, b = xy_gauss_std[0], xy_gauss_std[1]
    xy_gauss_proj_width = 2 / np.sqrt((perp_in_ellipse[0] / a) ** 2 + (perp_in_ellipse[1] / b) ** 2)
    xy_gauss_proj_length = 2 / np.sqrt((dir_in_ellipse[0] / a) ** 2 + (dir_in_ellipse[1] / b) ** 2)

    results = dict(
        xy_gauss_soma_d_um=float(np.linalg.norm(direction)),
        xy_gauss_soma_dx_um=float(direction[0]),
        xy_gauss_soma_dy_um=float(direction[1]),
        xy_gauss_soma_angle_deg=float(xy_gauss_soma_angle_deg),
        xy_gauss_proj_width=float(xy_gauss_proj_width),
        xy_gauss_proj_length=float(np.asarray(xy_gauss_proj_length)),
    )

    return results


def plot_gauss_xy_stats(
        skel: Skeleton,
        xy_dens: np.ndarray,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        xy_soma: tuple[float, float],
        xy_gauss_mean: tuple[float, float],
        xy_gauss_std: tuple[float, float],
        xy_gauss_theta: float,
        xy_gauss_soma_angle_deg: float,
        xy_gauss_proj_width: float,
        xy_gauss_proj_length: float,
):
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(xy_dens.T, extent=(xmin, xmax, ymin, ymax), vmin=0, origin='lower', cmap='Grays', zorder=0)

    sk.plot.projection(ax=ax, skel=skel, plane='xy')

    ax.set_aspect('equal', 'box')
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax))

    # Plot soma
    ax.plot(xy_soma[0], xy_soma[1], 'bo', markersize=10, label='Soma', zorder=5)

    # Plot Gaussian center
    ax.plot(xy_gauss_mean[0], xy_gauss_mean[1], 'go', markersize=10, label='Gaussian Center', zorder=5)

    # Plot line from soma to Gaussian center
    ax.plot([xy_soma[0], xy_gauss_mean[0]], [xy_soma[1], xy_gauss_mean[1]],
            'k-', linewidth=8, alpha=0.5, label='Soma-Gaussian Vector', zorder=4)

    # Plot Gaussian ellipse
    from matplotlib.patches import Ellipse
    ellipse = Ellipse(
        xy=xy_gauss_mean,
        width=4 * xy_gauss_std[0],  # 2 std devs for width
        height=4 * xy_gauss_std[1],  # 2 std devs for height
        angle=np.rad2deg(xy_gauss_theta),
        facecolor='none',
        edgecolor='blue',
        linewidth=2,
        label='Gaussian (2σ)',
        zorder=3)
    ax.add_patch(ellipse)

    # Plot projected axes
    angle_rad = np.deg2rad(xy_gauss_soma_angle_deg)
    # Length axis (along soma-to-Gaussian direction)
    length_dx = xy_gauss_proj_length * np.cos(angle_rad)
    length_dy = xy_gauss_proj_length * np.sin(angle_rad)
    ax.plot([xy_gauss_mean[0] - length_dx, xy_gauss_mean[0] + length_dx],
            [xy_gauss_mean[1] - length_dy, xy_gauss_mean[1] + length_dy],
            'c-', linewidth=2, label=f'Proj Length ({xy_gauss_proj_length:.1f} μm)', zorder=4)

    # Width axis (orthogonal to soma-to-Gaussian direction)
    width_dx = xy_gauss_proj_width * np.cos(angle_rad + np.pi / 2)
    width_dy = xy_gauss_proj_width * np.sin(angle_rad + np.pi / 2)
    ax.plot([xy_gauss_mean[0] - width_dx, xy_gauss_mean[0] + width_dx],
            [xy_gauss_mean[1] - width_dy, xy_gauss_mean[1] + width_dy],
            'm-', linewidth=2, label=f'Proj Width ({xy_gauss_proj_width:.1f} μm)', zorder=4)

    ax.set_xlabel('X (μm)')
    ax.set_ylabel('Y (μm)')
    ax.set_aspect('equal', 'box')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig, ax
