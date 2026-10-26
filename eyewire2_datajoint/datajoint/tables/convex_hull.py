from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils import load_skel
from eyewire2_datajoint.utils.skel import compute_convex_hull_features


class ConvexHullTemplate(dj.Computed):
    database = ""
    _kind: str = 'dendrites'  # 'dendrites' or 'axon'
    _zlim = None

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        post_has_axon : bool  # Has Axon? 1 = True, 0 = False
        ---
        hull_perimeter : float32  # perimeter of the convex hull in um
        hull_area : float32  # area of the convex hull in um^2
        hull_diameter : float32  # diameter of a circle with the same area
        hull_points : <blob>  # vertices of the convex hull
        """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>2").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key):
        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        skel = load_skel(swc_file)

        if self._kind == 'dendrites':
            mask = (skel.ntype == 3) | (skel.ntype == 4)
        else:
            mask = skel.ntype == 2

        # Apply _zlim as a plain z mask instead of load_skel(zlim=...): cropping disconnects the arbor
        # (e.g. RGC somata lie below the IPL), and load_skel would then keep only one connected fragment.
        if self._zlim is not None:
            mask &= (skel.nodes[:, 2] >= self._zlim[0]) & (skel.nodes[:, 2] <= self._zlim[1])

        nodes = skel.nodes[mask, :2]
        if nodes.shape[0] >= 3:  # Need at least 3 points to compute a convex hull
            hull_dict = compute_convex_hull_features(nodes)
            row = dict(
                **key,
                post_has_axon=post_has_axon,
                hull_perimeter=hull_dict['hull_perimeter'],
                hull_area=hull_dict['hull_area'],
                hull_diameter=hull_dict['hull_diameter'],
                hull_points=hull_dict['hull_points'].astype(np.float32),
            )
        else:
            row = dict(
                **key,
                post_has_axon=post_has_axon,
                hull_perimeter=0,
                hull_area=0,
                hull_diameter=0,
                hull_points=nodes.astype(np.float32),
            )

        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file, swc_file = (self.tab_skel_final & key).fetch1('skel_file', 'swc_file')
        skel_file = skel_file.full_path if skel_file is not None else None
        swc_file = swc_file.full_path if swc_file is not None else None
        hull_points = (self & key).fetch1('hull_points')
        skel = load_skel(swc_file or skel_file)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        projection(ax=ax, skel=skel, plane='xy', draw_edges=True)
        ax.plot(np.append(hull_points[:, 0], hull_points[0, 0]),
                np.append(hull_points[:, 1], hull_points[0, 1]),
                color='darkblue', marker='o', ls='-', lw=2, alpha=0.9, zorder=2, clip_on=False)
        ax.set_xlim(hull_points[:, 0].min() - 30, hull_points[:, 0].max() + 30)
        ax.set_ylim(hull_points[:, 1].min() - 30, hull_points[:, 1].max() + 30)
        ax.set_title(f'Convex Hull\nKey: {key}')
        ax.set_aspect('equal', 'box')
        plt.show()




class ConvexHullONOFFTemplate(dj.Computed):
    """Separate convex hulls for the ON and OFF layer, e.g. to distinguish mono- from bistratified cells.

    `_zlim_on` and `_zlim_off` are (zmin, zmax) in um; override them in subclasses if needed.
    If a layer has fewer than 3 nodes, its size is zero; with no nodes, its hull has no points.
    """
    database = ""
    _kind: str = 'dendrites'  # 'dendrites' or 'axon'
    _zlim_on = (-12, 5)
    _zlim_off = (5, 22)

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        post_has_axon : bool  # Has Axon? 1 = True, 0 = False
        ---
        on_hull_perimeter : float32  # perimeter of the ON layer convex hull in um
        on_hull_area : float32  # area of the ON layer convex hull in um^2
        on_hull_diameter : float32  # diameter of a circle with the same area as the ON layer hull
        on_hull_points : <blob>  # vertices of the ON layer convex hull
        off_hull_perimeter : float32  # perimeter of the OFF layer convex hull in um
        off_hull_area : float32  # area of the OFF layer convex hull in um^2
        off_hull_diameter : float32  # diameter of a circle with the same area as the OFF layer hull
        off_hull_points : <blob>  # vertices of the OFF layer convex hull
        """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>2").proj()
        except (AttributeError, TypeError):
            pass

    def _compute_layer_hull(self, skel, zlim):
        # Select layer nodes by a plain z mask instead of load_skel(zlim=...): cropping to a thin
        # slab disconnects the arbor, and load_skel would then keep only one connected fragment.
        if self._kind == 'dendrites':
            mask = (skel.ntype == 3) | (skel.ntype == 4)
        else:
            mask = skel.ntype == 2
        mask &= (skel.nodes[:, 2] >= zlim[0]) & (skel.nodes[:, 2] <= zlim[1])

        nodes = skel.nodes[mask, :2]
        if nodes.shape[0] >= 3:  # Need at least 3 points to compute a convex hull
            hull_dict = compute_convex_hull_features(nodes)
            return dict(
                hull_perimeter=hull_dict['hull_perimeter'],
                hull_area=hull_dict['hull_area'],
                hull_diameter=hull_dict['hull_diameter'],
                hull_points=hull_dict['hull_points'].astype(np.float32),
            )
        else:
            return dict(
                hull_perimeter=0,
                hull_area=0,
                hull_diameter=0,
                hull_points=nodes.astype(np.float32).reshape(-1, 2),
            )

    def make(self, key):
        assert self._zlim_on is not None and self._zlim_off is not None, "Set _zlim_on and _zlim_off"

        swc_file, post_has_axon = (self.tab_skel_final & key).fetch1('swc_file', 'post_has_axon')
        swc_file = swc_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        skel = load_skel(swc_file)

        row = dict(**key, post_has_axon=post_has_axon)
        for layer, zlim in [('on', self._zlim_on), ('off', self._zlim_off)]:
            for name, value in self._compute_layer_hull(skel, zlim).items():
                row[f'{layer}_{name}'] = value

        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file, swc_file = (self.tab_skel_final & key).fetch1('skel_file', 'swc_file')
        skel_file = skel_file.full_path if skel_file is not None else None
        swc_file = swc_file.full_path if swc_file is not None else None
        on_points, off_points = (self & key).fetch1('on_hull_points', 'off_hull_points')
        skel = load_skel(swc_file or skel_file)

        layers = [('ON', on_points, self._zlim_on, 'tab:orange'), ('OFF', off_points, self._zlim_off, 'tab:blue')]

        fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(12, 6), sharex=True)
        projection(ax=ax_top, skel=skel, plane='xy', draw_edges=True)
        projection(ax=ax_side, skel=skel, plane='xz', draw_edges=True)

        for label, points, zlim, color in layers:
            if len(points) == 0:
                continue
            ax_top.plot(np.append(points[:, 0], points[0, 0]),
                        np.append(points[:, 1], points[0, 1]),
                        color=color, marker='o', ls='-', lw=2, alpha=0.9, zorder=2, clip_on=False,
                        label=f'{label} {zlim}')
            xmin, xmax = points[:, 0].min(), points[:, 0].max()
            ax_side.add_patch(plt.Rectangle(
                (xmin, zlim[0]), xmax - xmin, zlim[1] - zlim[0],
                facecolor=color, edgecolor=color, alpha=0.3, lw=2, zorder=2, label=f'{label} {zlim}'))

        all_points = np.concatenate([on_points.reshape(-1, 2), off_points.reshape(-1, 2)], axis=0)
        if len(all_points) > 0:
            ax_top.set_xlim(all_points[:, 0].min() - 30, all_points[:, 0].max() + 30)
            ax_top.set_ylim(all_points[:, 1].min() - 30, all_points[:, 1].max() + 30)
            ax_top.legend(loc='upper right')
            ax_side.legend(loc='upper right')
        zmin = min(self._zlim_on[0], self._zlim_off[0])
        zmax = max(self._zlim_on[1], self._zlim_off[1])
        ax_side.set_ylim(zmin - 10, zmax + 10)

        ax_top.set_title(f'ON/OFF Convex Hull (top view)\nKey: {key}')
        ax_side.set_title('Side view')
        ax_top.set_aspect('equal', 'box')
        ax_side.set_aspect('equal', 'box')
        plt.tight_layout()
        plt.show()
