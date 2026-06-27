from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from scipy.spatial import ConvexHull


class ConvexHullTemplate(dj.Computed):
    database = ""
    _use_dendrites = True  # whether to use dendrites or axons
    _zlim = None

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        post_has_axon : tinyint  # Has Axon? 1 = True, 0 = False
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
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def load_skel(path, target_unit='um', zlim=None):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)

        if zlim is not None:
            zmin, zmax = zlim
            nodes_to_remove = np.where((skel.nodes[:, 2] < zmin) | (skel.nodes[:, 2] > zmax))[0]
            sk.post.prune(
                skel=skel,
                kind="nodes",
                nodes=nodes_to_remove
            )
        return skel

    def make(self, key, exists: str = 'error', verbose: bool = False):
        skel_file, post_has_axon = (self.tab_skel_final & key).fetch1('skel_file', 'post_has_axon')
        post_has_axon = 0 if post_has_axon is None else post_has_axon
        skel = self.load_skel(skel_file, zlim=self._zlim)

        if self._use_dendrites:
            mask = (skel.ntype == 3) | (skel.ntype == 4)
        else:
            mask = skel.ntype == 2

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

        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        hull_points = (self & key).fetch1('hull_points')
        skel = self.load_skel(skel_file)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        sk.plot.projection(ax=ax, skel=skel, plane='xy', draw_edges=True)
        ax.plot(np.append(hull_points[:, 0], hull_points[0, 0]),
                np.append(hull_points[:, 1], hull_points[0, 1]),
                color='darkblue', marker='o', ls='-', lw=2, alpha=0.9, zorder=2, clip_on=False)
        ax.set_xlim(hull_points[:, 0].min() - 30, hull_points[:, 0].max() + 30)
        ax.set_ylim(hull_points[:, 1].min() - 30, hull_points[:, 1].max() + 30)
        ax.set_title(f'Convex Hull\nKey: {key}')
        ax.set_aspect('equal', 'box')
        plt.show()


def compute_convex_hull_features(points):
    """
    Compute convex hull features for a set of 2D points.

    Parameters:
        points (np.ndarray): Array of shape (n_points, 2)

    Returns:
        dict: Dictionary with hull vertices, area, perimeter, and equivalent diameter
    """
    assert points.ndim == 2, f"Expected 2D points, got {points.ndim}D"
    assert points.shape[1] == 2, f"Expected points with 2 coordinates, got {points.shape[1]}"

    hull = ConvexHull(points)

    perimeter = hull.area  # In 2D, 'area' attribute gives the perimeter
    area = hull.volume  # In 2D, 'volume' attribute gives the area
    hull_points = points[hull.vertices, :2]

    return {
        'hull_points': hull_points,
        'hull_area': area,
        'hull_perimeter': perimeter,
        'hull_diameter': np.sqrt(4 * area / np.pi) if area > 1e-20 else 0.0,
    }
