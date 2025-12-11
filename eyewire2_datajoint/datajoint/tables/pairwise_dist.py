from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from shapely import Polygon


class HullOverlapTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_hull.proj(**dict(cell1="cell", hull_points1="hull_points"))
        -> self.tab_hull.proj(**dict(cell2="cell", hull_points2="hull_points"))
        ---
        hulls_iou : float
        hulls_inter : float
        hulls_union : float
        """
        return definition

    @property
    @abstractmethod
    def tab_hull(self):
        pass

    def _tab_hull1(self):
        return self.tab_hull.proj(**dict(cell1="cell", hull_points1="hull_points"))

    def _tab_hull2(self):
        return self.tab_hull.proj(**dict(cell2="cell", hull_points2="hull_points"))

    @property
    def key_source(self):
        try:
            return (self._tab_hull1() * self._tab_hull2()).proj() & "cell1 < cell2"
        except (AttributeError, TypeError):
            pass

    def make(self, key):
        hull_points1 = (self._tab_hull1() & key).fetch1('hull_points1')
        hull_points2 = (self._tab_hull2() & key).fetch1('hull_points2')

        inter, union = polygon_iou(hull_points1, hull_points2)

        if inter == 0.:
            return

        self.insert1(dict(
            **key,
            hulls_inter=inter,
            hulls_union=union,
            hulls_iou=inter / union if union > 0 else 0.0,
        ))

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        hull_points1 = (self._tab_hull1() & key).fetch1('hull_points1')
        hull_points2 = (self._tab_hull2() & key).fetch1('hull_points2')
        inter, union, iou = (self & key).fetch1('hulls_inter', 'hulls_union', 'hulls_iou')

        key1 = key.copy()
        key1['cell'] = key1.pop('cell1')
        key2 = key.copy()
        key2['cell'] = key2.pop('cell2')

        skel1_file = (self.tab_hull.tab_skel_final & key1).fetch1('skel_file')
        skel1 = self.tab_hull().load_skel(skel1_file)

        skel2_file = (self.tab_hull.tab_skel_final & key2).fetch1('skel_file')
        skel2 = self.tab_hull().load_skel(skel2_file)

        fig, axs = plt.subplots(1, 2, figsize=(10, 6))

        # ---- Convert to shapely polygons ----
        poly1 = Polygon(hull_points1)
        poly2 = Polygon(hull_points2)
        inter = poly1.intersection(poly2)

        # ---- Plot polygons ----
        ax = axs[0]
        p1x, p1y = poly1.exterior.xy
        p2x, p2y = poly2.exterior.xy

        sk.plot.projection(ax=ax, skel=skel1, plane='xy', draw_skel=True, circle_alpha=0.)
        sk.plot.projection(ax=ax, skel=skel2, plane='xy', draw_skel=True, circle_alpha=0.)

        ax.fill(p1x, p1y, alpha=0.4, fc='tab:blue', ec='black', label='Polygon 1')
        ax.fill(p2x, p2y, alpha=0.4, fc='tab:orange', ec='black', label='Polygon 2')

        # ---- Plot intersection region (if nonempty) ----
        if not inter.is_empty:
            if inter.geom_type == 'Polygon':
                ix, iy = inter.exterior.xy
                ax.fill(ix, iy, alpha=0.6, fc='tab:green', ec='black', label='Intersection')
            elif inter.geom_type == 'MultiPolygon':
                for geom in inter.geoms:
                    ix, iy = geom.exterior.xy
                    ax.fill(ix, iy, alpha=0.6, fc='tab:green', ec='black')

        # ---- Style ----
        xmin = min(hull_points1[:, 0].min(), hull_points2[:, 0].min()) - 50
        xmax = max(hull_points1[:, 0].max(), hull_points2[:, 0].max()) + 50
        ymin = min(hull_points1[:, 1].min(), hull_points2[:, 1].min()) - 50
        ymax = max(hull_points1[:, 1].max(), hull_points2[:, 1].max()) + 50
        zmin = min(skel1.nodes[:, 2].min(), skel2.nodes[:, 2].min()) - 2
        zmax = max(skel1.nodes[:, 2].max(), skel2.nodes[:, 2].max()) + 2

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect('equal', 'box')
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=6)
        ax.set_title(f'IoU = {iou:.4f}')
        ax.grid(True)

        ax = axs[1]
        sk.plot.projection(ax=ax, skel=skel1, plane='xz', draw_skel=True, circle_alpha=0.)
        sk.plot.projection(ax=ax, skel=skel2, plane='xz', draw_skel=True, circle_alpha=0.)
        ax.set_ylim(zmin, zmax)
        ax.set_aspect('equal', 'box')

        plt.show()


def polygon_iou(poly1, poly2):
    """
    poly1 and poly2 are (N,2) numpy arrays representing polygon vertices (in order).
    Returns IoU = intersection_area / union_area.
    """
    polyA = Polygon(poly1)
    polyB = Polygon(poly2)

    inter = polyA.intersection(polyB).area
    union = polyA.union(polyB).area

    if union == 0:
        return 0.0, 0.0

    return inter, union
