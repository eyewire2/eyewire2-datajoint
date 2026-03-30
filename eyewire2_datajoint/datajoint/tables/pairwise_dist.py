from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import colormaps
from matplotlib import pyplot as plt
from shapely import Polygon
from tqdm.notebook import tqdm


class HullOverlapTemplate(dj.Manual):
    """
    Hull-overlap between two neurons (manual table with ``add1`` / ``add``).

    Follows the same pattern as :class:`ContactSitesMeshTemplate`: the table is
    populated via explicit ``add1`` (single pair) or ``add`` (one-to-many) calls
    rather than a ``make`` method.
    """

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

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def _add1_core(self, key1, hull_points1, key2, add_if_empty=True):
        """Core logic for a single cell1–cell2 pair (hull_points1 already loaded)."""
        hull_points2, key2 = (self._tab_hull2() & key2).fetch1("hull_points2", "KEY")

        key = {**key1, **key2}

        if len(self & key) != 0:
            return

        inter, union = polygon_iou(hull_points1, hull_points2)

        if inter == 0.:
            return

        self.insert1(dict(
            **key,
            hulls_inter=inter,
            hulls_union=union,
            hulls_iou=inter / union if union > 0 else 0.0,
        ))

    # ------------------------------------------------------------------
    # Public add methods
    # ------------------------------------------------------------------

    def add1(self, key1, key2, add_if_empty=True):
        """Compute and insert overlap for a single cell1–cell2 pair.

        Parameters
        ----------
        key1 : dict
            Primary-key restriction for cell1.
        key2 : dict
            Primary-key restriction for cell2.
        add_if_empty : bool
            If *False*, skip when an entry for this pair already exists.
        """
        hull_points1, key1 = (self._tab_hull1() & key1).fetch1("hull_points1", "KEY")
        self._add1_core(key1, hull_points1, key2, add_if_empty=add_if_empty)

    def add(self, key1, key2s, add_if_empty=True):
        """Batch variant of :meth:`add1`.

        Hull points for *cell1* are loaded once and reused for every partner in
        *key2s*.

        Parameters
        ----------
        key1 : dict
            Primary-key restriction for cell1 (loaded once).
        key2s : list[dict]
            List of primary-key restrictions for cell2.
        add_if_empty : bool
            Passed through to the per-pair logic.
        """
        hull_points1, key1 = (self._tab_hull1() & key1).fetch1("hull_points1", "KEY")

        for key2 in tqdm(key2s):
            self._add1_core(key1, hull_points1, key2, add_if_empty=add_if_empty)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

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

        skel1_file = (self._tab_hull1().tab_skel_final & key1).fetch1('skel_file')
        skel1 = self.tab_hull().load_skel(skel1_file)

        skel2_file = (self._tab_hull2().tab_skel_final & key2).fetch1('skel_file')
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

    def plot_overlaps_to_cell(self, cell, restriction=None, planes=("xy",)):
        """
        Plot one cell and all convex hulls with which it overlaps.

        The target cell is drawn in gray; each partner is coloured by the XY
        angle from the target soma to the partner soma (cyclic ``hsv``
        colormap).  Convex hulls are shown as filled polygons in XY planes;
        intersection regions are highlighted with increased opacity.

        Parameters
        ----------
        cell : str
            Primary key value of the target cell.
        restriction : dict | str | None
            Optional extra DataJoint restriction applied before querying.
        planes : tuple[str]
            Which projection planes to show.  Each element must be ``"xy"``
            or ``"xz"``.  Defaults to ``("xy",)``.

        Returns
        -------
        fig : matplotlib.figure.Figure | None
        axs : list[matplotlib.axes.Axes] | None
        """
        # -- Collect all overlap entries involving *cell* -----------------
        q1 = self & {"cell1": cell}
        q2 = self & {"cell2": cell}
        if restriction is not None:
            q1 = q1 & restriction
            q2 = q2 & restriction

        keys1 = q1.fetch("KEY")  # cell is cell1, partner is cell2
        keys2 = q2.fetch("KEY")  # cell is cell2, partner is cell1

        if len(keys1) == 0 and len(keys2) == 0:
            print(f"No hull overlaps found for cell {cell}.")
            return None, None

        # -- Load target hull & skeleton ---------------------------------
        if len(keys1) > 0:
            ref_key = keys1[0]
            target_hull = (self._tab_hull1() & ref_key).fetch1("hull_points1")
            tkey = ref_key.copy()
            tkey["cell"] = tkey.pop("cell1")
        else:
            ref_key = keys2[0]
            target_hull = (self._tab_hull2() & ref_key).fetch1("hull_points2")
            tkey = ref_key.copy()
            tkey["cell"] = tkey.pop("cell2")

        target_skel_file = (self.tab_hull.tab_skel_final & tkey).fetch1("skel_file")
        target_skel = self.tab_hull().load_skel(target_skel_file)
        target_poly = Polygon(target_hull)

        # -- Load partner hulls & skeletons ------------------------------
        entries = []
        for key in keys1:
            partner_hull = (self._tab_hull2() & key).fetch1("hull_points2")
            iou = (self & key).fetch1("hulls_iou")
            pkey = key.copy()
            pkey["cell"] = pkey.pop("cell2")
            psf = (self._tab_hull2().tab_skel_final & pkey).fetch1("skel_file")
            pskel = self.tab_hull().load_skel(psf)
            entries.append(dict(partner=key["cell2"], hull=partner_hull, skel=pskel, iou=iou))

        for key in keys2:
            partner_hull = (self._tab_hull1() & key).fetch1("hull_points1")
            iou = (self & key).fetch1("hulls_iou")
            pkey = key.copy()
            pkey["cell"] = pkey.pop("cell1")
            psf = (self.tab_hull.tab_skel_final & pkey).fetch1("skel_file")
            pskel = self.tab_hull().load_skel(psf)
            entries.append(dict(partner=key["cell1"], hull=partner_hull, skel=pskel, iou=iou))

        # -- Angle-based cyclic colouring (soma → partner in XY) ---------
        target_soma_xy = target_skel.soma.center[:2]
        partner_soma_xys = np.array([e["skel"].soma.center[:2] for e in entries])
        dx = partner_soma_xys[:, 0] - target_soma_xy[0]
        dy = partner_soma_xys[:, 1] - target_soma_xy[1]
        angles_01 = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi)
        cmap = colormaps.get_cmap("hsv")
        colors = [cmap(a) for a in angles_01]

        # -- Collect arrays for axis-limit computation -------------------
        all_node_arrays = [target_skel.nodes[target_skel.ntype != 2]]
        all_hull_pts = [target_hull]
        for e in entries:
            s = e["skel"]
            all_node_arrays.append(s.nodes[s.ntype != 2])
            all_hull_pts.append(e["hull"])

        # -- Plot --------------------------------------------------------
        n_planes = len(planes)
        fig, axs = plt.subplots(1, n_planes, figsize=(12, 12))
        if n_planes == 1:
            axs = [axs]

        for plane, ax in zip(planes, axs):
            # Partner skeletons (+ hulls in XY)
            for entry, color in zip(entries, colors):
                sk.plot.projection(
                    ax=ax, skel=entry["skel"], plane=plane,
                    draw_skel=True, circle_alpha=0.2,
                    color_by="ntype", skel_cmap=[color] * 8,
                )
                if plane == "xy":
                    poly = Polygon(entry["hull"])
                    px, py = poly.exterior.xy
                    ax.fill(px, py, alpha=0.3, fc=color, ec="black", linewidth=0.5)
                    # Highlight intersection region
                    inter_geom = target_poly.intersection(poly)
                    if not inter_geom.is_empty:
                        geoms = (
                            inter_geom.geoms
                            if inter_geom.geom_type == "MultiPolygon"
                            else [inter_geom]
                        )
                        for geom in geoms:
                            ix, iy = geom.exterior.xy
                            ax.fill(ix, iy, alpha=0.5, fc=color, ec="black", linewidth=1)

            # Target skeleton + hull (drawn on top)
            sk.plot.projection(
                ax=ax, skel=target_skel, plane=plane,
                draw_skel=True, circle_alpha=0.5,
                color_by="ntype", skel_cmap="gray",
            )
            if plane == "xy":
                tx, ty = target_poly.exterior.xy
                ax.fill(tx, ty, alpha=0.3, fc="gray", ec="black", linewidth=0.5)

            # Axis limits
            dim0, dim1 = {"xy": (0, 1), "xz": (0, 2)}[plane]
            all_nodes = np.vstack(all_node_arrays)
            if plane == "xy":
                all_hp = np.vstack(all_hull_pts)
                lo0 = min(all_nodes[:, dim0].min(), all_hp[:, 0].min())
                hi0 = max(all_nodes[:, dim0].max(), all_hp[:, 0].max())
                lo1 = min(all_nodes[:, dim1].min(), all_hp[:, 1].min())
                hi1 = max(all_nodes[:, dim1].max(), all_hp[:, 1].max())
            else:
                lo0, hi0 = all_nodes[:, dim0].min(), all_nodes[:, dim0].max()
                lo1, hi1 = all_nodes[:, dim1].min(), all_nodes[:, dim1].max()

            pad_x, pad_z = 50, 2
            pad0 = pad_x
            pad1 = pad_x if plane == "xy" else pad_z
            ax.set_xlim(lo0 - pad0, hi0 + pad0)
            ax.set_ylim(lo1 - pad1, hi1 + pad1)
            ax.set_aspect("equal", "box")
            ax.set_xlabel(f"{plane[0]} (µm)")
            ax.set_ylabel(f"{plane[1]} (µm)")
            ax.set_title(f"{plane.upper()} — {len(entries)} overlapping hull(s)")

        # -- Legend ------------------------------------------------------
        handles = []
        for entry, color in zip(entries, colors):
            handles.append(plt.Line2D(
                [0], [0], marker="o", color="w",
                markerfacecolor=color, markersize=8,
                label=f"cell {entry['partner']}  (IoU={entry['iou']:.4f})",
            ))
        handles.append(plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="gray", markersize=8,
            label=f"cell {cell}  (target)",
        ))
        axs[-1].legend(
            handles=handles, loc="upper left", fontsize=7,
            framealpha=0.8, bbox_to_anchor=(1, 1),
        )
        fig.suptitle(f"Hull overlaps to cell {cell}", fontsize=11)
        plt.tight_layout()
        plt.show()
        return fig, axs


# ===========================================================================
# Cross-schema variant
# ===========================================================================
# The template above assumes both cells live in the *same* schema (single
# ``tab_hull``).  The "Cross" variant below supports directional pairs where
# cell1 comes from one schema and cell2 from another (e.g. postsynaptic
# hulls in the local schema, presynaptic hulls from a different layer).
#
# Convention:  cell1 = local schema  ("target")
#              cell2 = other schema  ("partner / presynaptic")
# ===========================================================================


class CrossHullOverlapTemplate(HullOverlapTemplate):
    """
    Cross-schema hull-overlap computation.

    Like :class:`HullOverlapTemplate` but cell1 and cell2 come from
    different schemas.  Provide ``tab_hull1`` (local) and ``tab_hull2``
    (other schema) instead of a single ``tab_hull``.
    """

    @property
    @abstractmethod
    def tab_hull1(self):
        pass

    @property
    @abstractmethod
    def tab_hull2(self):
        pass

    # Satisfy the base-class abstract ``tab_hull``; default to local table.
    @property
    def tab_hull(self):
        return self.tab_hull1

    # -- projections use separate tables for each side -------------------

    def _tab_hull1(self):
        return self.tab_hull1.proj(**dict(cell1="cell", hull_points1="hull_points"))

    def _tab_hull2(self):
        return self.tab_hull2.proj(**dict(cell2="cell", hull_points2="hull_points"))

    # -- key_source: directional (no "cell1 < cell2") -------------------

    @property
    def key_source(self):
        try:
            return (self._tab_hull1() * self._tab_hull2()).proj()
        except (AttributeError, TypeError):
            pass

    @property
    def definition(self):
        return f"""
        cell1 : varchar(18)
        cell2 : varchar(18)
        skel_kws_id : tinyint unsigned
        surface_id : tinyint unsigned
        warper_id : tinyint unsigned
        ew : tinyint unsigned
        ---
        hulls_iou : float
        hulls_inter : float
        hulls_union : float
        """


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
