import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import colormaps
from matplotlib import pyplot as plt
from shapely import Polygon
from tqdm.notebook import tqdm

from eyewire2_datajoint.utils.color import build_pair_colors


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

        if not add_if_empty and inter == 0.:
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

    def plot_overlaps_to_cell(
            self,
            cell,
            restriction=None,
            draw_partner_skels=False,
            groups=None,
            hull_alpha=0.0,
    ):
        """
        Plot one cell and all convex hulls with which it overlaps (XY plane).

        By default only the target cell's skeleton is drawn; partner cells
        are represented by their convex-hull outlines only.  Set
        *draw_partner_skels* to ``True`` to also render partner skeletons.

        Parameters
        ----------
        cell : str
            Primary key value of the target cell.
        restriction : dict | str | None
            Optional extra DataJoint restriction applied before querying.
        draw_partner_skels : bool
            If ``True``, draw skeletons for every partner cell in addition
            to their hulls.  Defaults to ``False`` (hull outlines only).
        groups : dict[str | int, str] | None
            Optional mapping ``{cell_id: group_name}``.  Cells that share
            the same group name (typically a cell type) receive the same
            colour and a single shared legend entry.  When ``None``
            (default), each partner gets an individual colour derived from
            its angular position relative to the target soma.
        hull_alpha : float
            Face alpha for partner convex-hull polygons.  Defaults to
            ``0.0`` (outline only, no fill).

        Returns
        -------
        fig : matplotlib.figure.Figure | None
        ax : matplotlib.axes.Axes | None
        """
        if restriction is None:
            restriction = {}

        tab = self & {"cell1": cell} & restriction & self._tab_hull2()

        target_key = (self._tab_hull1() & f"cell1='{cell}'" & restriction).fetch1("KEY")
        target_key["cell"] = cell

        # Get target cell
        target_skel_file = (self._tab_hull1().tab_skel_final & target_key).fetch1("skel_file")
        target_skel = self._tab_hull1().load_skel(target_skel_file)
        target_hull = (self._tab_hull1() & target_key).fetch1("hull_points1")
        target_poly = Polygon(target_hull)

        # Load partner cells
        iou = tab.fetch("hulls_iou")
        partner_hulls, partner_keys = (self._tab_hull2() & tab).fetch("hull_points2", "KEY")

        partner_entries = []
        for i, key in enumerate(partner_keys):
            if draw_partner_skels:
                pkey = key.copy()
                pkey["cell"] = key["cell2"]
                partner_skel_file = (self._tab_hull2().tab_skel_final & pkey).fetch1("skel_file")
                partner_skel = self._tab_hull2().load_skel(partner_skel_file) if partner_skel_file is not None else None
            else:
                partner_skel = None

            partner_entries.append(dict(partner=key["cell2"], hull=partner_hulls[i], iou=iou[i], skel=partner_skel))

        n_partners = len(partner_entries)

        # -- Warn if too many partner skeletons requested ----------------
        if draw_partner_skels and n_partners > 10:
            warnings.warn(
                f"Drawing skeletons for {n_partners} partner cells — "
                "this may be slow and produce a cluttered plot. "
                "Consider using draw_partner_skels=False.",
                stacklevel=2,
            )

        # -- Colouring ---------------------------------------------------
        if groups is not None:
            colors, _, grouped, group_colors = build_pair_colors(
                partner_entries, groups=groups,
            )
            group_names = list(grouped.keys())
        else:
            cmap = colormaps.get_cmap("hsv")
            colors = [cmap(i / (n_partners - 1)) for i in range(n_partners)]

        # -- Collect arrays for axis-limit computation -------------------
        all_hull_pts = [target_hull]
        for e in partner_entries:
            all_hull_pts.append(e["hull"])

        # -- Plot --------------------------------------------------------
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))

        # Partner hulls (+ optional skeletons)
        for entry, color in zip(partner_entries, colors):
            if draw_partner_skels:
                sk.plot.projection(
                    ax=ax, skel=entry["skel"], plane="xy",
                    draw_skel=True, circle_alpha=0.2,
                    color_by="ntype", skel_cmap=[color] * 8,
                )
            poly = Polygon(entry["hull"])
            px, py = poly.exterior.xy

            if hull_alpha > 0:
                ax.fill(px, py, fc=color, alpha=hull_alpha, ec="none")
            ax.plot(px, py, color=color, alpha=1.0, linewidth=2)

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
                    if hull_alpha > 0:
                        ax.fill(ix, iy, fc=color, alpha=hull_alpha, ec="none")
                    ax.plot(ix, iy, color=color, alpha=1.0, linewidth=1)

        # Target skeleton + hull (drawn on top)
        sk.plot.projection(
            ax=ax, skel=target_skel, plane="xy",
            draw_skel=True, circle_alpha=0.5,
            color_by="ntype", skel_cmap="gray",
        )
        tx, ty = target_poly.exterior.xy
        ax.fill(tx, ty, alpha=0.3, fc="gray", ec="black", linewidth=0.5)

        # Axis limits
        all_hp = np.vstack(all_hull_pts)
        lo0 = all_hp[:, 0].min()
        hi0 = all_hp[:, 0].max()
        lo1 = all_hp[:, 1].min()
        hi1 = all_hp[:, 1].max()

        pad = 50
        ax.set_xlim(lo0 - pad, hi0 + pad)
        ax.set_ylim(lo1 - pad, hi1 + pad)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        ax.set_title(f"XY — {n_partners} overlapping hull(s)")

        # -- Legend ------------------------------------------------------
        handles = []
        if groups is not None:
            # One legend entry per group
            for gname in group_names:
                hex_color = group_colors[gname]
                g_entries = grouped[gname]
                mean_iou = np.mean([e["iou"] for e in g_entries])
                handles.append(plt.Line2D(
                    [0], [0], marker="o", color="w",
                    markerfacecolor=hex_color, markersize=8,
                    label=f"{gname}  (n={len(g_entries)}, mean IoU={mean_iou:.4f})",
                ))

            handles.append(plt.Line2D(
                [0], [0], marker="o", color="w",
                markerfacecolor="gray", markersize=8,
                label=f"cell {cell}  (target)",
            ))

            ax.legend(
                handles=handles, loc="upper left", fontsize=7,
                framealpha=0.8, bbox_to_anchor=(1, 1),
            )
        fig.suptitle(f"Hull overlaps to cell {cell}", fontsize=11)
        plt.tight_layout()
        plt.show()
        return fig, ax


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
