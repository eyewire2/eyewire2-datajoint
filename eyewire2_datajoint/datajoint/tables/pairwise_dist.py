import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import colormaps
from matplotlib import pyplot as plt
from pygments import highlight
from shapely import MultiLineString, Polygon
from tqdm.notebook import tqdm

from eyewire2_datajoint.utils import load_skel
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
        hulls_iou : float32
        hulls_inter : float32
        hulls_union : float32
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

    def _merge_keys(self, key1, key2):
        """Combine cell1's and cell2's primary-key dicts into the composite insert key.

        Overridden by cross-schema subclasses that need to reconcile
        attributes without a shared lineage across the two source tables.
        Returning ``None`` signals that the pair should be skipped.
        """
        return {**key1, **key2}

    def _add1_core(self, key1, hull_points1, key2, add_if_empty=True):
        """Core logic for a single cell1–cell2 pair (hull_points1 already loaded)."""
        hull_points2, key2 = (self._tab_hull2() & key2).fetch1("hull_points2", "KEY")

        key = self._merge_keys(key1, key2)
        if key is None:
            return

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
        *key2s*.  All partner hull points are fetched in a single query and
        results are inserted in one batch call.

        Parameters
        ----------
        key1 : dict
            Primary-key restriction for cell1 (loaded once).
        key2s : list[dict] | restriction
            List of primary-key restrictions for cell2.
        add_if_empty : bool
            Passed through to the per-pair logic.
        """
        print('Fetching hull target ...')
        hull_points1, key1 = (self._tab_hull1() & key1).fetch1("hull_points1", "KEY")

        # Batch-fetch all cell2 hull points in one query. Uses `as_dict=True`
        # rather than `.fetch("hull_points2", "KEY")` because `hull_points2`
        # is a ragged (variable-length) array per row -- datajoint v2's
        # multi-attribute `.fetch()` tries to stack same-named attributes
        # into a single homogeneous np.array, which raises ValueError for
        # ragged blobs.
        tab2 = self._tab_hull2() & key2s
        print('Fetching hulls ...')
        rows2 = tab2.to_dicts()

        if len(rows2) == 0:
            return

        print('Finding existing keys ...')
        existing = set(map(_freeze_key, (self & key1).keys()))

        print('Iterate keys ...')
        rows = []
        n_skipped = 0
        n_mismatch = 0
        for r2 in tqdm(rows2):
            hp2 = r2.pop("hull_points2")
            ckey = self._merge_keys(key1, r2)
            if ckey is None:
                n_mismatch += 1
                continue
            if _freeze_key(ckey) in existing:
                n_skipped += 1
                continue

            inter, union = polygon_iou(hull_points1, hp2)

            if not add_if_empty and inter == 0.:
                continue

            rows.append(dict(
                **ckey,
                hulls_inter=inter,
                hulls_union=union,
                hulls_iou=inter / union if union > 0 else 0.0,
            ))

        msg = f"Skipped {n_skipped} keys because they already existed."
        if n_mismatch:
            msg += f" Skipped {n_mismatch} keys due to a ds mismatch between cell1 and cell2."
        print(msg)

        if rows:
            self.insert(rows)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.keys())

        hull_points1 = (self._tab_hull1() & key).fetch1('hull_points1')
        hull_points2 = (self._tab_hull2() & key).fetch1('hull_points2')
        inter, union, iou = (self & key).fetch1('hulls_inter', 'hulls_union', 'hulls_iou')

        key1 = key.copy()
        key1['cell'] = key1.pop('cell1')
        key2 = key.copy()
        key2['cell'] = key2.pop('cell2')

        skel1_file = (self._tab_hull1().tab_skel_final & key1).fetch1('skel_file').full_path
        skel1 = load_skel(skel1_file)

        skel2_file = (self._tab_hull2().tab_skel_final & key2).fetch1('skel_file').full_path
        skel2 = load_skel(skel2_file)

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

        # For cross-schema subclasses, `self`'s own cell2/hull-side columns
        # are plain (no FK lineage), so joining/restricting them against
        # `_tab_hull2()` (whose namesake attributes carry real lineage) can
        # raise a DataJoint v2 "different lineages" error. Restrict `self`
        # with plain conditions only, fetch the matching hull rows
        # separately via a plain dict-based restriction (never a
        # QueryExpression join), and combine by cell2 in Python.
        tab = self & {"cell1": cell} & restriction

        target_key = (self._tab_hull1() & f"cell1='{cell}'" & restriction).fetch1("KEY")
        target_key["cell"] = cell

        # Get target cell
        target_skel_file = (self._tab_hull1().tab_skel_final & target_key).fetch1("skel_file")
        target_skel = load_skel(target_skel_file.full_path)
        target_hull = (self._tab_hull1() & target_key).fetch1("hull_points1")
        target_poly = Polygon(target_hull)

        # Load partner cells
        rows = tab.to_dicts()
        cell2s = sorted({r["cell2"] for r in rows})
        hull_rows = (self._tab_hull2() & [{"cell2": c} for c in cell2s]).to_dicts()
        hull_by_cell2 = {r["cell2"]: r for r in hull_rows}

        partner_entries = []
        for r in rows:
            hr = hull_by_cell2.get(r["cell2"])
            if hr is None:
                continue  # hull no longer exists for this partner
            key = {k: v for k, v in hr.items() if k != "hull_points2"}

            if draw_partner_skels:
                pkey = key.copy()
                pkey["cell"] = key["cell2"]
                partner_skel_file = (self._tab_hull2().tab_skel_final & pkey).fetch1("skel_file")
                partner_skel = load_skel(partner_skel_file.full_path) if partner_skel_file is not None else None
            else:
                partner_skel = None

            partner_entries.append(dict(
                partner=key["cell2"], hull=hr["hull_points2"],
                iou=r["hulls_iou"], skel=partner_skel,
            ))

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
    # `skel_kws_id`/`surface_id`/`warper_id`/`post_has_axon` are per-schema
    # Lookup/computed IDs with no cross-schema meaning (schema A's
    # `warper_id=1` isn't schema B's `warper_id=1`), so both sides are kept
    # under distinct suffixed names. `ds` is treated as the one attribute
    # that *does* mean the same thing across schemas (bc_schema is a subset
    # of the same physical dataset as the local schema) -- it's kept
    # unrenamed on side 1 and exposed as `ds2` on side 2 purely so the join
    # below doesn't collide, then constrained equal explicitly.

    def _tab_hull1(self):
        return self.tab_hull1.proj(
            cell1="cell", hull_points1="hull_points",
            skel_kws_id1="skel_kws_id", surface_id1="surface_id",
            warper_id1="warper_id", post_has_axon1="post_has_axon",
        )

    def _tab_hull2(self):
        return self.tab_hull2.proj(
            cell2="cell", hull_points2="hull_points",
            skel_kws_id2="skel_kws_id", surface_id2="surface_id",
            warper_id2="warper_id", post_has_axon2="post_has_axon",
            ds2="ds",
        )

    def _merge_keys(self, key1, key2):
        if key1["ds"] != key2["ds2"]:
            return None
        return {**key1, **{k: v for k, v in key2.items() if k != "ds2"}}

    # -- key_source: directional (no "cell1 < cell2") -------------------

    @property
    def key_source(self):
        try:
            return (self._tab_hull1() * self._tab_hull2()).proj() & "ds = ds2"
        except (AttributeError, TypeError):
            pass

    @property
    def definition(self):
        return f"""
        cell1 : int64
        cell2 : int64
        skel_kws_id1 : int8
        skel_kws_id2 : int8
        surface_id1 : int8
        surface_id2 : int8
        warper_id1 : int8
        warper_id2 : int8
        ds : int8
        post_has_axon1 : bool
        post_has_axon2 : bool
        ---
        hulls_iou : float32
        hulls_inter : float32
        hulls_union : float32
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


# ===========================================================================
# Shared skeleton ↔ hull helpers
# ===========================================================================


def skel_to_multiline_xy(skel, use_dendrites=True):
    """Convert skeleton edges to a Shapely :class:`MultiLineString` in the XY plane.

    Parameters
    ----------
    skel : skeliner.Skeleton
        Skeleton with ``.nodes`` (N, 3), ``.edges`` (M, 2), and ``.ntype`` (N,).
    use_dendrites : bool
        If *True* (default), keep dendrite nodes (ntype 3 & 4).
        If *False*, keep axon nodes (ntype 2).

    Returns
    -------
    shapely.MultiLineString | None
        ``None`` when no qualifying edges exist.
    """
    if use_dendrites:
        mask = (skel.ntype == 3) | (skel.ntype == 4)
    else:
        mask = skel.ntype == 2

    lines = []
    for a, b in skel.edges:
        if mask[a] and mask[b]:
            lines.append((
                (float(skel.nodes[a, 0]), float(skel.nodes[a, 1])),
                (float(skel.nodes[b, 0]), float(skel.nodes[b, 1])),
            ))

    if not lines:
        return None
    return MultiLineString(lines)


def skel_hull_overlap(multiline, hull_points):
    """Length of a :class:`MultiLineString` that falls inside a convex-hull polygon.

    Parameters
    ----------
    multiline : shapely.MultiLineString
        Skeleton edges projected to XY.
    hull_points : np.ndarray
        (K, 2) vertices of the convex-hull polygon.

    Returns
    -------
    length_inside : float
        Total length of skeleton segments inside the hull.
    length_total : float
        Total length of all skeleton segments.
    """
    poly = Polygon(hull_points)
    inside = multiline.intersection(poly)
    return inside.length, multiline.length


# ===========================================================================
# Cross-schema skeleton-vs-hull variant
# ===========================================================================
# Like CrossHullOverlapTemplate but cell1 is represented by its *actual
# skeleton path* (projected to XY) rather than its convex hull.  This
# dramatically reduces false positives for sparse neurons whose convex hull
# would enclose too much empty space.
#
# Convention:  cell1 = skeleton side  ("target")
#              cell2 = hull side      ("partner")
# ===========================================================================


class CrossSkelHullOverlapTemplate(dj.Manual):
    """
    Cross-schema skeleton-to-hull overlap.

    Cell1 is represented by its skeleton path (XY projection), cell2 by its
    convex hull.  Stores the fraction (and absolute length) of cell1's
    skeleton that lies inside cell2's hull—giving a much tighter overlap
    signal for sparse neurons than hull-vs-hull IoU.

    Populated via ``add1`` / ``add`` calls (same pattern as
    :class:`HullOverlapTemplate`).
    """

    database = ""
    _kind: str = 'dendrites'  # 'dendrites' or 'axon'

    @property
    def definition(self):
        return f"""
        cell1 : int64
        cell2 : int64
        skel_kws_id1 : int8
        skel_kws_id2 : int8
        surface_id1 : int8
        surface_id2 : int8
        warper_id1 : int8
        warper_id2 : int8
        ds : int8
        post_has_axon : bool
        ---
        skel_frac_inside : float32   # fraction of cell1 skeleton length inside cell2 hull
        skel_length_inside : float32 # skeleton length inside hull (µm)
        skel_length_total : float32  # total cell1 skeleton length (µm)
        """

    # ------------------------------------------------------------------
    # Abstract table references
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def tab_skel1(self):
        """SkelFinal-like table for cell1 (skeleton side)."""
        pass

    @property
    @abstractmethod
    def tab_hull2(self):
        """ConvexHull-like table for cell2 (hull side)."""
        pass

    # ------------------------------------------------------------------
    # Projections
    # ------------------------------------------------------------------

    # `skel_kws_id`/`surface_id`/`warper_id` are per-schema Lookup/computed
    # IDs with no cross-schema meaning, so both sides are kept under
    # distinct suffixed names. `ds` is treated as meaning the same thing
    # across schemas (bc_schema is a subset of the same physical dataset) --
    # kept unrenamed on the skeleton side, exposed as `ds2` on the hull side
    # purely so the join below doesn't collide, then constrained equal.

    def _tab_skel1(self):
        return self.tab_skel1.proj(
            cell1="cell", skel_file1="skel_file",
            skel_kws_id1="skel_kws_id", surface_id1="surface_id", warper_id1="warper_id",
        )

    def _tab_hull2(self):
        return self.tab_hull2.proj(
            cell2="cell", hull_points2="hull_points",
            skel_kws_id2="skel_kws_id", surface_id2="surface_id", warper_id2="warper_id",
            ds2="ds",
        )

    def _merge_keys(self, key1, key2):
        if key1["ds"] != key2["ds2"]:
            return None
        return {**key1, **{k: v for k, v in key2.items() if k != "ds2"}}

    @property
    def key_source(self):
        try:
            return (self._tab_skel1() * self._tab_hull2()).proj() & "ds = ds2"
        except (AttributeError, TypeError):
            pass

    # ------------------------------------------------------------------
    # Skeleton loading
    # ------------------------------------------------------------------

    def _load_skel_multiline(self, key1):
        """Load cell1 skeleton and convert to a MultiLineString (XY)."""
        skel_file1, key1 = (self._tab_skel1() & key1).fetch1("skel_file1", "KEY")
        skel = load_skel(skel_file1.full_path)
        multiline = skel_to_multiline_xy(skel, use_dendrites=(self._kind == 'dendrites'))
        return multiline, key1

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def _add1_core(self, key1, skel_multiline, key2, add_if_empty=True):
        """Core logic for a single cell1–cell2 pair (multiline already loaded)."""
        hull_points2, key2 = (self._tab_hull2() & key2).fetch1("hull_points2", "KEY")

        key = self._merge_keys(key1, key2)
        if key is None:
            return

        if len(self & key) != 0:
            return

        length_inside, length_total = skel_hull_overlap(skel_multiline, hull_points2)
        frac = length_inside / length_total if length_total > 0 else 0.0

        if not add_if_empty and length_inside == 0.0:
            return

        self.insert1(dict(
            **key,
            skel_frac_inside=frac,
            skel_length_inside=length_inside,
            skel_length_total=length_total,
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
            If *False*, skip when the skeleton has zero length inside the hull.
        """
        multiline, key1 = self._load_skel_multiline(key1)
        if multiline is None:
            return
        self._add1_core(key1, multiline, key2, add_if_empty=add_if_empty)

    def add(self, key1, key2s, add_if_empty=True):
        """Batch variant of :meth:`add1`.

        The skeleton for *cell1* is loaded once and reused for every partner
        in *key2s*.  All partner hull points are fetched in a single query
        and results are inserted in one batch call.

        Parameters
        ----------
        key1 : dict
            Primary-key restriction for cell1 (loaded once).
        key2s : list[dict]
            List of primary-key restrictions for cell2.
        add_if_empty : bool
            Passed through to the per-pair logic.
        """
        multiline, key1 = self._load_skel_multiline(key1)
        if multiline is None:
            return

        # Batch-fetch all cell2 hull points in one query. Uses `as_dict=True`
        # rather than `.fetch("hull_points2", "KEY")` because `hull_points2`
        # is a ragged (variable-length) array per row -- datajoint v2's
        # multi-attribute `.fetch()` tries to stack same-named attributes
        # into a single homogeneous np.array, which raises ValueError for
        # ragged blobs.
        tab2 = self._tab_hull2() & key2s
        print('Fetching hulls ...')
        rows2 = tab2.to_dicts()

        if len(rows2) == 0:
            return

        print('Finding existing keys ...')
        existing = set(map(_freeze_key, (self & key1).keys()))

        print('Iterate keys ...')
        rows = []
        n_skipped = 0
        n_mismatch = 0
        for r2 in tqdm(rows2):
            hp2 = r2.pop("hull_points2")
            ckey = self._merge_keys(key1, r2)
            if ckey is None:
                n_mismatch += 1
                continue
            if _freeze_key(ckey) in existing:
                n_skipped += 1
                continue

            length_inside, length_total = skel_hull_overlap(multiline, hp2)
            frac = length_inside / length_total if length_total > 0 else 0.0

            if not add_if_empty and length_inside == 0.0:
                continue

            rows.append(dict(
                **ckey,
                skel_frac_inside=frac,
                skel_length_inside=length_inside,
                skel_length_total=length_total,
            ))

        msg = f"Skipped {n_skipped} keys because they already existed."
        if n_mismatch:
            msg += f" Skipped {n_mismatch} keys due to a ds mismatch between cell1 and cell2."
        print(msg)

        if rows:
            self.insert(rows)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot1(self, key=None):
        """Plot a single skeleton-vs-hull pair."""
        if key is None:
            key = np.random.choice(self.keys())

        frac, l_in, l_tot = (self & key).fetch1(
            "skel_frac_inside", "skel_length_inside", "skel_length_total",
        )

        # Load cell1 skeleton
        skel_file1 = (self._tab_skel1() & key).fetch1("skel_file1")
        skel1 = load_skel(skel_file1.full_path)

        # Load cell2 hull + skeleton (for context). tab_hull2.tab_skel_final
        # uses the real (unsuffixed) attribute names, so map cell2/*_2 back.
        hull_points2 = (self._tab_hull2() & key).fetch1("hull_points2")
        key2 = {k[:-1]: v for k, v in key.items() if k.endswith("2")}
        key2["ds"] = key["ds"]
        key2["post_has_axon"] = key["post_has_axon"]
        skel_file2 = (self.tab_hull2.tab_skel_final & key2).fetch1("skel_file")
        skel2 = load_skel(skel_file2.full_path)

        poly2 = Polygon(hull_points2)

        fig, ax = plt.subplots(1, 1, figsize=(8, 8))

        # Skeleton of cell1
        multiline = skel_to_multiline_xy(skel1, use_dendrites=(self._kind == 'dendrites'))
        if multiline is not None:
            inside_geom = multiline.intersection(poly2)
            outside_geom = multiline.difference(poly2)

            for geom in _iter_lines(outside_geom):
                xs, ys = geom.xy
                ax.plot(xs, ys, color="tab:blue", linewidth=1.5, alpha=0.4)
            for geom in _iter_lines(inside_geom):
                xs, ys = geom.xy
                ax.plot(xs, ys, color="tab:blue", linewidth=2.5, alpha=1.0)

        # Hull of cell2
        p2x, p2y = poly2.exterior.xy
        ax.fill(p2x, p2y, alpha=0.15, fc="tab:orange", ec="tab:orange", linewidth=2)

        # Cell2 skeleton (faint)
        sk.plot.projection(
            ax=ax, skel=skel2, plane="xy",
            draw_skel=True, circle_alpha=0.0,
            color_by="ntype", skel_cmap=["tab:orange"] * 8,
        )

        ax.set_aspect("equal", "box")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        ax.set_title(
            f"cell1={key['cell1']}  →  cell2={key['cell2']}\n"
            f"frac inside = {frac:.4f}   "
            f"({l_in:.1f} / {l_tot:.1f} µm)"
        )
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        return fig, ax

    def plot_overlaps_to_cell(
            self,
            cell,
            restriction=None,
            draw_partner_skels=False,
            highlight_intersections=False,
            groups=None,
            hull_alpha=0.0,
    ):
        """
        Plot one cell's skeleton and all partner hulls it overlaps with (XY).

        Parameters
        ----------
        cell : str
            Primary key value of the target cell (cell1 / skeleton side).
        restriction : dict | str | None
            Optional extra DataJoint restriction.
        draw_partner_skels : bool
            If ``True``, draw skeletons for every partner cell.
        highlight_intersections : bool
            Highlight intersetions between target skel and hulls
        groups : dict[str | int, str] | None
            Optional ``{cell_id: group_name}`` mapping for grouped colouring.
        hull_alpha : float
            Face alpha for partner convex-hull polygons (default 0 = outline only).

        Returns
        -------
        fig, ax
        """
        if restriction is None:
            restriction = {}

        # `self`'s own cell2/skel_kws_id2/... columns are plain (no FK
        # lineage), so DataJoint v2 refuses to join/restrict them against
        # `_tab_hull2()` (whose namesake attributes carry real lineage from
        # bc_schema). Restrict `self` with plain conditions only, fetch the
        # matching hull rows separately via a plain dict-based restriction
        # (never a QueryExpression join), and combine by cell2 in Python.
        tab = self & f"cell1='{cell}' AND skel_frac_inside > 0" & restriction

        rows = tab.to_dicts()
        if not rows:
            print(f"No overlaps found for cell {cell}.")
            return None, None

        cell2s = sorted({r["cell2"] for r in rows})
        hull_rows = (self._tab_hull2() & [{"cell2": c} for c in cell2s]).to_dicts()
        hull_by_cell2 = {r["cell2"]: r for r in hull_rows}

        # Target skeleton
        print(f"Get target skeleton ...")
        target_skel_key = (self._tab_skel1() & f"cell1='{cell}'" & restriction).fetch1("KEY")
        skel_file1 = (self._tab_skel1() & target_skel_key).fetch1("skel_file1")
        target_skel = load_skel(skel_file1.full_path)
        target_multiline = skel_to_multiline_xy(target_skel, use_dendrites=(self._kind == 'dendrites'))

        # Partner hulls -- built from `rows`/`hull_by_cell2` together so
        # frac_vals/partner_hulls/partner_keys stay aligned by construction.
        print(f"Get partner hulls ...")
        frac_vals = []
        partner_hulls = []
        partner_keys = []
        for r in rows:
            hr = hull_by_cell2.get(r["cell2"])
            if hr is None:
                continue  # hull no longer exists for this partner
            frac_vals.append(r["skel_frac_inside"])
            partner_hulls.append(hr["hull_points2"])
            partner_keys.append({k: v for k, v in hr.items() if k != "hull_points2"})

        if draw_partner_skels:
            print(f"Get partner skels ...")
        partner_entries = []
        for i, pkey in enumerate(partner_keys):
            if draw_partner_skels:
                # tab_hull2.tab_skel_final uses the real (unsuffixed)
                # attribute names, so map cell2/*_2/ds2 back.
                pk = {k[:-1]: v for k, v in pkey.items() if k.endswith("2")}
                pk["post_has_axon"] = pkey["post_has_axon"]
                pf = (self.tab_hull2.tab_skel_final & pk).fetch1("skel_file")
                pskel = load_skel(pf.full_path) if pf is not None else None
            else:
                pskel = None
            partner_entries.append(dict(
                partner=pkey["cell2"], hull=partner_hulls[i],
                iou=frac_vals[i], skel=pskel,
            ))

        n_partners = len(partner_entries)

        if draw_partner_skels and n_partners > 10:
            warnings.warn(
                f"Drawing skeletons for {n_partners} partner cells — "
                "this may be slow.  Consider draw_partner_skels=False.",
                stacklevel=2,
            )

        # Colouring
        print(f"Get colors ...")
        if groups is not None:
            colors, _, grouped, group_colors = build_pair_colors(
                partner_entries, groups=groups,
            )
            group_names = list(grouped.keys())
        else:
            cmap = colormaps.get_cmap("hsv")
            colors = (
                [cmap(i / (n_partners - 1)) for i in range(n_partners)]
                if n_partners > 1
                else [cmap(0.0)]
            )

        # Collect hull points for axis limits
        print(f"Create data lims ...")
        all_pts = []
        if target_multiline is not None:
            bounds = target_multiline.bounds  # (minx, miny, maxx, maxy)
            all_pts.append(np.array([[bounds[0], bounds[1]], [bounds[2], bounds[3]]]))
        for e in partner_entries:
            all_pts.append(e["hull"])

        print(f"Create plot ...")
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))

        # Partner hulls (+ optional skeletons)
        for entry, color in zip(partner_entries, colors):
            if draw_partner_skels and entry["skel"] is not None:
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

            # Highlight skeleton segments inside this hull
            if target_multiline is not None and highlight_intersections:
                inside_geom = target_multiline.intersection(poly)
                if not inside_geom.is_empty:
                    for geom in _iter_lines(inside_geom):
                        xs, ys = geom.xy
                        ax.plot(xs, ys, color=color, linewidth=2, alpha=0.7)

        # Target skeleton (drawn on top, gray)
        sk.plot.projection(
            ax=ax, skel=target_skel, plane="xy",
            draw_skel=True, circle_alpha=0.5,
            color_by="ntype", skel_cmap="gray",
        )

        # Axis limits
        all_hp = np.vstack(all_pts)
        pad = 50
        ax.set_xlim(all_hp[:, 0].min() - pad, all_hp[:, 0].max() + pad)
        ax.set_ylim(all_hp[:, 1].min() - pad, all_hp[:, 1].max() + pad)
        ax.set_aspect("equal", "box")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        ax.set_title(f"XY — {n_partners} overlapping hull(s)")

        # Legend
        handles = []
        if groups is not None:
            for gname in group_names:
                hex_color = group_colors[gname]
                g_entries = grouped[gname]
                mean_frac = np.mean([e["iou"] for e in g_entries])
                handles.append(plt.Line2D(
                    [0], [0], marker="o", color="w",
                    markerfacecolor=hex_color, markersize=8,
                    label=f"{gname}  (n={len(g_entries)}, mean frac={mean_frac:.4f})",
                ))
            handles.append(plt.Line2D(
                [0], [0], marker="o", color="w",
                markerfacecolor="gray", markersize=8,
                label=f"cell {cell}  (target skel)",
            ))
            ax.legend(
                handles=handles, loc="upper left", fontsize=7,
                framealpha=0.8, bbox_to_anchor=(1, 1),
            )

        fig.suptitle(f"Skeleton-hull overlaps to\n{cell=}")
        plt.tight_layout()
        plt.show()
        return fig, ax


# ===========================================================================
# Internal helpers
# ===========================================================================


def _freeze_key(d):
    """Convert a dict to a frozenset of items for hashable set lookups."""
    return frozenset(d.items())


def _iter_lines(geom):
    """Yield individual LineString objects from a (Multi)LineString or GeometryCollection."""
    if geom.is_empty:
        return
    if geom.geom_type == "LineString":
        yield geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            if g.geom_type == "LineString":
                yield g

