import copy
from abc import abstractmethod

import datajoint as dj
import numpy as np
import seaborn as sns
import skeliner as sk
from matplotlib import colors as mcolors, pyplot as plt
from tqdm.notebook import tqdm

from eyewire2_datajoint.datajoint.tables.pairwise_dist import _freeze_key
from eyewire2_datajoint.utils.color import build_pair_colors
from eyewire2_datajoint.utils.io import load_mesh

_NG_LINK_PREFIX = (
    "https://spelunker.cave-explorer.org/#!"
    "middleauth+https://global.daf-apis.com/nglstate/api/v1/"
)


# ---------------------------------------------------------------------------
# Neuroglancer state helpers (module-level, private)
# ---------------------------------------------------------------------------

def _build_cells_layer(state_template, cell_ids, cell_colors, layer_name, visible=True):
    """
    Build a segmentation layer containing all cells, each with its own colour.

    Parameters
    ----------
    state_template : dict
        Neuroglancer state JSON (used only to clone the segment-layer structure).
    cell_ids : list[int]
        Segment IDs to include.
    cell_colors : list[str]
        Hex colour strings (one per cell, same order as cell_ids).
    layer_name : str
        Name shown in the neuroglancer layer panel.
    """
    layer = copy.deepcopy(state_template["layers"][1])
    str_ids = [str(i) for i in cell_ids]
    layer["segments"] = str_ids
    layer["segmentColors"] = dict(zip(str_ids, cell_colors))
    layer["name"] = layer_name
    layer["visible"] = visible
    return layer


def _build_annotations_layer(centers_nm, descriptions, voxel_size_nm, layer_name, visible=True):
    """
    Build a neuroglancer point-annotation layer from contact-site centres.

    Parameters
    ----------
    centers_nm : np.ndarray, shape (N, 3)
        Contact-site positions in nm.
    descriptions : list[str]
        One description string per annotation (e.g. partner cell id + area).
    voxel_size_nm : array-like, shape (3,)
        Voxel size in nm used to convert nm → voxel coordinates.
    layer_name : str
        Name shown in the neuroglancer layer panel.
    """
    centers_vox = centers_nm / np.asarray(voxel_size_nm)

    annotations = []
    for i, (pos, desc) in enumerate(zip(centers_vox, descriptions)):
        annotations.append({
            "id": str(i),
            "type": "point",
            "point": [float(pos[0]), float(pos[1]), float(pos[2])],
            "description": desc,
        })

    return {
        "type": "annotation",
        "name": layer_name,
        "source": "local://annotations",
        "annotationColor": "#ffdd44",
        "annotations": annotations,
        "visible": visible,
    }


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


def plot_contact_stats(
        cell,
        df,
        palette,
        group_order,
        distance_bins,
):
    # -- Figure with two subplots -----------------------------------
    fig, (ax_count, ax_dist, ax_norm) = plt.subplots(1, 3, figsize=(15, 4), width_ratios=(3, 2, 2))

    # Left: countplot per group
    sns.countplot(
        data=df,
        x="group",
        hue="group",
        palette=palette,
        hue_order=group_order,
        order=group_order,
        ax=ax_count,
    )
    ax_count.set_xlabel("Group")
    ax_count.set_ylabel("Contact sites")
    ax_count.set_title(f"Contact sites to\ncell={cell}")

    # Right: histogram by distance to soma, hue = group
    sns.histplot(
        data=df,
        x="dist_to_soma_um",
        hue="group",
        hue_order=group_order,
        palette=palette,
        bins=distance_bins,
        multiple="stack",
        ax=ax_dist,
        legend=False,
    )
    ax_dist.set_xlabel("Distance to soma (µm)")
    ax_dist.set_ylabel("Contact sites")
    ax_dist.set_title(f"Contact sites vs. distance\ncell={cell}")

    # Normalized stacked bar chart: fraction per group within each bin
    all_dists = df["dist_to_soma_um"].values
    bin_edges = np.linspace(all_dists.min(), all_dists.max(), distance_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = bin_edges[1] - bin_edges[0]

    group_counts = {}
    for g in group_order:
        g_dists = df.loc[df["group"] == g, "dist_to_soma_um"].values
        counts, _ = np.histogram(g_dists, bins=bin_edges)
        group_counts[g] = counts

    counts_matrix = np.array([group_counts[g] for g in group_order], dtype=float)
    totals = counts_matrix.sum(axis=0)
    fractions = np.where(totals > 0, counts_matrix / totals, 0.0)

    bottoms = np.zeros(len(bin_centers))
    for g, frac in zip(group_order[::-1], fractions[::-1]):
        ax_norm.bar(
            bin_centers, frac, width=bin_width * 0.9,
            bottom=bottoms, color=palette[g], label=g,
        )
        bottoms += frac

    ax_norm.set_xlim(bin_edges[0], bin_edges[-1])
    ax_norm.set_ylim(0, 1)
    ax_norm.set_xlabel("Distance to soma (µm)")
    ax_norm.set_ylabel("Fraction")
    ax_norm.set_title(f"Contact sites fraction vs. distance\ncell={cell}")

    fig.tight_layout()

    return fig, (ax_count, ax_dist, ax_norm)


class _ContactSitesBase(dj.Manual):
    database = ""

    # Subclasses set this to convert stored `areas` to µm² for plotting.
    # ContactSitesApproxTemplate: areas already in µm² → factor = 1.0
    # ContactSitesMeshTemplate:   areas in nm²          → factor = 1e-6
    _area_to_um2: float = 1.0

    # CAVE client for neuroglancer state upload (set in the schema).
    _client = None

    # Neuroglancer template state ID and voxel size.
    _ng_state_id: int = 5261085937500160
    _voxel_size_nm: np.ndarray = np.array([16, 16, 40])

    @property
    @abstractmethod
    def tab_skel(self):
        pass

    def _tab_skel1(self):
        return self.tab_skel.proj(cell1="cell", skel_kws_id1="skel_kws_id", skel_file1="skel_file")

    def _tab_skel2(self):
        return self.tab_skel.proj(cell2="cell", skel_kws_id2="skel_kws_id", skel_file2="skel_file")

    def _merge_keys(self, key1, key2):
        """Combine cell1's and cell2's primary-key dicts into the composite insert key.

        Overridden by cross-schema subclasses that need to reconcile
        attributes without a shared lineage across the two source tables.
        Returning ``None`` signals that the pair should be skipped.
        """
        return {**key1, **key2}

    @property
    def key_source(self):
        try:
            return (self._tab_skel1() * self._tab_skel2()).proj() & "cell1 < cell2"
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def _load_skel(path):
        """Load skeleton in µm (required by sk.pair functions)."""
        # `path` is usually a fetched <filepath@store> value, which needs
        # `.full_path` to get an actual path -- unwrap it here once so
        # every call site can just pass the fetched value straight through.
        if hasattr(path, 'full_path'):
            path = path.full_path
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit="um")

        return skel

    # ------------------------------------------------------------------
    # Internal helpers shared by plot and neuroglancer functions
    # ------------------------------------------------------------------

    def _collect_entries(self, cell, restriction=None):
        """
        Return (target_skel_file, entries) where entries is a list of dicts:
            partner, partner_skel_file, centers (nm), areas (stored units), total_area (µm²)
        Returns (None, []) if no contacts are found.
        """
        joined = (self & {"cell1": cell} & "n_sites > 0") * self._tab_skel1() * self._tab_skel2()
        if restriction is not None:
            joined = joined & restriction

        entries = []
        target_skel_file = None

        rows_as1 = joined.fetch(
            "cell2", "skel_file1", "skel_file2", "centers", "areas", "total_area",
            as_dict=True,
        )
        for r in rows_as1:
            if len(r["centers"]) == 0:
                continue
            if target_skel_file is None:
                target_skel_file = r["skel_file1"]
            entries.append(dict(
                partner=r["cell2"],
                partner_skel_file=r["skel_file2"],
                centers=r["centers"],
                areas=r["areas"],
                total_area=r["total_area"],
            ))

        rows_as2 = (joined & {"cell2": cell} & "n_sites > 0").fetch(
            "cell1", "skel_file1", "skel_file2", "centers", "areas", "total_area",
            as_dict=True,
        )
        for r in rows_as2:
            if len(r["centers"]) == 0:
                continue
            if target_skel_file is None:
                target_skel_file = r["skel_file2"]
            entries.append(dict(
                partner=r["cell1"],
                partner_skel_file=r["skel_file1"],
                centers=r["centers"],
                areas=r["areas"],
                total_area=r["total_area"],
            ))

        return target_skel_file, entries

    # ------------------------------------------------------------------
    # Plotting helpers
    # ------------------------------------------------------------------

    def _scatter_sites(self, ax, centers_nm, areas_um2, plane, color, label=None):
        dim0, dim1 = {"xy": (0, 1), "xz": (0, 2)}[plane]
        centers_um = centers_nm * 1e-3
        s = np.clip(areas_um2 * 20, 10, 300)
        ax.scatter(
            centers_um[:, dim0], centers_um[:, dim1],
            s=s, color=color, edgecolors="black", linewidths=0.4,
            zorder=5, label=label,
        )

    @staticmethod
    def _compute_data_lims(node_arrays_um, centers_nm=None, plane="xy", pad_um=20.0):
        """
        Return ``(xlim, ylim)`` covering all skeleton nodes and contact-site centres.

        Parameters
        ----------
        node_arrays_um : list of np.ndarray, shape (N, 3)
            Skeleton node coordinates in µm.
        centers_nm : np.ndarray | None
            Contact-site centres in nm; converted to µm internally.
        plane : str
            ``"xy"`` or ``"xz"``.
        pad_um : float
            Padding added on each side of the bounding box (µm).
        """
        dim0, dim1 = {"xy": (0, 1), "xz": (0, 2)}[plane]
        all_pts = np.vstack(node_arrays_um)
        if centers_nm is not None and len(centers_nm) > 0:
            all_pts = np.vstack([all_pts, np.asarray(centers_nm) * 1e-3])
        xlim = (all_pts[:, dim0].min() - pad_um, all_pts[:, dim0].max() + pad_um)
        ylim = (all_pts[:, dim1].min() - pad_um, all_pts[:, dim1].max() + pad_um)
        return xlim, ylim

    def plot1(self, key=None, planes=("xy",)):
        """Plot the two skeletons and their pairwise contact sites.

        Parameters
        ----------
        planes : tuple[str]
            Which projection planes to show. Each element must be ``"xy"`` or
            ``"xz"``. Defaults to ``("xy",)``.
        """
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        skel_file1, skel_file2 = (self._tab_skel1() * self._tab_skel2() & key).fetch1(
            "skel_file1", "skel_file2"
        )
        skel1 = self._load_skel(skel_file1)
        skel2 = self._load_skel(skel_file2)

        centers_nm, areas = (self & key).fetch1("centers", "areas")
        areas_um2 = areas * self._area_to_um2

        n_planes = len(planes)
        fig, axs = plt.subplots(1, n_planes, figsize=(12, 12))
        if n_planes == 1:
            axs = [axs]

        for plane, ax in zip(planes, axs):
            sk.plot.projection(ax=ax, skel=skel1, plane=plane, color_by='ntype', skel_cmap=["tab:blue"] * 8,
                               circle_alpha=0.5, draw_skel=True)
            sk.plot.projection(ax=ax, skel=skel2, plane=plane, color_by='ntype', skel_cmap=["tab:green"] * 8,
                               circle_alpha=0.5, draw_skel=True)

            self._scatter_sites(ax, centers_nm, areas_um2, plane, color="red", label="contact sites")

            xlim, ylim = self._compute_data_lims(
                [skel1.nodes[skel1.ntype != 2], skel2.nodes[skel2.ntype != 2]],
                centers_nm=centers_nm, plane=plane
            )
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect("equal", "box")
            ax.set_title(f"{plane.upper()} — {len(centers_nm)} sites, "
                         f"total {areas_um2.sum():.2f} µm²")
            ax.set_xlabel(f"{plane[0]} (µm)")
            ax.set_ylabel(f"{plane[1]} (µm)")

        axs[0].legend(loc="upper right", fontsize=8)
        cell1 = key.get("cell1", "?")
        cell2 = key.get("cell2", "?")
        fig.suptitle(f"Contact sites: {cell1} ↔ {cell2}", fontsize=11)
        plt.tight_layout()
        plt.show()
        return fig, axs

    def plot_contacts_to_cell(self, cell, restriction=None, planes=("xy",), groups=None):
        """
        Plot all partner cells that have contact sites with `cell`.

        The target cell is drawn in gray; each partner is coloured by the XY
        angle from the target soma to the partner soma (cyclic ``hsv`` colormap),
        so that direction selectivity can be read from the hue.
        Contact-site scatter points are coloured to match their partner and sized
        proportionally to area.

        When *groups* is provided, partners sharing the same group name receive
        a common colour from a qualitative palette instead of angle-based hues.

        Parameters
        ----------
        cell : int
            Primary key value of the target cell.
        restriction : dict | str | None
            Optional extra DataJoint restriction applied before querying
            (e.g. ``{"skel_kws_id1": 1, "skel_kws_id2": 1}``).
        planes : tuple[str]
            Which projection planes to show. Each element must be ``"xy"`` or
            ``"xz"``. Defaults to ``("xy",)``.
        groups : dict[int, str] | None
            Optional mapping of partner cell IDs to group names.  When
            provided, partners that share the same group name are drawn with
            a uniform colour.  Partners not present in the dict are
            collected into an ``"other"`` group.
        """
        target_skel_file, entries = self._collect_entries(cell, restriction)

        if not entries:
            print(f"No contact sites found for cell {cell}.")
            return None, None

        target_skel = self._load_skel(target_skel_file)

        # Pre-load partner skeletons once so they can be reused across planes
        # and to collect node arrays for data-limit computation.
        partner_skels = [self._load_skel(e["partner_skel_file"])
                         for e in entries]

        # Angle-based cyclic colouring (soma → partner direction in XY)
        # or group-based colouring when groups is provided
        target_soma_xy = target_skel.soma.center[:2]
        partner_soma_xys = np.array([s.soma.center[:2] for s in partner_skels])
        colors, _, grouped, group_hex = build_pair_colors(
            entries,
            target_soma_xy=target_soma_xy,
            partner_soma_xys=partner_soma_xys,
            groups=groups,
        )

        all_node_arrays = [target_skel.nodes[target_skel.ntype != 2]] + [s.nodes[s.ntype != 2] for s in partner_skels]
        all_centers_nm = np.vstack([e["centers"] for e in entries])

        n_planes = len(planes)
        fig, axs = plt.subplots(1, n_planes, figsize=(12, 12))
        if n_planes == 1:
            axs = [axs]

        for plane, ax in zip(planes, axs):
            for entry, color, partner_skel in zip(entries, colors, partner_skels):
                sk.plot.projection(
                    ax=ax, skel=partner_skel, plane=plane,
                    draw_skel=True, circle_alpha=0.2,
                    color_by='ntype', skel_cmap=[color] * 8,
                )
                areas_um2 = entry["areas"] * self._area_to_um2
                self._scatter_sites(ax, entry["centers"], areas_um2, plane, color=color)

            sk.plot.projection(
                ax=ax, skel=target_skel, plane=plane,
                draw_skel=True, circle_alpha=0.5,
                color_by='ntype', skel_cmap='gray',
            )

            xlim, ylim = self._compute_data_lims(
                all_node_arrays, centers_nm=all_centers_nm, plane=plane
            )
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect("equal", "box")
            ax.set_xlabel(f"{plane[0]} (µm)")
            ax.set_ylabel(f"{plane[1]} (µm)")

        handles = []
        if grouped is not None:
            for gname, g_entries in grouped.items():
                total = sum(e["total_area"] for e in g_entries)
                handles.append(plt.Line2D(
                    [0], [0], marker="o", color="w",
                    markerfacecolor=group_hex[gname], markersize=8,
                    label=f"{gname}  ({total:.2f} µm², {len(g_entries)} cells)",
                ))
        else:
            for entry, color in zip(entries, colors):
                handles.append(plt.Line2D(
                    [0], [0], marker="o", color="w",
                    markerfacecolor=color, markersize=8,
                    label=f"cell {entry['partner']}  ({entry['total_area']:.2f} µm²)",
                ))
        handles.append(plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor="black", markersize=8,
            label=f"cell {cell}  (target)",
        ))
        axs[-1].legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.8, bbox_to_anchor=(1, 1))
        for ax, plane in zip(axs, planes):
            ax.set_title(f"{plane.upper()} — {len(entries)} partner(s)")
        fig.suptitle(f"Contacts to cell {cell}", fontsize=11)
        plt.tight_layout()
        plt.show()
        return fig, axs

    def plot_contact_stats_to_cell(self, cell, groups, group_order=None, restriction=None, distance_bins=10, palette=None):
        """
        Create a two-panel figure for contact sites.

        **Left axis** – seaborn countplot: number of contact sites per group.

        **Right axis** – seaborn histplot: contact sites binned by Euclidean
        distance to the target-cell soma, coloured (``hue``) by group.

        Uses the same data-fetching logic as
        :meth:`neuroglancer_contacts_to_cell`.

        Parameters
        ----------
        cell : int
            Primary key value of the target cell (cell1).
        groups : dict[int, str]
            Mapping of partner cell IDs to group names.
        restriction : dict | str | None
            Optional extra DataJoint restriction.
        distance_bins : int
            Number of bins for the distance histogram (default 10).
        palette : dict | str | None
            Colour palette for groups

        Returns
        -------
        tuple[matplotlib.axes.Axes, matplotlib.axes.Axes]
            ``(ax_count, ax_dist)`` – the two axes objects.
        """
        import matplotlib.pyplot as plt
        import pandas as pd

        # -- Fetch contact data -----------------------------------------
        target_skel_file, entries = self._collect_entries(cell, restriction)

        if not entries:
            print(f"No contact sites found for cell {cell}.")
            return None

        # -- Load target soma position ----------------------------------
        target_skel = self._load_skel(target_skel_file)
        target_skel.convert_unit(target_unit="nm")
        center_nm = np.median(target_skel.nodes, axis=0)[:2]

        # -- Assign groups, compute distances ---------------------------
        # Each observation = one contact site.
        records = []
        for entry in entries:
            gname = groups.get(entry["partner"], "other")
            centers = np.atleast_2d(np.asarray(entry["centers"], dtype=np.float64))
            for idx in range(len(centers)):
                dist_um = float(np.linalg.norm(centers[idx, :2] - center_nm)) / 1e3
                records.append({"group": gname, "dist_to_soma_um": dist_um})

        if not records:
            print(f"No contact sites found for cell {cell}.")
            return None

        df = pd.DataFrame(records)

        # Preserve group insertion order for the x-axis
        if group_order is None:
            group_order = list(dict.fromkeys(
                groups.get(e["partner"], "other") for e in entries
            ))
        else:
            group_order = [g for g in group_order if g in groups.values()]

        # Build color palette
        if palette is None:
            _, _, _, palette = build_pair_colors(entries, groups=groups)
            cmap = plt.colormaps.get_cmap("tab20")
            for i, g in enumerate(group_order):
                if g not in palette:
                    palette[g] = mcolors.to_hex(cmap((len(palette) + i) % cmap.N))

        return plot_contact_stats(
            cell,
            df,
            palette,
            group_order,
            distance_bins,
        )

    def neuroglancer_contacts_to_cell(self, cell, restriction=None, groups=None, palette=None):
        """
        Build and upload a neuroglancer state showing `cell` and all partner cells
        that have recorded contact sites with it.

        The target cell is shown in gray (layer ``"Target"``).

        **Default behaviour** (``groups=None``):  Each partner gets its own
        segmentation layer (``"C0"``, ``"C1"``, …) coloured by the XY angle
        from the target soma to the partner soma using a cyclic colormap.
        Each partner also gets a matching point-annotation layer
        (``"aC0"``, ``"aC1"``, …) showing its contact-site centres.

        **Grouped behaviour** (``groups`` provided):  Partners are grouped by
        the supplied mapping.  Each group gets one segmentation layer (named
        after the group) and one annotation layer (``"a<group>"``), all
        sharing a single colour per group drawn from a qualitative colormap.

        Requires ``_client`` to be set on the concrete table class.

        Parameters
        ----------
        cell : int
            Primary key value of the target cell.
        restriction : dict | str | None
            Optional extra DataJoint restriction (same as in plot_contacts_to_cell).
        groups : dict[str | int, str] | None
            Optional mapping of partner cell IDs to group names.  When
            provided, partners that share the same group name are merged into
            a single neuroglancer layer coloured uniformly.  Partners not
            present in the dict are collected into an ``"other"`` group.
        palette : dict[str, str] | None
            Optional mapping of group names to hex colour strings (e.g.
            ``{"ON": "#1f77b4", "OFF": "#ff7f0e"}``).  Only used when
            *groups* is also provided.  When ``None``, colours are derived
            automatically from :func:`build_pair_colors`, matching the
            default behaviour of :meth:`plot_contact_stats_to_cell`.
            Pass the palette returned by that method to keep link and
            figure colours in sync.

        Returns
        -------
        str
            Neuroglancer link URL.
        """
        if self._client is None:
            raise RuntimeError(
                f"{type(self).__name__}._client is not set. "
                "Assign a CAVEclient instance to the class attribute `_client`."
            )

        _, entries = self._collect_entries(cell, restriction)

        if not entries:
            print(f"No contact sites found for cell {cell}.")
            return None

        target_hex_color = "#E8E8E8"

        # --- Build state ----------------------------------------------
        state = self._client.state.get_state_json(self._ng_state_id)

        # Target cell
        target_layer = _build_cells_layer(
            state_template=state,
            cell_ids=[cell],
            cell_colors=[target_hex_color],
            layer_name="Target",
        )
        state["layers"].append(target_layer)

        if groups is not None:
            # ---- Grouped mode ----------------------------------------
            _, entry_hex, grouped, group_hex = build_pair_colors(
                entries, groups=groups,
            )
            if palette is not None and group_hex is not None:
                group_hex.update({
                    k: (v if isinstance(v, str) else mcolors.to_hex(v))
                    for k, v in palette.items()
                })

            for gname, g_entries in grouped.items():
                hex_color = group_hex[gname]

                # Segmentation layer with all cells in this group
                g_cell_ids = [e["partner"] for e in g_entries]
                g_cell_colors = [hex_color] * len(g_cell_ids)
                seg_layer = _build_cells_layer(
                    state_template=state,
                    cell_ids=g_cell_ids,
                    cell_colors=g_cell_colors,
                    layer_name=gname,
                    visible=False,
                )
                state["layers"].append(seg_layer)

                # Annotation layer with all contact sites in this group
                all_centers = []
                all_descriptions = []
                for e in g_entries:
                    areas_um2 = e["areas"] * self._area_to_um2
                    all_centers.append(np.asarray(e["centers"]))
                    all_descriptions.extend(
                        f"partner: {e['partner']} | {a:.3f} µm²"
                        for a in areas_um2
                    )
                all_centers = np.vstack(all_centers)

                ann_layer = _build_annotations_layer(
                    centers_nm=all_centers,
                    descriptions=all_descriptions,
                    voxel_size_nm=self._voxel_size_nm,
                    layer_name=f"a{gname}",
                )
                ann_layer["annotationColor"] = hex_color
                state["layers"].append(ann_layer)

        else:
            # ---- Per-partner mode (original behaviour) ---------------
            # Load skeletons for soma positions (needed for angle-based colouring)
            target_skel = self._load_skel(
                self._collect_entries(cell, restriction)[0]
            )
            partner_skels = [self._load_skel(e["partner_skel_file"]) for e in entries]

            target_soma_xy = target_skel.soma.center[:2]
            partner_soma_xys = np.array([s.soma.center[:2] for s in partner_skels])
            _, entry_hex, _, _ = build_pair_colors(
                entries,
                target_soma_xy=target_soma_xy,
                partner_soma_xys=partner_soma_xys,
            )

            for i, (entry, hex_color) in enumerate(zip(entries, entry_hex)):
                # Segmentation layer
                partner_layer = _build_cells_layer(
                    state_template=state,
                    cell_ids=[entry["partner"]],
                    cell_colors=[hex_color],
                    layer_name=f"C{i}",
                    visible=False,
                )
                state["layers"].append(partner_layer)

                # Annotation layer for this partner's contact sites
                areas_um2 = entry["areas"] * self._area_to_um2
                descriptions = [
                    f"partner: {entry['partner']} | {a:.3f} µm²" for a in areas_um2
                ]
                ann_layer = _build_annotations_layer(
                    centers_nm=np.asarray(entry["centers"]),
                    descriptions=descriptions,
                    voxel_size_nm=self._voxel_size_nm,
                    layer_name=f"aC{i}",
                )
                ann_layer["annotationColor"] = hex_color
                state["layers"].append(ann_layer)

        # --- Upload and return link -----------------------------------
        new_id = self._client.state.upload_state_json(state)
        link = f"{_NG_LINK_PREFIX}{new_id}"
        print(link)
        return link


# ---------------------------------------------------------------------------
# Approximate (skeleton-only) template
# ---------------------------------------------------------------------------

class ContactSitesApproxTemplate(_ContactSitesBase):
    """
    Skeleton-based (approximate) contact sites between two neurons.

    Uses sk.pair.approximate_contact_sites, which substitutes spherical cap areas
    for the true mesh contact area. Faster than the mesh-based variant but less accurate.

    Class attributes
    ----------------
    _tol_nm : float
        Tolerance radius (nm) used when clustering seeds into sites.
        Typically 50–55 for Eyewire II data.
    """

    _tol_nm: float = 54.0
    _area_to_um2: float = 1.0  # areas stored in µm²

    @property
    def definition(self):
        return f"""
        -> self.tab_skel.proj(cell1="cell", skel_kws_id1="skel_kws_id", skel_file1="skel_file")
        -> self.tab_skel.proj(cell2="cell", skel_kws_id2="skel_kws_id", skel_file2="skel_file")
        ---
        n_seeds     : int32           # contact seeds found from skeleton pair
        n_sites     : int32           # contact sites after approximation
        total_area  : float32         # total contact area (µm²)
        centers     : <blob>      # (N, 3) contact site centres in nm
        areas       : <blob>      # (N,) contact site areas in µm²
        """

    def _add1_core(self, key, skel1, skel_file2, add_if_empty=True):
        """Pure computation for a single pair.

        Returns a row dict ready for insertion, or *None* when the pair
        should be skipped.  Does **no** database I/O.
        """
        skel2 = self._load_skel(skel_file2)  # µm

        try:
            seeds = sk.pair.find_contact_seeds(skel1, skel2)
        except Exception as e:
            print(f"Error with find_contact_seeds: {e}")
            return None

        if not add_if_empty and len(seeds.pos) == 0:
            return None

        try:
            approx = sk.pair.approximate_contact_sites(
                skel1, skel2,
                seeds=seeds,
                tol_nm=self._tol_nm,
                area_unit="um^2",
            )
        except Exception as e:
            print(f"Error with approximate_contact_sites: {e}")
            return None

        if not add_if_empty and len(approx.area_A) == 0:
            return None

        # approx.center is in µm → convert to nm for storage
        centers_nm = approx.center * 1e3

        return dict(
            **key,
            n_seeds=len(seeds.pos),
            n_sites=len(approx.area_A),
            total_area=float(approx.area_A.sum()),
            centers=centers_nm.astype(np.float32),
            areas=approx.area_A.astype(np.float32),
        )

    def add1(self, key1, key2, add_if_empty=True):
        skel_file1, key1 = (self._tab_skel1() & key1).fetch1("skel_file1", 'KEY')
        skel_file2, key2 = (self._tab_skel2() & key2).fetch1("skel_file2", 'KEY')
        key = self._merge_keys(key1, key2)
        if key is None:
            return
        if len(self & key) != 0:
            return
        skel1 = self._load_skel(skel_file1)
        row = self._add1_core(key, skel1, skel_file2, add_if_empty=add_if_empty)
        if row is not None:
            self.insert1(row, skip_duplicates=True)

    def add(self, key1, key2s, add_if_empty=True, batchsize=50):
        """Batch variant of :meth:`add1`.

        Fetches all cell2 skeleton paths and checks for existing pairs in
        single queries, then inserts rows in batches of *batchsize* to avoid
        losing all progress if the run is interrupted.

        Parameters
        ----------
        key1 : dict
            Primary-key restriction for cell1 (loaded once).
        key2s : list[dict] | restriction
            List of primary-key restrictions for cell2.
        add_if_empty : bool
            Passed through to the per-pair logic.
        batchsize : int
            Number of rows to accumulate before each intermediate insert.
            Set to 0 or None to collect all rows and insert once at the end
            (original behaviour).
        """
        skel_file1, key1 = (self._tab_skel1() & key1).fetch1("skel_file1", 'KEY')
        skel1 = self._load_skel(skel_file1)

        # Batch-fetch all cell2 skeleton paths and resolved keys
        skel_files2, all_keys2 = (self._tab_skel2() & key2s).fetch("skel_file2", 'KEY')

        # Determine which pairs already exist in one query
        print('Finding existing keys ...')
        existing = set(map(_freeze_key, (self & key1).fetch("KEY")))

        print('Iterate keys ...')
        rows = []
        n_mismatch = 0
        for skel_file2, key2 in tqdm(zip(skel_files2, all_keys2), total=len(all_keys2)):
            ckey = self._merge_keys(key1, key2)
            if ckey is None:
                n_mismatch += 1
                continue
            if _freeze_key(ckey) in existing:
                continue

            row = self._add1_core(ckey, skel1, skel_file2, add_if_empty=add_if_empty)
            if row is not None:
                rows.append(row)

            if batchsize and len(rows) >= batchsize:
                self.insert(rows, skip_duplicates=True)
                rows = []

        if n_mismatch:
            print(f"Skipped {n_mismatch} keys due to a ds mismatch between cell1 and cell2.")

        if rows:
            self.insert(rows, skip_duplicates=True)


# ---------------------------------------------------------------------------
# Mesh-based template
# ---------------------------------------------------------------------------

class ContactSitesMeshTemplate(_ContactSitesBase):
    """
    Mesh-based contact sites between two neurons.

    Uses sk.pair.find_contact_seeds (skeletons) to seed the search, then
    sk.pair.map_contact_sites (meshes) to compute the true surface area of each
    contact patch. Optionally filters patches by shape quality via class-level
    attributes (set to None to disable a criterion).

    Class attributes
    ----------------
    _aspect_max : float | None
        Maximum aspect ratio; rejects very elongated (band-like) patches.
    _roundness_min : float | None
        Minimum roundness; prefers compact blobs.
    _normal_opposition_max : float | None
        Ensures reasonably opposed surface normals.
    _faces_min : int | None
        Minimum face count; discards tiny/degenerate patches.
    _normal_dispersion_max : float | None
        Avoids noisy/fragmented patches.
    """

    _aspect_max: float = 6.0
    _roundness_min: float = 0.25
    _normal_opposition_max: float = -0.2
    _faces_min: int = 3
    _normal_dispersion_max: float = 0.8
    _area_to_um2: float = 1e-6  # areas stored in nm²

    @property
    @abstractmethod
    def tab_mesh(self):
        pass

    def _tab_mesh1(self):
        return self.tab_mesh.proj(cell1="cell", mesh_file1="mesh_file")

    def _tab_mesh2(self):
        return self.tab_mesh.proj(cell2="cell", mesh_file2="mesh_file")

    @property
    def key_source(self):
        try:
            skel_pairs = (self._tab_skel1() * self._tab_skel2()).proj() & "cell1 < cell2"
            mesh_pairs = (self._tab_mesh1() * self._tab_mesh2()).proj()
            return skel_pairs * mesh_pairs
        except (AttributeError, TypeError):
            pass

    @property
    def definition(self):
        return f"""
        -> self.tab_skel.proj(cell1="cell", skel_kws_id1="skel_kws_id", skel_file1="skel_file")
        -> self.tab_skel.proj(cell2="cell", skel_kws_id2="skel_kws_id", skel_file2="skel_file")
        ---
        n_seeds     : int32           # contact seeds found from skeleton pair
        n_sites_raw : int32           # contact sites before quality filtering
        n_sites     : int32           # contact sites after quality filtering
        total_area  : float32         # total contact area across filtered sites (µm²)
        centers     : <blob>      # (N, 3) contact site centres in nm  (filtered)
        areas       : <blob>      # (N,) contact site areas in nm²  (filtered)
        """

    def _filter_params(self):
        return dict(
            aspect_max=self._aspect_max,
            roundness_min=self._roundness_min,
            normal_opposition_max=self._normal_opposition_max,
            faces_min=self._faces_min,
            normal_dispersion_max=self._normal_dispersion_max,
        )

    def _add1_core(self, key, skel1, mesh1, skel_file2, mesh_file2, add_if_empty=True):
        """Pure computation for a single pair.

        Returns a row dict ready for insertion, or *None* when the pair
        should be skipped.  Does **no** database I/O.
        """
        skel2 = self._load_skel(skel_file2)  # µm

        try:
            seeds = sk.pair.find_contact_seeds(skel1, skel2)
        except Exception as e:
            print(f"Error with find_contact_seeds: {e}")
            return None

        if len(seeds.pos) == 0:
            return None

        mesh2 = load_mesh(mesh_file2.full_path)

        # sk.pair.map_contact_sites expects seed positions in nm
        try:
            sites = sk.pair.map_contact_sites(mesh1, mesh2, seeds.pos * 1e3)
        except Exception as e:
            print(f"Failed to process contact sites: {e}")
            return None

        n_sites_raw = len(sites.area_A)

        if not add_if_empty and n_sites_raw == 0:
            return None

        try:
            sites_with_stats = sk.pair.compute_contact_stats(mesh1, mesh2, sites)
        except Exception as e:
            print(f"Error with compute_contact_stats: {e}")
            return None

        filter_params = self._filter_params()
        if (any(v is not None for v in filter_params.values())
                and (sites_with_stats.pairs_AB is not None)
                and len(sites_with_stats.pairs_AB) > 0):
            try:
                sites_filtered = sk.pair.filter_contact_sites(sites_with_stats, **filter_params)
            except Exception as e:
                print(f"Error with filter_contact_sites: {e}")
                return None
        else:
            sites_filtered = sites_with_stats

        n_sites = len(sites_filtered.area_A)
        if n_sites == 0:
            return None

        # seeds_A: mesh-mapped site positions in nm
        centers_nm = sites_filtered.seeds_A  # (N, 3), nm

        return dict(
            **key,
            n_seeds=len(seeds.pos),
            n_sites_raw=n_sites_raw,
            n_sites=n_sites,
            total_area=float(sites_filtered.area_A.sum() * 1e-6),
            centers=centers_nm.astype(np.float32),
            areas=sites_filtered.area_A.astype(np.float32),
        )

    def add1(self, key1, key2, add_if_empty=True):
        skel_file1, key1 = (self._tab_skel1() & key1).fetch1("skel_file1", 'KEY')
        mesh_file1 = (self._tab_mesh1() & key1).fetch1("mesh_file1")
        skel_file2, key2 = (self._tab_skel2() & key2).fetch1("skel_file2", 'KEY')
        mesh_file2 = (self._tab_mesh2() & key2).fetch1("mesh_file2")
        key = self._merge_keys(key1, key2)
        if key is None:
            return
        if len(self & key) != 0:
            return
        skel1 = self._load_skel(skel_file1)
        mesh1 = load_mesh(mesh_file1.full_path)
        row = self._add1_core(key, skel1, mesh1, skel_file2, mesh_file2,
                              add_if_empty=add_if_empty)
        if row is not None:
            self.insert1(row, skip_duplicates=True)

    def add(self, key1, key2s, add_if_empty=True, batchsize=3):
        """Batch variant of :meth:`add1`.

        Fetches all cell2 skeleton/mesh paths and checks for existing pairs
        in single queries, then inserts rows in batches of *batchsize* to
        avoid losing all progress if the run is interrupted.

        Parameters
        ----------
        key1 : dict
            Primary-key restriction for cell1 (skeleton and mesh loaded once).
        key2s : list[dict]
            List of primary-key restrictions for cell2.
        add_if_empty : bool
            Passed through to the per-pair logic.
        batchsize : int
            Number of rows to accumulate before each intermediate insert.
            Set to 0 or None to collect all rows and insert once at the end
            (original behaviour).
        """
        skel_file1, key1 = (self._tab_skel1() & key1).fetch1("skel_file1", 'KEY')
        mesh_file1 = (self._tab_mesh1() & key1).fetch1("mesh_file1")
        skel1 = self._load_skel(skel_file1)
        mesh1 = load_mesh(mesh_file1.full_path)

        # Batch-fetch all cell2 skeleton paths and resolved keys
        skel_files2, all_keys2 = (self._tab_skel2() & key2s).fetch("skel_file2", "KEY")

        # Batch-fetch all cell2 mesh paths and build a lookup by cell2
        mesh_files2_arr, mesh_keys2 = (self._tab_mesh2() & key2s).fetch(
            "mesh_file2", "KEY"
        )
        mesh_lookup = {k["cell2"]: f for k, f in zip(mesh_keys2, mesh_files2_arr)}

        print('Finding existing keys ...')
        existing = set(map(_freeze_key, (self & key1).fetch("KEY")))

        print('Iterate keys ...')
        rows = []
        n_mismatch = 0
        for skel_file2, key2 in tqdm(zip(skel_files2, all_keys2), total=len(all_keys2)):
            ckey = self._merge_keys(key1, key2)
            if ckey is None:
                n_mismatch += 1
                continue
            if _freeze_key(ckey) in existing:
                continue

            mesh_file2 = mesh_lookup.get(key2["cell2"])
            if mesh_file2 is None:
                continue

            row = self._add1_core(ckey, skel1, mesh1, skel_file2, mesh_file2, add_if_empty=add_if_empty)
            if row is not None:
                rows.append(row)

            if batchsize and len(rows) >= batchsize:
                self.insert(rows, skip_duplicates=True)
                rows = []

        if n_mismatch:
            print(f"Skipped {n_mismatch} keys due to a ds mismatch between cell1 and cell2.")

        if rows:
            self.insert(rows, skip_duplicates=True)


# ===========================================================================
# Cross-schema variants
# ===========================================================================
# The templates above assume both cells live in the *same* schema (single
# ``tab_skel`` / ``tab_mesh``).  The "Cross" variants below support
# directional pairs where cell1 comes from one schema and cell2 from another
# (e.g. postsynaptic cells in the local schema, presynaptic cells from a
# different layer).
#
# Convention:  cell1 = local schema  ("target")
#              cell2 = other schema  ("partner / presynaptic")
# ===========================================================================


# ---------------------------------------------------------------------------
# Cross-schema base
# ---------------------------------------------------------------------------

class _CrossContactSitesBase(_ContactSitesBase):
    """
    Base for cross-schema contact tables where cell1 and cell2 come from
    different schemas (e.g. postsynaptic and presynaptic layers).

    Pairs are directional: cell1 is always from the *local* schema
    (``tab_skel1``), cell2 from the *other* schema (``tab_skel2``).
    """

    @property
    @abstractmethod
    def tab_skel1(self):
        pass

    @property
    @abstractmethod
    def tab_skel2(self):
        pass

    # Satisfy the base-class abstract ``tab_skel``; default to local table.
    @property
    def tab_skel(self):
        return self.tab_skel1

    # -- projections use separate tables for each side -------------------
    # `skel_kws_id` is a per-schema Lookup ID with no cross-schema meaning
    # (schema A's `skel_kws_id=1` isn't schema B's `skel_kws_id=1`), so both
    # sides are kept under distinct suffixed names. `ds` is treated as
    # meaning the same thing across schemas (bc_schema is a subset of the
    # same physical dataset as the local schema) -- kept unrenamed on side 1
    # and exposed as `ds2` on side 2 purely so the join below doesn't
    # collide, then constrained equal explicitly.

    def _tab_skel1(self):
        return self.tab_skel1.proj(
            cell1="cell", skel_file1="skel_file", skel_kws_id1="skel_kws_id",
        )

    def _tab_skel2(self):
        return self.tab_skel2.proj(
            cell2="cell", skel_file2="skel_file", skel_kws_id2="skel_kws_id",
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
            return (self._tab_skel1() * self._tab_skel2()).proj() & "ds = ds2"
        except (AttributeError, TypeError):
            pass

    # -- _collect_entries: cell is always cell1 (local schema) -----------

    def _collect_entries(self, cell, restriction=None):
        """Directional variant: *cell* is always cell1 (local schema).

        Partners are always cell2 (other schema).
        """
        # `self`'s cell1/cell2 come from the flat (lineage-less)
        # cross-schema tables, so joining them via `*` against
        # `_tab_skel1()`/`_tab_skel2()` (whose namesake attributes carry
        # real FK lineage) raises a DataJoint v2 "different lineages"
        # error. Fetch base rows and skeleton files separately (plain
        # dict-based restrictions only) and merge by cell1/cell2 in Python.
        base = self & {"cell1": cell} & "n_sites > 0"
        if restriction is not None:
            base = base & restriction

        rows = base.to_dicts()

        entries = []
        target_skel_file = None

        if not rows:
            return target_skel_file, entries

        cell1s = {r["cell1"] for r in rows}
        cell2s = {r["cell2"] for r in rows}
        skel1_by_cell = {
            r["cell1"]: r["skel_file1"]
            for r in (self._tab_skel1() & [{"cell1": c} for c in cell1s]).to_dicts()
        }
        skel2_by_cell = {
            r["cell2"]: r["skel_file2"]
            for r in (self._tab_skel2() & [{"cell2": c} for c in cell2s]).to_dicts()
        }

        for r in rows:
            if len(r["centers"]) == 0:
                continue
            skel_file1 = skel1_by_cell.get(r["cell1"])
            skel_file2 = skel2_by_cell.get(r["cell2"])
            if skel_file1 is None or skel_file2 is None:
                continue
            if target_skel_file is None:
                target_skel_file = skel_file1
            entries.append(dict(
                partner=r["cell2"],
                partner_skel_file=skel_file2,
                centers=r["centers"],
                areas=r["areas"],
                total_area=r["total_area"],
            ))

        return target_skel_file, entries


# ---------------------------------------------------------------------------
# Cross-schema approximate (skeleton-only) template
# ---------------------------------------------------------------------------

class CrossContactSitesApproxTemplate(_CrossContactSitesBase, ContactSitesApproxTemplate):
    """
    Cross-schema skeleton-based (approximate) contact sites.

    Like :class:`ContactSitesApproxTemplate` but cell1 and cell2 come from
    different schemas.  Provide ``tab_skel1`` (local) and ``tab_skel2``
    (other schema) instead of a single ``tab_skel``.
    """

    @property
    def definition(self):
        return f"""
        cell1 : int64
        cell2 : int64
        skel_kws_id1 : int8
        skel_kws_id2 : int8
        ds : int8
        ---
        n_seeds     : int32           # contact seeds found from skeleton pair
        n_sites     : int32           # contact sites after approximation
        total_area  : float32         # total contact area (µm²)
        centers     : <blob>      # (N, 3) contact site centres in nm
        areas       : <blob>      # (N,) contact site areas in µm²
        """


# ---------------------------------------------------------------------------
# Cross-schema mesh-based template
# ---------------------------------------------------------------------------

class CrossContactSitesMeshTemplate(_CrossContactSitesBase, ContactSitesMeshTemplate):
    """
    Cross-schema mesh-based contact sites.

    Like :class:`ContactSitesMeshTemplate` but cell1 and cell2 come from
    different schemas.  Provide ``tab_skel1`` / ``tab_skel2`` and
    ``tab_mesh1`` / ``tab_mesh2`` instead of single ``tab_skel`` / ``tab_mesh``.
    """

    @property
    @abstractmethod
    def tab_mesh1(self):
        pass

    @property
    @abstractmethod
    def tab_mesh2(self):
        pass

    # Satisfy the base-class abstract ``tab_mesh``.
    @property
    def tab_mesh(self):
        return self.tab_mesh1

    def _tab_mesh1(self):
        return self.tab_mesh1.proj(cell1="cell", mesh_file1="mesh_file")

    def _tab_mesh2(self):
        return self.tab_mesh2.proj(cell2="cell", mesh_file2="mesh_file")

    @property
    def definition(self):
        return f"""
        cell1 : int64
        cell2 : int64
        skel_kws_id1 : int8
        skel_kws_id2 : int8
        ds : int8
        ---
        n_seeds     : int32           # contact seeds found from skeleton pair
        n_sites_raw : int32           # contact sites before quality filtering
        n_sites     : int32           # contact sites after quality filtering
        total_area  : float32         # total contact area across filtered sites (µm²)
        centers     : <blob>      # (N, 3) contact site centres in nm  (filtered)
        areas       : <blob>      # (N,) contact site areas in nm²  (filtered)
        """
