"""
Contact ↔ Ribbon association table.

For every contact site stored in a cross-schema contact table
(:class:`CrossContactSitesMeshTemplate` or
:class:`CrossContactSitesApproxTemplate`), find the closest ribbon synapse
from a :class:`RibbonTemplate` table within a configurable Euclidean
distance threshold (``_max_ribbon_dist``, in µm).
"""

from abc import abstractmethod

import datajoint as dj
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from scipy.spatial.distance import cdist

from eyewire2_datajoint.datajoint.tables.contact_area import (
    _build_cells_layer,
    _build_annotations_layer,
    _NG_LINK_PREFIX, plot_contact_stats,
)
from eyewire2_datajoint.utils.color import build_pair_colors


class ContactRibbonTemplate(dj.Computed):
    """
    Closest ribbon for each contact site (within ``_max_ribbon_dist`` µm).

    Class attributes
    ----------------
    _max_ribbon_dist : float
        Maximum allowed Euclidean distance (µm) between a contact-site
        centre and the nearest ribbon centroid.  Contacts whose nearest
        ribbon is farther away are still stored with ``rb_id = -1`` and
        ``dist_um = -1`` so that the table stays in sync with
        ``tab_contact``.
    _ribbon_file : str
        Path to ribbon file.
        Among others, it has columns: 'rb_id', 'size', 'centroid_x', 'centroid_y', 'centroid_z'
    _ribbon_cell_file : str
        Path to ribbon-to-cell mapping file.
        After reset_index, the columns are: 'rb_id', 'ew', 'cell'

    """

    database = ""

    # -- class attribute (override in concrete subclass) --------------------
    _max_ribbon_dist: float = 5.0  # µm
    _ribbon_file: str | None = None  # Path to ribbon file
    _ribbon_cell_file: str | None = None  # Path to ribbon to cell mapping file
    _voxel_size: np.ndarray = np.array([16, 16, 40])  # nm per voxel

    # -- abstract table links -----------------------------------------------

    @property
    @abstractmethod
    def tab_contact(self):
        """Cross-schema contact-sites table."""

    # -- definition ----------------------------------------------------------
    @property
    def definition(self):
        return f"""
        -> self.tab_contact
        ---
        num_ribbons : int32
        ribbon_sites : <blob>     # (N, 1) distance between ribbon centre and contact in nm
        ribbon_distances_nm  : <blob>      # (N, 1) distance between ribbon centre and contact in nm
        ribbon_xyz_centers_nm : <blob>      # (N, 3) closest ribbons contact site centres in nm, NaN if no match
        """

    @property
    def key_source(self):
        try:
            return self.tab_contact.proj()
        except (AttributeError, TypeError):
            pass

    def populate(
            self,
            *restrictions,
            suppress_errors=False,
            return_exception_objects=False,
            reserve_jobs=False,
            max_calls=None,
            display_progress=False,
            processes=1,
            make_kwargs=None,
    ):
        if make_kwargs is None:
            make_kwargs = dict()

        print(f"Loading {self._ribbon_file} ...")
        df_ribbons = pd.read_pickle(self._ribbon_file).astype(dtype={
            'rb_id': int, 'centroid_x': int, 'centroid_y': int, 'centroid_z': int})

        print(f"Loading {self._ribbon_cell_file} ...")
        df_cells = pd.read_pickle(self._ribbon_cell_file).reset_index().astype(
            dtype={'rb_id': int, 'cell': str})

        print(f"Building df_mapping ...")
        df_mapping = df_cells.merge(df_ribbons, on='rb_id', how='left').set_index('cell')

        make_kwargs['df_mapping'] = df_mapping

        super().populate(
            *restrictions,
            suppress_errors=suppress_errors,
            return_exception_objects=return_exception_objects,
            reserve_jobs=reserve_jobs,
            max_calls=max_calls,
            display_progress=display_progress,
            processes=processes,
            make_kwargs=make_kwargs,
        )

    def make(self, key, df_mapping: pd.DataFrame):
        """Find the closest ribbon(s) for every contact-site centre.

        Parameters
        ----------
        key : dict
            Primary key of the contact row.
        df_mapping : pd.DataFrame
            DataFrame mapping cell-IDs to ribbons.
        """
        # Fetch the contact-site centres (N, 3) in **nm**.
        centers, areas = (self.tab_contact & key).fetch1('centers', 'areas')
        centers = np.atleast_2d(np.asarray(centers, dtype=np.float64))

        n_sites = len(centers)
        max_dist_nm = self._max_ribbon_dist * 1e3  # µm → nm

        bc_cell = str(key['cell2'])
        try:
            cell_ribbon_centers_nm = df_mapping.loc[bc_cell, [
                'centroid_x', 'centroid_y', 'centroid_z']].values.astype(np.float64) * self._voxel_size
        except KeyError as e:
            print(f"Failed with {e}, did not find cell in mapping. Ignoring.")
            cell_ribbon_centers_nm = np.empty((0, 3), dtype=np.float64)

        # (N_sites, M_ribbons) pairwise Euclidean distances – one call
        dist_matrix = cdist(centers, cell_ribbon_centers_nm)

        # Per-site: count of ribbons within threshold
        within_mask = dist_matrix <= max_dist_nm  # (N_sites, M_ribbons)
        ribbon_sites = within_mask.sum(axis=1).astype(np.int32)  # (N_sites,)

        # Collect matched ribbon centres and distances across all sites
        all_centers = []
        all_dists = []
        for i in range(n_sites):
            idx = np.where(within_mask[i])[0]
            if len(idx) == 0:
                continue
            d = dist_matrix[i, idx]
            order = np.argsort(d)
            all_dists.append(d[order])
            all_centers.append(cell_ribbon_centers_nm[idx[order]])

        if all_dists:
            matched_dists = np.concatenate(all_dists).astype(np.float32)
            matched_centers = np.vstack(all_centers).astype(np.float32)
        else:
            matched_dists = np.empty((0,), dtype=np.float32)
            matched_centers = np.empty((0, 3), dtype=np.float32)

        self.insert1(dict(
            **key,
            num_ribbons=int(matched_dists.shape[0]),
            ribbon_sites=ribbon_sites,
            ribbon_distances_nm=matched_dists,
            ribbon_xyz_centers_nm=matched_centers,
        ))

    # ------------------------------------------------------------------
    # Neuroglancer helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_ribbon_lines_layer(
            contact_centers_nm, ribbon_sites, ribbon_centers_nm,
            voxel_size_nm, layer_name, color="#ff4444",
    ):
        """Build a neuroglancer *line*-annotation layer connecting each
        contact-site centre to its closest ribbon (if one was matched).

        Parameters
        ----------
        contact_centers_nm : np.ndarray, shape (N, 3)
        ribbon_sites : np.ndarray, shape (N,)
            Number of ribbons matched for each contact site.
        ribbon_centers_nm : np.ndarray, shape (M, 3)
            Flat/stacked ribbon centres (grouped by site, sorted by distance).
        voxel_size_nm : array-like, shape (3,)
        layer_name : str
        color : str
            Hex colour for the annotation lines.
        """
        voxel_size = np.asarray(voxel_size_nm, dtype=float)
        offsets = np.concatenate([[0], np.cumsum(ribbon_sites)])

        annotations = []
        ann_id = 0
        for i, n_rb in enumerate(ribbon_sites):
            if n_rb == 0:
                continue
            contact_vox = contact_centers_nm[i] / voxel_size
            ribbon_vox = ribbon_centers_nm[offsets[i]] / voxel_size  # closest
            dist_nm = np.linalg.norm(
                contact_centers_nm[i] - ribbon_centers_nm[offsets[i]]
            )
            annotations.append({
                "id": str(ann_id),
                "type": "line",
                "pointA": [float(contact_vox[0]), float(contact_vox[1]), float(contact_vox[2])],
                "pointB": [float(ribbon_vox[0]), float(ribbon_vox[1]), float(ribbon_vox[2])],
                "description": f"site {i} → ribbon ({dist_nm:.0f} nm)",
            })
            ann_id += 1

        return {
            "type": "annotation",
            "name": layer_name,
            "source": "local://annotations",
            "annotationColor": color,
            "annotations": annotations,
            "visible": True,
        }

    # ------------------------------------------------------------------
    # Neuroglancer visualisation
    # ------------------------------------------------------------------

    def neuroglancer_contacts_to_cell(self, cell, restriction=None, show_contacts=False, groups=None, palette=None):
        """
        Build and upload a neuroglancer state showing *cell* and all partner
        cells that have recorded contact sites, with line annotations
        connecting each contact centre to its closest ribbon synapse.

        Behaves identically to
        :meth:`~contact_area._ContactSitesBase.neuroglancer_contacts_to_cell`
        (target cell in gray, partners coloured by angle or group, contact
        point annotations per partner), plus an additional layer of *line*
        annotations (one per contact site that has a ribbon match) drawn from
        the contact centre to the nearest ribbon centroid.

        Parameters
        ----------
        cell : int
            Primary key value of the target cell (cell1).
        restriction : dict | str | None
            Optional extra DataJoint restriction.
        groups : dict[int, str] | None
            Optional mapping of partner cell IDs to group names.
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
        tab = self.tab_contact

        if tab._client is None:
            raise RuntimeError(
                f"{type(self).__name__}: tab_contact._client is not set. "
                "Assign a CAVEclient instance to the class attribute `_client`."
            )

        # -- Fetch contact + ribbon data in one pass --------------------
        base = (self * tab & {"cell1": cell} & "n_sites > 0")
        if restriction is not None:
            base = base & restriction

        # `base`'s cell1/cell2 come from the flat (lineage-less)
        # cross-schema tables, so joining them via `*` against
        # `_tab_skel1()`/`_tab_skel2()` (whose namesake attributes carry
        # real FK lineage) raises a DataJoint v2 "different lineages"
        # error. Fetch base rows and skeleton files separately (plain
        # dict-based restrictions only) and merge by cell1/cell2 in Python.
        rows = base.to_dicts()

        if not rows:
            print(f"No contact sites found for cell {cell}.")
            return None

        cell1s = {r["cell1"] for r in rows}
        cell2s = {r["cell2"] for r in rows}
        skel1_by_cell = {
            r["cell1"]: r["skel_file1"]
            for r in (tab()._tab_skel1() & [{"cell1": c} for c in cell1s]).to_dicts()
        }
        skel2_by_cell = {
            r["cell2"]: r["skel_file2"]
            for r in (tab()._tab_skel2() & [{"cell2": c} for c in cell2s]).to_dicts()
        }
        for r in rows:
            r["skel_file1"] = skel1_by_cell.get(r["cell1"])
            r["skel_file2"] = skel2_by_cell.get(r["cell2"])
        rows = [r for r in rows if r["skel_file1"] is not None and r["skel_file2"] is not None]

        if not rows:
            print(f"No contact sites found for cell {cell}.")
            return None

        entries = []
        target_skel_file = None
        for r in rows:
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
                ribbon_sites=r["ribbon_sites"],
                ribbon_xyz_centers_nm=r["ribbon_xyz_centers_nm"],
            ))

        if not entries:
            print(f"No contact sites found for cell {cell}.")
            return None

        # -- Filter to ribbon-matched partners when contacts hidden -----
        if not show_contacts:
            entries = [
                e for e in entries
                if np.asarray(e["ribbon_sites"]).sum() > 0
            ]
            if not entries:
                print(f"No ribbon-matched contact sites found for cell {cell}.")
                return None

        # -- Colours ----------------------------------------------------
        target_hex_color = "#E8E8E8"
        voxel_size_nm = tab._voxel_size_nm

        if groups is not None:
            _, entry_hex, grouped, group_hex = build_pair_colors(
                entries, groups=groups,
            )
            if palette is not None and group_hex is not None:
                group_hex.update({
                    k: (v if isinstance(v, str) else mcolors.to_hex(v))
                    for k, v in palette.items()
                })
        else:
            target_skel = tab._load_skel(target_skel_file)
            partner_skels = [tab._load_skel(e["partner_skel_file"])
                             for e in entries]
            target_soma_xy = target_skel.soma.center[:2]
            partner_soma_xys = np.array(
                [s.soma.center[:2] for s in partner_skels]
            )
            _, entry_hex, grouped, group_hex = build_pair_colors(
                entries,
                target_soma_xy=target_soma_xy,
                partner_soma_xys=partner_soma_xys,
            )

        # -- Build state ------------------------------------------------
        state = tab._client.state.get_state_json(tab._ng_state_id)

        # Target cell layer
        target_layer = _build_cells_layer(
            state_template=state,
            cell_ids=[cell],
            cell_colors=[target_hex_color],
            layer_name="Target",
        )
        state["layers"].append(target_layer)

        if grouped is not None:
            # ---- Grouped mode ----------------------------------------
            for gname, g_entries in grouped.items():
                hex_color = group_hex[gname]
                area_to_um2 = tab._area_to_um2

                # Segmentation layer
                g_cell_ids = [e["partner"] for e in g_entries]
                seg_layer = _build_cells_layer(
                    state_template=state,
                    cell_ids=g_cell_ids,
                    cell_colors=[hex_color] * len(g_cell_ids),
                    layer_name=gname,
                    visible=False,
                )
                state["layers"].append(seg_layer)

                # Contact point annotations
                if show_contacts:
                    all_centers = []
                    all_descriptions = []
                    for e in g_entries:
                        areas_um2 = e["areas"] * area_to_um2
                        all_centers.append(np.asarray(e["centers"]))
                        all_descriptions.extend(
                            f"partner: {e['partner']} | {a:.3f} µm²"
                            for a in areas_um2
                        )
                    all_centers = np.vstack(all_centers)

                    ann_layer = _build_annotations_layer(
                        centers_nm=all_centers,
                        descriptions=all_descriptions,
                        voxel_size_nm=voxel_size_nm,
                        layer_name=f"a{gname}",
                        visible=False,
                    )
                    ann_layer["annotationColor"] = hex_color
                    state["layers"].append(ann_layer)

                # Ribbon-line annotations – single layer per group
                g_contact_centers = []
                g_ribbon_sites = []
                g_ribbon_centers = []
                for e in g_entries:
                    g_contact_centers.append(np.asarray(e["centers"]))
                    g_ribbon_sites.append(e["ribbon_sites"])
                    rc = np.asarray(e["ribbon_xyz_centers_nm"])
                    if rc.size > 0:
                        g_ribbon_centers.append(rc)

                lines_layer = self._build_ribbon_lines_layer(
                    contact_centers_nm=np.vstack(g_contact_centers),
                    ribbon_sites=np.concatenate(g_ribbon_sites),
                    ribbon_centers_nm=(
                        np.vstack(g_ribbon_centers)
                        if g_ribbon_centers
                        else np.empty((0, 3), dtype=np.float32)
                    ),
                    voxel_size_nm=voxel_size_nm,
                    layer_name=f"r{gname}",
                    color=hex_color,
                )
                state["layers"].append(lines_layer)

        else:
            # ---- Per-partner mode ------------------------------------
            for i, (entry, hex_color) in enumerate(zip(entries, entry_hex)):
                area_to_um2 = tab._area_to_um2

                # Segmentation layer
                partner_layer = _build_cells_layer(
                    state_template=state,
                    cell_ids=[entry["partner"]],
                    cell_colors=[hex_color],
                    layer_name=f"C{i}",
                    visible=False,
                )
                state["layers"].append(partner_layer)

                # Contact point annotations
                areas_um2 = entry["areas"] * area_to_um2
                descriptions = [
                    f"partner: {entry['partner']} | {a:.3f} µm²"
                    for a in areas_um2
                ]
                ann_layer = _build_annotations_layer(
                    centers_nm=np.asarray(entry["centers"]),
                    descriptions=descriptions,
                    voxel_size_nm=voxel_size_nm,
                    layer_name=f"aC{i}",
                )
                ann_layer["annotationColor"] = hex_color
                state["layers"].append(ann_layer)

                # Ribbon-line annotations
                lines_layer = self._build_ribbon_lines_layer(
                    contact_centers_nm=np.asarray(entry["centers"]),
                    ribbon_sites=entry["ribbon_sites"],
                    ribbon_centers_nm=np.asarray(entry["ribbon_xyz_centers_nm"]),
                    voxel_size_nm=voxel_size_nm,
                    layer_name=f"rC{i}",
                    color=hex_color,
                )
                state["layers"].append(lines_layer)

        # -- Upload and return link ------------------------------------
        new_id = tab._client.state.upload_state_json(state)
        link = f"{_NG_LINK_PREFIX}{new_id}"
        print(link)
        return link

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_contact_stats_to_cell(self, cell, groups, group_order=None, restriction=None, palette=None, distance_bins=10):
        """
        Create a two-panel figure for ribbon-matched contact sites.

        **Left axis** – seaborn countplot: number of ribbon-matched contact
        sites per group.

        **Right axis** – seaborn histplot: ribbon-matched contact sites
        binned by Euclidean distance to the target-cell soma, coloured
        (``hue``) by group.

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
            Color Palette

        Returns
        -------
        tuple[matplotlib.axes.Axes, matplotlib.axes.Axes]
            ``(ax_count, ax_dist)`` – the two axes objects.
        """
        import matplotlib.pyplot as plt
        import seaborn as sns

        tab = self.tab_contact

        # -- Fetch contact + ribbon data --------------------------------
        base = (self * tab & {"cell1": cell} & "n_sites > 0")
        if restriction is not None:
            base = base & restriction

        # `base`'s cell1 comes from the flat (lineage-less) cross-schema
        # tables, so joining it via `*` against `_tab_skel1()` (whose
        # namesake attribute carries real FK lineage) raises a DataJoint v2
        # "different lineages" error. Fetch base rows and skeleton files
        # separately (plain dict-based restriction only) and merge by
        # cell1 in Python.
        rows = base.to_dicts()

        if not rows:
            print(f"No contact sites found for cell {cell}.")
            return None

        cell1s = {r["cell1"] for r in rows}
        skel1_by_cell = {
            r["cell1"]: r["skel_file1"]
            for r in (tab()._tab_skel1() & [{"cell1": c} for c in cell1s]).to_dicts()
        }
        for r in rows:
            r["skel_file1"] = skel1_by_cell.get(r["cell1"])
        rows = [r for r in rows if r["skel_file1"] is not None]

        if not rows:
            print(f"No contact sites found for cell {cell}.")
            return None

        # -- Load target soma position (µm → nm) -----------------------
        target_skel_file = rows[0]["skel_file1"]
        target_skel = tab._load_skel(target_skel_file)
        target_skel.convert_unit(target_unit="nm")
        center_nm = np.median(target_skel.nodes, axis=0)[:2]

        # -- Build entries -----------------------------------------------
        entries = []
        for r in rows:
            if len(r["centers"]) == 0:
                continue
            entries.append(dict(
                partner=r["cell2"],
                centers=r["centers"],
                ribbon_sites=r["ribbon_sites"],
            ))

        if not entries:
            print(f"No contact sites found for cell {cell}.")
            return None

        # -- Assign groups, count ribbon contacts, compute distances ----
        # Each observation = one contact site with ≥1 matched ribbon.
        records = []

        for entry in entries:
            gname = groups.get(entry["partner"], "other")
            centers = np.atleast_2d(np.asarray(entry["centers"], dtype=np.float64))
            ribbon_sites = np.asarray(entry["ribbon_sites"])
            for idx in np.where(ribbon_sites > 0)[0]:
                dist_um = float(np.linalg.norm(centers[idx, :2] - center_nm)) / 1e3
                records.append({"group": gname, "dist_to_soma_um": dist_um})

        if not records:
            print(f"No ribbon-matched contact sites found for cell {cell}.")
            return None

        df = pd.DataFrame(records)

         # Preserve group insertion order for the x-axis
        if group_order is None:
            group_order = list(dict.fromkeys(
                groups.get(e["partner"], "other") for e in entries
            ))
        else:
            group_order = [g for g in group_order if g in groups.values()]

        # -- Colour palette (consistent with build_pair_colors) ---------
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
