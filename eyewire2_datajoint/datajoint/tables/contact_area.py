import copy
from abc import abstractmethod

import datajoint as dj
from matplotlib import colors as mcolors
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from matplotlib import colormaps

from eyewire2_datajoint.utils.io import load_mesh

_NG_LINK_PREFIX = (
    "https://spelunker.cave-explorer.org/#!"
    "middleauth+https://global.daf-apis.com/nglstate/api/v1/"
)


# ---------------------------------------------------------------------------
# Neuroglancer state helpers (module-level, private)
# ---------------------------------------------------------------------------

def _build_cells_layer(state_template, cell_ids, cell_colors, layer_name):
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
    layer["visible"] = True
    return layer


def _build_annotations_layer(centers_nm, descriptions, voxel_size_nm, layer_name):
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
        "visible": True,
    }


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class _ContactSitesBase(dj.Computed):
    database = ""

    # Subclasses set this to convert stored `areas` to µm² for plotting.
    # ContactSitesApproxTemplate: areas already in µm² → factor = 1.0
    # ContactSitesMeshTemplate:   areas in nm²          → factor = 1e-6
    _area_to_um2: float = 1.0

    # CAVE client for neuroglancer state upload (set in the schema).
    _client = None

    # Neuroglancer template state ID and voxel size.
    _ng_state_id: int = 6631492699553792
    _voxel_size_nm: np.ndarray = np.array([16, 16, 40])

    @property
    @abstractmethod
    def tab_skel(self):
        pass

    def _tab_skel1(self):
        return self.tab_skel.proj(cell1="cell", skel_kws_id1="skel_kws_id", skel_file1="skel_file")

    def _tab_skel2(self):
        return self.tab_skel.proj(cell2="cell", skel_kws_id2="skel_kws_id", skel_file2="skel_file")

    @property
    def key_source(self):
        try:
            return (self._tab_skel1() * self._tab_skel2()).proj() & "cell1 < cell2"
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def _load_skel(path):
        """Load skeleton in µm (required by sk.pair functions)."""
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
        joined = self._tab_skel1() * self._tab_skel2() * self
        if restriction is not None:
            joined = joined & restriction

        entries = []
        target_skel_file = None

        rows_as1 = (joined & {"cell1": cell}).fetch(
            "cell2", "skel_file1", "skel_file2", "centers", "areas", "total_area",
            as_dict=True,
        )
        for r in rows_as1:
            if target_skel_file is None:
                target_skel_file = r["skel_file1"]
            entries.append(dict(
                partner=r["cell2"],
                partner_skel_file=r["skel_file2"],
                centers=r["centers"],
                areas=r["areas"],
                total_area=r["total_area"],
            ))

        rows_as2 = (joined & {"cell2": cell}).fetch(
            "cell1", "skel_file1", "skel_file2", "centers", "areas", "total_area",
            as_dict=True,
        )
        for r in rows_as2:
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

    def plot1(self, key=None):
        """Plot the two skeletons and their pairwise contact sites."""
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        skel_file1, skel_file2 = (self._tab_skel1() * self._tab_skel2() & key).fetch1(
            "skel_file1", "skel_file2"
        )
        skel1 = self._load_skel(skel_file1)
        skel2 = self._load_skel(skel_file2)

        centers_nm, areas = (self & key).fetch1("centers", "areas")
        areas_um2 = areas * self._area_to_um2

        fig, axs = plt.subplots(1, 2, figsize=(14, 6))

        for plane, ax in zip(("xy", "xz"), axs):
            sk.plot.projection(ax=ax, skel=skel1, plane=plane, draw_skel=True, circle_alpha=0.0)
            sk.plot.projection(ax=ax, skel=skel2, plane=plane, draw_skel=True, circle_alpha=0.0)
            self._scatter_sites(ax, centers_nm, areas_um2, plane,
                                color="tab:orange", label="contact sites")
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

    def plot_contacts_to_cell(self, cell, restriction=None):
        """
        Plot all partner cells that have contact sites with `cell`.

        The target cell is drawn in black; each partner gets a distinct colour.
        Contact-site scatter points are coloured to match their partner and sized
        proportionally to area.

        Parameters
        ----------
        cell : int
            Primary key value of the target cell.
        restriction : dict | str | None
            Optional extra DataJoint restriction applied before querying
            (e.g. ``{"skel_kws_id1": 1, "skel_kws_id2": 1}``).
        """
        target_skel_file, entries = self._collect_entries(cell, restriction)

        if not entries:
            print(f"No contact sites found for cell {cell}.")
            return None, None

        target_skel = self._load_skel(target_skel_file)

        cmap = colormaps.get_cmap("tab10")
        colors = [cmap(i % 10) for i in range(len(entries))]

        fig, axs = plt.subplots(1, 2, figsize=(14, 6))

        for plane, ax in zip(("xy", "xz"), axs):
            sk.plot.projection(
                ax=ax, skel=target_skel, plane=plane,
                draw_skel=True, circle_alpha=0.0,
                skel_color="black",
            )

            for entry, color in zip(entries, colors):
                partner_skel = self._load_skel(entry["partner_skel_file"])
                sk.plot.projection(
                    ax=ax, skel=partner_skel, plane=plane,
                    draw_skel=True, circle_alpha=0.0,
                    skel_color=color,
                )
                areas_um2 = entry["areas"] * self._area_to_um2
                self._scatter_sites(ax, entry["centers"], areas_um2, plane, color=color)

            ax.set_aspect("equal", "box")
            ax.set_xlabel(f"{plane[0]} (µm)")
            ax.set_ylabel(f"{plane[1]} (µm)")

        handles = []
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
        axs[0].legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.8)
        axs[0].set_title(f"XY — {len(entries)} partner(s)")
        axs[1].set_title("XZ")
        fig.suptitle(f"Contacts to cell {cell}", fontsize=11)
        plt.tight_layout()
        plt.show()
        return fig, axs

    def neuroglancer_contacts_to_cell(self, cell, restriction=None):
        """
        Build and upload a neuroglancer state showing `cell` and all partner cells
        that have recorded contact sites with it.

        The target cell is shown in gray; each partner cell gets a distinct tab10
        colour. All contact-site centres are shown as a point-annotation layer.

        Requires ``_client`` to be set on the concrete table class.

        Parameters
        ----------
        cell : int
            Primary key value of the target cell.
        restriction : dict | str | None
            Optional extra DataJoint restriction (same as in plot_contacts_to_cell).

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

        # --- Assign colours -------------------------------------------
        cmap = colormaps.get_cmap("tab10")
        partner_hex_colors = [
            mcolors.to_hex(cmap(i % 10)) for i in range(len(entries))
        ]
        target_hex_color = "#808080"

        all_cell_ids = [cell] + [e["partner"] for e in entries]
        all_hex_colors = [target_hex_color] + partner_hex_colors

        # --- Build state ----------------------------------------------
        state = self._client.state.get_state_json(self._ng_state_id)

        cells_layer = _build_cells_layer(
            state_template=state,
            cell_ids=all_cell_ids,
            cell_colors=all_hex_colors,
            layer_name=f"cell {cell} + contacts",
        )
        state["layers"].append(cells_layer)

        # Collect all contact-site centres and per-site descriptions
        all_centers_nm = []
        all_descriptions = []
        for entry in entries:
            areas_um2 = entry["areas"] * self._area_to_um2
            for pos, area in zip(entry["centers"], areas_um2):
                all_centers_nm.append(pos)
                all_descriptions.append(
                    f"partner: {entry['partner']} | {area:.3f} µm²"
                )

        ann_layer = _build_annotations_layer(
            centers_nm=np.array(all_centers_nm),
            descriptions=all_descriptions,
            voxel_size_nm=self._voxel_size_nm,
            layer_name="contact sites",
        )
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
        -> self._tab_skel1()
        -> self._tab_skel2()
        ---
        n_seeds     : int           # contact seeds found from skeleton pair
        n_sites     : int           # contact sites after approximation
        total_area  : float         # total contact area (µm²)
        centers     : longblob      # (N, 3) contact site centres in nm
        areas       : longblob      # (N,) contact site areas in µm²
        """

    def make(self, key):
        skel_file1, skel_file2 = (self._tab_skel1() * self._tab_skel2() & key).fetch1(
            "skel_file1", "skel_file2"
        )
        skel1 = self._load_skel(skel_file1)  # µm
        skel2 = self._load_skel(skel_file2)  # µm

        seeds = sk.pair.find_contact_seeds(skel1, skel2)
        if len(seeds.pos) == 0:
            return

        approx = sk.pair.approximate_contact_sites(
            skel1, skel2,
            seeds=seeds,
            tol_nm=self._tol_nm,
            area_unit="um^2",
        )

        if len(approx.area_A) == 0:
            return

        # approx.center is in µm → convert to nm for storage
        centers_nm = approx.center * 1e3

        self.insert1(dict(
            **key,
            n_seeds=len(seeds.pos),
            n_sites=len(approx.area_A),
            total_area=float(approx.area_A.sum()),
            centers=centers_nm.astype(np.float32),
            areas=approx.area_A.astype(np.float32),
        ))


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
        -> self._tab_skel1()
        -> self._tab_skel2()
        ---
        n_seeds     : int           # contact seeds found from skeleton pair
        n_sites_raw : int           # contact sites before quality filtering
        n_sites     : int           # contact sites after quality filtering
        total_area  : float         # total contact area across filtered sites (µm²)
        centers     : longblob      # (N, 3) contact site centres in nm  (filtered)
        areas       : longblob      # (N,) contact site areas in nm²  (filtered)
        """

    def _filter_params(self):
        return dict(
            aspect_max=self._aspect_max,
            roundness_min=self._roundness_min,
            normal_opposition_max=self._normal_opposition_max,
            faces_min=self._faces_min,
            normal_dispersion_max=self._normal_dispersion_max,
        )

    def make(self, key):
        skel_file1, skel_file2 = (self._tab_skel1() * self._tab_skel2() & key).fetch1(
            "skel_file1", "skel_file2"
        )
        mesh_file1, mesh_file2 = (self._tab_mesh1() * self._tab_mesh2() & key).fetch1(
            "mesh_file1", "mesh_file2"
        )

        skel1 = self._load_skel(skel_file1)  # µm
        skel2 = self._load_skel(skel_file2)  # µm

        seeds = sk.pair.find_contact_seeds(skel1, skel2)
        if len(seeds.pos) == 0:
            return

        mesh1 = load_mesh(mesh_file1)
        mesh2 = load_mesh(mesh_file2)

        # sk.pair.map_contact_sites expects seed positions in nm
        sites = sk.pair.map_contact_sites(mesh1, mesh2, seeds.pos * 1e3)
        n_sites_raw = len(sites.area_A)

        if n_sites_raw == 0:
            return

        sites_with_stats = sk.pair.compute_contact_stats(mesh1, mesh2, sites)

        filter_params = self._filter_params()
        if any(v is not None for v in filter_params.values()):
            sites_filtered = sk.pair.filter_contact_sites(sites_with_stats, **filter_params)
        else:
            sites_filtered = sites_with_stats

        n_sites = len(sites_filtered.area_A)
        if n_sites == 0:
            return

        # seeds_A: mesh-mapped site positions in nm
        centers_nm = sites_filtered.seeds_A  # (N, 3), nm

        self.insert1(dict(
            **key,
            n_seeds=len(seeds.pos),
            n_sites_raw=n_sites_raw,
            n_sites=n_sites,
            total_area=float(sites_filtered.area_A.sum() * 1e-6),
            centers=centers_nm.astype(np.float32),
            areas=sites_filtered.area_A.astype(np.float32),
        ))
