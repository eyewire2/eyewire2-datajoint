import copy
import os
import warnings
from abc import abstractmethod

import bulb_detection as bd
import datajoint as dj
import numpy as np
import pandas as pd
import pywarper
import skeliner as sk
from matplotlib import pyplot as plt
from pywarper.unwarper import unwarp_nodes, unwarp_skeleton

from eyewire2_datajoint.paths import get_data_dir
from eyewire2_datajoint.utils import load_mesh, load_skel
from eyewire2_datajoint.utils.postprocess import calibrate_radii

# Same neuroglancer link convention as _ContactSitesBase in contact_area.py.
_NG_LINK_PREFIX = (
    "https://spelunker.cave-explorer.org/#!"
    "middleauth+https://global.daf-apis.com/nglstate/api/v1/"
)


def _local_annotation_source(voxelsize_m: np.ndarray) -> dict:
    """A `local://annotations` source with an explicit outputDimensions
    transform, for annotation layers whose points are given in raw voxel
    coordinates. This is what an annotation layer's `source` must be --
    cloning a segmentation layer's `graphene://` source instead (an earlier
    bug here) silently produces a state with no visible annotations."""
    return {
        'url': 'local://annotations',
        'transform': {
            'outputDimensions': {
                'x': [float(voxelsize_m[0]), 'm'],
                'y': [float(voxelsize_m[1]), 'm'],
                'z': [float(voxelsize_m[2]), 'm'],
            }
        }
    }


def _load_surface_mapping(tab_skel_final, key) -> tuple[dict, dict]:
    """Fetch the pywarper surface mapping + warp kwargs used to flatten this
    cell's skeleton, via tab_skel_final's own tab_warper/tab_surface foreign
    keys -- the same chain SkelFinalTemplate.make_compute uses for the
    forward warp. Needed to convert skeleton/annotation coordinates (stored
    in flattened/warped space) back to raw space, matching the mesh and
    segmentation neuroglancer displays."""
    tab_warper = tab_skel_final.tab_warper
    warper_kws, pywarper_version = (tab_warper & key).fetch1('warper_kws', 'pywarper_version')
    if pywarper_version != pywarper.__version__:
        warnings.warn(
            f"Pywarper version mismatch: expected {pywarper.__version__}, got {pywarper_version}."
        )
    global_map_path = (tab_warper.tab_surface & key).fetch1('global_map_path')
    with np.load(global_map_path, allow_pickle=True) as data:
        global_map = dict(data)
    return global_map, warper_kws


def _pick_branch_zoom_center(skel, along_frac: float = 0.7) -> tuple[float, float]:
    """Pick an (x, y) point on a long root-to-leaf branch, for a representative
    single-branch zoom-in. Walks the topologically longest root-to-leaf path
    and returns the point `along_frac` of the way along it, so the zoom lands
    on a clean, mostly-unbranched stretch of dendrite rather than the crowded
    soma region."""
    leaf_nodes = skel.nodes_of_degree(k=1)
    skel_graph = skel._igraph()
    paths = skel_graph.get_shortest_paths(0, to=leaf_nodes)
    longest_path = max(paths, key=len)
    center_node = longest_path[int(along_frac * (len(longest_path) - 1))]
    return float(skel.nodes[center_node, 0]), float(skel.nodes[center_node, 1])


def _perp_basis(tangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal vectors spanning the plane perpendicular to `tangent`."""
    t = tangent / (np.linalg.norm(tangent) + 1e-12)
    arbitrary = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(t, arbitrary)
    u /= np.linalg.norm(u) + 1e-12
    v = np.cross(t, u)
    return u, v


def _generate_calibrated_radius_ring_layer(
        skel, geodesic_dists: np.ndarray, radii: np.ndarray, voxelsize: np.ndarray, source,
        step_um: float = 50.0, n_points: int = 12, color: str = '#0000ff',
) -> dict:
    """Neuroglancer line-annotation layer drawing a closed n_points-gon ring
    (approximating a circle) every `step_um` of geodesic distance from the
    soma, radius equal to the calibrated radius interpolated at that point --
    a visual sanity check of the calibration.

    Each skeleton edge is walked once and checked for the distance marks it
    crosses, so branch points don't produce duplicate rings on their shared
    proximal segment. Rings are oriented perpendicular to the local edge
    direction, approximating the neurite's true cross-section.

    Parameters
    ----------
    skel : sk.Skeleton
    geodesic_dists : np.ndarray
        Geodesic distance (μm) from the soma, one per skeleton node.
    radii : np.ndarray
        Radius (μm), one per skeleton node.
    voxelsize : np.ndarray
        (x, y, z) voxel size in meters.
    source : dict or str
        The Neuroglancer source the annotations are anchored to.
    step_um : float, optional
        Spacing between rings, in μm. Default 50.0.
    n_points : int, optional
        Number of points approximating each ring. Default 12.
    color : str, optional
        Hex color for the ring lines.
    """
    annotations = []
    for n1, n2 in skel.edges:
        d1, d2 = geodesic_dists[n1], geodesic_dists[n2]
        if d1 == d2:
            continue
        lo, hi = (n1, n2) if d1 < d2 else (n2, n1)
        d_lo, d_hi = geodesic_dists[lo], geodesic_dists[hi]
        tangent = skel.nodes[hi] - skel.nodes[lo]

        first_mark = np.ceil(d_lo / step_um) * step_um
        for mark in np.arange(first_mark, d_hi, step_um):
            if mark <= 0:
                continue
            t = (mark - d_lo) / (d_hi - d_lo)
            center_um = skel.nodes[lo] + t * tangent
            radius_um = radii[lo] + t * (radii[hi] - radii[lo])

            u, v = _perp_basis(tangent)
            angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
            ring_vox = np.array([
                (center_um + radius_um * (np.cos(a) * u + np.sin(a) * v)) / (voxelsize * 1e6)
                for a in angles
            ])

            for i in range(n_points):
                annotations.append({
                    'pointA': ring_vox[i].tolist(),
                    'pointB': ring_vox[(i + 1) % n_points].tolist(),
                    'type': 'line',
                    'id': '',
                })

    return {
        'type': 'annotation',
        'source': source,
        'tool': 'annotateLine',
        'tab': 'annotations',
        'annotationColor': color,
        'annotations': annotations,
        'name': f'calibrated radius rings (every {step_um:g} μm)',
    }


class SkelFinalCalTemplate(dj.Computed):
    """Calibrates skeleton radii against the mesh and writes a dedicated SWC.

    The npz file referenced by SkelFinal is updated in-place: a 'calibrated'
    key is added to skel.radii.  A new *_cal.swc file is written alongside it
    so downstream tools can use the calibrated radii without parsing the npz.

    Calibration is performed in raw (unwarped) node space because ray-casting
    must agree with the mesh geometry.  The warped node positions are restored
    afterward; only the radii dict is changed.
    """
    database = ""

    # CAVE client for neuroglancer state upload (set in the schema).
    _client = None
    # Neuroglancer template state ID and voxel size -- same convention as
    # _ContactSitesBase in contact_area.py.
    _ng_state_id: int = 5261085937500160
    _voxel_size_nm: np.ndarray = np.array([16, 16, 40])

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        ---
        swc_cal_file = NULL : <filepath@data>
        """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    @abstractmethod
    def tab_mesh(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False):
        skel_file = (self.tab_skel_final & key).fetch1('skel_file').full_path
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file').full_path

        skel = load_skel(skel_file, target_unit='nm')
        mesh = load_mesh(mesh_file)

        nodes_raw = skel.extra.get('nodes_raw', None)
        if nodes_raw is None:
            raise ValueError(
                f"'nodes_raw' not found in skeleton extra data for {key}. "
                "Cannot calibrate radii without pre-warp node positions."
            )
        nodes_raw_nm = np.asarray(nodes_raw) * 1e3  # µm → nm (nodes_raw stored in µm)
        nodes_warped = skel.nodes.copy()

        if nodes_warped.shape != nodes_raw_nm.shape:
            raise ValueError(
                f"Node count changed during post-processing for {key}; cannot calibrate radii."
            )

        # Calibrate using unwarped positions (mesh is in raw space)
        skel.nodes = nodes_raw_nm
        calibrate_radii(skel, mesh, verbose=verbose)
        skel.nodes = nodes_warped  # restore warped positions

        skel.extra.setdefault('postprocessing', {})['radii'] = 'calibrated'
        skel.convert_unit(target_unit='um')

        # Overwrite npz in-place (adds 'calibrated' key to skel.radii)
        skel.to_npz(skel_file)

        # Write calibrated SWC alongside the npz
        swc_cal_file = str(skel_file).replace('.npz', '_cal.swc')
        skel.to_swc(swc_cal_file, radius_metric='calibrated')

        self.insert1({**key, 'swc_cal_file': swc_cal_file})

    def plot1(self, key=None, zoom_window_um: float = 20.0, save=False):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        key = self.key_source & key
        cell, swc_cal_file = (self & key).fetch1('cell', 'swc_cal_file')
        swc_cal_file = swc_cal_file.full_path
        if not os.path.exists(swc_cal_file):
            raise FileNotFoundError(f"Calibrated SWC file {swc_cal_file} does not exist.")

        skel = load_skel(swc_cal_file, target_unit='um')

        fig, axs = plt.subplots(1, 2, figsize=(14, 7))

        sk.plot2d(skel, ax=axs[0], unit='μm', color_by='ntype', skel_cmap="Set2")
        axs[0].set_aspect('equal', adjustable='box')
        axs[0].set_title("whole skeleton")

        center_x, center_y = _pick_branch_zoom_center(skel)
        sk.plot2d(skel, ax=axs[1], unit='μm', color_by='ntype', skel_cmap="Set2",
                  circle_alpha=0, draw_cylinders=True, cylinder_alpha=0.3)
        axs[1].set_xlim(center_x - zoom_window_um, center_x + zoom_window_um)
        axs[1].set_ylim(center_y - zoom_window_um, center_y + zoom_window_um)
        axs[1].set_aspect('equal', adjustable='box')
        axs[1].set_title("zoomed branch (calibrated radii)")

        fig.suptitle(f"cell {cell}")
        if save:
            png_file = str(swc_cal_file).replace('.swc', '.png')
            fig.savefig(png_file)

        return fig, axs

    def spawn_neuroglancer_link(
            self, key=None, ring_step_um: float = 50.0, n_ring_points: int = 12,
            skel_color: str = '#ff0000', ring_color: str = '#0000ff',
    ):
        """Build and upload a neuroglancer state showing this cell's calibrated
        skeleton as two layers: the centerlines (one line per skeleton edge),
        and a 12-point ring every `ring_step_um` of geodesic distance whose
        radius is the calibrated radius interpolated at that point -- a
        visual sanity check that calibration tracks the mesh thickness.

        The stored skeleton is in flattened/warped space, but neuroglancer's
        mesh/segmentation is in raw (unwarped) space -- so the skeleton is
        unwarped via pywarper before any coordinates are used, using the
        same surface mapping and warp kwargs the forward warp used (fetched
        via tab_skel_final's tab_warper/tab_surface).

        Requires `_client` to be set on the concrete table class (a
        CAVEclient instance, e.g. the schema's `cave_client` singleton).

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

        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        key = self.key_source & key
        cell, swc_cal_file = (self & key).fetch1('cell', 'swc_cal_file')
        swc_cal_file = swc_cal_file.full_path
        if not os.path.exists(swc_cal_file):
            raise FileNotFoundError(f"Calibrated SWC file {swc_cal_file} does not exist.")

        skel = load_skel(swc_cal_file, target_unit='um')
        global_map, warper_kws = _load_surface_mapping(self.tab_skel_final, key)
        skel = unwarp_skeleton(skel=skel, surface_mapping=global_map, **warper_kws)

        geodesic_dists = bd.graph.compute_geodesic_distances(skel=skel)
        # SWC only stores one radius column, so the calibrated values written
        # by make() come back under 'median'/'mean'/'trim' (all identical),
        # not 'calibrated' -- any of them is the calibrated radius here.
        radii = skel.radii['median']

        state = self._client.state.get_state_json(self._ng_state_id)

        cell_layer = copy.deepcopy(state['layers'][1])
        cell_layer['segments'] = [str(cell)]
        cell_layer['segmentColors'] = {str(cell): '#E8E8E8'}
        cell_layer['name'] = 'Target'
        state['layers'].append(cell_layer)

        voxelsize_m = np.asarray(self._voxel_size_nm, dtype=float) * 1e-9
        ann_source = _local_annotation_source(voxelsize_m)

        skel_layer = bd.neuroglancer_io.generate_skel_ann_layer(
            skel=skel, voxelsize=voxelsize_m, source_url=ann_source, color=skel_color,
        )
        state['layers'].append(skel_layer)

        ring_layer = _generate_calibrated_radius_ring_layer(
            skel=skel, geodesic_dists=geodesic_dists, radii=radii, voxelsize=voxelsize_m,
            source=ann_source, step_um=ring_step_um, n_points=n_ring_points,
            color=ring_color,
        )
        state['layers'].append(ring_layer)

        new_id = self._client.state.upload_state_json(state)
        link = f"{_NG_LINK_PREFIX}{new_id}"
        print(link)
        return link


class BulbDetectionTemplate(dj.Computed):
    """Detects dendritic bulbs on the calibrated skeleton using `bulb_detection`.

    Runs bulb_detection.signal.predict_bulbs (root-to-leaf median-filter/MAD peak
    detection) followed by merge_split_clusters on the calibrated radii, writes one
    CSV per cell with the node ids / coordinates / span of every detected bulb, and
    stores count + span-length summary statistics as columns.

    window_size_um / k / merge_threshold_um are plain class attributes (not part of
    the primary key) so a subclass can retune them, but doing so is not meant to be
    routine -- there is deliberately no parameter axis in the schema, unlike the
    MorphoPyStat v1/v2/v3-style versioned tables.
    """
    database = ""

    # bulb_detection.signal.predict_bulbs / merge_split_clusters parameters --
    # defaults per bulb-detection's own 04_parameter_tuning.ipynb.
    window_size_um: float = 15.0
    k: float = 2.0
    merge_threshold_um: float = 1.0

    # CAVE client for neuroglancer state upload (set in the schema).
    _client = None
    # Neuroglancer template state ID and voxel size -- same convention as
    # _ContactSitesBase in contact_area.py.
    _ng_state_id: int = 5261085937500160
    _voxel_size_nm: np.ndarray = np.array([16, 16, 40])

    _CSV_COLS = [
        'bulb_id',
        'start_x_um', 'start_y_um', 'start_z_um',
        'end_x_um', 'end_y_um', 'end_z_um',
        'span_length_um', 'node_ids',
    ]

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        ---
        bulb_csv_file = NULL : <filepath@data>
        n_bulbs : int32
        span_length_um_mean = NULL : float32
        span_length_um_median = NULL : float32
        span_length_um_std = NULL : float32
        """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final_cal(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj() & self.tab_skel_final_cal().proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False):
        cell, ds, skel_file = (self.tab_skel_final & key).fetch1('cell', 'ds', 'skel_file')
        skel_file = skel_file.full_path

        skel = load_skel(skel_file, target_unit='um')
        geodesic_dists = bd.graph.compute_geodesic_distances(skel=skel)
        radii = skel.radii['calibrated']

        bulb_clusters, bulb_coords, _thresholds = bd.signal.predict_bulbs(
            skel=skel,
            geodesic_dists=geodesic_dists,
            radii=radii,
            window_size=self.window_size_um,
            k=self.k,
        )
        bulb_clusters, bulb_coords = bd.signal.merge_split_clusters(
            skel=skel,
            geodesic_dists=geodesic_dists,
            clusters=bulb_clusters,
            merge_threshold_um=self.merge_threshold_um,
        )

        n_bulbs = len(bulb_clusters)
        span_lengths_um = np.array([
            float(np.linalg.norm(np.asarray(end_coords) - np.asarray(start_coords)))
            for start_coords, end_coords in bulb_coords
        ])

        rows = [
            {
                'bulb_id': bulb_id,
                'start_x_um': float(start_coords[0]),
                'start_y_um': float(start_coords[1]),
                'start_z_um': float(start_coords[2]),
                'end_x_um': float(end_coords[0]),
                'end_y_um': float(end_coords[1]),
                'end_z_um': float(end_coords[2]),
                'span_length_um': float(span_um),
                'node_ids': ';'.join(str(int(n)) for n in node_ids),
            }
            for bulb_id, (node_ids, (start_coords, end_coords), span_um)
            in enumerate(zip(bulb_clusters, bulb_coords, span_lengths_um))
        ]

        location = get_data_dir(ds=ds, kind='bulb')
        os.makedirs(location, exist_ok=True)
        bulb_csv_file = os.path.join(location, f"{cell}_bulbs.csv")
        pd.DataFrame(rows, columns=self._CSV_COLS).to_csv(bulb_csv_file, index=False)

        row = {
            **key,
            'bulb_csv_file': bulb_csv_file,
            'n_bulbs': n_bulbs,
            'span_length_um_mean': float(np.mean(span_lengths_um)) if n_bulbs else None,
            'span_length_um_median': float(np.median(span_lengths_um)) if n_bulbs else None,
            'span_length_um_std': float(np.std(span_lengths_um)) if n_bulbs else None,
        }
        self.insert1(row)

    def plot1(self, key=None, zoom_window_um: float = 20.0, save=False):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        key = self.key_source & key
        cell, n_bulbs, bulb_csv_file = (self & key).fetch1('cell', 'n_bulbs', 'bulb_csv_file')
        skel_file = (self.tab_skel_final & key).fetch1('skel_file').full_path
        if not os.path.exists(skel_file):
            raise FileNotFoundError(f"Skeleton file {skel_file} does not exist.")

        skel = load_skel(skel_file, target_unit='um')

        bulbs = pd.read_csv(bulb_csv_file.full_path) if bulb_csv_file is not None else pd.DataFrame(
            columns=self._CSV_COLS)
        starts = bulbs[['start_x_um', 'start_y_um', 'start_z_um']].to_numpy()
        ends = bulbs[['end_x_um', 'end_y_um', 'end_z_um']].to_numpy()

        fig, axs = plt.subplots(1, 2, figsize=(14, 7))

        bd.visualization.plot_anns_on_skeleton(
            skel=skel, ann_starts=starts, ann_ends=ends, ax=axs[0],
            label='predicted bulbs', title="whole skeleton",
        )
        axs[0].set_aspect('equal', adjustable='box')

        center_x, center_y = _pick_branch_zoom_center(skel)
        bd.visualization.plot_anns_on_skeleton(
            skel=skel, ann_starts=starts, ann_ends=ends, ax=axs[1],
            label='predicted bulbs', title="zoomed branch",
        )
        axs[1].set_xlim(center_x - zoom_window_um, center_x + zoom_window_um)
        axs[1].set_ylim(center_y - zoom_window_um, center_y + zoom_window_um)
        axs[1].set_aspect('equal', adjustable='box')

        fig.suptitle(f"cell {cell} — {n_bulbs} predicted bulb(s)")
        if save:
            png_file = str(bulb_csv_file.full_path).replace('.csv', '.png')
            fig.savefig(png_file)

        return fig, axs

    def spawn_neuroglancer_link(self, key=None, color: str = '#48b54c'):
        """Build and upload a neuroglancer state showing this cell's predicted
        bulbs as a line-annotation layer, mirroring bulb-detection's
        02_bulb_detection.py section 3 (generate_pred_bulb_ann_layer + upload).

        Instead of anchoring to an existing per-cell annotation state (which
        only exists for cells with a curated JsonState row), this clones the
        segmentation layer out of a fresh copy of the repo's shared
        neuroglancer template state (`_ng_state_id`) and adds the target cell
        plus the predicted-bulb annotations to it.

        The stored bulb coordinates come from the calibrated skeleton, which
        is in flattened/warped space, but neuroglancer's mesh/segmentation is
        in raw (unwarped) space -- so the bulb start/end points are unwarped
        via pywarper before building the annotation layer, using the same
        surface mapping and warp kwargs the forward warp used (fetched via
        tab_skel_final's tab_warper/tab_surface).

        Requires `_client` to be set on the concrete table class (a
        CAVEclient instance, e.g. the schema's `cave_client` singleton).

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

        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        key = self.key_source & key
        cell, bulb_csv_file = (self & key).fetch1('cell', 'bulb_csv_file')

        bulbs = pd.read_csv(bulb_csv_file.full_path) if bulb_csv_file is not None else pd.DataFrame(
            columns=self._CSV_COLS)
        starts_um = bulbs[['start_x_um', 'start_y_um', 'start_z_um']].to_numpy()
        ends_um = bulbs[['end_x_um', 'end_y_um', 'end_z_um']].to_numpy()

        if len(starts_um):
            global_map, warper_kws = _load_surface_mapping(self.tab_skel_final, key)
            stacked_raw = unwarp_nodes(np.vstack([starts_um, ends_um]), global_map, **warper_kws)
            starts_um, ends_um = np.split(stacked_raw, 2, axis=0)

        state = self._client.state.get_state_json(self._ng_state_id)

        cell_layer = copy.deepcopy(state['layers'][1])
        cell_layer['segments'] = [str(cell)]
        cell_layer['segmentColors'] = {str(cell): '#E8E8E8'}
        cell_layer['name'] = 'Target'
        state['layers'].append(cell_layer)

        # bulb_detection.neuroglancer_io expects voxel size in meters.
        voxelsize_m = np.asarray(self._voxel_size_nm, dtype=float) * 1e-9
        bulb_layer = bd.neuroglancer_io.generate_pred_bulb_ann_layer(
            predicted_bulb_coords=list(zip(starts_um, ends_um)),
            voxelsize=voxelsize_m,
            source=_local_annotation_source(voxelsize_m),
            color=color,
        )
        bulb_layer['name'] = f'Predicted bulbs ({len(bulbs)})'
        state['layers'].append(bulb_layer)

        new_id = self._client.state.upload_state_json(state)
        link = f"{_NG_LINK_PREFIX}{new_id}"
        print(link)
        return link
