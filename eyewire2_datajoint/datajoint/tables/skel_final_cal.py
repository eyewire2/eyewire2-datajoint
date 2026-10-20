import copy
import multiprocessing as mp
import os
import warnings
from abc import abstractmethod

try:
    import bulb_detection as bd
except ImportError:
    bd = None
import datajoint as dj
import numpy as np
import pandas as pd
import pywarper
import skeliner as sk
from matplotlib import pyplot as plt
from pywarper.unwarper import unwarp_nodes, unwarp_skeleton
from tqdm import tqdm
import zipfile

from eyewire2_datajoint.datajoint.tables.density_polar import (
    DensityPolarMarginalsTemplate, _plot_r_marginal, _plot_theta_marginal, _plot_z_marginal,
)
from eyewire2_datajoint.paths import get_data_dir
from eyewire2_datajoint.utils import load_mesh, load_skel
from eyewire2_datajoint.utils.density_marginals import decompose_3d, reconstruct
from eyewire2_datajoint.utils.postprocess import calibrate_radii
from eyewire2_datajoint.utils.skel import get_skel_center
from eyewire2_datajoint.utils.xyz import plot_polar_r_theta, plot_rz_density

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


def _load_surface_mapping(tab_warper, key) -> tuple[dict, dict]:
    """Fetch the pywarper surface mapping + warp kwargs used to flatten this
    cell's skeleton, via tab_skel_final's own tab_warper/tab_surface foreign
    keys -- the same chain SkelFinalTemplate.make_compute uses for the
    forward warp. Needed to convert skeleton/annotation coordinates (stored
    in flattened/warped space) back to raw space, matching the mesh and
    segmentation neuroglancer displays."""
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
        step_um: float = 5.0, n_points: int = 12, color: str = '#0000ff',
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
        Spacing between rings, in μm. Default 5.0.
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


def _require_bulb_detection():
    if bd is None:
        raise ImportError(
            "bulb_detection is required for this operation but is not installed. "
            "It is a private package; install it via `pip install eyewire2-datajoint[bulb-detection]` "
            "if you have access, or ask for access."
        )


def _make_cheap_compute(args):
    """Worker: build the calibrated SWC for one row whose stored skeleton
    already carries 'calibrated' radii (no DB access). A skeleton without
    'calibrated' radii is a normal, expected outcome -- returned via
    ``needs_full`` rather than raised -- so only genuine errors (e.g. a
    missing file) propagate out of the pool."""
    key, skel_file = args
    try:
        skel = load_skel(skel_file, target_unit='um')
    except zipfile.BadZipFile as e:
        raise RuntimeError(f"Corrupt skeleton npz for {key}: {skel_file}") from e
    if 'calibrated' not in skel.radii:
        return dict(key=key, swc_cal_file=None, needs_full=True)
    swc_cal_file = str(skel_file).replace('.npz', '_cal.swc')
    skel.to_swc(swc_cal_file, radius_metric='calibrated')
    return dict(key=key, swc_cal_file=swc_cal_file, needs_full=False)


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
    _ng_state_id: int = 5958481914888192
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
            return (self.tab_skel_final & "skel_file IS NOT NULL AND n_edges>0").proj()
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

    def make_cheap(self, key, verbose=False):
        """Fast path for a SkelFinal row whose ``skel_file`` ALREADY carries a
        'calibrated' radii key -- e.g. carried forward by
        ``SkelFinal.reflatten()`` from a sibling row computed under a
        different SAC surface. Mesh ray-casting only depends on the raw node
        positions and the mesh, neither of which changed, so this skips
        ``calibrate_radii()`` entirely and just writes the calibrated SWC.

        Raises ``ValueError`` if the stored skeleton has no 'calibrated'
        radii -- call ``make()`` for that cell instead.
        """
        skel_file = (self.tab_skel_final & key).fetch1('skel_file').full_path
        skel = load_skel(skel_file, target_unit='um')
        if 'calibrated' not in skel.radii:
            raise ValueError(f"{key}: stored skeleton has no 'calibrated' radii; use make() instead.")

        swc_cal_file = str(skel_file).replace('.npz', '_cal.swc')
        skel.to_swc(swc_cal_file, radius_metric='calibrated')
        if verbose:
            print(f"[make_cheap] wrote {swc_cal_file} from already-calibrated radii (no mesh access)")
        self.insert1({**key, 'swc_cal_file': swc_cal_file}, allow_direct_insert=True)

    def populate_cheap(self, restriction=None, verbose=True, processes=1):
        """Bulk ``make_cheap()`` over ``key_source & restriction``, for after
        ``SkelFinal.reflatten()`` has produced new rows that already carry
        calibrated radii forward. Cells whose skeleton has no 'calibrated'
        radii are left alone and returned, for a normal ``populate()`` (full
        mesh calibration) to pick up instead.

        Parameters
        ----------
        restriction
            A DataJoint restriction selecting which rows to process (default: all).
        verbose
            Print a progress bar and a summary.
        processes
            Number of worker processes for the per-cell SWC read/write (default 1,
            i.e. sequential). Only the file I/O is parallelised; DB inserts always
            happen in the main process.

        Returns
        -------
        list of dict
            Keys that were NOT cheap-populatable (no calibrated radii stored).
        """
        if restriction is None:
            restriction = {}
        rel = (self.key_source & restriction) - self.proj()
        keys, skel_files = (self.tab_skel_final & rel).fetch('KEY', 'skel_file')
        tasks = [(key, sf.full_path) for key, sf in zip(keys, skel_files)]

        needs_full = []

        def _handle(res):
            if res['needs_full']:
                needs_full.append(res['key'])
            else:
                self.insert1({**res['key'], 'swc_cal_file': res['swc_cal_file']}, allow_direct_insert=True)

        if processes and processes > 1:
            with mp.Pool(processes) as pool:
                for res in tqdm(pool.imap_unordered(_make_cheap_compute, tasks),
                                 total=len(tasks), disable=not verbose, desc='populate_cheap'):
                    _handle(res)
        else:
            for task in tqdm(tasks, disable=not verbose, desc='populate_cheap'):
                _handle(_make_cheap_compute(task))

        if verbose:
            print(f"populate_cheap: {len(tasks) - len(needs_full)} written cheaply, "
                  f"{len(needs_full)} need a full make() (no calibrated radii stored)")
        return needs_full

    def plot1(self, key=None, zoom_window_um: float = 5.0, save=False):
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
            self, key=None, ring_step_um: float = 5.0, n_ring_points: int = 12,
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
        _require_bulb_detection()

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
        # SWC only stores one radius column, so the calibrated values written
        # by make() come back under 'median'/'mean'/'trim' (all identical),
        # not 'calibrated' -- any of them is the calibrated radius here.
        skel.radii['calibrated'] = skel.radii['median']

        global_map, warper_kws = _load_surface_mapping(self.tab_skel_final.tab_warper, key)
        skel = unwarp_skeleton(skel=skel, surface_mapping=global_map)

        geodesic_dists = bd.graph.compute_geodesic_distances(skel=skel)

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
            skel=skel, geodesic_dists=geodesic_dists, radii=skel.radii['calibrated'], voxelsize=voxelsize_m,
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
    _ng_state_id: int = 5958481914888192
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
        -> self.tab_skel_final_cal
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
    def tab_skel_final_cal(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final_cal & "swc_cal_file IS NOT NULL").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False):
        _require_bulb_detection()

        cell, ds, skel_file = (self.tab_skel_final_cal & key).fetch1('cell', 'ds', 'swc_cal_file')
        skel_file = skel_file.full_path

        skel = load_skel(skel_file, target_unit='um')
        # SWC only stores one radius column, so the calibrated values written
        # by make() come back under 'median'/'mean'/'trim' (all identical),
        # not 'calibrated' -- any of them is the calibrated radius here.
        skel.radii['calibrated'] = skel.radii['median']

        geodesic_dists = bd.graph.compute_geodesic_distances(skel=skel)

        bulb_clusters, bulb_coords, _thresholds = bd.signal.predict_bulbs(
            skel=skel,
            geodesic_dists=geodesic_dists,
            radii=skel.radii['calibrated'],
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

    def plot1(self, key=None, zoom_window_um: float = 5.0, save=False):
        _require_bulb_detection()

        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        key = self.key_source & key
        cell, n_bulbs, bulb_csv_file = (self & key).fetch1('cell', 'n_bulbs', 'bulb_csv_file')
        skel_file = (self.tab_skel_final_cal & key).fetch1('swc_cal_file').full_path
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

    def spawn_neuroglancer_link(self, key=None, color: str = '#ff0000'):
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
        _require_bulb_detection()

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
            global_map, warper_kws = _load_surface_mapping(self.tab_skel_final_cal.tab_skel_final.tab_warper, key)
            stacked_raw = unwarp_nodes(np.vstack([starts_um, ends_um]), global_map)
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


class BulbProfileTemplate(dj.Computed):
    """Bins BulbDetectionTemplate's detected bulbs into the same polar
    (r, theta, z) grid as DensityPolarMarginalsTemplate, and decomposes the
    resulting histogram into 1D marginals + 2D residuals the same way (via
    eyewire2_datajoint.utils.density_marginals.decompose_3d).

    Each bulb contributes a single point -- the midpoint of its start/end
    span -- weighted by count (default) or by span_length_um, chosen via
    the `bulb_measure` key in tab_polar_dens_params's polar_dens_kws
    ('count' or 'span_length_um'). Bin edges and center convention come
    from the same tab_polar_dens_params row DensityPolarMarginalsTemplate
    uses, so the two profiles are directly comparable.
    """
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_polar_dens_params
        -> self.tab_bulb_detection
        ---
        n_bulbs : int32  # Number of bulbs within the bounding box
        total_bulb_mass : float32  # Total bulb mass (count, or span_length_um sum) within the bounding box
        bulb_dens_r : <blob>  # 1d r-density (=normalized bulb mass per r-bin)
        bulb_dens_t : <blob>  # 1d t-density (=normalized bulb mass per t-bin)
        bulb_dens_z : <blob>  # 1d z-density (=normalized bulb mass per z-bin)
        bulb_dens_rt_res : <blob>  # 2d (r, t) density, as residuals from 1d marginals
        bulb_dens_rz_res : <blob>  # 2d (r, z) density, as residuals from 1d marginals
        bulb_dens_tz_res : <blob>  # 2d (t, z) density, as residuals from 1d marginals
        var_expl_z1d : float32  # R² of 3D histogram explained by z marginal alone (uniform in r, t)
        var_expl_1d : float32  # R² of 3D histogram explained by 1D marginals alone
        var_expl_2d : float32  # R² of 3D histogram explained by 1D + 2D marginals
        polar_center_x_um : float32 # x coordinate of the center used for polar conversion
        polar_center_y_um : float32 # y coordinate of the center used for polar conversion
        """
        return definition

    @property
    @abstractmethod
    def tab_polar_dens_params(self):
        pass

    @property
    @abstractmethod
    def tab_bulb_detection(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final_cal(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_bulb_detection & "bulb_csv_file IS NOT NULL").proj() * self.tab_polar_dens_params.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def _fetch_bulb_midpoints(bulb_csv_file, bulb_measure: str = 'count') -> tuple[np.ndarray, np.ndarray]:
        """Bulb midpoints (n, 3) in um and their weights (n,), per `bulb_measure`."""
        bulbs = (
            pd.read_csv(bulb_csv_file.full_path) if bulb_csv_file is not None
            else pd.DataFrame(columns=BulbDetectionTemplate._CSV_COLS)
        )
        if not len(bulbs):
            return np.zeros((0, 3)), np.zeros((0,))

        starts_um = bulbs[['start_x_um', 'start_y_um', 'start_z_um']].to_numpy()
        ends_um = bulbs[['end_x_um', 'end_y_um', 'end_z_um']].to_numpy()
        points_um = (starts_um + ends_um) / 2
        weights = (
            np.ones(len(bulbs)) if bulb_measure == 'count'
            else bulbs['span_length_um'].to_numpy()
        )
        return points_um, weights

    def make(self, key, verbose: bool = False):
        r_edges, t_edges, z_edges, polar_dens_kws = (self.tab_polar_dens_params & key).fetch1(
            'r_edges', 't_edges', 'z_edges', 'polar_dens_kws')

        polar_dens_kws = dict(polar_dens_kws) if polar_dens_kws else {}

        bulb_measure = polar_dens_kws.pop('bulb_measure', 'count')
        if bulb_measure not in ('count', 'span_length_um'):
            raise ValueError("bulb_measure must be one of {'count', 'span_length_um'}")
        center = polar_dens_kws.pop('center', 'soma')
        auto_center_z = polar_dens_kws.pop('auto_center_z', False)
        drop_axon = polar_dens_kws.pop('drop_axon', True)
        drop_dendrites = polar_dens_kws.pop('drop_dendrites', False)

        swc_file = (self.tab_skel_final_cal & key).fetch1('swc_cal_file').full_path
        skel = load_skel(swc_file, target_unit='um', drop_axon=drop_axon, drop_dendrites=drop_dendrites)
        center_x, center_y = get_skel_center(center, skel)

        bulb_csv_file = (self.tab_bulb_detection & key).fetch1('bulb_csv_file')
        points_um, weights = self._fetch_bulb_midpoints(bulb_csv_file, bulb_measure)

        dxs = points_um[:, 0] - center_x
        dys = points_um[:, 1] - center_y
        zs = points_um[:, 2]
        if auto_center_z and len(zs):
            zs = zs - zs.mean()

        rs = np.sqrt(dxs ** 2 + dys ** 2)
        thetas = np.arctan2(dys, dxs)

        in_bounds = (
            (rs >= r_edges[0]) & (rs <= r_edges[-1]) &
            (thetas >= t_edges[0]) & (thetas <= t_edges[-1]) &
            (zs >= z_edges[0]) & (zs <= z_edges[-1])
        )
        rs, thetas, zs, weights = rs[in_bounds], thetas[in_bounds], zs[in_bounds], weights[in_bounds]

        histogram, _ = np.histogramdd(
            np.column_stack([rs, thetas, zs]), bins=[r_edges, t_edges, z_edges], weights=weights)

        n_bulbs = int(in_bounds.sum())
        total_bulb_mass = float(histogram.sum())

        marginals, _ = decompose_3d(histogram[None, ...], res_3d=False)

        mr = marginals['x'][0]
        mt = marginals['y'][0]
        mz = marginals['z'][0]
        mrt_res = marginals['xy_res'][0]
        mrz_res = marginals['xz_res'][0]
        mtz_res = marginals['yz_res'][0]

        ss_total = np.sum((histogram - histogram.mean()) ** 2)
        nr, nt = histogram.shape[0], histogram.shape[1]
        if ss_total > 0:
            hist_z1d = total_bulb_mass * mz[None, None, :] / (nr * nt)
            var_expl_z1d = float(1 - np.sum((histogram - hist_z1d) ** 2) / ss_total)
            hist_1d = total_bulb_mass * mr[:, None, None] * mt[None, :, None] * mz[None, None, :]
            var_expl_1d = float(1 - np.sum((histogram - hist_1d) ** 2) / ss_total)
            hist_2d = reconstruct(total_bulb_mass, mr, mt, mz, mrt_res, mrz_res, mtz_res)
            var_expl_2d = float(1 - np.sum((histogram - hist_2d) ** 2) / ss_total)
        else:
            var_expl_z1d = 0
            var_expl_1d = 0
            var_expl_2d = 0

        row = dict(
            **key,
            n_bulbs=n_bulbs,
            total_bulb_mass=total_bulb_mass,
            bulb_dens_r=mr.astype(np.float32),
            bulb_dens_t=mt.astype(np.float32),
            bulb_dens_z=mz.astype(np.float32),
            bulb_dens_rt_res=mrt_res.astype(np.float32),
            bulb_dens_rz_res=mrz_res.astype(np.float32),
            bulb_dens_tz_res=mtz_res.astype(np.float32),
            var_expl_z1d=var_expl_z1d,
            var_expl_1d=var_expl_1d,
            var_expl_2d=var_expl_2d,
            polar_center_x_um=float(center_x),
            polar_center_y_um=float(center_y),
        )
        self.insert1(row)

    def plot1(self, key=None, r_scale='auto'):
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        swc_file = (self.tab_skel_final_cal & key).fetch1("swc_cal_file").full_path
        bulb_csv_file = (self.tab_bulb_detection & key).fetch1("bulb_csv_file")

        (n_bulbs, total_bulb_mass,
         bulb_dens_r, bulb_dens_t, bulb_dens_z,
         bulb_dens_rt_res, bulb_dens_rz_res, bulb_dens_tz_res,
         polar_center_x_um, polar_center_y_um,
         var_expl_z1d, var_expl_1d, var_expl_2d) = (self & key).fetch1(
            "n_bulbs", "total_bulb_mass",
            "bulb_dens_r", "bulb_dens_t", "bulb_dens_z",
            "bulb_dens_rt_res", "bulb_dens_rz_res", "bulb_dens_tz_res",
            "polar_center_x_um", "polar_center_y_um",
            "var_expl_z1d", "var_expl_1d", "var_expl_2d")

        r_edges, t_edges, z_edges, polar_dens_kws = (
            self.tab_polar_dens_params & key
        ).fetch1("r_edges", "t_edges", "z_edges", "polar_dens_kws")

        skel = load_skel(swc_file, target_unit="um", drop_axon=True)
        points_um, _weights = self._fetch_bulb_midpoints(bulb_csv_file)

        if r_scale == "auto":
            r_scale = DensityPolarMarginalsTemplate._infer_r_scale(r_edges)

        # 4 columns: t | r | z | XZ+XY skel (with bulb overlay)
        # 3 rows:    1D marginals | 2D reconstructions | 2D residuals
        fig = plt.figure(figsize=(14, 8), layout='tight')
        gs = fig.add_gridspec(3, 4, height_ratios=[1.5, 4, 4], width_ratios=[3, 3, 3, 3])

        ax_xz = fig.add_subplot(gs[1, 3])
        DensityPolarMarginalsTemplate._plot_skel_xz(ax_xz, skel, polar_center_x_um, z_edges, polar_dens_kws)
        if len(points_um):
            ax_xz.scatter(points_um[:, 0], points_um[:, 2], c="magenta", s=10, marker="o", label="bulbs")
            ax_xz.legend()

        ax_xy = fig.add_subplot(gs[2, 3])
        DensityPolarMarginalsTemplate._plot_skel_xy(ax_xy, skel, polar_center_x_um, polar_center_y_um)
        if len(points_um):
            ax_xy.scatter(points_um[:, 0], points_um[:, 1], c="magenta", s=10, marker="o", label="bulbs")
            ax_xy.legend()

        fig.suptitle(
            f"{n_bulbs} bulb(s), mass={total_bulb_mass:.3g}   "
            f"R² z-1D={var_expl_z1d:.3f}   R² 1D={var_expl_1d:.3f}   R² 2D={var_expl_2d:.3f}",
            fontsize=10, family='monospace')

        if var_expl_z1d == 0 and var_expl_1d == 0 and var_expl_2d == 0:
            for col in [0, 1, 2]:
                for row in range(3):
                    fig.add_subplot(gs[row, col]).axis('off')
            plt.show()
            return

        r_centers = (r_edges[:-1] + r_edges[1:]) / 2
        t_centers = (t_edges[:-1] + t_edges[1:]) / 2
        t_xticks = [t_edges[0], 0, t_edges[-1]]
        t_xticklabels = [f"{int(np.degrees(v))}°" for v in t_xticks]

        # --- Row 0: 1D marginals ---
        ax_z1d = fig.add_subplot(gs[0, 0])
        _plot_z_marginal(ax_z1d, z_edges, bulb_dens_z)

        ax_r1d = fig.add_subplot(gs[0, 1])
        _plot_r_marginal(ax_r1d, r_edges, bulb_dens_r, r_scale=r_scale, linthresh=r_edges[1])

        ax_t1d = fig.add_subplot(gs[0, 2])
        _plot_theta_marginal(ax_t1d, t_edges, bulb_dens_t)

        # --- Row 1: 2D reconstructions ---
        mrt = bulb_dens_rt_res + bulb_dens_r[:, None] * bulb_dens_t[None, :]  # (Nr, Nt)
        mrz = bulb_dens_rz_res + bulb_dens_r[:, None] * bulb_dens_z[None, :]  # (Nr, Nz)
        mtz = bulb_dens_tz_res + bulb_dens_t[:, None] * bulb_dens_z[None, :]  # (Nt, Nz)

        ax_rt_recon = fig.add_subplot(gs[1, 0], projection="polar")
        pcm_rt = plot_polar_r_theta(
            ax_rt_recon, mrt[:, :, None], r_edges, t_edges,
            r_scale=r_scale, r_linthresh=r_edges[1])
        ax_rt_recon.set_title("r-θ reconstruction")
        plt.colorbar(pcm_rt, ax=ax_rt_recon)

        ax_rz_recon = fig.add_subplot(gs[1, 1])
        im_rz = plot_rz_density(
            ax_rz_recon, mrz[:, None, :], r_edges, z_edges,
            r_scale=r_scale, r_linthresh=r_edges[1])
        ax_rz_recon.set_title("r-z reconstruction")
        plt.colorbar(im_rz, ax=ax_rz_recon)

        ax_tz_recon = fig.add_subplot(gs[1, 2])
        im_tz = ax_tz_recon.pcolormesh(
            t_edges, z_edges, mtz.T, shading="flat", cmap="viridis")
        ax_tz_recon.set_xticks(t_xticks)
        ax_tz_recon.set_xticklabels(t_xticklabels)
        ax_tz_recon.set_xlabel("θ")
        ax_tz_recon.set_ylabel("z [µm]")
        ax_tz_recon.set_title("t-z reconstruction")
        plt.colorbar(im_tz, ax=ax_tz_recon)

        # --- Row 2: 2D residuals ---
        ax_rt_res = fig.add_subplot(gs[2, 0], projection="polar")
        vmax_rt = np.abs(bulb_dens_rt_res).max() or 1.0
        Theta, R = np.meshgrid(t_centers, r_centers)
        pcm_rt_res = ax_rt_res.pcolormesh(
            Theta, R, bulb_dens_rt_res,
            shading="nearest", cmap="RdBu_r", vmin=-vmax_rt, vmax=vmax_rt)
        ax_rt_res.set_theta_zero_location("E")
        ax_rt_res.set_theta_direction(1)
        if r_scale == "symlog":
            ax_rt_res.set_rscale("symlog", linthresh=r_edges[1])
        elif r_scale is not None:
            ax_rt_res.set_rscale(r_scale)
        ax_rt_res.set_title("r-θ residual")
        plt.colorbar(pcm_rt_res, ax=ax_rt_res)

        ax_rz_res = fig.add_subplot(gs[2, 1])
        vmax_rz = np.abs(bulb_dens_rz_res).max() or 1.0
        im_rz_res = ax_rz_res.pcolormesh(
            r_edges, z_edges, bulb_dens_rz_res.T,
            shading="flat", cmap="RdBu_r", vmin=-vmax_rz, vmax=vmax_rz)
        if r_scale == "symlog":
            ax_rz_res.set_xscale("symlog", linthresh=r_edges[1])
        elif r_scale == "log":
            ax_rz_res.set_xscale("log")
        ax_rz_res.set_xlabel("r [µm]")
        ax_rz_res.set_ylabel("z [µm]")
        ax_rz_res.set_title("r-z residual")
        plt.colorbar(im_rz_res, ax=ax_rz_res)

        ax_tz_res = fig.add_subplot(gs[2, 2])
        vmax_tz = np.abs(bulb_dens_tz_res).max() or 1.0
        im_tz_res = ax_tz_res.pcolormesh(
            t_edges, z_edges, bulb_dens_tz_res.T,
            shading="flat", cmap="RdBu_r", vmin=-vmax_tz, vmax=vmax_tz)
        ax_tz_res.set_xticks(t_xticks)
        ax_tz_res.set_xticklabels(t_xticklabels)
        ax_tz_res.set_xlabel("θ")
        ax_tz_res.set_ylabel("z [µm]")
        ax_tz_res.set_title("t-z residual")
        plt.colorbar(im_tz_res, ax=ax_tz_res)

        plt.tight_layout()
        return fig


class DensityPolarVolumeMarginalsTemplate(DensityPolarMarginalsTemplate):
    """Polar (r, theta, z) *volume* density marginals from the calibrated skeleton.

    Same decomposition as DensityPolarMarginalsTemplate, but the mass binned is
    dendritic volume (sum of per-segment frusta, using the calibrated radii in
    SkelFinalCal's SWC) instead of cable length, so the radii must be calibrated
    for the numbers to be meaningful. Bin edges / center / drop_axon etc. come
    from the same tab_polar_dens_params row as the length-based table.
    """
    database = ""

    _total_col = 'total_volume'
    # The calibrated radius is written to the SWC's single radius column, which
    # comes back identically under 'median'/'mean'/'trim' (see BulbDetection).
    _profile_kws = {'measure': 'volume', 'radius_metric': 'median'}

    @property
    def definition(self):
        definition = f"""
        -> self.tab_polar_dens_params
        -> self.tab_skel_final_cal
        ---
        total_volume : float32  # Total dendritic volume (um^3) within the bounding box
        polar_dens_r : <blob>  # 1d r-density (=normalized volume per r-bin)
        polar_dens_t : <blob>  # 1d t-density (=normalized volume per t-bin)
        polar_dens_z : <blob>  # 1d z-density (=normalized volume per z-bin)
        polar_dens_rt_res : <blob>  # 2d (r, t) density, as residuals from 1d marginals
        polar_dens_rz_res : <blob>  # 2d (r, z) density, as residuals from 1d marginals
        polar_dens_tz_res : <blob>  # 2d (t, z) density, as residuals from 1d marginals
        var_expl_z1d : float32  # R² of 3D histogram explained by z marginal alone (uniform in r, t)
        var_expl_1d : float32  # R² of 3D histogram explained by 1D marginals alone
        var_expl_2d : float32  # R² of 3D histogram explained by 1D + 2D marginals
        polar_center_x_um : float32 # x coordinate of the center used for polar conversion
        polar_center_y_um : float32 # y coordinate of the center used for polar conversion
        """
        return definition

    @property
    @abstractmethod
    def tab_skel_final_cal(self):
        pass

    @property
    def tab_skel_final(self):
        return self.tab_skel_final_cal

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final_cal & "swc_cal_file IS NOT NULL").proj() * self.tab_polar_dens_params.proj()
        except (AttributeError, TypeError):
            pass

    def _swc_path(self, key):
        return (self.tab_skel_final_cal & key).fetch1('swc_cal_file').full_path
