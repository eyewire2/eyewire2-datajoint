import os
from abc import abstractmethod

import bulb_detection as bd
import datajoint as dj
import numpy as np
import pandas as pd
import skeliner as sk
from matplotlib import pyplot as plt

from eyewire2_datajoint.paths import get_data_dir
from eyewire2_datajoint.utils import load_mesh, load_skel
from eyewire2_datajoint.utils.postprocess import calibrate_radii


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
