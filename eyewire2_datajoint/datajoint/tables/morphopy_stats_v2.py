import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import pandas as pd
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils import load_morph


class MorphoPyStatsV2Template(dj.Computed):
    database = ""
    _zlim = None

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            post_has_cal : tinyint  # Has radius calibration? 1 = True, 0 = False
            post_has_axon : tinyint  # Has Axon? 1 = True, 0 = False
            ---
            branch_points : int 
            tips : int
            total_length : float32
            total_surface : float32
            total_volume : float32
            max_branch_order : int
            tree_asymmetry : float32
            max_segment_path_length : float32
            median_intermediate_segment_pl : float32
            median_terminal_segment_pl : float32
            radius_median : float32
            radius_mean : float32
            radius_std : float32
            radius_q5 : float32
            radius_q95 : float32
            path_angle_median : float32
            path_angle_mean : float32
            path_angle_std : float32
            path_angle_q5 : float32
            path_angle_q95 : float32
            tortuosity_median : float32
            tortuosity_mean : float32
            tortuosity_std : float32
            tortuosity_q5 : float32
            tortuosity_q95 : float32
            branch_angle_median : float32
            branch_angle_mean : float32
            branch_angle_std : float32
            branch_angle_q5 : float32
            branch_angle_q95 : float32
            max_path_dist_to_soma = NULL : float32
            mean_soma_exit_angle = NULL : float32
            """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def load_skel(path, target_unit='um'):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        return skel

    def make(self, key, verbose: bool = False):
        skel_file, post_has_axon = (self.tab_skel_final & key).fetch1('skel_file', 'post_has_axon')
        post_has_axon = 0 if post_has_axon is None else post_has_axon
        if len(self.tab_skel_final.CalibratedRadii & key) > 0:
            post_has_cal = int((self.tab_skel_final.CalibratedRadii & key).fetch1('post_has_cal'))
        else:
            post_has_cal = 0
        morph = load_morph(skel_file, target_unit='um', zlim=self._zlim, to_morphopy=True, morphopy_soma_center=True)

        #if len(morph.get_dendrite_nodes()) < 20 or len(morph.get_branchpoints()) < 1:
        #    return

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            morph_stats = dict(compute_morphometric_statistics(morph).iloc[0])

        row = dict(**key, post_has_cal=post_has_cal, post_has_axon=post_has_axon, **morph_stats)
        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        stats = (self & key).fetch1()
        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        skel = self.load_skel(skel_file)
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        print(stats)
        projection(ax=ax, skel=skel, plane='xy', draw_edges=True, color_by='ntype')
        plt.show()


def compute_morphometric_statistics(neurontree=None, format="wide"):
    """
    Compute various morphometric statistics of a NeuronTree.

    Robust to degenerate / tiny trees: empty arrays are replaced by
    sensible dummy values so all non-nullable schema fields get filled.
    """
    if neurontree is None:
        return None

    # Per-statistic dummy values used when the underlying array is empty.
    # Chosen so downstream stats are not misleading: zero for counts/lengths,
    # zero for angles/asymmetry, 1.0 for tortuosity (a straight segment),
    # 0.0 for radii.
    EMPTY_DUMMY = {
        "radius":       0.0,
        "path_angle":   0.0,
        "tortuosity":   1.0,
        "branch_angle": 0.0,
    }

    def _safe_arr(x):
        a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float)
        return a

    def _get_stats(arr, kind, dummy=0.0):
        arr = _safe_arr(arr)
        if arr.size == 0:
            # Return the dummy for every stat kind so the field is never NaN.
            return float(dummy)
        if kind == "mean":
            return float(np.mean(arr))
        if kind == "median":
            return float(np.median(arr))
        if kind == "std":
            return float(np.std(arr))
        if kind == "q5":
            return float(np.percentile(arr, 5))
        if kind == "q95":
            return float(np.percentile(arr, 95))
        raise NotImplementedError(f"Statistic {kind} not implemented")

    def _safe_max(values, default=0.0):
        values = list(values)
        return float(np.max(values)) if len(values) > 0 else float(default)

    def _safe_sum(values, default=0.0):
        values = list(values)
        return float(np.sum(values)) if len(values) > 0 else float(default)

    def _safe_median(values, default=0.0):
        values = list(values)
        return float(np.median(values)) if len(values) > 0 else float(default)

    def _safe_mean_or_none(values):
        values = list(values)
        return float(np.mean(values)) if len(values) > 0 else None

    # --- gather raw quantities defensively -----------------------------------
    tips = neurontree.get_tips()
    root = neurontree.get_root()

    # radii (excluding soma)
    try:
        radii = neurontree.get_node_attributes("radius")
        if root in radii:
            radii.pop(root)
        radii = np.array(list(radii.values()), dtype=float)
    except Exception:
        radii = np.array([], dtype=float)

    try:
        path_angles = list(neurontree.get_path_angles().values())
    except Exception:
        path_angles = []

    # topological minor — may fail on degenerate trees
    try:
        R = neurontree.get_topological_minor()
    except Exception:
        R = None

    if R is not None:
        try:
            segment_length = R.get_segment_length()
        except Exception:
            segment_length = {}
        terminal_segment_pl = [v for k, v in segment_length.items() if k[1] in tips]
        intermediate_segment_pl = [v for k, v in segment_length.items() if k[1] not in tips]

        try:
            tortuosity = [
                e[2]["path_length"] / e[2]["euclidean_dist"]
                for e in R.edges(data=True)
                if e[2].get("euclidean_dist", 0) > 0
            ]
        except Exception:
            tortuosity = []

        try:
            branch_angles = list(R.get_branch_angles().values())
        except Exception:
            branch_angles = []
    else:
        segment_length = {}
        terminal_segment_pl = []
        intermediate_segment_pl = []
        tortuosity = []
        branch_angles = []

    # --- assemble output -----------------------------------------------------
    z = dict()

    try:
        z["branch_points"] = int(neurontree.get_branchpoints().size)
    except Exception:
        z["branch_points"] = 0
    z["tips"] = int(tips.size) if hasattr(tips, "size") else len(tips)

    try:
        z["total_length"] = _safe_sum(neurontree.get_edge_attributes("path_length").values())
    except Exception:
        z["total_length"] = 0.0
    try:
        z["total_surface"] = _safe_sum(neurontree.get_surface().values())
    except Exception:
        z["total_surface"] = 0.0
    try:
        z["total_volume"] = _safe_sum(neurontree.get_volume().values())
    except Exception:
        z["total_volume"] = 0.0

    # nullable in schema -> use None when unavailable
    try:
        z["max_path_dist_to_soma"] = _safe_mean_or_none([np.max(list(neurontree.get_path_length().values()))])
    except (ValueError, Exception):
        z["max_path_dist_to_soma"] = None
    try:
        z["mean_soma_exit_angle"] = _safe_mean_or_none(neurontree.get_soma_angles())
    except Exception:
        z["mean_soma_exit_angle"] = None

    try:
        z["max_branch_order"] = int(_safe_max(neurontree.get_branch_order().values(), default=0))
    except Exception:
        z["max_branch_order"] = 0

    z["max_segment_path_length"] = _safe_max(segment_length.values(), default=0.0)
    # original used [0] + intermediate; keep that semantics, just safely
    z["median_intermediate_segment_pl"] = _safe_median([0.0] + list(intermediate_segment_pl), default=0.0)
    z["median_terminal_segment_pl"] = _safe_median(terminal_segment_pl, default=0.0)

    for stat in ["median", "mean", "std", "q5", "q95"]:
        z[f"radius_{stat}"]       = _get_stats(radii,         stat, dummy=EMPTY_DUMMY["radius"])
        z[f"path_angle_{stat}"]   = _get_stats(path_angles,   stat, dummy=EMPTY_DUMMY["path_angle"])
        z[f"tortuosity_{stat}"]   = _get_stats(tortuosity,    stat, dummy=EMPTY_DUMMY["tortuosity"])
        z[f"branch_angle_{stat}"] = _get_stats(branch_angles, stat, dummy=EMPTY_DUMMY["branch_angle"])

    # tree asymmetry
    try:
        if R is not None:
            weights, psad = R.get_psad()
            wsum = float(np.sum(list(weights.values()))) if len(weights) else 0.0
            if wsum != 0:
                z["tree_asymmetry"] = float(
                    np.sum([weights[k] * psad[k] for k in psad.keys()]) / wsum
                )
            else:
                z["tree_asymmetry"] = 0.0
        else:
            z["tree_asymmetry"] = 0.0
    except Exception:
        z["tree_asymmetry"] = 0.0

    morph = pd.DataFrame.from_dict(z, orient="index").T
    if format == "long":
        morph = morph.T.reset_index().rename(columns={0: "value", "index": "statistic"})
    return morph
