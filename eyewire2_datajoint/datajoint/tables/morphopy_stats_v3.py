import time
import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import pandas as pd
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils import load_morph


class MorphoPyStatAllTemplate(dj.Computed):
    database = ""
    _zlim = None
    _rlim = None 
    _r_center = 'soma'
    _radius_metric = 'calibrated'

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            post_has_axon : bool  # Has Axon?
            ---
            branch_points : int32
            width : float32
            depth : float32
            height : float32
            stems : int32
            tips : int32
            total_length : float32
            total_surface : float32
            total_volume : float32
            max_branch_order : int32
            tree_asymmetry : float32
            max_segment_path_length : float32
            median_intermediate_segment_pl : float32
            median_terminal_segment_pl : float32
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
            radius_median : float32
            radius_mean : float32
            radius_std : float32
            radius_q5 : float32
            radius_q95 : float32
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

    def make(self, key, verbose=False, dry_run=False, timeit=False):
        skel_file, post_has_axon = (self.tab_skel_final & key).fetch1('skel_file', 'post_has_axon')
        skel_file = skel_file.full_path
        post_has_axon = 0 if post_has_axon is None else post_has_axon

        t0 = time.time()
        morph = load_morph(skel_file, target_unit='um',
                           zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, 
                           to_morphopy=True, morphopy_soma_center=True, morphopy_radius_metric=self._radius_metric,
                           verbose=verbose)

        t1 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            morph_stats = dict(compute_morphometric_statistics(
                neurontree=morph, incl_no_radii=True, incl_radii=True).iloc[0])

        t2 = time.time()

        row = dict(**key, post_has_axon=post_has_axon, **morph_stats)
        if not dry_run:
            self.insert1(row)

        t3 = time.time()
        if timeit:
            print(f"[make] load_morph took {t1 - t0:.2f} seconds")
            print(f"[make] compute_morphometric_statistics took {t2 - t1:.2f} seconds")
            print(f"[make] insert1 took {t3 - t2:.2f} seconds")
            print(f"[make] Total time: {t3 - t0:.2f} seconds")


    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        stats = (self & key).fetch1()
        skel_file = (self.tab_skel_final.proj('skel_file', post_has_axon_='post_has_axon') & key).fetch1('skel_file').full_path
        skel = load_morph(skel_file, target_unit='um',
                          zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, drop_axon=True,
                          to_morphopy=False, verbose=False)
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        print(stats)
        projection(ax=ax, skel=skel, plane='xy', draw_edges=True, color_by='ntype')
        plt.show()


class MorphoPyStatRadiiTemplate(dj.Computed):
    database = ""
    _zlim = None
    _rlim = None
    _r_center = 'soma'
    _radius_metric = 'calibrated'

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            post_has_axon : bool  # Has Axon? 1 = True, 0 = False
            ---
            total_surface : float32
            total_volume : float32
            radius_median : float32
            radius_mean : float32
            radius_std : float32
            radius_q5 : float32
            radius_q95 : float32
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

    def make(self, key, verbose=False, dry_run=False, timeit=False):      
        skel_file, post_has_axon = (self.tab_skel_final & key).fetch1('skel_file', 'post_has_axon')
        skel_file = skel_file.full_path
        post_has_axon = False if post_has_axon is None else bool(post_has_axon)

        t0 = time.time()
        morph = load_morph(skel_file, target_unit='um',
                        zlim=self._zlim, rlim=self._rlim, r_center=self._r_center,
                        to_morphopy=True, morphopy_soma_center=True, morphopy_radius_metric=self._radius_metric,
                        verbose=verbose)
        t1 = time.time()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            morph_stats = dict(compute_morphometric_statistics(
                neurontree=morph, incl_no_radii=False, incl_radii=True).iloc[0])

        t2 = time.time()

        row = dict(**key, post_has_axon=post_has_axon, **morph_stats)
        if not dry_run:
            self.insert1(row)

        t3 = time.time()
        if timeit:
            print(f"[make] load_morph took {t1 - t0:.2f} seconds")
            print(f"[make] compute_morphometric_statistics took {t2 - t1:.2f} seconds")
            print(f"[make] insert1 took {t3 - t2:.2f} seconds")
            print(f"[make] Total time: {t3 - t0:.2f} seconds")

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        stats = (self & key).fetch1()
        skel_file = (self.tab_skel_final.proj('skel_file', post_has_axon_='post_has_axon') & key).fetch1('skel_file').full_path
        skel = load_morph(skel_file, target_unit='um',
                          zlim=self._zlim, rlim=self._rlim, r_center=self._r_center, drop_axon=True,
                          to_morphopy=False, verbose=False)
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        print(stats)
        projection(ax=ax, skel=skel, plane='xy', draw_edges=True, color_by='ntype')
        plt.show()


class MorphoPyStatAxonTemplate(dj.Computed):
    database = ""
    _zlim = None
    _rlim = None
    _r_center = 'soma'
    _radius_metric = 'calibrated'

    @property
    def definition(self):
        definition = f"""
            -> self.tab_skel_final
            post_has_axon : bool  # Has Axon?
            ---
            branch_points : int32
            total_length : float32
            path_angle_median : float32
            path_angle_mean : float32
            path_angle_std : float32
            path_angle_q5 : float32
            path_angle_q95 : float32
            max_path_dist_to_soma = NULL : float32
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

    def make(self, key, verbose=False, dry_run=False, timeit=False):
        skel_file, post_has_axon = (self.tab_skel_final & key).fetch1('skel_file', 'post_has_axon')
        skel_file = skel_file.full_path
        post_has_axon = False if post_has_axon is None else bool(post_has_axon)

        t0 = time.time()
        morph = load_morph(skel_file, target_unit='um',
                           zlim=self._zlim, rlim=self._rlim, r_center=self._r_center,
                           drop_axon=False, to_morphopy=True, morphopy_soma_center=True,
                           morphopy_radius_metric=self._radius_metric, verbose=verbose)

        axon_tree = morph.get_axonal_tree()

        t1 = time.time()

        def _safe_arr(x):
            a = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float)
            return a

        def _stat(arr, kind):
            arr = _safe_arr(arr)
            if arr.size == 0:
                return 0.0
            return float({"mean": np.mean, "median": np.median, "std": np.std,
                          "q5": lambda a: np.percentile(a, 5),
                          "q95": lambda a: np.percentile(a, 95)}[kind](arr))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)

            try:
                branch_points = int(axon_tree.get_branchpoints().size)
            except Exception:
                branch_points = 0

            try:
                lengths = list(axon_tree.get_edge_attributes("path_length").values())
                total_length = float(np.sum(lengths)) if lengths else 0.0
            except Exception:
                total_length = 0.0

            try:
                path_angles = list(axon_tree.get_path_angles().values())
            except Exception:
                path_angles = []

            try:
                pl = list(axon_tree.get_path_length().values())
                max_path_dist_to_soma = float(np.max(pl)) if pl else None
            except Exception:
                max_path_dist_to_soma = None

        t2 = time.time()

        row = dict(
            **key,
            post_has_axon=post_has_axon,
            branch_points=branch_points,
            total_length=total_length,
            path_angle_median=_stat(path_angles, "median"),
            path_angle_mean=_stat(path_angles, "mean"),
            path_angle_std=_stat(path_angles, "std"),
            path_angle_q5=_stat(path_angles, "q5"),
            path_angle_q95=_stat(path_angles, "q95"),
            max_path_dist_to_soma=max_path_dist_to_soma,
        )
        if not dry_run:
            self.insert1(row)

        t3 = time.time()
        if timeit:
            print(f"[make] load_morph took {t1 - t0:.2f} seconds")
            print(f"[make] compute axon stats took {t2 - t1:.2f} seconds")
            print(f"[make] insert1 took {t3 - t2:.2f} seconds")
            print(f"[make] Total time: {t3 - t0:.2f} seconds")


def compute_morphometric_statistics(neurontree=None, incl_no_radii=True, incl_radii=True, format="wide", verbose=False):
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

    # --- assemble output -----------------------------------------------------
    root = neurontree.get_root()
    z = dict()

    if incl_no_radii:
        # --- gather raw quantities defensively -----------------------------------
        tips = neurontree.get_tips()

        try:
            path_angles = list(neurontree.get_path_angles().values())
        except Exception as e:
            print(f"[morphopy] path_angles failed: {e}")
            path_angles = []

        # topological minor — may fail on degenerate trees
        try:
            R = neurontree.get_topological_minor()
        except Exception as e:
            print(f"[morphopy] get_topological_minor failed: {e}")
            R = None

        if R is not None:
            try:
                segment_length = R.get_segment_length()
            except Exception as e:
                print(f"[morphopy] segment_length failed: {e}")
                segment_length = {}
            terminal_segment_pl = [v for k, v in segment_length.items() if k[1] in tips]
            intermediate_segment_pl = [v for k, v in segment_length.items() if k[1] not in tips]

            try:
                tortuosity = [
                    e[2]["path_length"] / e[2]["euclidean_dist"]
                    for e in R.edges(data=True)
                    if e[2].get("euclidean_dist", 0) > 0
                ]
            except Exception as e:
                print(f"[morphopy] tortuosity failed: {e}")
                tortuosity = []

            try:
                branch_angles = list(R.get_branch_angles().values())
            except Exception as e:
                print(f"[morphopy] branch_angles failed: {e}")
                branch_angles = []
        else:
            segment_length = {}
            terminal_segment_pl = []
            intermediate_segment_pl = []
            tortuosity = []
            branch_angles = []

        extent = neurontree.get_extent()
        z["width"] = extent[0]
        z["depth"] = extent[1]
        z["height"] = extent[2]

        z["tips"] = int(tips.size) if hasattr(tips, "size") else len(tips)
        z["stems"] = len(neurontree.edges(root))

        try:
            z["branch_points"] = int(neurontree.get_branchpoints().size)
        except Exception as e:
            print(f"[morphopy] branch_points failed: {e}")
            z["branch_points"] = 0
        try:
            z["total_length"] = _safe_sum(neurontree.get_edge_attributes("path_length").values())
        except Exception as e:
            print(f"[morphopy] total_length failed: {e}")
            z["total_length"] = 0.0

        # nullable in schema -> use None when unavailable
        try:
            z["max_path_dist_to_soma"] = _safe_mean_or_none([np.max(list(neurontree.get_path_length().values()))])
        except Exception as e:
            print(f"[morphopy] max_path_dist_to_soma failed: {e}")
            z["max_path_dist_to_soma"] = None
        try:
            z["mean_soma_exit_angle"] = _safe_mean_or_none(neurontree.get_soma_angles())
        except Exception as e:
            print(f"[morphopy] mean_soma_exit_angle failed: {e}")
            z["mean_soma_exit_angle"] = None

        try:
            z["max_branch_order"] = int(_safe_max(neurontree.get_branch_order().values(), default=0))
        except Exception as e:
            print(f"[morphopy] max_branch_order failed: {e}")
            z["max_branch_order"] = 0

        z["max_segment_path_length"] = _safe_max(segment_length.values(), default=0.0)
        # original used [0] + intermediate; keep that semantics, just safely
        z["median_intermediate_segment_pl"] = _safe_median([0.0] + list(intermediate_segment_pl), default=0.0)
        z["median_terminal_segment_pl"] = _safe_median(terminal_segment_pl, default=0.0)

        for stat in ["median", "mean", "std", "q5", "q95"]:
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
        except Exception as e:
            print(f"[morphopy] tree_asymmetry failed: {e}")
            z["tree_asymmetry"] = 0.0

    if incl_radii:
        # radii (excluding soma)
        try:
            radii = neurontree.get_node_attributes("radius")
            if root in radii:
                radii.pop(root)
            radii = np.array(list(radii.values()), dtype=float)
        except Exception as e:
            print(f"[morphopy] radii failed: {e}")
            radii = np.array([], dtype=float)

        for stat in ["median", "mean", "std", "q5", "q95"]:
            z[f"radius_{stat}"] = _get_stats(radii, stat, dummy=EMPTY_DUMMY["radius"])

        try:
            z["total_surface"] = _safe_sum(neurontree.get_surface().values())
        except Exception as e:
            print(f"[morphopy] total_surface failed: {e}")
            z["total_surface"] = 0.0
        try:
            z["total_volume"] = _safe_sum(neurontree.get_volume().values())
        except Exception as e:
            print(f"[morphopy] total_volume failed: {e}")
            z["total_volume"] = 0.0

    morph = pd.DataFrame.from_dict(z, orient="index").T
    if format == "long":
        morph = morph.T.reset_index().rename(columns={0: "value", "index": "statistic"})
    return morph
