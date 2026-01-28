import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import pandas as pd
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils import skel_to_morphopy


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
            total_length : float
            total_surface : float
            total_volume : float
            max_branch_order : int
            tree_asymmetry : float
            max_segment_path_length : float
            median_intermediate_segment_pl : float
            median_terminal_segment_pl : float
            radius_median : float
            radius_mean : float
            radius_std : float
            radius_q5 : float
            radius_q95 : float
            path_angle_median : float
            path_angle_mean : float
            path_angle_std : float
            path_angle_q5 : float
            path_angle_q95 : float
            tortuosity_median : float
            tortuosity_mean : float
            tortuosity_std : float
            tortuosity_q5 : float
            tortuosity_q95 : float
            branch_angle_median : float
            branch_angle_mean : float
            branch_angle_std : float
            branch_angle_q5 : float
            branch_angle_q95 : float
            max_path_dist_to_soma = NULL : float
            mean_soma_exit_angle = NULL : float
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

    @staticmethod
    def load_morph(path, target_unit='um', zlim=None, to_morphopy=True):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)

        if zlim is not None:
            zmin, zmax = zlim
            nodes_to_remove = np.where((skel.nodes[:, 2] < zmin) | (skel.nodes[:, 2] > zmax))[0]

            sk.post.prune(
                skel=skel,
                kind="nodes",
                nodes=nodes_to_remove
            )

            if 0 in nodes_to_remove:
                skel = sk.post.reroot(skel, axis='z', mode='max', verbose=False)

        skel.ntype[0] = 1  # Set root to soma

        if to_morphopy:
            morph = skel_to_morphopy(skel=skel, soma_center=True)
            return morph
        else:
            return skel

    def make(self, key, verbose: bool = False):
        skel_file, post_has_axon = (self.tab_skel_final & key).fetch1('skel_file', 'post_has_axon')
        post_has_axon = 0 if post_has_axon is None else post_has_axon
        if len(self.tab_skel_final.CalibratedRadii & key) > 0:
            post_has_cal = int((self.tab_skel_final.CalibratedRadii & key).fetch1('post_has_cal'))
        else:
            post_has_cal = 0
        morph = self.load_morph(skel_file, zlim=self._zlim)

        if len(morph.get_dendrite_nodes()) < 20:
            return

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
    Compute various morphometric statistics of a NeuronTree which is passed as an object

    :param neurontree: NeuronTree instance, holds complete data of an swc file
    :param format: String determines the data format of the returned statistics.
     Options are 'wide'(default) and 'long'. For more information read\n
     http://www.cookbook-r.com/Manipulating_data/Converting_data_between_wide_and_long_format/
    :return: pandas dataframe object with dictionary of all statistics
    """
    if neurontree is None:
        return None

    def _get_stats(arr: np.ndarray | list, kind: str):
        if len(arr) == 0:
            return np.nan
        elif kind == "mean":
            return np.mean(arr)
        elif kind == "median":
            return np.median(arr)
        elif kind == "std":
            return np.std(arr)
        elif kind == 'q5':
            return np.percentile(arr, 5)
        elif kind == 'q95':
            return np.percentile(arr, 95)
        else:
            raise NotImplementedError(f"Statistic {kind} not implemented")

    tips = neurontree.get_tips()
    root = neurontree.get_root()
    # get all radii
    radii = neurontree.get_node_attributes("radius")
    # delete the soma
    radii.pop(root)
    radii = np.array(list(radii.values()))

    path_angles = list(neurontree.get_path_angles().values())

    R = neurontree.get_topological_minor()
    segment_length = R.get_segment_length()
    terminal_segment_pl = [item[1] for item in segment_length.items() if item[0][1] in tips]
    intermediate_segment_pl = [item[1] for item in segment_length.items() if item[0][1] not in tips]

    tortuosity = [e[2]["path_length"] / e[2]["euclidean_dist"] for e in R.edges(data=True)]
    branch_angles = list(R.get_branch_angles().values())

    z = dict()
    z["branch_points"] = neurontree.get_branchpoints().size
    z["tips"] = tips.size

    z["total_length"] = np.sum(list(neurontree.get_edge_attributes("path_length").values()))
    z["total_surface"] = np.sum(list(neurontree.get_surface().values()))
    z["total_volume"] = np.sum(list(neurontree.get_volume().values()))

    z["max_path_dist_to_soma"] = np.max(list(neurontree.get_path_length().values()))
    z["max_branch_order"] = np.max(list(neurontree.get_branch_order().values()))
    z["mean_soma_exit_angle"] = np.mean(neurontree.get_soma_angles())

    z["max_segment_path_length"] = np.max(list(segment_length.values()))
    z["median_intermediate_segment_pl"] = np.median([0] + intermediate_segment_pl)
    z["median_terminal_segment_pl"] = np.median(terminal_segment_pl)

    for stat in ["median", "mean", "std", "q5", "q95"]:
        z[f"radius_{stat}"] = _get_stats(radii, stat)
        z[f"path_angle_{stat}"] = _get_stats(path_angles, stat)
        z[f"tortuosity_{stat}"] = _get_stats(np.array(tortuosity), stat)
        z[f"branch_angle_{stat}"] = _get_stats(np.array(branch_angles), stat)

    # get tree asymmetry
    weights, psad = R.get_psad()
    if np.sum(list(weights.values())) != 0:
        z["tree_asymmetry"] = np.sum(
            [weights[k] * psad[k] for k in psad.keys()]
        ) / np.sum(list(weights.values()))
    else:
        z["tree_asymmetry"] = 0

    morph = pd.DataFrame.from_dict(z, orient="index").T
    if format == "long":
        morph = morph.T.reset_index().rename(columns={0: "value", "index": "statistic"})
    return morph
