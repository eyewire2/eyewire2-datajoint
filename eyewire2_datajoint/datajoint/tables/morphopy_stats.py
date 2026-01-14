import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import pandas as pd
import skeliner as sk
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils import skel_to_morphopy


class MorphoPyStatsTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        post_has_cal : tinyint  # Has radius calibration? 1 = True, 0 = False
        post_has_axon : tinyint  # Has Axon? 1 = True, 0 = False
        ---
        branch_points : int 
        width : float
        depth : float
        height : float
        tips : float
        stems : int
        total_length : float
        avg_thickness : float
        max_thickness : float
        total_surface : float
        total_volume : float
        max_branch_order : float
        max_path_angle : float
        min_path_angle : float
        median_path_angle : float
        max_segment_path_length : float
        median_intermediate_segment_pl : float
        median_terminal_segment_pl : float
        log_max_tortuosity : float
        log_min_tortuosity : float
        log_median_tortuosity : float
        max_branch_angle : float
        min_branch_angle : float
        mean_branch_angle : float
        max_degree : int
        tree_asymmetry : float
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
    def load_morph(path, target_unit='um'):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        skel.ntype[0] = 1  # Set root to soma
        morph = skel_to_morphopy(skel=skel, soma_center=True)
        return morph

    def make(self, key, verbose: bool = False):
        skel_file, post_has_axon = (self.tab_skel_final & key).fetch1('skel_file', 'post_has_axon')
        post_has_axon = 0 if post_has_axon is None else post_has_axon
        if len(self.tab_skel_final.CalibratedRadii & key) > 0:
            post_has_cal = int((self.tab_skel_final.CalibratedRadii & key).fetch1('post_has_cal'))
        else:
            post_has_cal = 0
        morph = self.load_morph(skel_file)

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

    z = dict()
    z["branch_points"] = neurontree.get_branchpoints().size

    extent = neurontree.get_extent()
    z["width"] = extent[0]
    z["depth"] = extent[1]
    z["height"] = extent[2]

    tips = neurontree.get_tips()
    z["tips"] = tips.size

    root = neurontree.get_root()
    z["stems"] = len(neurontree.edges(root))

    z["total_length"] = np.sum(
        list(neurontree.get_edge_attributes("path_length").values())
    )
    # get all radii
    radii = neurontree.get_node_attributes("radius")
    # delete the soma
    radii.pop(root)
    z["avg_thickness"] = np.mean(list(radii.values()))
    z["max_thickness"] = np.max(list(radii.values()))

    z["total_surface"] = np.sum(list(neurontree.get_surface().values()))
    z["total_volume"] = np.sum(list(neurontree.get_volume().values()))

    z["max_path_dist_to_soma"] = np.max(list(neurontree.get_path_length().values()))
    z["max_branch_order"] = np.max(list(neurontree.get_branch_order().values()))

    path_angles = list(neurontree.get_path_angles().values())

    if len(path_angles) > 0:
        z["max_path_angle"] = np.percentile(path_angles, 99.5)
        z["min_path_angle"] = np.min(path_angles)
        z["median_path_angle"] = np.median(path_angles)
    else:
        z["max_path_angle"] = np.nan
        z["min_path_angle"] = np.nan
        z["median_path_angle"] = np.nan
    z["mean_soma_exit_angle"] = np.mean(neurontree.get_soma_angles())

    R = neurontree.get_topological_minor()
    segment_length = R.get_segment_length()
    terminal_segment_pl = [
        item[1] for item in segment_length.items() if item[0][1] in tips
    ]
    intermediate_segment_pl = [
        item[1] for item in segment_length.items() if item[0][1] not in tips
    ]

    z["max_segment_path_length"] = np.max(list(segment_length.values()))
    z["median_intermediate_segment_pl"] = np.median([0] + intermediate_segment_pl)
    z["median_terminal_segment_pl"] = np.median(terminal_segment_pl)

    tortuosity = [
        e[2]["path_length"] / e[2]["euclidean_dist"] for e in R.edges(data=True)
    ]

    z["log_max_tortuosity"] = np.log(np.percentile(tortuosity, 99.5))
    z["log_min_tortuosity"] = np.log(np.min(tortuosity))
    z["log_median_tortuosity"] = np.log(np.median(tortuosity))

    branch_angles = list(R.get_branch_angles().values())
    z["max_branch_angle"] = np.max(branch_angles)
    z["min_branch_angle"] = np.min(branch_angles)
    z["mean_branch_angle"] = np.mean(branch_angles)

    # get maximal degree within data
    if neurontree._nxversion >= 2:
        # changed for version 2.x of networkX
        z["max_degree"] = np.max(
            [item[1] for item in R.get_graph().out_degree() if item[0] != R.get_root()]
        )
    else:
        z["max_degree"] = np.max(
            [
                item[1]
                for item in R.get_graph().out_degree().items()
                if item[0] != R.get_root()
            ]
        )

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