import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from morphopy.computation.feature_presentation import compute_morphometric_statistics
from skeliner.plot import projection

from eyewire2_datajoint.utils import skel_to_morphopy


class MorphoPyStatsTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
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
        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        morph = self.load_morph(skel_file)

        if len(morph.get_dendrite_nodes()) < 20:
            return

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            morph_stats = dict(compute_morphometric_statistics(morph).iloc[0])

        row = dict(**key, **morph_stats)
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
