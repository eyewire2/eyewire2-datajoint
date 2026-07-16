from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt
from skeliner.plot import projection

from eyewire2_datajoint.utils import load_skel, skel_to_morphopy_tree


class MorphoPyDistsTemplate(dj.Computed):
    database = ""
    _kind: str = 'dendrites'  # 'dendrites' or 'axon'
    _zlim = None
    _statistics = {
        'branch_order': np.arange(0.5, 200.5 + 0.1, 10),
        'strahler_order': np.arange(0.5, 20.5 + 0.1, 1),
        'branch_angle': np.arange(0, 180 + 0.1, 10),
        'path_angle': np.arange(0, 180 + 0.1, 10),
        'root_angle': np.arange(0, 180 + 0.1, 10),
        'thickness': np.arange(0, 3 + 0.1, 0.1),
        'segment_length': 10. ** np.arange(-1, 3 + 0.1, 0.5),
        'path_length': 10. ** np.arange(-1, 3 + 0.1, 0.5),
        'radial_dist': 10. ** np.arange(-1, 3 + 0.1, 0.5),
    }

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        ---
        branch_order : <blob>
        strahler_order : <blob>
        branch_angle : <blob>
        path_angle : <blob>
        root_angle : <blob>
        thickness : <blob>
        segment_length : <blob>
        path_length : <blob>
        radial_dist : <blob>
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

    def make(self, key, verbose: bool = False):
        skel_file = (self.tab_skel_final & key).fetch1('skel_file').full_path
        skel = load_skel(skel_file, target_unit='um', zlim=self._zlim)
        tree = skel_to_morphopy_tree(skel, center='soma', kind=self._kind,
                                     min_dendrite_nodes=20, min_branchpoints=1)
        if tree is None:
            return

        tree_minor = tree.get_topological_minor()

        morph_dists = dict()
        for stat, bins in self._statistics.items():
            tree_compute = tree_minor if stat in ['branch_order', 'strahler_order', 'root_angle'] else tree
            dist, edges = tree_compute.get_histogram(stat, bins=bins)
            morph_dists[stat] = dist

        row = dict(**key, **morph_dists)
        self.insert1(row)

    def plot1(self, key=None):
        from matplotlib.patches import Circle
        
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file, swc_file = (self.tab_skel_final & key).fetch1('skel_file', 'swc_file')
        skel_file = skel_file.full_path
        swc_file = swc_file.full_path if swc_file is not None else None
        skel = load_skel(swc_file or skel_file, target_unit='um')
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        projection(ax=ax, skel=skel, plane='xy', draw_edges=True, color_by='ntype')
        plt.show()

        dists = (self & key).fetch1()

        nrows = int(np.ceil(len(self._statistics) / 3))
        ncols = int(np.ceil(len(self._statistics) / nrows))

        fig, axs = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
        for i, (stat, bins) in enumerate(self._statistics.items()):
            ax = axs.flatten()[i]
            ax.bar(0.5 * (bins[:-1] + bins[1:]), dists[stat], width=np.diff(bins), align='center', edgecolor='k')
            ax.set_title(stat)
            ax.set_xlim(bins[0], bins[-1])
            if np.var(np.diff(bins)) > 0.1:
                ax.set_xscale('log')
            ax.set_xlabel('Value')
            ax.set_ylabel('Frequency')
        plt.tight_layout()
        plt.show()
