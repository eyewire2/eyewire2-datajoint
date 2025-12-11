import warnings
from abc import abstractmethod

import datajoint as dj
import matplotlib.cm as cm
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt

from eyewire2_datajoint.utils import skel_to_morphopy


class MorphoPyShollTemplate(dj.Computed):
    database = ""
    _use_dendrites = True  # whether to use dendrites or axons
    _radii = 10 ** np.arange(0.1, 3 + 0.1, 0.2)

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        ---
        sholl_profile : blob 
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

        tree = morph.get_dendritic_tree() if self._use_dendrites else morph.get_axonal_tree()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            counts, radii = tree.get_sholl_intersection_profile(
                proj='xy', steps=None, centroid='soma', radii=self._radii)

        row = dict(**key, sholl_profile=counts)
        self.insert1(row)

    def plot1(self, key=None, logx=True, palette='tab20'):
        from matplotlib.patches import Circle

        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        counts = (self & key).fetch1('sholl_profile')
        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        morph = self.load_morph(skel_file)
        tree = morph.get_dendritic_tree() if self._use_dendrites else morph.get_axonal_tree()

        fig = plt.figure(figsize=(12, 5))

        # Create colormap
        n_radii = len(self._radii)
        cmap = cm.get_cmap(palette, n_radii)

        # Left plot: Morphology with colored Sholl spheres
        ax1 = plt.subplot(121)
        tree.draw_2D(fig, projection='xy')
        ax1.set_xlabel('X (um)')
        ax1.set_ylabel('Y (um)')
        ax1.set_aspect('equal', 'datalim')

        for i, r in enumerate(self._radii):
            color = cmap(i)
            circ1 = Circle((0, 0), r, edgecolor=color, fill=False, linewidth=2, zorder=-10)
            circ2 = Circle((0, 0), r, edgecolor=color, fill=False, linewidth=2, alpha=0.3, zorder=+1000)
            ax1.add_artist(circ1)
            ax1.add_artist(circ2)

        plt.title('Morphology with Sholl spheres')

        # Right plot: Intersection profile with colored points
        ax2 = plt.subplot(122)
        if logx:
            ax2.set_xscale('log')
        ax2.axhline(0, color='black', linewidth=0.8, zorder=0)

        # Plot line in gray
        ax2.plot(self._radii, counts, '-', color='lightgray', linewidth=1, zorder=1)

        # Plot colored points
        for i, (r, c) in enumerate(zip(self._radii, counts)):
            color = cmap(i)
            ax2.plot(r, c, 'o', color=color, markersize=8, zorder=2)
            ax2.text(r, c, str(c), horizontalalignment='right', verticalalignment='top', )

        ax2.set_xlabel('Radial distance (um)')
        ax2.set_ylabel('#intersections')
        plt.title('Intersection profile')

        plt.tight_layout()

    def plot(self, restriction=None, logx=True):
        if restriction is None:
            restriction = dict()

        sholl_profiles = (self & restriction).fetch('sholl_profile')

        fig, ax = plt.subplots(1, 1, figsize=(10, 4))

        for profile in sholl_profiles:
            ax.plot(self._radii, profile, '-', alpha=0.3, lw=0.8)

        ax.set(xlabel='Radial distance (um)', ylabel='#intersections', title='Sholl profiles')

        if logx:
            ax.set_xscale('log')

        plt.tight_layout()
        return fig, ax
