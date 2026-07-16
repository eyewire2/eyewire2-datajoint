import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt

from eyewire2_datajoint.utils import load_skel, skel_to_morphopy_tree


class MorphoPyShollTemplate(dj.Computed):
    database = ""
    _kind: str = 'dendrites'  # 'dendrites' or 'axon'
    _radii = 10 ** np.arange(0.1, 3 + 0.1, 0.2)
    _zlim = None

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        ---
        sholl_profile_max : int32
        sholl_profile : <blob>
        """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "swc_file IS NOT NULL AND n_nodes>1").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose: bool = False):
        swc_file = (self.tab_skel_final & key).fetch1('swc_file').full_path
        skel = load_skel(swc_file, target_unit='um', zlim=self._zlim)
        tree = skel_to_morphopy_tree(skel, center='soma', kind=self._kind,
                                     min_dendrite_nodes=20, min_branchpoints=1)
        if tree is None:
            return

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            counts, radii = tree.get_sholl_intersection_profile(
                proj='xy', steps=None, centroid='soma', radii=self._radii)

        if verbose:
            print(f"Sholl profile: {counts}")

        row = dict(**key, sholl_profile=counts, sholl_profile_max=max(counts))
        self.insert1(row)

    def plot1(self, key=None, logx: bool | str = 'auto', palette='tab20'):
        from matplotlib.patches import Circle

        if key is None:
            key = np.random.choice(self.fetch('KEY'))
        counts = (self & key).fetch1('sholl_profile')
        swc_file = (self.tab_skel_final & key).fetch1('swc_file').full_path
        skel = load_skel(swc_file, target_unit='um', zlim=self._zlim)
        tree = skel_to_morphopy_tree(skel, center='soma', kind=self._kind)

        fig = plt.figure(figsize=(12, 5))

        # Create colormap
        n_radii = len(self._radii)
        cmap = plt.get_cmap(palette, n_radii)

        # Left plot: Morphology with colored Sholl spheres
        ax1 = plt.subplot(121)
        tree.draw_2D(fig, projection='xy')
        ax1.set_xlabel('X (um)')
        ax1.set_ylabel('Y (um)')
        ax1.set_aspect('equal', 'datalim')

        ax1.plot(0, 0, marker='o', color='red', markersize=8)
        for i, r in enumerate(self._radii):
            color = cmap(i)
            circ1 = Circle((0, 0), r, edgecolor=color, fill=False, linewidth=2, zorder=-10)
            circ2 = Circle((0, 0), r, edgecolor=color, fill=False, linewidth=2, alpha=0.3, zorder=+1000)
            ax1.add_artist(circ1)
            ax1.add_artist(circ2)

        plt.title('Morphology with Sholl spheres')

        # Right plot: Intersection profile with colored points
        ax2 = plt.subplot(122)

        if logx == 'auto':
            logx_ = np.var(np.diff(np.log10(self._radii))) > 0.1
        else:
            logx_ = logx

        if logx_:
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
