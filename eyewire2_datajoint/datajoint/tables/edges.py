from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt

from eyewire2_datajoint.utils import get_bounds


class HitsEdgeTemplate(dj.Computed):
    database = ""
    _min_distance = 1.0

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel
        ---
        n_nodes : int  # Total number of nodes in the skeleton
        n_hits_edges : smallint  # Number of nodes that hit any boundary
        n_hits_zmax : smallint  # Number of nodes that hit the zmax boundary
        n_hits_zmin : smallint  # Number of nodes that hit the zmin boundary
        n_hits_xmax : smallint  # Number of nodes that hit the xmax boundary
        n_hits_xmin : smallint  # Number of nodes that hit the xmin boundary
        n_hits_ymin : smallint  # Number of nodes that hit the ymin boundary
        n_hits_ymax : smallint  # Number of nodes that hit the ymax boundary
        """
        return definition

    @property
    @abstractmethod
    def tab_skel(self):
        pass

    @staticmethod
    def load_skel(path, target_unit='um'):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        return skel

    @property
    def key_source(self):
        try:
            return (self.tab_skel & "skel_file IS NOT NULL").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose: bool = False):
        ew, skel_file = (self.tab_skel & key).fetch1('ew', 'skel_file')
        skel = self.load_skel(skel_file, target_unit='um')

        bounds = get_bounds(ew=ew)
        xmin, xmax, ymin, ymax, zmin, zmax = bounds

        n_hist = count_hits_boundary(
            skel=skel,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            zmin=zmin,
            zmax=zmax,
            min_distance=self._min_distance,
        )

        row = dict(
            **key,
            n_nodes=n_hist['n_nodes'],
            n_hits_edges=n_hist['n_hits_edges'],
            n_hits_zmax=n_hist['n_hits_zmax'],
            n_hits_zmin=n_hist['n_hits_zmin'],
            n_hits_xmax=n_hist['n_hits_xmax'],
            n_hits_xmin=n_hist['n_hits_xmin'],
            n_hits_ymax=n_hist['n_hits_ymax'],
            n_hits_ymin=n_hist['n_hits_ymin'],
        )

        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file, ew = (self.tab_skel & key).fetch1('skel_file', 'ew')
        skel = self.load_skel(skel_file, target_unit='um')

        bounds = get_bounds(ew=ew)
        xmin, xmax, ymin, ymax, zmin, zmax = bounds

        n_hist = count_hits_boundary(
            skel=skel,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            zmin=zmin,
            zmax=zmax,
            min_distance=self._min_distance,
        )

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        sk.plot.projection(skel=skel, ax=ax, plane='xz', draw_edges=True)

        # Highlight nodes that hit boundaries
        for i, dim in enumerate(['x', 'y', 'z']):
            for bound in ['min', 'max']:
                hit_key = f'hits_{dim}{bound}'
                hits = n_hist[hit_key]
                if np.any(hits):
                    ax.scatter(
                        skel.nodes[hits, 0],
                        skel.nodes[hits, 2],
                        s=20,
                        label=f'Hit {dim}{bound}',
                        alpha=0.6
                    )


def count_hits_boundary(
        skel: sk.Skeleton,
        xmin : float | int,
        xmax : float | int,
        ymin : float | int,
        ymax : float | int,
        zmin : float | int,
        zmax : float | int,
        min_distance: float = 1.0,  #  Distance to count as hit (it will almost never be exactly on the boundary)
):
    nodes = skel.nodes
    n_nodes = nodes.shape[0]

    hits_xmin = nodes[:, 0] <= xmin + min_distance
    hits_xmax = nodes[:, 0] >= xmax - min_distance
    hits_ymin = nodes[:, 1] <= ymin + min_distance
    hits_ymax = nodes[:, 1] >= ymax - min_distance
    hits_zmin = nodes[:, 2] <= zmin + min_distance
    hits_zmax = nodes[:, 2] >= zmax - min_distance

    n_hits_xmin = np.sum(hits_xmin)
    n_hits_xmax = np.sum(hits_xmax)
    n_hits_ymin = np.sum(hits_ymin)
    n_hits_ymax = np.sum(hits_ymax)
    n_hits_zmin = np.sum(hits_zmin)
    n_hits_zmax = np.sum(hits_zmax)

    n_hits_edges = np.sum(
        hits_xmin |
        hits_xmax |
        hits_ymin |
        hits_ymax |
        hits_zmin |
        hits_zmax
    )

    return {
        'n_nodes': n_nodes,
        'n_hits_xmin': n_hits_xmin,
        'n_hits_xmax': n_hits_xmax,
        'n_hits_ymin': n_hits_ymin,
        'n_hits_ymax': n_hits_ymax,
        'n_hits_zmin': n_hits_zmin,
        'n_hits_zmax': n_hits_zmax,
        'n_hits_edges': n_hits_edges,
        'hits_xmin': hits_xmin,
        'hits_xmax': hits_xmax,
        'hits_ymin': hits_ymin,
        'hits_ymax': hits_ymax,
        'hits_zmin': hits_zmin,
        'hits_zmax': hits_zmax,
    }
