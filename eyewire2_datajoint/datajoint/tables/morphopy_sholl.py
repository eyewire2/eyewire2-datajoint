import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt
from shapely.geometry import MultiLineString

from eyewire2_datajoint.utils import load_skel, skel_to_morphopy_tree


def sholl_intersection_profile_fast(tree, proj="xy", steps=36, centroid="soma", radii=None):
    """Faster equivalent of ``NeuronTree.get_sholl_intersection_profile``.

    A neuron skeleton is a tree (no cycles), so along any single straight edge
    the (squared) distance to the sholl center is a convex function of the
    edge parameter t in [0, 1] - it is maximal at the edge's endpoints and has
    one minimum somewhere on (or clamped to) the edge. That means the number
    of times a circle of radius r crosses an edge is fully determined by three
    precomputed numbers per edge (its closest approach to the center, and its
    two endpoint distances), with no need to solve a line-circle intersection
    or deduplicate intersection points per radius:

    - r <= closest approach: circle never reaches the edge -> 0 crossings
    - closest approach < r <= min(endpoint distances): both endpoints are
      outside/on the circle but the edge dips inside it -> 2 crossings
    - min(endpoint distances) < r <= max(endpoint distances): one endpoint is
      inside, the other outside -> 1 crossing
    - r > max(endpoint distances): the whole edge is inside the circle -> 0

    This lets every radius be evaluated with one vectorized comparison across
    all edges at once instead of a per-radius quadratic solve + point-dedup.

    Matches the signature and return value of
    ``NeuronTree.get_sholl_intersection_profile``.
    """
    G = tree.get_graph()

    if proj == "xy":
        indx = [0, 1]
    elif proj == "xz":
        indx = [0, 2]
    elif proj == "yz":
        indx = [1, 2]
    else:
        raise ValueError("Projection %s not implemented" % proj)

    pos_by_node = {n: np.round(np.asarray(data["pos"])[indx], 2) for n, data in G.nodes(data=True)}
    coords = [(pos_by_node[u], pos_by_node[v]) for u, v in G.edges()]
    # remove illegal (projected-degenerate) edges, matching the baseline
    coords = [c for c in coords if (c[0][0] != c[1][0] or c[0][1] != c[1][1])]

    if len(coords) == 0:
        if radii is None:
            radii = [(0.0 / steps) * k for k in range(1, steps + 1)]
        return [0] * len(radii), [0] + list(radii)

    p1 = np.array([c[0] for c in coords], dtype=float)
    p2 = np.array([c[1] for c in coords], dtype=float)

    if centroid == "centroid":
        lines = MultiLineString([(tuple(c[0]), tuple(c[1])) for c in coords])
        center = np.array(lines.convex_hull.centroid.coords[0], dtype=float)
    elif centroid == "soma":
        center = np.asarray(G.nodes[tree.get_root()]["pos"], dtype=float)[indx]
    else:
        raise ValueError("Centroid %s is not defined" % centroid)

    if radii is None:
        endpoint_dists = np.sqrt(np.maximum(
            np.sum((p1 - center) ** 2, axis=1),
            np.sum((p2 - center) ** 2, axis=1),
        ))
        r_max = np.max(endpoint_dists) if endpoint_dists.size > 0 else 0.0
        radii = [(r_max / steps) * k for k in range(1, steps + 1)]

    d = p2 - p1
    a = np.sum(d * d, axis=1)

    p1c = p1 - center
    p2c = p2 - center
    d1 = np.sqrt(np.sum(p1c * p1c, axis=1))
    d2 = np.sqrt(np.sum(p2c * p2c, axis=1))
    lo_endpoint = np.minimum(d1, d2)
    hi_endpoint = np.maximum(d1, d2)

    # closest approach of the (clamped) edge to the center
    b = 2.0 * np.sum(p1c * d, axis=1)
    t_star = np.clip(-b / (2.0 * a), 0.0, 1.0)
    closest = p1 + t_star[:, None] * d
    closest_dist = np.sqrt(np.sum((closest - center) ** 2, axis=1))

    radii_arr = np.asarray(list(radii), dtype=float)[:, None]  # (n_radii, 1)
    two_crossings = (closest_dist[None, :] < radii_arr) & (radii_arr <= lo_endpoint[None, :])
    one_crossing = (lo_endpoint[None, :] < radii_arr) & (radii_arr <= hi_endpoint[None, :])
    counts = np.sum(2 * two_crossings + one_crossing, axis=1)

    intersections = counts.astype(int).tolist()
    intervals = [0] + list(radii)
    return intersections, intervals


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
            counts, radii = sholl_intersection_profile_fast(
                tree, proj='xy', steps=None, centroid='soma', radii=self._radii)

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
