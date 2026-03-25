from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from scipy.spatial import ConvexHull


class VolumeBoundary:
    """
    Precomputes per-z-bin convex hull XY boundaries from all neuron node positions.

    For each z-bin, a 2D convex hull is computed from all nodes falling in that bin
    (plus neighbouring bins for smoothing). When checking whether a tip hits the
    effective tissue boundary, the distance from the tip to the hull perimeter is used.
    The hit side (xmax / xmin / ymax / ymin) is determined by the outward normal of
    the closest hull edge.
    """

    _SIDE_XMAX = 0
    _SIDE_XMIN = 1
    _SIDE_YMAX = 2
    _SIDE_YMIN = 3

    def __init__(
        self,
        nodes_xyz: np.ndarray,
        z_bin_size: float = 10.0,
        z_smooth_bins: int = 2,
    ):
        """
        Parameters
        ----------
        nodes_xyz : (N, 3) array of all neuron node positions in µm
        z_bin_size : z bin width in µm
        z_smooth_bins : number of neighbouring bins to include on each side for
                        smoothing (effective window = 2*z_smooth_bins + 1 bins)
        """
        z = nodes_xyz[:, 2]
        self.zmin = float(z.min())
        self.zmax = float(z.max())
        self.z_bin_size = z_bin_size

        z_edges = np.arange(self.zmin, self.zmax + z_bin_size, z_bin_size)
        self._z_bin_edges = z_edges
        self._z_bin_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

        self._hull_verts: list[np.ndarray | None] = []

        for i in range(len(self._z_bin_centers)):
            lo = max(0, i - z_smooth_bins)
            hi = min(len(z_edges) - 1, i + z_smooth_bins + 1)
            mask = (z >= z_edges[lo]) & (z < z_edges[hi])
            pts_xy = nodes_xyz[mask, :2]

            if len(pts_xy) >= 3:
                hull = ConvexHull(pts_xy)
                verts = pts_xy[hull.vertices]
                self._hull_verts.append(_ensure_ccw(verts))
            else:
                self._hull_verts.append(None)

    def save(self, path: str) -> None:
        """
        Save the boundary to a .npz file for later reloading.

        Hull vertices are stored as a padded 3-D array; empty bins are
        represented by rows of NaN.
        """
        max_verts = max((v.shape[0] for v in self._hull_verts if v is not None), default=0)
        n_bins = len(self._hull_verts)
        hull_array = np.full((n_bins, max_verts, 2), np.nan)
        for i, v in enumerate(self._hull_verts):
            if v is not None:
                hull_array[i, : v.shape[0]] = v
        np.savez(
            path,
            hull_array=hull_array,
            z_bin_edges=self._z_bin_edges,
            zmin=self.zmin,
            zmax=self.zmax,
            z_bin_size=self.z_bin_size,
        )

    @classmethod
    def load(cls, path: str) -> "VolumeBoundary":
        """Load a VolumeBoundary previously saved with save()."""
        data = np.load(path)
        obj = cls.__new__(cls)
        obj.zmin = float(data['zmin'])
        obj.zmax = float(data['zmax'])
        obj.z_bin_size = float(data['z_bin_size'])
        obj._z_bin_edges = data['z_bin_edges']
        obj._z_bin_centers = 0.5 * (obj._z_bin_edges[:-1] + obj._z_bin_edges[1:])
        hull_array = data['hull_array']
        obj._hull_verts = []
        for row in hull_array:
            valid = ~np.isnan(row[:, 0])
            obj._hull_verts.append(row[valid] if valid.any() else None)
        return obj

    def _bin_index(self, z: float | np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self._z_bin_edges[1:], z)
        return np.clip(idx, 0, len(self._hull_verts) - 1).astype(int)

    def check_hits(self, tips_xyz: np.ndarray, min_distance: float) -> dict:
        """
        Check which tips are within min_distance of the effective tissue boundary.

        Z boundaries use the global zmin/zmax of the volume.
        XY boundaries use the per-z-bin convex hull perimeter; hit side is
        classified by the outward normal of the closest hull edge.

        Parameters
        ----------
        tips_xyz : (T, 3) array of tip positions in µm
        min_distance : distance threshold in µm

        Returns
        -------
        dict with scalar counts (n_*) and boolean arrays (hits_*) for plotting.
        """
        n_tips = len(tips_xyz)

        hits_zmin = tips_xyz[:, 2] <= self.zmin + min_distance
        hits_zmax = tips_xyz[:, 2] >= self.zmax - min_distance

        xy_dists = np.full(n_tips, np.inf)
        side_codes = np.full(n_tips, -1, dtype=int)

        bin_indices = self._bin_index(tips_xyz[:, 2])
        for bin_idx in np.unique(bin_indices):
            hull_verts = self._hull_verts[bin_idx]
            if hull_verts is None:
                continue
            mask = bin_indices == bin_idx
            dists, sides = _points_to_hull_distances(tips_xyz[mask, :2], hull_verts)
            xy_dists[mask] = dists
            side_codes[mask] = sides

        hits_xy = xy_dists <= min_distance
        hits_xmax = hits_xy & (side_codes == self._SIDE_XMAX)
        hits_xmin = hits_xy & (side_codes == self._SIDE_XMIN)
        hits_ymax = hits_xy & (side_codes == self._SIDE_YMAX)
        hits_ymin = hits_xy & (side_codes == self._SIDE_YMIN)
        hits_boundary = hits_xy | hits_zmin | hits_zmax

        return dict(
            n_tips=n_tips,
            n_hits_boundary=int(np.sum(hits_boundary)),
            n_hits_zmax=int(np.sum(hits_zmax)),
            n_hits_zmin=int(np.sum(hits_zmin)),
            n_hits_xmax=int(np.sum(hits_xmax)),
            n_hits_xmin=int(np.sum(hits_xmin)),
            n_hits_ymax=int(np.sum(hits_ymax)),
            n_hits_ymin=int(np.sum(hits_ymin)),
            # boolean arrays for plotting
            hits_boundary=hits_boundary,
            hits_zmax=hits_zmax,
            hits_zmin=hits_zmin,
            hits_xmax=hits_xmax,
            hits_xmin=hits_xmin,
            hits_ymax=hits_ymax,
            hits_ymin=hits_ymin,
        )


def _ensure_ccw(verts: np.ndarray) -> np.ndarray:
    """Return vertices in counter-clockwise order (flip if clockwise)."""
    # Shoelace signed area: positive = CCW
    xs, ys = verts[:, 0], verts[:, 1]
    area = np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys)
    if area < 0:
        return verts[::-1]
    return verts


def _points_to_hull_distances(
    points_xy: np.ndarray,
    hull_verts_ccw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized: minimum distance from each point to a CCW convex hull boundary,
    and the side classification of the closest edge.

    Returns
    -------
    distances : (T,) array of distances to hull perimeter
    side_codes : (T,) int array  0=xmax, 1=xmin, 2=ymax, 3=ymin
    """
    n_pts = len(points_xy)
    n_edges = len(hull_verts_ccw)

    min_dists = np.full(n_pts, np.inf)
    best_nx = np.zeros(n_pts)
    best_ny = np.zeros(n_pts)

    for i in range(n_edges):
        a = hull_verts_ccw[i]
        b = hull_verts_ccw[(i + 1) % n_edges]
        ab = b - a  # (2,)
        ab_sq = float(ab @ ab)
        if ab_sq == 0.0:
            continue

        ap = points_xy - a  # (T, 2)
        t = np.clip(ap @ ab / ab_sq, 0.0, 1.0)  # (T,)
        proj = a + t[:, np.newaxis] * ab  # (T, 2)
        dists = np.linalg.norm(points_xy - proj, axis=1)  # (T,)

        # Outward normal of CCW edge: rotate edge 90° clockwise → (dy, -dx)
        nx, ny = ab[1], -ab[0]
        mag = np.sqrt(nx * nx + ny * ny)
        nx, ny = nx / mag, ny / mag

        update = dists < min_dists
        min_dists[update] = dists[update]
        best_nx[update] = nx
        best_ny[update] = ny

    # Classify by dominant outward-normal component
    x_dominant = np.abs(best_nx) >= np.abs(best_ny)
    side_codes = np.where(
        x_dominant,
        np.where(best_nx > 0, 0, 1),   # 0=xmax, 1=xmin
        np.where(best_ny > 0, 2, 3),   # 2=ymax, 3=ymin
    ).astype(int)

    return min_dists, side_codes


class HitsEdgeTemplate(dj.Computed):
    database = ""
    _min_distance = 1.0

    # Option 1 – provide a pre-saved boundary file (preferred for repeated use):
    #   MyTable._boundary_file = "/path/to/boundary.npz"
    # Option 2 – provide raw node positions to compute the boundary on first call:
    #   MyTable._all_nodes_xyz = np.vstack([skel.nodes for skel in all_skels])
    _boundary_file: str | None = None
    _all_nodes_xyz: np.ndarray | None = None
    _z_bin_size: float = 10.0    # µm per z-bin (used only when computing from nodes)
    _z_smooth_bins: int = 2      # neighbouring bins included for hull smoothing
    _volume_boundary: VolumeBoundary | None = None

    @property
    def definition(self):
        return f"""
        -> self.tab_skel
        ---
        n_dendrite_nodes : int      # Number of dendritic nodes (ntype=3)
        n_hits_boundary : smallint  # Dendritic nodes hitting any effective boundary
        n_hits_zmax : smallint
        n_hits_zmin : smallint
        n_hits_xmax : smallint      # Hits near xmax side of per-z convex hull
        n_hits_xmin : smallint
        n_hits_ymax : smallint
        n_hits_ymin : smallint
        """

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

    @classmethod
    def get_volume_boundary(cls) -> VolumeBoundary:
        """Return the cached VolumeBoundary, loading or computing it on first call."""
        if cls._volume_boundary is None:
            if cls._boundary_file is not None:
                cls._volume_boundary = VolumeBoundary.load(cls._boundary_file)
            elif cls._all_nodes_xyz is not None:
                cls._volume_boundary = VolumeBoundary(
                    nodes_xyz=cls._all_nodes_xyz,
                    z_bin_size=cls._z_bin_size,
                    z_smooth_bins=cls._z_smooth_bins,
                )
            else:
                raise ValueError(
                    f"{cls.__name__}: set either _boundary_file (path to a saved "
                    ".npz) or _all_nodes_xyz ((N,3) µm array) before populate()."
                )
        return cls._volume_boundary

    def make(self, key):
        skel_file = (self.tab_skel & key).fetch1('skel_file')
        skel = self.load_skel(skel_file, target_unit='um')

        dendrite_nodes = skel.nodes[skel.ntype == 3]

        boundary = self.get_volume_boundary()
        result = boundary.check_hits(dendrite_nodes, min_distance=self._min_distance)

        self.insert1(dict(
            **key,
            n_dendrite_nodes=result['n_tips'],
            n_hits_boundary=result['n_hits_boundary'],
            n_hits_zmax=result['n_hits_zmax'],
            n_hits_zmin=result['n_hits_zmin'],
            n_hits_xmax=result['n_hits_xmax'],
            n_hits_xmin=result['n_hits_xmin'],
            n_hits_ymax=result['n_hits_ymax'],
            n_hits_ymin=result['n_hits_ymin'],
        ))

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        skel_file = (self.tab_skel & key).fetch1('skel_file')
        skel = self.load_skel(skel_file, target_unit='um')

        dendrite_nodes = skel.nodes[skel.ntype == 3]

        boundary = self.get_volume_boundary()
        result = boundary.check_hits(dendrite_nodes, min_distance=self._min_distance)

        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        sk.plot.projection(skel=skel, ax=ax, plane='xz', draw_edges=True)

        colors = dict(
            hits_zmax='red', hits_zmin='blue',
            hits_xmax='green', hits_xmin='orange',
            hits_ymax='purple', hits_ymin='brown',
        )
        for side, color in colors.items():
            hits = result[side]
            if np.any(hits):
                ax.scatter(
                    dendrite_nodes[hits, 0],
                    dendrite_nodes[hits, 2],
                    s=20, label=side, alpha=0.6, color=color,
                )

        ax.legend()
        return fig, ax
