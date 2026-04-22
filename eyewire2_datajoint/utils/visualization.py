"""Visualization utilities for eyewire2_datajoint.

This module contains functions for visualizing neuron data, particularly
for plotting flattened neurons in various views (top-view, side-view).
"""

import os
import pathlib
from itertools import cycle

import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from matplotlib.ticker import FuncFormatter

# Voxel scale factors
S_XY = 1000 / 16  # 62.5  vox per µm   (X and Y)
S_Z = 1000 / 40  # 25    vox per µm   (Z)


def read_swc(path):
    """Read an SWC file and return its contents as a numpy array.

    Args:
        path: Path to the SWC file.

    Returns:
        numpy.ndarray: The contents of the SWC file.
    """
    return np.loadtxt(path, dtype=float)


def deduplicate(paths):
    """Remove duplicate paths based on the stem of the filename.

    Args:
        paths: List of paths to deduplicate.

    Returns:
        list: Deduplicated list of paths.
    """
    seen, keep = set(), []
    for p in sorted(paths):
        ident = p.stem.split('_')[0]
        if ident not in seen:
            keep.append(p)
            seen.add(ident)
    return keep


def segments_xyz(nodes):
    """Extract segments from nodes.

    Args:
        nodes: Numpy array of nodes.

    Returns:
        tuple: (parent_nodes, child_nodes) where each is a numpy array of shape (N, 3).
    """
    ids = nodes[:, 0].astype(int)
    parents = nodes[:, 6].astype(int)
    valid = parents != -1
    child_ix = np.where(valid)[0]
    parent_ix = np.searchsorted(ids, parents[valid])
    return nodes[parent_ix, 2:5], nodes[child_ix, 2:5]


def add_circles(ax, circs, cols):
    """Add circles to a matplotlib axis.

    Args:
        ax: Matplotlib axis.
        circs: List of Circle patches.
        cols: List of colors for the circles.
    """
    ax.add_collection(PatchCollection(circs, facecolor=cols, edgecolor='none',
                                      alpha=.6, match_original=True))


def make_formatter(scale):
    """Return a formatter that converts µm → voxel index.

    Args:
        scale: Scale factor to convert µm to voxel index.

    Returns:
        FuncFormatter: A formatter for matplotlib axes.
    """
    return FuncFormatter(lambda x, _pos: f"{int(x * scale)}")


def get_data_paths(cell_type):
    """Get paths to SWC files for a specific cell type.

    Args:
        cell_type: Type of cell to get paths for (e.g., "sac-on", "sac-off", "gcl-calcium").

    Returns:
        list: List of paths to SWC files.
    """
    from eyewire2_datajoint import utils

    data_dir = os.path.join(utils.get_data_path(), 'swc-flat')
    data_dir = os.path.join(data_dir, sorted(os.listdir(data_dir))[-1])
    base = pathlib.Path(data_dir)

    return deduplicate((base / cell_type).glob("*.swc"))


def process_cell_xy(path, containers, color=None):
    """Process a cell for top-view (X-Y) visualization.

    Args:
        path: Path to the SWC file.
        containers: Dictionary of containers for storing visualization data.
        color: Color to use for the cell. If None, a color will be generated.

    Returns:
        tuple: (color, soma_position) where color is the color used for the cell
               and soma_position is the position of the soma.
    """
    if color is None:
        color = next(containers.get('colors', cycle(plt.get_cmap('tab20').colors)))

    nodes = read_swc(path)

    # soma
    soma = nodes[0, 2:5]
    r = nodes[0, 5]
    circle = Circle((soma[0], soma[1]), r)

    containers['circs'].append(circle)
    containers['circ_cols'].append(color)
    containers['bounds'].append(soma[:2])

    # neurite segments
    p, c = segments_xyz(nodes)
    seg_xy = np.stack([p[:, :2], c[:, :2]], axis=1)
    containers['lines'].extend(seg_xy)
    containers['cols'].extend([color] * len(p))

    return color, soma


def process_cell_side_view(path, containers, color=None):
    """Process a cell for side-view (X-Z, Y-Z) visualization.

    Args:
        path: Path to the SWC file.
        containers: Dictionary of containers for storing visualization data.
        color: Color to use for the cell. If None, a color will be generated.

    Returns:
        color: The color used for the cell.
    """
    if color is None:
        color = next(containers.get('colors', cycle(plt.get_cmap('tab20').colors)))

    nodes = read_swc(path)
    soma = nodes[0, 2:5]
    r = nodes[0, 5]

    containers['circs_xz'].append(Circle((soma[0], soma[2]), r))
    containers['circs_yz'].append(Circle((soma[1], soma[2]), r))

    p, c = segments_xyz(nodes)
    seg_xz = np.stack([p[:, [0, 2]], c[:, [0, 2]]], axis=1)
    seg_yz = np.stack([p[:, [1, 2]], c[:, [1, 2]]], axis=1)

    containers['lines_xz'].extend(seg_xz)
    containers['lines_yz'].extend(seg_yz)

    return color


def create_top_view_figure(containers, title=None, figsize=(12, 6)):
    """Create a top-view (X-Y) figure.

    Args:
        containers: Dictionary of containers with visualization data.
        title: Title for the figure. If None, no title will be set.
        figsize: Size of the figure.

    Returns:
        tuple: (fig, ax) where fig is the matplotlib figure and ax is the axis.
    """
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    ax = fig.add_subplot(111)

    ax.add_collection(LineCollection(containers['lines'], colors=containers['cols'], lw=.4, alpha=.9))
    add_circles(ax, containers['circs'], containers['circ_cols'])

    ax.set_aspect('equal')
    ax.xaxis.set_major_formatter(make_formatter(S_XY))
    ax.yaxis.set_major_formatter(make_formatter(S_XY))
    ax.set_xlabel("X (voxel)")
    ax.set_ylabel("Y (voxel)")
    if title:
        ax.set_title(title, fontsize=10)
    ax.autoscale()

    return fig, ax


def create_side_view_figure(containers, title_xz=None, title_yz=None, figsize=(8, 4)):
    """Create a side-view (X-Z, Y-Z) figure.

    Args:
        containers: Dictionary of containers with visualization data.
        title_xz: Title for the X-Z view. If None, a default title will be used.
        title_yz: Title for the Y-Z view. If None, a default title will be used.
        figsize: Size of the figure.

    Returns:
        tuple: (fig, axs) where fig is the matplotlib figure and axs is a dictionary of axes.
    """
    fig = plt.figure(figsize=figsize, constrained_layout=True)
    mosaic = """
    A
    B
    """
    axs = fig.subplot_mosaic(mosaic, gridspec_kw={'hspace': 0.025})
    ax_xz, ax_yz = axs['A'], axs['B']

    # neurites
    ax_xz.add_collection(
        LineCollection(containers['lines_xz'], colors=containers.get('color', 'tab:blue'), lw=.4, alpha=.9))
    ax_yz.add_collection(
        LineCollection(containers['lines_yz'], colors=containers.get('color', 'tab:blue'), lw=.4, alpha=.9))

    # somata
    ax_xz.add_collection(
        PatchCollection(containers['circs_xz'], facecolor=containers.get('color', 'tab:blue'), edgecolor='none',
                        alpha=.6))
    ax_yz.add_collection(
        PatchCollection(containers['circs_yz'], facecolor=containers.get('color', 'tab:blue'), edgecolor='none',
                        alpha=.6))

    for name, ax in axs.items():
        ax.set_aspect('equal')
        ax.xaxis.set_major_formatter(make_formatter(S_XY))
        ax.yaxis.set_major_formatter(make_formatter(S_Z))
        ax.set_xlabel({'A': 'X', 'B': 'Y'}[name])
        ax.set_ylabel("Z (voxel)")
        ax.set_title({'A': title_xz or '(A) X-Z view', 'B': title_yz or '(B) Y–Z view'}[name],
                     fontsize=10)
        ax.autoscale()

    return fig, axs


def plot_xy_profiles(ax, xy_dist, hull, com_hull, xy_x, xy_y, normed_arbor, com_xy):
    im = ax.imshow(
        xy_dist.T, origin="lower",
        extent=[xy_x[0], xy_x[-1], xy_y[0], xy_y[-1]],
        cmap="Greys", norm=Normalize(vmin=0, vmax=xy_dist.max()),
        zorder=1
    )

    ax.scatter(
        normed_arbor.nodes[:, 0],
        normed_arbor.nodes[:, 1],
        s=2, color='red', zorder=10, label='_', alpha=0.5,
    )

    ax.scatter(
        normed_arbor.nodes[0, 0],
        normed_arbor.nodes[0, 1],
        s=100, color='blue', zorder=99, label='soma'
    )

    ax.scatter(
        com_hull[0], com_hull[1],
        s=100, color='orange', zorder=99, label='hull centroid'
    )

    ax.scatter(
        com_xy[0], com_xy[1],
        s=100, color='pink', zorder=99, label='arbor center'
    )

    ax.fill(hull[:, 0], hull[:, 1], facecolor="none", edgecolor="orange", linewidth=1)

    ax.legend(frameon=False, loc='upper left')


def plot_z_profiles(axs, normed_arbor, z_bins, z_dist):
    axs[0].scatter(
        normed_arbor.nodes[:, 0],
        normed_arbor.nodes[:, 2],
        s=2, color='red', zorder=10, label='_', alpha=0.5,
    )
    axs[0].scatter(
        normed_arbor.nodes[0, 0],
        normed_arbor.nodes[0, 2],
        s=100, color='blue', zorder=99, label='soma'
    )

    axs[1].plot(z_dist, z_bins, c='r')
    axs[0].sharey(axs[1])

    for ax in axs:
        ax.axhline(0, c='blue', ls='--')
        ax.axhline(12, c='green', ls='--')


def plot_skel(skel, title="", hlines=False, scale=1, unit='nm'):
    fig, axs = sk.plot3v(
        skel, scale=scale, unit=unit,
        color_by="ntype", skel_cmap="Set2", title=title,
    )

    if hlines:
        axs['B'].axhline(0, c='blue', ls='--')
        axs['B'].axhline(12, c='green', ls='--')

        axs['C'].axvline(0, c='blue', ls='--')
        axs['C'].axvline(12, c='green', ls='--')

    return fig, axs


def plot_z_profile(skel, z_profile_extent):
    FIG_H_IN = 4.0  # fixed physical height  [inch]
    RIGHT_W_IN = 1.25  # physical width of the right pane [inch]

    # --------------------------------------------------------------------------- #
    # 1.  Work out how wide the *left* pane must be so that 1 µm on X == 1 µm on Z
    # --------------------------------------------------------------------------- #
    xyz = skel.nodes  # (N, 3) columns → (x, y, z)
    x_span_um = np.ptp(xyz[:, 0])
    z_span_um = np.ptp(xyz[:, 2])
    LEFT_W_IN = FIG_H_IN * (x_span_um / z_span_um)  # 1:1 scale
    FIG_W_IN = LEFT_W_IN + RIGHT_W_IN  # total figure width

    # --------------------------------------------------------------------------- #
    # 2.  Make the figure — NO gap between the two cells
    # --------------------------------------------------------------------------- #
    fig, (ax_nodes, ax_prof) = plt.subplots(
        1, 2,
        figsize=(FIG_W_IN, FIG_H_IN),
        sharey=True,
        gridspec_kw={'width_ratios': [LEFT_W_IN, RIGHT_W_IN], 'wspace': 0}
    )

    # critical: push the *patch* of each axes against the neighbour
    ax_nodes.set_anchor('E')  # left pane anchored to its *east* side
    ax_prof.set_anchor('W')  # right pane anchored to its *west* side

    # --------------------------------------------------------------------------- #
    # 3.  Left panel — arbor, true 1:1 scale
    # --------------------------------------------------------------------------- #
    sk.plot2d(skel, plane="xz",
              ax=ax_nodes, color_by="ntype", skel_cmap="Set2")
    ax_nodes.set_xlabel('X (µm)')
    ax_nodes.set_ylabel('Z (µm)')
    ax_nodes.set_aspect('equal', adjustable='box')  # keep the scale

    colors = ["C3", "C0"]
    for i, y in enumerate((0, 12)):
        ax_nodes.axhline(y, ls='--', c=colors[i])
    ax_nodes.text(ax_nodes.get_xlim()[1], 0, 'ON SAC ', va='bottom', ha='right', fontsize=10, color=colors[0])
    ax_nodes.text(ax_nodes.get_xlim()[1], 12, 'OFF SAC ', va='bottom', ha='right', fontsize=10, color=colors[1])
    ax_nodes.spines['top'].set_visible(False)
    ax_nodes.spines['right'].set_visible(False)
    # ax_nodes.set_title(f"{seg_id}")
    # --------------------------------------------------------------------------- #
    # 4.  Right panel — fixed-width stratification profile
    # --------------------------------------------------------------------------- #
    zp = skel.extra["z_profile"]
    ax_prof.plot(zp["distribution"], zp["x"], lw=2, c='black')
    ax_prof.barh(zp["x"], zp["histogram"], color='gray', alpha=0.5)
    ax_prof.set_xlabel('dendritic length')
    ax_prof.set_title('Z-Profile')

    ax_prof.axhline(0, ls='--', c=colors[0])
    ax_prof.axhline(12, ls='--', c=colors[1])
    ax_prof.spines['top'].set_visible(False)
    ax_prof.spines['right'].set_visible(False)

    for ax in (ax_nodes, ax_prof):
        ax.set_ylim(z_profile_extent)

    # --------------------------------------------------------------------------- #
    fig.tight_layout(pad=0, rect=(0., 0., 1., 0.93))

    return fig, (ax_nodes, ax_prof)


def plot_arbor_from_skeleton(normed_arbor, z_bins, z_hist, z_dist):
    fig, (ax_nodes, ax_prof) = plt.subplots(
        1, 2,
        figsize=(8, 2),
        sharey=True,  # align the y-axes
        gridspec_kw={'width_ratios': [5, 1]}
    )

    # --- left: flattened arbor ----------------------------------------
    ax_nodes.scatter(
        normed_arbor.nodes[:, 0],  # flattened X in µm
        normed_arbor.nodes[:, 2],  # depth (0…12 µm)
        s=3, c='tab:gray', alpha=0.6
    )
    ax_nodes.set_xlabel('flattened X (µm)')
    ax_nodes.set_ylabel('depth in IPL (µm)')
    ax_nodes.set_title('Arbor in normed depth')

    # guide lines at ON / OFF SAC
    for y in (0, 12):
        ax_nodes.axhline(y, ls='--', c='k')
    ax_nodes.text(ax_nodes.get_xlim()[1], 0,
                  'ON SAC', va='bottom', ha='right', fontsize=10)
    ax_nodes.text(ax_nodes.get_xlim()[1], 12,
                  'OFF SAC', va='bottom', ha='right', fontsize=10)

    ax_nodes.scatter(
        normed_arbor.nodes[0, 0],  # flattened X in µm
        normed_arbor.nodes[0, 2],  # depth (0…12 µm)
        s=200, c='tab:blue', alpha=0.6
    )
    # --- right: depth profile (horizontal) ----------------------------
    ax_prof.plot(z_dist, z_bins, lw=2, c='tab:blue')
    ax_prof.barh(z_bins, z_hist, color="gray", alpha=0.5)
    ax_prof.set_xlabel('dendritic length')
    ax_prof.set_title('Depth profile')
    ax_prof.axhline(0, ls='--', c='k')
    ax_prof.axhline(12, ls='--', c='k')

    # remove unneeded spines to tidy the small panel
    ax_prof.spines['top'].set_visible(False)
    ax_prof.spines['right'].set_visible(False)

    fig.tight_layout()
    plt.show()

def plot_z_profile_per_group(df, n_cols=3, z_grid=None, col_z_dist='z_profile_norm', col_group='label_raw', sort=True):
    cell_types = sorted(df[col_group].unique())
    n_groups = len(cell_types)
    n_rows = int(np.ceil(n_groups / n_cols))

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(10, n_rows * 2), sharex=True, sharey=False, squeeze=False)

    for i, cell_type in enumerate(cell_types):
        ax = axs.flat[i]
        if z_grid is not None:
            ax.axvline(0, c='gray', zorder=100)
            ax.axvline(12, c='gray', zorder=100)

    for i, cell_type in enumerate(cell_types):
        ax = axs.flat[i]
        df2_group_labeled = df[df[col_group] == cell_type]

        if df2_group_labeled.shape[0] > 1:
            z_dists = np.vstack(df2_group_labeled[col_z_dist])
        elif df2_group_labeled.shape[0] == 1:
            z_dists = np.atleast_2d(df2_group_labeled[col_z_dist].iloc[0])
        else:
            continue

        if sort:
            z_dists = z_dists[np.argsort(np.argmax(z_dists, axis=1))]

        if z_grid is None:
            z_grid = np.arange(z_dists.shape[1])

        ax.imshow(z_dists, extent=(z_grid[0], z_grid[-1], 0, z_dists.shape[0]),
                  aspect='auto', interpolation='None')
        ax.set_title(f"{cell_type}", fontsize=10)

    for ax in axs.flat[len(cell_types):]:
        ax.axis('off')

    for ax in axs[-1, :]:
        ax.set_xlabel('z (um)')
    for ax in axs[:, 0]:
        ax.set_ylabel('n')

    plt.tight_layout()
    plt.show()