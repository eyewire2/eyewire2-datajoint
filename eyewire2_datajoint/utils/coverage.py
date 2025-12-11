import warnings

import cell_mosaics
import matplotlib.cm as cm
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap


def plot_coverage(
        coverage_count: 'np.ndarray',
        cell_outlines: 'Iterable[np.ndarray] | None' = None,
        extent: 'tuple[float, float, float, float] | None' = None,
        ax: 'Axes | None' = None,
        colormap: 'str' = 'viridis',
        figsize: 'tuple[int, int]' = (10, 8),
        show_max_coverage: 'bool' = True,
        alpha: 'float' = 1.0,
        interpolation: 'str' = 'nearest',
        edgecolor='k',
        edge_kws=None,
        plot_cbar=True,
        min_val=None,
        max_val=None,
):
    # From cell_mosaics.plotting.plot_coverage

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = None

    # Set up discrete colormap for integer data
    min_val = int(np.min(coverage_count)) if min_val is None else min_val
    max_val = int(np.max(coverage_count)) if max_val is None else max_val
    n_levels = max_val - min_val + 1

    if max_val < int(np.max(coverage_count)):
        warnings.warn(f'max_val too small. Should be >={int(np.max(coverage_count))}')

    if min_val > int(np.min(coverage_count)):
        warnings.warn('max_val too small')

    # Get colors from the specified colormap
    base_cmap = cm.get_cmap(colormap)
    colors = base_cmap(np.linspace(0, 1, n_levels))
    discrete_cmap = ListedColormap(colors)

    im = ax.imshow(
        coverage_count,
        extent=extent,
        origin='lower',
        cmap=discrete_cmap,
        alpha=alpha,
        interpolation=interpolation,
        vmin=min_val - 0.5,
        vmax=max_val + 0.5
    )

    if plot_cbar:
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Coverage', rotation=270, labelpad=20)

        # Set discrete ticks on colorbar
        cbar.set_ticks(np.arange(min_val, max_val + 1))

    if cell_outlines is not None:
        for poly in cell_outlines:
            cell_mosaics.plotting.plot_polygon(ax, poly, edgecolor=edgecolor, facealpha=0, edge_kws=edge_kws)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')

    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    return fig, ax, im
