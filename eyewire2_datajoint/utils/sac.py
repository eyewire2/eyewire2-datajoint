"""
Utility functions for processing Starburst Amacrine Cells (SACs).
These functions were extracted from the notebook 3a-flatten-sacs.ipynb.
"""

import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import skeliner as sk
from eyewire2_datajoint import utils
from eyewire2_datajoint.utils import visualization as viz
from matplotlib import pyplot as plt


def read_sac_trace(swc_files):
    """
    Reads SWC files and extracts x, y, and z coordinate traces, returning them as
    NumPy arrays. Handles European decimal style by converting commas to dots.

    :param swc_files: List of file paths to SWC files.
    :type swc_files: list of str
    :return: Three NumPy arrays representing the x, y, and z coordinates extracted
        from the SWC files.
    :rtype: tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
    """
    xs, ys, zs = [], [], []

    for swc_file in swc_files:
        data = np.loadtxt(swc_file, comments="#", usecols=(2, 3, 4))
        xs.append(data[:, 0])
        ys.append(data[:, 1])
        zs.append(data[:, 2])
    return np.hstack(xs), np.hstack(ys), np.hstack(zs)


def flatten_cell_catch_errors(swc_path, *args, **kwargs):
    try:
        return flatten_cell(swc_path, *args, **kwargs)
    except Exception as e:
        return f"Error processing {swc_path}: {e}"


def flatten_cell(swc_path, w, z_profile_extent, version_dir=None, swc_trg_dir=None, png_trg_dir=None,
                 overwrite=False, verbose=False, ew1=False, copy_warper=False, save=True):
    """
    Flatten a cell by warping its arbor.
    
    Parameters:
        swc_path (str): Path to the SWC file
        w (pywarper.Warper): Warper object containing surface mapping and voxel resolution
        version_dir (str): Subdirectory name for output
        z_profile_extent (tuple(float, float)): Extent of the z-profile in micrometers
        overwrite (bool): Whether to overwrite existing files
        verbose (bool): Whether to print verbose output
        ew1 (bool): Whether to use the EyeWire 1 data path structure
        copy_warper (bool): Whether to copy the warper object, used for parallel processing
        
    Returns:
        str or None: Path to the output file if successful, None otherwise
    """
    swc_name = Path(swc_path).name
    cell_class_dir = Path(swc_path).parent.name

    if copy_warper:
        w = deepcopy(w)

    w.verbose = verbose
    w.skeleton = sk.io.load_swc(swc_path)  # μm
    w.warp_skeleton(z_profile_extent=z_profile_extent)
    fig, axs = viz.plot_z_profile(w.warped_skeleton, z_profile_extent=z_profile_extent)

    if not save:
        return fig, axs
    else:
        norm_filename = os.path.join(utils.get_data_path(ew1=ew1), swc_trg_dir, version_dir, cell_class_dir, swc_name)
        png_filename = os.path.join(
            utils.get_data_path(ew1=ew1), png_trg_dir, version_dir, cell_class_dir, swc_name.replace('.swc', '.png'))

        if os.path.exists(norm_filename) and not overwrite:
            return None

        os.makedirs(Path(norm_filename).parent, exist_ok=True)
        os.makedirs(Path(png_filename).parent, exist_ok=True)

        if verbose:
            print(f"Raw file: {swc_path}\n--> Norm file: {norm_filename}")

        w.warped_skeleton.to_swc(norm_filename, scale=1)  # μm
        w.warped_skeleton.to_npz(norm_filename.replace('.swc', '.npz'))

        fig.savefig(png_filename, dpi=300, bbox_inches='tight')
        plt.close(fig)

        return norm_filename