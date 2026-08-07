# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: ew2-dj2
#     language: python
#     name: ew2-dj2
# ---

# %% [markdown]
# # Fit SAC surface
#
# Reads the ON/OFF SAC skeleton lists produced by `collect_SACs_*.py`, fits an
# IPL surface through each layer, and builds the conformal ON/OFF mapping used
# to warp skeletons into IPL depth coordinates.
#
# All dataset-specific paths/parameters come from a YAML config; see
# fit_SAC_surface_ew2.yaml / fit_SAC_surface_e2006.yaml for examples.
#
# Usage:
#     uv run eyewire2_datajoint/scripts/0_fit_sac_surface/fit_SAC_surface.py --config eyewire2_datajoint/scripts/0_fit_sac_surface/fit_SAC_surface_ew2.yaml
#     uv run eyewire2_datajoint/scripts/0_fit_sac_surface/fit_SAC_surface.py --config eyewire2_datajoint/scripts/0_fit_sac_surface/fit_SAC_surface_e2006.yaml

# %%
import argparse
import os
from datetime import date
from pathlib import Path

import numpy as np
import skeliner as sk
from tqdm import tqdm

from eyewire2_datajoint.utils.io import load_config, load_skel
from eyewire2_datajoint.utils.postprocess import merge_near_soma_nodes_until_stable
from eyewire2_datajoint.utils.sac import build_sac_layers, plot_sac_points, read_sac_trace

# %%
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

parser = argparse.ArgumentParser(description="Fit an ON/OFF SAC surface and conformal mapping.")
parser.add_argument(
    "--config",
    default=str(SCRIPT_DIR / "fit_SAC_surface_e2006.yaml"),
    help="Path to fit-SAC-surface config YAML file.",
)
# parse_known_args ignores extra argv (e.g. a Jupyter kernel's -f flag) so this
# still runs unmodified from a notebook.
args, _ = parser.parse_known_args()

cfg = load_config(args.config)
print(f"Using config: {args.config}")
cfg

# %% [markdown]
# # Collect SACs

# %%
sac_lists_dir = SCRIPT_DIR / cfg["sac_lists_dir"]

latest_datestamp = sorted(f for f in os.listdir(sac_lists_dir) if f.startswith("20"))[-1]
print(latest_datestamp)

# %%
on_sacs = np.loadtxt(sac_lists_dir / f"{latest_datestamp}/on_sacs_{latest_datestamp}.txt", dtype=str)
off_sacs = np.loadtxt(sac_lists_dir / f"{latest_datestamp}/off_sacs_{latest_datestamp}.txt", dtype=str)

# %%
len(on_sacs), len(off_sacs)

# %%
data_root = cfg["data_root"]
skel_dir = cfg["skel_dir"]

len(os.listdir(skel_dir))

# %% [markdown]
# ## Collapse soma nodes
#
# `skel_dir` holds raw (pre-final) skeletons -- `.npz` for some datasets (e.g.
# ew2), already-converted `.swc` for others (e.g. e2006) -- where the soma is
# still a cluster of individual nodes rather than a single collapsed one.
# Those extra near-soma nodes bias the surface fit below, so run skeliner's
# mesh-free soma-merge post-processing step (same routine the final-skeleton
# pipeline uses for mesh-free datasets) on every SAC skeleton and write the
# cleaned-up result as `.swc` into `post_soma_dir`, a new folder next to the
# raw skeletons. The surface fit reads from `post_soma_dir`, not `skel_dir`.

# %%
post_soma_dir = os.path.join(data_root, cfg.get("post_soma_dir", "skel_post_soma"))
os.makedirs(post_soma_dir, exist_ok=True)
print(f"Post-soma SWCs: {post_soma_dir}")

# %%
for cell in tqdm(np.concatenate([on_sacs, off_sacs])):
    swc_file = os.path.join(post_soma_dir, f"{cell}.swc")
    if os.path.isfile(swc_file):
        continue

    npz_path = os.path.join(skel_dir, f"{cell}.npz")
    swc_path = os.path.join(skel_dir, f"{cell}.swc")
    src_path = npz_path if os.path.isfile(npz_path) else swc_path

    skel = load_skel(src_path, target_unit="nm")
    if skel.node2verts is not None and len(skel.node2verts) == 0:
        # An npz round-trip turns an originally-None node2verts (e.g. a pure-SWC
        # source) into an empty list rather than None; merge_near_soma_nodes only
        # checks `is not None` and indexes it per node, so this would otherwise
        # IndexError. Same guard used in eyewire2_datajoint's skel_final pipeline.
        skel.node2verts = None
    skel = merge_near_soma_nodes_until_stable(skel, mesh_vertices=None, verbose=False)
    sk.io.to_swc(skel, path=swc_file, radius_metric="trim")

# %% [markdown]
# ## Fit surface

# %%
on_sac_swc_paths = [os.path.join(post_soma_dir, f"{cell}.swc") for cell in on_sacs]
off_sac_swc_paths = [os.path.join(post_soma_dir, f"{cell}.swc") for cell in off_sacs]

assert len(set(on_sacs).intersection(set(off_sacs))) == 0

# %%
min_nodes = cfg.get("min_nodes", 0)

x_off, y_off, z_off = read_sac_trace(off_sac_swc_paths, min_nodes=min_nodes)
x_on, y_on, z_on = read_sac_trace(on_sac_swc_paths, min_nodes=min_nodes)

# %%
print(f"{x_off.shape=}, {x_off.min()=:.1f}, , {x_off.max()=:.1f}")
print(f"{x_on.shape=}, {x_on.min()=:.1f}, , {x_on.max()=:.1f}")

# %%
bounds = cfg["bounds"]

# %%
grid_spacing = cfg.get("grid_spacing", 5.0)  # µm

sac_on, sac_off = build_sac_layers(x_on, y_on, z_on, x_off, y_off, z_off, grid_spacing=grid_spacing)

# %%
plot_sac_points(sac_off, sac_on, bounds)

# %%
from pywarper.surface import fit_sac_surface

xmax = bounds[1]
ymax = bounds[3]
smoothness = cfg.get("smoothness", 15)

off_sac_surface, off_xgrid, off_ygrid = fit_sac_surface(
    sac_off["x"], sac_off["y"], sac_off["z"], xmax=xmax, ymax=ymax, smoothness=smoothness)
on_sac_surface, on_xgrid, on_ygrid = fit_sac_surface(
    sac_on["x"], sac_on["y"], sac_on["z"], xmax=xmax, ymax=ymax, smoothness=smoothness)

# %%
from pywarper.surface import build_mapping

conformal_jump = cfg.get("conformal_jump", 1)  # Downsample factor
n_anchors = cfg.get("n_anchors", 16)

global_map = build_mapping(on_sac_surface,
                           off_sac_surface,
                           bounds=bounds,
                           conformal_jump=conformal_jump,
                           n_anchors=n_anchors,
                           verbose=True)

# %%
datestamp = date.today().strftime('%Y%m%d')

warper_path = os.path.join(data_root, 'sac-surface', datestamp)
os.makedirs(warper_path, exist_ok=True)
print(f'Saving warper to: {warper_path}')

# %%
sac_surface_filepath = os.path.join(warper_path, f"sac_surface_j{conformal_jump}_a{n_anchors}.npz")
with open(sac_surface_filepath, "wb") as f:
    np.savez(f, off_sac_surface=off_sac_surface, on_sac_surface=on_sac_surface,
             off_xgrid=off_xgrid, off_ygrid=off_ygrid,
             on_xgrid=on_xgrid, on_ygrid=on_ygrid)

global_map_filepath = os.path.join(warper_path, f"global_map_j{conformal_jump}_a{n_anchors}.npz")
with open(global_map_filepath, "wb") as f:
    np.savez(f, **global_map)

print(sac_surface_filepath)
print(global_map_filepath)

# %%
