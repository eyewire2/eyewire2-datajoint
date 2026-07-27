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
# # Collect SACs

# %%
import os

latest_datestamp = sorted([f for f in os.listdir('sac_lists') if f.startswith("20")])[-1]
print(latest_datestamp)

# %%
import numpy as np

on_sacs = np.loadtxt(f'sac_lists/{latest_datestamp}/on_sacs_{latest_datestamp}.txt', dtype=str)
off_sacs = np.loadtxt(f'sac_lists/{latest_datestamp}/off_sacs_{latest_datestamp}.txt', dtype=str)

# %%
len(on_sacs), len(off_sacs)

# %% [markdown]
# ## Skel dir

# %%
skel_dir = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/skel/197572403d25843e47aacdafefbf1fed/"

len(os.listdir(skel_dir))

# %%
# Convert to swc
import skeliner as sk
from tqdm import tqdm

for cell in tqdm(np.concatenate([on_sacs, off_sacs])):
    npz_file = os.path.join(skel_dir, f"{cell}.npz")
    swc_file = npz_file.replace('.npz', '.swc')

    if os.path.isfile(swc_file):
        continue
    
    skel = sk.io.load_npz(npz_file)
    sk.io.to_swc(skel, path=swc_file, radius_metric='trim')

# %% [markdown]
# ## Fit surface

# %%
on_sac_swc_paths = [os.path.join(skel_dir, f"{cell}.swc") for cell in on_sacs]
off_sac_swc_paths = [os.path.join(skel_dir, f"{cell}.swc") for cell in off_sacs]

assert len(set(on_sacs).intersection(set(off_sacs))) == 0

# %%
from eyewire2_datajoint.utils.sac import read_sac_trace

x_off, y_off, z_off = read_sac_trace(off_sac_swc_paths)
x_on, y_on, z_on = read_sac_trace(on_sac_swc_paths)

# %%
print(f"{x_off.shape=}, {x_off.min()=:.1f}, , {x_off.max()=:.1f}")
print(f"{x_on.shape=}, {x_on.min()=:.1f}, , {x_on.max()=:.1f}")

# %%
bounds = [0, 1311, 0, 1311]

# %%
import numpy as np
import matplotlib.pyplot as plt

from eyewire2_datajoint.utils.sac import build_sac_layers

grid_spacing = 5.0  # µm

sac_on, sac_off = build_sac_layers(x_on, y_on, z_on, x_off, y_off, z_off, grid_spacing=grid_spacing)

# %%
from eyewire2_datajoint.utils.sac import plot_sac_points

plot_sac_points(sac_off, sac_on, bounds)

# %%
from pywarper.surface import fit_sac_surface

xmax = bounds[1]
ymax = bounds[3]

off_sac_surface, off_xgrid, off_ygrid = fit_sac_surface(
    sac_off["x"], sac_off["y"], sac_off["z"], xmax=xmax, ymax=ymax, smoothness=15)
on_sac_surface, on_xgrid, on_ygrid = fit_sac_surface(
    sac_on["x"], sac_on["y"], sac_on["z"], xmax=xmax, ymax=ymax, smoothness=15)

# %%
# !uv pip show pywarper

# %%
# !uv pip show pygridfit

# %%
from pywarper.surface import build_mapping

conformal_jump = 1 # Downsample factor
n_anchors = 16

global_map = build_mapping(on_sac_surface,
                           off_sac_surface,
                           bounds=bounds,
                           conformal_jump=conformal_jump,
                           n_anchors=n_anchors,
                           verbose=True)

# %%
from datetime import date

datestamp = date.today().strftime('%Y%m%d')

data_path = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2"

warper_path = os.path.join(data_path, 'sac-surface', datestamp)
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

print(sac_surface_filepath, global_map_filepath)

# %%
