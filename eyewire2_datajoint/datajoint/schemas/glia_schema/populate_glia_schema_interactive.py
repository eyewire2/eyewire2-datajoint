# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: ew2-dj2
#     language: python
#     name: ew2-dj2
# ---

# %% [markdown]
# # Populate Glia Schema
# As in `populate_glia_schema.py`, but with more manual control.

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import os
import datajoint as dj
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
import pandas as pd
import warnings

from tqdm.notebook import tqdm
from IPython.display import clear_output

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.glia_schema import *

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import CONFIG, setup

# %%
glia_schema = setup(create_tables=True)

# %%
diagram = dj.Diagram(glia_schema)
diagram

# %% [markdown]
# # Datasets

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import populate_dataset

populate_dataset()
Dataset()

# %%
# mesh_all_glia = (Mesh() & "ds=2").to_arrays('cell')

# np.save('../../mesh_all_glia', mesh_all_glia)

# %% [markdown]
# # Spreadsheets and Cell Lists

# %% [markdown]
# ## DS2: main CSV spreadsheet

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import MAIN_COL_DICT

Spreadsheet().add1(ds=2, spsh_id=3,
                   spsh_file='https://docs.google.com/spreadsheets/d/1o4i53h92oyzsBc8jEWKmF8ZnfyXKXtFCTaYSecs8tBk/edit?gid=1936435762#gid=1936435762',
                   is_file=False, col_dict=MAIN_COL_DICT)

# %%
# Spreadsheet().sync_gsheet(
#     ds=2, spsh_id=1, save_dir=EW2_MAIN_DIR, sheet_name="All Cells", confirm_deletions=False, local_browser=False)

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import EW2_MAIN_DIR

files = [f for f in sorted(os.listdir(EW2_MAIN_DIR)) if f.startswith("Eyewire II Proofread Cells Main List - All Glia")]
latest_spsh = files[-1]
print(latest_spsh)

Spreadsheet().sync_csv(ds=2, spsh_id=3, csv_path=os.path.join(EW2_MAIN_DIR, latest_spsh),
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell(), confirm_deletions=True, run_if_name_not_new=False)

# %%
fig, ax = plt.subplots(1, 1, figsize=(22, 3))
sns.countplot(ax=ax, data=(SpreadsheetCell() & "ds=2").to_pandas(), x='celltype')
ax.tick_params(axis='x', labelrotation=90, labelsize=8)
plt.show()

# %% [markdown]
# # Mesh download

# %%
#Mesh().convert_existing(ds=2, verbose=True, n_workers=20)

# %%
# Add already downloaded meshes
Mesh().populate(make_kwargs=dict(verbose=False, download_missing=False), processes=30, display_progress=True)

# %%
check_corrupted = False
if check_corrupted:
    Mesh().remove_corrupted_meshes(ds=2, restriction=Mesh.proj() - Skel.proj(), verbose=True)

# %%
len(Cell() - Mesh())

# %%
Mesh().populate(make_kwargs=dict(verbose=False, download_missing=False), processes=1, display_progress=True, suppress_errors=False)

# %%
# # Download new meshes
Mesh().download_batches(verbose=True, batch_size=10)

# %%
# # Download new meshes
# Mesh().populate(make_kwargs=dict(verbose=False, download_missing=True), processes=1, display_progress=True, suppress_errors=False)

# %% [markdown]
# # Raw skeletons

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import populate_skel_params

populate_skel_params()

# %%
SkelParams()

# %%
ds = 2
print('#'*60, f'\n{ds=}', '\n' + '#'*60)
Skel().populate(
    f"ds={ds}",
    display_progress=True, suppress_errors=True,
    make_kwargs=dict(exists='accept', verbose=False, expect_soma=False),
    processes=10)

# %%
ds = 2
Skel().populate(
    f"ds={ds}",
    display_progress=True, suppress_errors=False,
    make_kwargs=dict(exists='overwrite', verbose=True, expect_soma=(ds==2)),
    processes=1, max_calls=1)

# %%
for ds in [2]:
    (Skel() & f"{ds=} AND n_nodes>100").plot1()

# %% [markdown]
# # Warpers

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import CONFIG

CONFIG['sac_surfaces']

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import populate_sac_surface_warper

populate_sac_surface_warper()

# %%
SACSurface()

# %%
Warper()

# %%
#from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import reflatten_for_new_sac_surface
#
#old = dict(surface_id=2,  ds=2, warper_id=2)
#new = dict(surface_id=12, ds=2, warper_id=12)
#
#reflatten_for_new_sac_surface(old, new, processes=10, verbose=True, exists='skip')

# %% [markdown]
# # Final skeletons

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import populate_skel_final

populate_skel_final(processes=10, exists='accept')

# %% [markdown]
# # Features

# %% [markdown]
# ## Convex hull

# %%
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    ConvexHull().populate(processes=5, display_progress=True, suppress_errors=False)

# %%
ConvexHull().plot1()

# %% [markdown]
# ## Stats

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import populate_morphopy_stats

populate_morphopy_stats()

# %%
(MorphoPyStat() & "ds=2").plot1()

# %% [markdown]
# ## Density

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import populate_polar_density

populate_polar_density()

# %%
DensityPolarMarginals().plot1()

# %%
from eyewire2_datajoint.datajoint.schemas.glia_schema.populate_glia_schema import populate_z_properties

populate_z_properties()

# %%
PercentilesZmarg().populate(processes=5)

# %%

# %%

# %%

# %%

# %%

# %%
