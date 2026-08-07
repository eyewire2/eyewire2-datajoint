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
# # Populate BC Schema
# As in `populate_bc_schema.py`, but with more manual control.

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
from eyewire2_datajoint.datajoint.schemas.bc_schema.bc_schema import *

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import CONFIG, setup

# %%
bc_schema = setup(create_tables=True)

# %%
diagram = dj.Diagram(bc_schema)
diagram

# %%
SupervoxelFromCoord().add_from_spreadsheet(ds=2, spsh_id=2, spreadsheet_cell_tab=SpreadsheetCell)

# %%
coords = list(zip(*SupervoxelFromCoord().fetch('seg_vox_x', 'seg_vox_y', 'seg_vox_z')))
n_changed = 0
for x, y, z in tqdm(coords):
    old, new = SupervoxelFromCoord().refresh_supervoxel(int(x), int(y), int(z), verbose=False)
    if new is not None and new != old:
        n_changed += 1
print(f"{n_changed}/{len(coords)} coord(s) corrected")


# %%
SupervoxelLineage().populate_from_csv(source=SupervoxelFromCoord())
SupervoxelLineage().sync_from_coords(suppress_errors=True, display_progress=True, refresh_stale=True)

# %% [markdown]
# # Datasets

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import populate_dataset

populate_dataset()
Dataset()

# %% [markdown]
# # Spreadsheets and Cell Lists

# %% [markdown]
# ## DS2: main CSV spreadsheet

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import MAIN_COL_DICT

Spreadsheet().add1(ds=2, spsh_id=2,
                   spsh_file='https://docs.google.com/spreadsheets/d/1o4i53h92oyzsBc8jEWKmF8ZnfyXKXtFCTaYSecs8tBk/edit?gid=966009737#gid=966009737',
                   is_file=False, col_dict=MAIN_COL_DICT)

# %%
# Spreadsheet().sync_gsheet(
#     ds=2, spsh_id=1, save_dir=EW2_MAIN_DIR, sheet_name="All Cells", confirm_deletions=False, local_browser=False)

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import EW2_MAIN_DIR

files = [f for f in sorted(os.listdir(EW2_MAIN_DIR)) if f.startswith("Eyewire II Proofread Cells Main List - All BCs")]
latest_spsh = files[-1]
print(latest_spsh)

# %%
Spreadsheet().sync_csv(ds=2, spsh_id=2, csv_path=os.path.join(EW2_MAIN_DIR, latest_spsh),
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell(), confirm_deletions=True, run_if_name_not_new=False)

# %%
SpreadsheetCell() & "ds=2"

# %%
fig, ax = plt.subplots(1, 1, figsize=(22, 3))
sns.countplot(ax=ax, data=(SpreadsheetCell() & "ds=2").to_pandas(), x='celltype')
ax.tick_params(axis='x', labelrotation=90, labelsize=8)
plt.show()

# %% [markdown]
# ## JSON states

# %%
restriction = "ds=2"
JsonState().populate(restriction, processes=20, make_kwargs=dict(exists='accept'),
                     display_progress=True, suppress_errors=True, max_calls=20)
JsonAnnots().populate(restriction, processes=1, display_progress=True, suppress_errors=False)

# %% [markdown]
# ## Lineages

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import populate_supervoxel_lineages

populate_supervoxel_lineages(ds=2, spsh_id=2, date="2026-08-07")

# %%
SupervoxelLineage().update_lineage()

# %%
# SupervoxelFromCoord().add_from_spreadsheet(ds=2, spsh_id=2, spreadsheet_cell_tab=SpreadsheetCell)

# %%
# SupervoxelFromCoord().export_csv()

# %%
# SupervoxelFromCoord().sync_from_spreadsheet(ds=2, spsh_id=2, spreadsheet_cell_tab=SpreadsheetCell)

# %%
# SupervoxelFromCoord().export_csv()

# %%
# SupervoxelLineage().populate_from_csv(verbose=True)

# %%
# #SupervoxelLineage().populate(display_progress=True, processes=5, suppress_errors=True)
# SupervoxelLineage().update_lineage("fetched_at<'2026-05-08'", verbose=1, display_progress=True)

# %%
SupervoxelLineage()

# %%
#SupervoxelLineage().export_csv()

# %% [markdown]
# # Mesh download

# %%
Mesh().compress_existing(ds=2, verbose=True, n_workers=20)

# %%
check_corrupted = True
if check_corrupted:
    Mesh().remove_corrupted_meshes(ds=2, restriction=Mesh.proj() - Skel.proj(), verbose=True)

# %%
# Add already downloaded meshes
Mesh().populate(make_kwargs=dict(verbose=False, download_missing=False), processes=30, display_progress=True)

# %%
len(Cell() - Mesh())

# %%
# Download new meshes
Mesh().download_batches(verbose=True, batch_size=10)

# %%
# Download new meshes
Mesh().populate(make_kwargs=dict(verbose=False, download_missing=True), processes=1, display_progress=True, suppress_errors=False)

# %% [markdown]
# # Raw skeletons

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import populate_skel_params

populate_skel_params()

# %%
SkelParams()

# %%
ds = 2
Skel().populate(
    f"ds={ds}",
    display_progress=True, suppress_errors=False,
    make_kwargs=dict(exists='overwrite', verbose=True, expect_soma=(ds==2)),
    processes=1, max_calls=1)

# %%
for ds in [2]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    Skel().populate(
        f"ds={ds}",
        display_progress=True, suppress_errors=True,
        make_kwargs=dict(exists='accept', verbose=False, expect_soma=False),
        processes=15)

# %%
for ds in [2]:
    (Skel() & f"{ds=} AND n_nodes>100").plot1()

# %% [markdown]
# # Warpers

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import CONFIG

CONFIG['sac_surfaces']

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import populate_sac_surface_warper

populate_sac_surface_warper()

# %%
SACSurface()

# %%
Warper()

# %% [markdown]
# # Final skeletons

# %%
len(Skel())

# %%
#(Skel & (Skel - SkelFinal.proj()).keys()).delete()

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import populate_skel_final

populate_skel_final(processes=15, exists='overwrite')

# %%
# DEBUG = True

# for ds in [1]:
#     print('#'*60, f'\n{ds=}', '\n' + '#'*60)
#     SkelFinal().populate(
#         f"ds={ds}",
#         Skel & "n_nodes>1000",
#         "cell='10007'",
#         display_progress=True, suppress_errors=False,
#         make_kwargs=dict(exists='overwrite', verbose=False),
#         processes=1 if DEBUG else 5,
#         max_calls=3 if DEBUG else None,
#     )

# %%
SkelFinal()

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
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import populate_morphopy_stats

populate_morphopy_stats()

# %%
(MorphoPyStat() & "ds=2").plot1()

# %% [markdown]
# ## Density

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import populate_polar_density

populate_polar_density()

# %%
DensityPolarMarginals().plot1()

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.populate_bc_schema import populate_z_properties

populate_z_properties()

# %%
PercentilesZmarg().populate(processes=5)

# %% [markdown]
# # Ribbon counts

# %%
spsh_file = (Spreadsheet() & "ds=2").fetch1("latest_csv")
df_spsh = pd.read_csv(spsh_file, dtype=str)

# %%
df_ribbons = pd.DataFrame(index=df_spsh.index)
df_ribbons["ds"] = 2

df_ribbons["cell"] = df_spsh["Latest SegID"]
df_ribbons["ribbon_count"] = df_spsh["ribbon_count"].apply(lambda x: int(x) if str(x).isdigit() else 0)
df_ribbons["ribbon_ipl_count"] = df_spsh["ribbon_IPL_count"].apply(lambda x: int(x) if str(x).isdigit() else 0)

df_ribbons = df_ribbons[df_ribbons["cell"].apply(lambda x: str(x).isdigit())].copy()

df_ribbons.head()

# %%
RibbonCounts().insert(df_ribbons, skip_duplicates=True)

# %% [markdown]
# # Cell coordinates

# %%
SpreadsheetCell()

# %%
df_no_coords = (SpreadsheetCell() & "ds=2 AND (soma_annot_x_vox IS NULL) AND (status_alt='Include' OR status_alt IS NULL) AND (cell IS NOT NULL)").proj("cell").to_pandas()
CellCoord().populate(df_no_coords, processes=1, make_kwargs=dict(verbose=True), display_progress=True, suppress_errors=True)

# %%

# %%
