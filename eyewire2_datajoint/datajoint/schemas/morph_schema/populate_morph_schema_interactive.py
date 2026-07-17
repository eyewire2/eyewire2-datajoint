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
# # Populate Morph Schema
# As in `populate_morph_schema.py`, but with more manual control.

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
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import *

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import CONFIG, setup

# %%
morph_schema = setup(create_tables=True)

# %%
diagram = dj.Diagram(
    morph_schema,
)
diagram

# %%
# morph_schema.drop()

# %% [markdown]
# # Datasets

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_dataset

populate_dataset()
Dataset()

# %% [markdown]
# # Spreadsheets and Cell Lists

# %%
Spreadsheet()

# %% [markdown]
# ## DS1: EW1 RGCs

# %%
from eyewire2_datajoint.utils import ew1

ew1_rgc_list = [
    int(cell_id)
    for key in ew1.ew1_urls
    for cell_id in ew1.extract_neuron_ids(ew1.ew1_urls[key])
    if key not in ['OFF-SAC', 'ON-SAC']]

df1_rgc = ew1.get_df_ew1(add_categories=False).reset_index().rename({"ew1_label": "ew1type", "cell_id": "cell"}, axis=1)
df1_rgc['row'] = df1_rgc['cell']
df1_rgc['nuc'] = "nan"
df1_rgc['status'] = 'Complete'
df1_rgc['cellclass'] = 'RGC'

df1_rgc

# %%
Spreadsheet().add1(df=df1_rgc, spsh_id=1, ds=1, save_dir="/gpfs01/berens/data/data/Eyewire2/morphologies-ew1/csv/",
                   col_dict={f"{c}_col": c for c in df1_rgc.columns})

# %%
Spreadsheet().sync_csv(ds=1, spsh_id=1, csv_path="/gpfs01/berens/data/data/Eyewire2/morphologies-ew1/csv/spreadsheet_1_1_20260701_170258.csv",
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell())

# %%
fig, ax = plt.subplots(1, 1, figsize=(22, 3))
sns.countplot(ax=ax, data=(SpreadsheetCell() & "ds=1").to_pandas(), x='ew1type')
ax.tick_params(axis='x', labelrotation=90, labelsize=8)
plt.show()

# %% [markdown]
# ## DS2: main CSV spreadsheet

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import MAIN_COL_DICT

Spreadsheet().add1(ds=2,
                   spsh_file='https://docs.google.com/spreadsheets/d/1o4i53h92oyzsBc8jEWKmF8ZnfyXKXtFCTaYSecs8tBk/edit?gid=1213375936#gid=1213375936',
                   is_file=False, col_dict=MAIN_COL_DICT)

# %%
# Spreadsheet().sync_gsheet(
#     ds=2, spsh_id=1, save_dir=EW2_MAIN_DIR, sheet_name="All Cells", confirm_deletions=False, local_browser=False)

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import EW2_MAIN_DIR

files = [f for f in sorted(os.listdir(EW2_MAIN_DIR)) if f.startswith("Eyewire II Proofread Cells Main List - All Cells")]
latest_spsh = files[-1]
print(latest_spsh)

# %%
Spreadsheet().sync_csv(ds=2, spsh_id=1, csv_path=os.path.join(EW2_MAIN_DIR, latest_spsh),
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
SupervoxelFromCoord().add_from_spreadsheet()

# %%
SupervoxelFromCoord().export_csv()

# %%
SupervoxelFromCoord().sync_from_spreadsheet(ds=2, spsh_id=1, spreadsheet_cell_tab=SpreadsheetCell)

# %%
SupervoxelFromCoord().export_csv()

# %%
SupervoxelLineage().populate_from_csv(verbose=True)

# %%
#SupervoxelLineage().export_csv()

# %%
#SupervoxelLineage().populate(display_progress=True, processes=5, suppress_errors=True)
SupervoxelLineage().update_lineage("fetched_at<'2026-05-08'", verbose=1, display_progress=True)

# %% [markdown]
# # Mesh download

# %%
Mesh().compress_existing(ds=1, verbose=True, n_workers=20)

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
Mesh().populate(make_kwargs=dict(verbose=False, download_missing=True), processes=1, display_progress=True, suppress_errors=True)

# %% [markdown]
# # Raw skeletons

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_skel_params

populate_skel_params()

# %%
SkelParams()

# %%
Skel().update_soma_check()

# %%
(Skel() & "n_nodes>5000 AND ds=2").plot1();

# %%
from eyewire2_datajoint.utils.io import load_mesh

# %%
mesh = load_mesh((Mesh() & "cell=720575940558794328").fetch1()["mesh_file"].full_path)

# %%
#(Skel() & (Skel().SomaCheck() & "soma_dist_nm>100000").to_pandas()).delete()

ds = 2
Skel().populate(
    f"ds={ds}",
    display_progress=True, suppress_errors=False,
    make_kwargs=dict(exists='overwrite', verbose=True, expect_soma=(ds==2)),
    processes=1, max_calls=1)

# %%
(Skel() & "cell=720575940558802581").plot1();

# %%
plt.hist((Skel().SomaCheck() & "soma_dist_nm IS NOT NULL and soma_dist_nm < 10000").to_arrays('soma_dist_nm'), bins=101)

# %%
40461*16#, 38882, 1800

# %%
(JsonState() & (SpreadsheetCell & ((Skel().SomaCheck() & "soma_dist_nm>10000")).keys()).keys()).delete()#.plot1();

# %%
JsonAnnots().populate(suppress_errors=True)

# %%
(Skel() & (Skel().SomaCheck() & "soma_dist_nm<1000")).plot1()

# %%
(Skel() & (Skel().SomaCheck() & "soma_dist_nm>50000"))

# %%
(Skel() & (Skel().SomaCheck() & "soma_dist_nm>50000" & "soma_dist_nm<60000")).plot1();

# %%
for ds in [2, 1]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    Skel().populate(
        f"ds={ds}",
        display_progress=True, suppress_errors=False,
        make_kwargs=dict(exists='accept', verbose=False, expect_soma=(ds==2)),
        processes=1)

# %%
for ds in [2]:
    (Skel() & f"{ds=} AND n_nodes>100").plot1()

# %% [markdown]
# # Warpers

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import CONFIG

CONFIG['sac_surfaces']

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_sac_surface_warper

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
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_skel_final

populate_skel_final()

# %%
DEBUG = True

for ds in [1]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    SkelFinal().populate(
        f"ds={ds}",
        Skel & "n_nodes>1000",
        "cell='10007'",
        display_progress=True, suppress_errors=False,
        make_kwargs=dict(exists='overwrite', verbose=False),
        processes=1 if DEBUG else 5,
        max_calls=3 if DEBUG else None,
    )

# %%
SkelFinal()

# %%
# (SkelFinal * SkelFinal.Soma() & "cell='720575940537038003'").fetch1()

# %%
# (Skel & "cell='720575940537038003'").plot1();
# (SkelFinal & "cell='720575940537038003'").plot1();

# %%
# (Skel & "cell='720575940538363059'").plot1();
# (SkelFinal & "cell='720575940538363059'").plot1();

# %%
keys = SkelFinal().keys()

for key in keys:
    print(key)
    (SkelFinal & key).plot1()
    plt.show()

# %%
for post_has_axon in [0, 1]:
    for post_has_soma in [0, 1]:
        for ds in [2, 1]:
            tab = SkelFinal() & f"{ds=} AND n_nodes>50 AND {post_has_soma=} AND {post_has_axon=}"
            if len(tab) > 0:
                (tab).plot1()

# %% [markdown]
# ### Radius calibration

# %%
for ds in [2]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    SkelFinalCal().populate(
        f"ds={ds}",
        display_progress=True, suppress_errors=False,
        make_kwargs=dict(verbose=False),
        processes=1)

# %%
SkelFinalCal()

# %% [markdown]
# # Features

# %% [markdown]
# ## Convex hull

# %%
# with warnings.catch_warnings():
#     warnings.simplefilter("ignore", RuntimeWarning)
#     ConvexHullIPL().populate(processes=20, display_progress=True, suppress_errors=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    ConvexHull().populate(processes=20, display_progress=True, suppress_errors=True)

# %%
ConvexHull().plot1()

# %% [markdown]
# ## Stats

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_morphopy_stats

#populate_morphopy_stats()

# %%
(MorphoPyStat() & "max_branch_order=0 AND branch_points>0" ).delete()

# %%
(MorphoPyStat() & "ds=2").plot1()

# %% [markdown]
# ## Density

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_polar_density

#populate_polar_density()

# %%
DensityPolarParams()

# %%
DensityPolarMarginals().plot1()

# %%
PercentilesZmarg().plot1()

# %% [markdown]
# ## Sholl

# %%
#populate_sholl()

# %%
MorphoPySholl().populate(max_calls=3, make_kwargs=dict(verbose=True))

# %%
MorphoPySholl().plot1()

# %% [markdown]
# # Cell coordinates

# %%
SpreadsheetCell()

# %%
df_no_coords = (SpreadsheetCell() & "ds=2 AND (soma_annot_x_vox IS NULL) AND (status_alt='Include' OR status_alt IS NULL) AND (cell IS NOT NULL)").proj("cell").to_pandas()
CellCoord().populate(df_no_coords, processes=1, make_kwargs=dict(verbose=True), display_progress=True, suppress_errors=True)

# %% [markdown]
# # Supervoxels

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_supervoxel_lineages

populate_supervoxel_lineages(ds=2, spsh_id=1, date="2026-05-08")

# %%
SupervoxelLineage().export_csv()

# %%
SupervoxelLineage().prune_lineage(dry_run=False)

# %%
import os
import pandas as pd

path = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/lineage/coords_to_supervoxel_lookup.csv"

CANON  = ['seg_vox_x', 'seg_vox_y', 'seg_vox_z', 'super_vox_id', 'error_msg']
SV_MIN = 10_000_000  # supervoxel IDs are ~1e16; voxel coords are < ~1e5

def norm(parts):
    parts = [p.strip() for p in parts]
    first = parts[0]
    is_old = first.lstrip("-").isdigit() and int(first) >= SV_MIN
    if is_old:
        # legacy layout: super_vox_id, seg_vox_x, seg_vox_y, seg_vox_z
        sv, x, y, z = parts[0], parts[1], parts[2], parts[3]
        err = ""
    else:
        # current layout: seg_vox_x, seg_vox_y, seg_vox_z, super_vox_id, error_msg...
        x, y, z = parts[0], parts[1], parts[2]
        sv  = parts[3] if len(parts) > 3 else ""
        err = ",".join(parts[4:]) if len(parts) > 4 else ""  # error_msg may contain commas
    return [x, y, z, sv, err]

fixed = []
with open(path) as f:
    next(f)  # discard the stale 4-column header
    for line in f:
        line = line.rstrip("\n")
        if line.strip():
            fixed.append(norm(line.split(",")))

df = pd.DataFrame(fixed, columns=CANON).replace("", pd.NA)
df['seg_vox_x']    = df['seg_vox_x'].astype('int64')
df['seg_vox_y']    = df['seg_vox_y'].astype('int64')
df['seg_vox_z']    = df['seg_vox_z'].astype('int64')
df['super_vox_id'] = df['super_vox_id'].astype('Int64')  # nullable

before = len(df)
# a coord may appear in both sections; keep the newer (appended) entry
df = df.drop_duplicates(subset=['seg_vox_x', 'seg_vox_y', 'seg_vox_z'], keep='last')

os.replace(path, path + ".bak")           # back up the original first
df.to_csv(path, index=False)
print(f"repaired: {before} rows -> {len(df)} unique; backup at {path}.bak")


# %%
path = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/lineage/coords_to_supervoxel_lookup.csv"
#path = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/lineage/supervoxel_lineage_lookup.csv"

pd.read_csv(path, on_bad_lines="warn")

with open(path) as f:
    for i, line in enumerate(f, start=1):
        if 111370 <= i <= 111375:
            print(i, repr(line))

# %%
with open(path) as f:
    for _ in range(5):
        print(repr(next(f)))

# %%
sns.countplot(np.vectorize(lambda x: x.date())(SupervoxelLineage().to_arrays('fetched_at')))

# %%
#populate_cell_coords()

# %% [markdown]
# # Hits edge

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_hits_edge

populate_hits_edge()

# %%
