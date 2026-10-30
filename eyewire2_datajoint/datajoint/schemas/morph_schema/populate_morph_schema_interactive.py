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
diagram = dj.Diagram(morph_schema)
diagram

# %%
# morph_schema.drop()

# %%
#(SkelFinal & {'cell': 720575940579314473, 'ds': 2, 'skel_kws_id': 0, 'surface_id': 2, 'warper_id': 2}).delete()

# %% [markdown]
# # Datasets

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_dataset

populate_dataset()
Dataset()

# %% [markdown]
# # Spreadsheets and Cell Lists

# %% [markdown]
# ## EW2 (ds=2): main CSV spreadsheet

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import MAIN_COL_DICT

Spreadsheet().add1(ds=2,
                   spsh_file='https://docs.google.com/spreadsheets/d/1o4i53h92oyzsBc8jEWKmF8ZnfyXKXtFCTaYSecs8tBk/edit?gid=1213375936#gid=1213375936',
                   is_file=False, col_dict=MAIN_COL_DICT)

# %%
Spreadsheet()

# %%
# Spreadsheet().sync_gsheet(
#     ds=2, spsh_id=1, save_dir=EW2_MAIN_DIR, sheet_name="All Cells", confirm_deletions=False, local_browser=False)

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import EW2_MAIN_DIR, MAIN_COL_DICT


files = [f for f in sorted(os.listdir(EW2_MAIN_DIR)) if f.startswith("Eyewire II Proofread Cells Main List - All Cells")]
latest_spsh = files[-1]
print(latest_spsh)

Spreadsheet().sync_csv(ds=2, spsh_id=1, csv_path=os.path.join(EW2_MAIN_DIR, latest_spsh), col_dict=MAIN_COL_DICT,
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell(), confirm_deletions=True, run_if_name_not_new=False)

# %%
cell_ids = set(Cell.to_arrays('cell')) 
spsh_ids = set(SpreadsheetCell.to_arrays('cell'))
#print(f"{len(cell_ids)=} vs. {len(spsh_ids)=}")
print(f"diff={cell_ids - spsh_ids}")

# %%
fig, ax = plt.subplots(1, 1, figsize=(22, 3))
sns.countplot(ax=ax, data=(SpreadsheetCell() & "ds=2").to_pandas(), x='celltype')
ax.tick_params(axis='x', labelrotation=90, labelsize=8)
plt.show()

# %% [markdown]
# ## EW1 (ds=1): RGCs only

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
df1_rgc[df1_rgc.ew1type == '3o']

# %%
MorphoPyStat & (SpreadsheetCell & "ds=1 AND ew1type='3o'").to_pandas()

# %%
Spreadsheet().add1(df=df1_rgc, spsh_id=1, ds=1, save_dir="/gpfs01/berens/data/data/Eyewire2/morphologies-ew1/csv/",
                   col_dict={f"{c}_col": c for c in df1_rgc.columns})

# %%
Spreadsheet().sync_csv(ds=1, spsh_id=1, csv_path="/gpfs01/berens/data/data/Eyewire2/morphologies-ew1/csv/spreadsheet_1_1_20260701_170258.csv",
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell(), run_if_name_not_new=False)

# %%
fig, ax = plt.subplots(1, 1, figsize=(22, 3))
sns.countplot(ax=ax, data=(SpreadsheetCell() & "ds=1").to_pandas(), x='ew1type')
ax.tick_params(axis='x', labelrotation=90, labelsize=8)
plt.show()

# %% [markdown]
# ## e2006 (ds=3)
#
# e2006_mapping.csv (from retinal_neuron_data_collection's
# export_e2006_skeletons.py) now has one row per skeleton *tracing*: a cell
# with several redundant tracings repeats its cell_id across several rows,
# distinguished by skeleton_id ("203" for a singleton, "203_a"/"203_b"/...
# for several). Cell/SpreadsheetCell need one entry per tracing (so
# Mesh/Skel can be built per tracing, matching the one-.swc-per-tracing
# files on disk).
#
# `row` (SpreadsheetRow's own varchar PK) just needs to be a stable unique
# string, and skeleton_id already is one -- so it's used directly, no
# encoding needed. `cell` is int64 though (everything downstream -- Mesh,
# Skel -- keys off it), so it can't hold "203_a" directly: each tracing
# gets a numeric pseudo id instead (eyewire2_datajoint.utils.e2006:
# cell_id*1000 + suffix_index), which Mesh/Skel decode back to the actual
# .swc file on disk.
#
# IMPORTANT: col_dict is always passed explicitly below, on *every* call,
# including sync_csv() -- if omitted there, DataJoint falls back to
# whatever col_dict was stored on the very first add1() call for this
# (ds, spsh_id), which add1()'s skip_duplicates=True silently never
# updates on a later call. (This bit us once already: an old stored
# col_dict pointed row_col/cell_col at the raw 'cell_id' column, which
# still exists in the new CSV, so it silently ingested un-encoded cell_ids
# as `cell` instead of erroring -- decode_pseudo_cell_id() then choked on
# them since they were never actually pseudo-encoded.)

# %%
from eyewire2_datajoint.utils.e2006 import add_pseudo_cell_id

E2006_RAW_CSV = "/gpfs01/berens/data/data/Eyewire2/morphologies-e2006/e2006_mapping.csv"
E2006_DJ_CSV_DIR = "/gpfs01/berens/data/data/Eyewire2/morphologies-e2006/csv/"

def load_e2006_df():
    df_e2006 = add_pseudo_cell_id(pd.read_csv(E2006_RAW_CSV))
    df_e2006["cell_class"] = df_e2006["cell_class"].replace({
        "glia": "Glia",
        "GC": "RGC",
        "PR": "Other",
        "unclassified": "Other",
    })
    df_e2006 = df_e2006.loc[df_e2006["cell_class"].isin(['AC', 'RGC', 'BC'])].copy()
    return df_e2006


# %%
COL_DICT = {
    'row_col': 'skeleton_id',
    'cell_col': 'pseudo_cell_id',
    'celltype_col': 'cell_type',
    'cellclass_col': 'cell_class',
}

df_e2006 = load_e2006_df()

Spreadsheet().add1(ds=3, df=df_e2006, save_dir=E2006_DJ_CSV_DIR, col_dict=COL_DICT)

# %%
spsh_file, latest_csv = (Spreadsheet() & "ds=3").fetch1('spsh_file', 'latest_csv')

csv_file = latest_csv if latest_csv is not None else spsh_file
Spreadsheet().sync_csv(ds=3, spsh_id=1, csv_path=spsh_file, col_dict=COL_DICT,
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell(),  confirm_deletions=True, run_if_name_not_new=True)

# %%
(SkelFinal & (SpreadsheetCell & "celltype='H14' AND ds=3").to_pandas()).plot1()

# %% [markdown]
# ## JSON states

# %%
restriction = "ds=2"
JsonState().populate(restriction, processes=5, make_kwargs=dict(exists='accept'),
                     display_progress=True, suppress_errors=True)
JsonAnnots().populate(restriction, processes=30, display_progress=True, suppress_errors=False)

# %%
import random
from eyewire2_datajoint.utils import json_annots
client = JsonState._cave_client.chunkedgraph

sample = random.sample([r for r in valid if cell_latest[r['cid']]], 150)
c = Counter(); ex = {}
for r in sample:
    cid = r['cid']
    st = json_annots.load_json(r['json_file'].full_path)
    segs = []
    for l in st['layers']:
        if l['type'] == 'segmentation':
            segs += [int(str(s).lstrip('!')) for s in l.get('segments', []) if str(s).lstrip('!').isdigit()]
    if not segs:
        key = 'state has no segments'
    else:
        latest_of_segs = {int(x) for s in segs for x in client.get_latest_roots(s)}
        if cid in latest_of_segs:
            key = 'state has OLD root of this cell (id outdated in state)'
        else:
            key = 'state has other cell(s) entirely'
    c[key] += 1; ex.setdefault(key, []).append((cid, segs[:3], r['json_file'].full_path))
print(c)
for k, v in ex.items(): print(k, v[:3])


# %%
for k, v in ex.items(): print(k, v[:3])

# %% [markdown]
# # Lineages
# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_supervoxel_lineages

populate_supervoxel_lineages(ds=2, spsh_id=1, date="2026-10-28")

# %%
#SupervoxelLineage().export_csv()

# %%
print('done')

# %% [markdown]
# # Mesh download

# %%
(Mesh & "ds=2" & "mesh_file LIKE '%720575940569584246%'")


# %%
Mesh().convert_existing(ds=2, verbose=True, n_workers=20, delete_source=True)
#Mesh().delete_converted_sources(ds=2, dry_run=False, verbose=True)

# %%
#Mesh().convert_existing(ds=2, verbose=True, n_workers=20)

# %%
check_corrupted = True
if check_corrupted:
    Mesh().remove_corrupted_meshes(ds=2, restriction=Mesh.proj() - Skel.proj(), verbose=True)

# %%
# Dummy meshes
Mesh().populate(dict(ds=3), make_kwargs=dict(verbose=False, download_missing=True), processes=10, display_progress=True, suppress_errors=True)

# %%
Mesh()._cv.mesh.get("720575940379390090", remove_duplicate_vertices=True)

# %%
Mesh().populate("ds=2", make_kwargs=dict(verbose=True, download_missing=True), processes=1, display_progress=True, max_calls=1)

# %%
# Add already downloaded meshes
Mesh().populate("ds=2", make_kwargs=dict(verbose=False, download_missing=False), processes=30, display_progress=True)

# %%
len((Cell & "ds=2").proj() - Mesh().proj())

# %%
#((Cell & "ds=2").proj() - Mesh().proj()).to_arrays('cell')

# %%
# Download new meshes
Mesh().download_batches(verbose=True, batch_size=10)

# %%
# Download new meshes
Mesh().populate("ds=2", make_kwargs=dict(verbose=False, download_missing=True), processes=1, display_progress=True, suppress_errors=False)

# %%
# mesh_all_cells = (Mesh() & "ds=2").to_arrays('cell')

# np.save('../../mesh_all_cells', mesh_all_cells)

# %% [markdown]
# ## Mesh preprocessing

# %%
if len(MeshPreprocParams()) == 0:
    MeshPreprocParams().add1(mesh_preproc_kws=dict())

# %%
(Skel & "n_nodes > 1000 AND ds=2")

# %%
Mesh & "cell=720575940570222657"

# %%
MeshPreproc().populate("cell=720575940570222657", make_kwargs=dict(verbose=True, exists='accept'))

# %%
(MeshPreproc() & "cell=720575940537158579").plot1();

# %%
(Skel & "cell=720575940383217908").plot1()

# %%
#SkelPreproc().populate("ds=2", max_calls=2)

# %%
SkelPreproc()

# %% [markdown]
# # Raw skeletons

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_skel_params

populate_skel_params()

# %%
SkelParams()

# %%
# Skel().update_soma_check()

# %%
(Skel() & "n_nodes>5000 AND ds=2").plot1();

# %%
# key = dict(cell=720575940568391309)
# (SkelFinal & key).plot1();

# %%
for ds in [3, 2, 1]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    Skel().populate(
        f"ds={ds}",
        display_progress=True, suppress_errors=True,
        make_kwargs=dict(exists='accept', verbose=False, expect_soma=(ds==2)),
        processes=5)

# %%
#[f for f in [f.full_path for f in Mesh().to_arrays('mesh_file')] if f.endswith('.npz')]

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

# %%
#(SkelFinal & dict(cell='720575940566565985')).plot1()

# %%
(SkelFinal() & "ds=2 AND cell='720575940383217908'").fetch1()

# %% [markdown]
# # Final skeletons

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_skel_final

populate_skel_final()

# %%
# DEBUG = True

# for ds in [3]:
#     print('#'*60, f'\n{ds=}', '\n' + '#'*60)
#     SkelFinal().populate(
#         f"ds={ds}",
#         Skel & "n_nodes>10 AND cell=246000",
        
#         display_progress=True, suppress_errors=False,
#         make_kwargs=dict(exists='overwrite', verbose=False),
#         processes=1 if DEBUG else 5,
#         max_calls=50 if DEBUG else None,
#     )

# %%
for cell in [720575940552113650,720575940565451805,720575940569099958,720575940577947140,720575940578747180]:
    (SkelFinal & dict(cell=cell)).plot1();

# %% [markdown]
# # Radius calibration

# %%
cells = ((SkelFinal - SkelFinalCal.proj()) & "ds=2").to_arrays('cell')

# %%
SkelFinalCal().populate_cheap("ds=2", verbose=True, processes=20)

# %%
# Delete skels where cal did not work
#(SkelFinalCal & (SkelFinalCal - (MorphoPyStatCalibratedRadii() & "ds=2").proj()).keys()).delete()

# %%
for ds in [2]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    SkelFinalCal().populate(
        f"ds={ds}",
        SkelFinal & "n_nodes > 3",
        display_progress=True, suppress_errors=False,
        make_kwargs=dict(verbose=False),
        processes=10,
    )

# %%
(SkelFinalCal() & (SkelFinal & "n_nodes>50")).plot1();

# %%
link = SkelFinalCal().spawn_neuroglancer_link()

# %% [markdown]
# ## Bulbs

# %%
BulbDetection().populate(
    SkelFinal & "n_nodes > 3",
    display_progress=True, suppress_errors=False,
    make_kwargs=dict(verbose=False),
    processes=20,
)

# %%
# cells_to_compute = [720575940563660917, 720575940563663430, 720575940580710552]
# link = BulbDetection().spawn_neuroglancer_link("cell=720575940563660917")

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_bulb_profiles

populate_bulb_profiles()

# %%
BulbProfile()

# %%
(BulbProfile() & "n_bulbs>200").plot1()

# %% [markdown]
# # Features

# %% [markdown]
# ## Hulls

# %% [markdown]
# ### Convex hull

# %%
ConvexHullIPL().populate(processes=20, display_progress=True, suppress_errors=True)

# %%
ConvexHull().populate(processes=20, display_progress=True, suppress_errors=True)

# %% [markdown]
# ### ON OFF hull

# %%
ConvexHullONOFF().populate(processes=20, display_progress=True, suppress_errors=True)

# %%
(ConvexHullONOFF()).plot1()

# %% [markdown]
# ### Tight Hull

# %%
len(TightHull())

# %%
#TightHull().drop()

# %%
#TightHull().populate("ds=2", (SkelFinal() & "n_nodes>50" & "n_nodes<200").proj(), max_calls=50, display_progress=True)

# %%
# for i in range(2):
#     (TightHull() & "hull_area > 0").plot1()

# %% [markdown]
# ## Stats

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_morphopy_stats

populate_morphopy_stats()

# %%
MorphoPyStatXYZ().populate("ds=2", processes=20, display_progress=True)

# %%
MorphoPyStatCalibratedRadii().populate(processes=20, display_progress=True)

# %%
MorphoPyStatPruned().populate(processes=20, display_progress=True)

# %% [markdown]
# ### Dendrite waviness

# %%
DendriteWaviness().populate("ds=2", processes=20, display_progress=True)

# %% [markdown]
# ### DendriteAsymmetry

# %%
DendriteAsymmetry().populate("ds=2", processes=20, display_progress=True)

# %% [markdown]
# ## Density

# %%
DensityPolarParams()

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_polar_density

populate_polar_density()

# %%
key = dict(cell=720575940537038003)
for polar_dens_id in [1, 2]:
    print(f"{polar_dens_id=}")
    (DensityPolarMarginals() & key & f"polar_dens_id={polar_dens_id}").plot1()
    plt.show()

# %%
polar_dens_id = 3
print(f"{polar_dens_id=}")
(DensityPolarVolumeMarginals () & f"polar_dens_id={polar_dens_id}").plot1()
plt.show()

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_z_properties

populate_z_properties()

# %%
PercentilesZmarg().plot1()

# %%
PercentilesZmarg()

# %% [markdown]
# ## Sholl

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_sholl

#populate_sholl()

# %%
(MorphoPySholl() & (SkelFinal & "post_has_axon=True").proj()).plot1()

# %% [markdown]
# # Hits edge

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_hits_edge

populate_hits_edge()

# %%
HitsEdge()

# %% [markdown]
# # Appendix

# %%
