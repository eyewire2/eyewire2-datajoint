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
# ## EW2 (ds=2): main CSV spreadsheet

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
# ## e2006 (ds=3)

# %%
COL_DICT = {
    'row_col': 'cell_id',
    'cell_col': 'cell_id',
    'celltype_col': 'paper_type',
    'celltype_alt_col': "cluster",
    'cellclass_col': 'cellclass',
    'cellclass_alt_col': 'displaced',
    'status_col': 'status',
}

Spreadsheet().add1(ds=3,
                   spsh_file="/gpfs01/berens/data/data/Eyewire2/morphologies-e2006/e2006_mapping.csv",
                   is_file=True, col_dict=COL_DICT)

# %%
Spreadsheet().sync_csv(ds=3, spsh_id=1, csv_path="/gpfs01/berens/data/data/Eyewire2/morphologies-e2006/e2006_mapping.csv",
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell())

# %% [markdown]
# ## JSON states

# %%
restriction = "ds=2"
JsonState().populate(restriction, processes=5, make_kwargs=dict(exists='accept'),
                     display_progress=True, suppress_errors=True)
JsonAnnots().populate(restriction, processes=1, display_progress=True, suppress_errors=False)

# %% [markdown]
# ## Lineages

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_supervoxel_lineages

populate_supervoxel_lineages(ds=2, spsh_id=1, date="2026-05-08")

# %%
print('done')

# %%
# SupervoxelFromCoord().add_from_spreadsheet(ds=2, spsh_id=1, spreadsheet_cell_tab=SpreadsheetCell)

# SupervoxelFromCoord().export_csv()

# SupervoxelFromCoord().sync_from_spreadsheet(ds=2, spsh_id=1, spreadsheet_cell_tab=SpreadsheetCell)

# SupervoxelFromCoord().export_csv()

# SupervoxelLineage().populate_from_csv(verbose=True)

# SupervoxelLineage().update_lineage("fetched_at<'2026-05-08'", verbose=1, display_progress=True)

# %%
#SupervoxelLineage().export_csv()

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
# Dummy meshes
Mesh().populate(dict(ds=3), make_kwargs=dict(verbose=False, download_missing=True), processes=10, display_progress=True, suppress_errors=True)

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
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_skel_params

populate_skel_params()

# %%
SkelParams()

# %%
# Skel().update_soma_check()

# %%
(Skel() & "n_nodes>5000 AND ds=2").plot1();

# %%
for ds in [3]:#, 2, 1]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    Skel().populate(
        f"ds={ds}",
        display_progress=True, suppress_errors=True,
        make_kwargs=dict(exists='accept', verbose=False, expect_soma=(ds==2)),
        processes=5)

# %%
Skel & "ds=3"

# %%
for ds in [3]:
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

for ds in [3]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    SkelFinal().populate(
        f"ds={ds}",
        Skel & "n_nodes>10",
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
SkelFinal & "ds=3"

# %%
for cell in (SpreadsheetCell() & "ds=3 AND celltype='H9'").to_arrays('cell'):
    tab = (SkelFinal() & f"ds=3 AND cell={cell}")
    if len(tab) > 0:
        tab.plot1()

# %%
for post_has_axon in [0, 1]:
    for post_has_soma in [0, 1]:
        for ds in [3]:
            tab = SkelFinal() & f"{ds=} AND n_nodes>50 AND {post_has_soma=} AND {post_has_axon=}"
            if len(tab) > 0:
                (tab).plot1()

# %% [markdown]
# ### Radius calibration

# %%
# for ds in [2]:
#     print('#'*60, f'\n{ds=}', '\n' + '#'*60)
#     SkelFinalCal().populate(
#         f"ds={ds}",
#         display_progress=True, suppress_errors=False,
#         make_kwargs=dict(verbose=False),
#         processes=1)

# %%
SkelFinalCal()

# %% [markdown]
# # Features

# %% [markdown]
# ## Convex hull

# %%
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    ConvexHullIPL().populate("ds<>3", processes=20, display_progress=True, suppress_errors=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    ConvexHull().populate(processes=20, display_progress=True, suppress_errors=True)

# %%
(ConvexHull() & "ds=3").plot1()

# %% [markdown]
# ## Stats

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_morphopy_stats

populate_morphopy_stats()

# %%
(MorphoPyStat() & "max_branch_order=0 AND branch_points>0" ).delete()

# %%
(MorphoPyStat() & "ds=2").plot1()

# %% [markdown]
# ## Density

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_polar_density

populate_polar_density()

# %%
DensityPolarParams()

# %%
DensityPolarMarginals().plot1()

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_z_properties

populate_z_properties()

# %%
PercentilesZmarg().plot1()

# %% [markdown]
# ## Sholl

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_sholl

populate_sholl()

# %% [markdown]
# # Hits edge

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_hits_edge

populate_hits_edge()

# %%
HitsEdge()

# %%
"""
Train a cellclass (BC/AC/RGC/HC/.../Fragment) classifier from exported cell-feature
pickles, predict cellclass for every cell, save the labeled dataframe, and write
predictions into CellClassClassifier/CellClass.

Feeds into rgc_ac_classifier.py and bc_classifier.py, which both read this
script's "all_neurons" pickle output.

Ported from the original CellClass-classifier notebook (which targeted a
sibling project's database module and utils). All interactive
plotting/exploration was dropped — see PLAN_CLASSIFIER_PORT.md for the audit
of what was and wasn't load-bearing for the labels.

Usage:
    uv run eyewire2_datajoint/scripts/2_cellclass_classifier/cellclass_classifier.py --verbose
"""

import argparse
import logging
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from eyewire2_datajoint.utils.classifier import make_basis, predict_top_classes, train_random_forest
from eyewire2_datajoint.utils.classifier_db import filter_valid_cells, write_predictions
from eyewire2_datajoint.utils.combine_features import compute_combined_features
from eyewire2_datajoint.utils.io import latest_pickle, load_config
from eyewire2_datajoint.utils.paths import resolve_io_dir, set_data_dir
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)


def load_data(cfg):
    in_cfg = cfg['input']
    cells_path = latest_pickle(resolve_io_dir(in_cfg, 'all_cells_dir'))
    bcs_path = latest_pickle(resolve_io_dir(in_cfg, 'all_bcs_dir'))
    logger.info(f"Loading {cells_path}")
    df_cells = pd.read_pickle(cells_path)
    logger.debug(f"all_cells shape: {df_cells.shape}")
    logger.info(f"Loading {bcs_path}")
    df_bcs = pd.read_pickle(bcs_path)
    logger.debug(f"all_bcs shape: {df_bcs.shape}")

    logger.debug(
        f"df_cells index dtype: {df_cells.index.dtype}, name: {df_cells.index.name}, "
        f"sample: {df_cells.index[:3].tolist()} ({[type(x).__name__ for x in df_cells.index[:3]]})"
    )
    logger.debug(
        f"df_bcs index dtype: {df_bcs.index.dtype}, name: {df_bcs.index.name}, "
        f"sample: {df_bcs.index[:3].tolist()} ({[type(x).__name__ for x in df_bcs.index[:3]]})"
    )

    df = pd.concat([df_cells, df_bcs])
    n_dupes = df.index.duplicated(keep='first').sum()
    df = df[~df.index.duplicated(keep='first')]
    logger.info(f"Merged dataframe shape: {df.shape} ({n_dupes} duplicate index entries dropped)")
    logger.debug(
        f"Merged index dtype: {df.index.dtype}, name: {df.index.name}, "
        f"sample: {df.index[:3].tolist()} ({[type(x).__name__ for x in df.index[:3]]})"
    )
    return df


def apply_mislabel_overrides(df, cfg):
    for cellclass, cell_ids in cfg.get('mislabel_overrides', {}).items():
        if not cell_ids:
            continue
        cell_ids_arr = np.array(cell_ids, dtype=df.index.dtype)
        logger.debug(
            f"[{cellclass}] df.index dtype: {df.index.dtype}; "
            f"cell_ids_arr dtype: {cell_ids_arr.dtype}, "
            f"sample: {cell_ids_arr[:3].tolist()} ({[type(x).__name__ for x in cell_ids_arr[:3]]})"
        )
        missing = [c for c in cell_ids_arr if c not in df.index]
        if missing:
            logger.warning(f"[{cellclass}] {len(missing)}/{len(cell_ids_arr)} mislabel_override cell_ids not found in df.index: {missing}")
        present = [c for c in cell_ids_arr if c in df.index]
        df.loc[present, 'cellclass'] = cellclass
    return df


def compute_validity_masks(df, cfg):
    filt = cfg['filters']
    hull_shape_idx = ((df['hull_perimeter'] + 10) / (df['hull_diameter'] + 10)) / np.pi - 1
    invalid_bcs = (df['cellclass'] == 'BC') & ~(
        (df['hull_diameter'] < filt['bc_hull_diameter_max'])
        & (df['hull_perimeter'] < filt['bc_hull_perimeter_max'])
        & (hull_shape_idx < filt['bc_hull_shape_idx_thresh'])
        & (df['height'] > filt['bc_height_min'])
    )

    df['valid_status'] = (
        df['status'].isin(filt['valid_statuses']) | df['status'].isnull()
    ) & ~(df['status_alt'] == 'Exclude') & ~invalid_bcs

    df['valid_cellclass'] = (
        df['cellclass'].isin(filt['valid_classes'])
        & ~(df['celltype_conf'] == 'Low')
        & (df['valid_status'] | (df['status'] == 'Wrong Type'))
        & ~invalid_bcs
    )

    invalid_types = [t.lower() for t in filt['invalid_types']]
    df['valid_celltype'] = (
        df['celltype'].notnull()
        & ~df['celltype'].astype(str).str.lower().isin(invalid_types)
        & ~(df['celltype_conf'] == 'Low')
        & ~df['celltype'].str.contains(' OR ', na=False)
        & df['valid_status']
        & ~invalid_bcs
    )
    logger.info(
        f"valid_cellclass={np.mean(df['valid_cellclass']):.0%}  valid_celltype={np.mean(df['valid_celltype']):.0%} "
        f"(invalid_bcs={int(invalid_bcs.sum())})")
    return df


def compute_weights(df, n=300, seed=None):
    weights = np.ones(len(df))
    rng = np.random.default_rng(seed)
    bc_mask = ((df['cellclass'] == 'BC') & df['valid_cellclass'] & (df['status'] == 'ok')).values
    bc_df = df[bc_mask]
    for celltype, _ in bc_df.groupby('celltype'):
        pos_idx = np.where((df['cellclass'] == 'BC') & (df['celltype'] == celltype))[0]
        if len(pos_idx) > n:
            selected = rng.choice(pos_idx, size=n, replace=False)
            weights[pos_idx] = 0
            weights[selected] = 1
    return weights


def engineer_features(df, cfg):
    feat_cfg = cfg['features']
    for col in feat_cfg.get('fillna_zero', []):
        df[col] = df[col].fillna(0)

    df['fda_weight'] = compute_weights(
        df, n=feat_cfg['weight_n_per_celltype'], seed=feat_cfg.get('weight_seed', 42))
    logger.debug(f"fda_weight: {int((df['fda_weight'] > 0).sum())}/{len(df)} rows have nonzero weight")

    df, feat_cols_raw, feat_cols_norm = compute_combined_features(
        df,
        polar_dens_id=feat_cfg['polar_dens_id'],
        rad_basis=make_basis(feat_cfg.get('rad_basis')),
        theta_basis=make_basis(feat_cfg.get('theta_basis')),
        z_basis=make_basis(feat_cfg.get('z_basis')),
        z_2d_basis=make_basis(feat_cfg.get('z_2d_basis')),
        n_r=feat_cfg['n_r'], n_t=feat_cfg['n_t'], n_z=feat_cfg['n_z'],
        n_rt_res=feat_cfg.get('n_rt_res', 0),
        n_rz_res=feat_cfg.get('n_rz_res', 0),
        n_tz_res=feat_cfg.get('n_tz_res', 0),
        weight_col='fda_weight',
        log_scale_vars=feat_cfg['log_scale_vars'],
        add_features=feat_cfg['add_features'],
        clip_range_pc=tuple(feat_cfg.get('clip_range_pc', (-20, 20))),
        clip_range_scalar=tuple(feat_cfg.get('clip_range_scalar', (-20, 20))),
        prefix=feat_cfg.get('prefix', ''),
        plot=False,
    )
    logger.info(f"Engineered {len(feat_cols_norm)} normalized feature columns")

    return df, feat_cols_norm


def train_and_predict(df, feat_cols_norm, cfg):
    clf_cfg = cfg['classifier']
    target_col = clf_cfg['target_col']

    incl_features = (df['fda_weight'] > 0) & df[feat_cols_norm].notna().all(axis=1)
    incl_clf = incl_features & df['valid_cellclass']
    logger.info(f"Training on {int(incl_clf.sum())}/{len(df)} rows (target={target_col!r})")

    label_counts = pd.DataFrame({
        'total': df[target_col].value_counts(dropna=False),
        'in_train_set': df.loc[incl_clf, target_col].value_counts(),
    }).fillna(0).astype(int).sort_values('total', ascending=False)
    logger.info(f"Label counts (total vs. in train set):\n{label_counts}")

    clf = train_random_forest(
        X=df.loc[incl_clf, feat_cols_norm].values,
        y=df.loc[incl_clf, target_col],
        apply_augmentation=clf_cfg.get('apply_augmentation', False),
        balance_rare_classes=clf_cfg.get('balance_rare_classes', False),
        augment_ratio=clf_cfg.get('augment_ratio', 0.5),
        noise_level=clf_cfg.get('noise_level', 0.1),
        class_weight=clf_cfg.get('class_weight', 'balanced'),
        random_state=clf_cfg.get('random_state', 100),
        max_depth=clf_cfg.get('max_depth', 8),
        calibrate=clf_cfg.get('calibrate', True),
        test_size=clf_cfg.get('test_size', 0.2),
        val_size=clf_cfg.get('val_size', 0.2),
    )

    y_classes = np.unique(df.loc[incl_clf, target_col])
    logger.info(f"Predicting over {y_classes.size} classes: {list(y_classes)}")
    df_pred = predict_top_classes(
        clf['rf'], df[feat_cols_norm].values, df=df,
        top_k=int(y_classes.size), other_threshold=clf_cfg.get('other_threshold', 0.0))

    df['cellclass_pred'] = df_pred['pred_1']
    df['cellclass_pred_prob'] = df_pred['pred_1_prob']

    new_cols = {}
    for y_class in y_classes:
        probs = np.zeros(len(df_pred))
        for k in range(1, y_classes.size + 1):
            mask = (df_pred[f'pred_{k}'] == y_class).values
            probs[mask] = df_pred.loc[mask, f'pred_{k}_prob'].values
        new_cols[f'cellclass_{y_class}_prob'] = probs
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    return df, df_pred


def save_outputs(df, feat_cols_norm, cfg):
    out_cfg = cfg['output']
    out_dir = resolve_io_dir(out_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')

    df_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)
    df.to_pickle(df_path)
    feat_path = out_dir / out_cfg['feat_names_filename_template'].format(timestamp=timestamp)
    pd.DataFrame(columns=feat_cols_norm).to_csv(feat_path)

    logger.info(f"Saved {df.shape} dataframe to {df_path}")
    return df_path


def write_to_db(df, df_pred, cfg):
    from eyewire2_datajoint.utils.dj_connect import connect

    pred_label_mapping = {
        'ds': 'ds',
        'pred_1': 'label1', 'pred_2': 'label2', 'pred_3': 'label3',
        'pred_1_prob': 'label1_prob', 'pred_2_prob': 'label2_prob', 'pred_3_prob': 'label3_prob',
    }

    for db_cfg in cfg['db_write']:
        schema = db_cfg['connection']['schema']
        ds = db_cfg.get('ds', 2)
        logger.info(f"Writing predictions to {schema!r} schema (ds={ds})")

        tabs = connect({'connection': db_cfg['connection']})
        classifier_table = getattr(tabs, db_cfg['classifier_table'])
        label_table = getattr(tabs, db_cfg['label_table'])

        classifier_name = f"{db_cfg['classifier_name_prefix']}-{date.today()}"

        df_labels = (
            df_pred.reset_index()[['cell'] + list(pred_label_mapping.keys())]
            .rename(columns=pred_label_mapping)
            .set_index('cell')
        )
        df_labels = df_labels[df_labels['ds'] == ds]
        logger.debug(f"[{schema}] {len(df_labels)} label rows before Cell-existence filter")
        df_labels = filter_valid_cells(df_labels, tabs.Cell, ds)

        write_predictions(
            classifier_table, label_table, classifier_name,
            valid_cellclass=db_cfg.get('valid_cellclass', False),
            df_labels=df_labels,
        )


def main(config_path, data_dir=None, no_save=False, no_db_write=False, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    if data_dir:
        set_data_dir(data_dir)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")
    df = load_data(cfg)
    df = apply_mislabel_overrides(df, cfg)
    df = compute_validity_masks(df, cfg)
    df, feat_cols_norm = engineer_features(df, cfg)
    df, df_pred = train_and_predict(df, feat_cols_norm, cfg)

    if no_save:
        logger.info("--no-save set, skipping pickle write")
    else:
        save_outputs(df, feat_cols_norm, cfg)

    if no_db_write:
        logger.info("--no-db-write set, skipping database write")
    else:
        write_to_db(df, df_pred, cfg)

    logger.info("done")


if __name__ == '__main__' and False:
    parser = argparse.ArgumentParser(description='Train cellclass classifier and write predictions to CellClass.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'cellclass_classifier_config.yaml'),
        help='Path to classifier config YAML file.',
    )
    parser.add_argument(
        '--data-dir',
        default=None,
        help='Override the base data directory (default: repo-root data/ folder).',
    )
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Skip writing the output pickle/feature-names CSV (dry run).',
    )
    parser.add_argument(
        '--no-db-write',
        action='store_true',
        help='Skip writing predictions to the database (dry run).',
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable DEBUG-level logging.',
    )
    parser.add_argument(
        '--log-file',
        default=None,
        help='Also write logs to this file, in addition to the console.',
    )
    args = parser.parse_args()
    main(args.config, args.data_dir, args.no_save, args.no_db_write, args.verbose, args.log_file)


# %%
