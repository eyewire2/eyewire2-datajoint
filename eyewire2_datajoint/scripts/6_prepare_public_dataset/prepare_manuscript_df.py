# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: ew2dj2-morph
#     language: python
#     name: ew2dj2-morph
# ---

# %% [markdown]
# # Setup
#
# Config-driven rewrite of the old `prepare_manuscript_df.py`/`prepare_huggingface_export.py`
# notebooks: reads `celltype_classifier.py`'s per-subset outputs (`clf_rgcs_and_acs`, `clf_bcs`),
# merges proofreading-spreadsheet metadata, computes cellclass/celltype consensus labels, drops
# cells that won't make it into the paper, computes the two feature spaces (all neurons, and
# BCs-only), computes `hull_center`, and writes the final pickle + parquet.
#
# All tunable values live in `prepare_manuscript_df_config.yaml` -- edit that file rather than
# this one for a different threshold/feature list/output location.

# %%
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from eyewire2_datajoint.paths import resolve_io_dir
from eyewire2_datajoint.utils.classifier import make_basis
from eyewire2_datajoint.utils.combine_features import compute_combined_features
from eyewire2_datajoint.utils.data_io import restore_numpy_arrays, safe_compare_arrays, serialize_numpy_arrays
from eyewire2_datajoint.utils.geometry import polygon_centroid
from eyewire2_datajoint.utils.io import latest_pickle, load_config
from eyewire2_datajoint.utils.labeling import add_class_consensus_label, add_type_consensus_label
from eyewire2_datajoint.utils.script_logging import setup_logging
from eyewire2_datajoint.utils.spreadsheet import load_main, resolve_ew2_main_dir

# %%
setup_logging(verbose=False)
np.random.seed(42)

# %%
CONFIG_PATH = Path("prepare_manuscript_df_config.yaml")
cfg = load_config(CONFIG_PATH)

# %% [markdown]
# # Load data
#
# Reads the latest `celltype_classifier.py` output for each subset -- these already carry
# `cellclass_{AC,RGC,BC}_prob`, `valid_status`/`valid_cellclass`/`valid_celltype`, and
# `celltype_pred{,2,3}[_prob]` from steps 2 (`cellclass_classifier.py`) and 3
# (`celltype_classifier.py`).

# %%
df_ga = pd.read_pickle(latest_pickle(resolve_io_dir(cfg['input'], 'rgcs_and_acs_dir'))).reset_index().set_index('cell')
df_bc = pd.read_pickle(latest_pickle(resolve_io_dir(cfg['input'], 'bcs_dir'))).reset_index().set_index('cell')
print(f"df_ga (ACs/RGCs): {df_ga.shape}")
print(f"df_bc (BCs):      {df_bc.shape}")

# %% [markdown]
# # Integrate proofreading spreadsheet
#
# The classifier pickles don't yet carry the master-spreadsheet-only columns (proofreader
# names, proofread link, ribbon counts, ...) -- merge those in by `Latest SegID`. `df.update()`
# is idempotent, so re-running this cell (e.g. after the upstream spreadsheet changes) is safe.


# %%
def merge_spreadsheet_metadata(df, spsh_cfg, id_col, sort_col):
    main_dir = resolve_ew2_main_dir(spsh_cfg['main_dir'])
    _, df_spsh = load_main(main_dir, prefix=spsh_cfg['filename_prefix'])

    ids_raw = df_spsh[id_col].str.strip()
    is_valid_id = ids_raw.str.fullmatch(r'\d+')
    df_spsh = df_spsh.copy()
    df_spsh[id_col] = ids_raw.where(is_valid_id).astype('Int64')

    merge_cols = spsh_cfg['merge_cols']
    right = (
        df_spsh[df_spsh[id_col].notna()]
        .sort_values(sort_col, na_position='last')
        .drop_duplicates(subset=id_col, keep='first')
        .set_index(id_col)[merge_cols]
    )
    right.index = right.index.astype(df.index.dtype)

    for col in merge_cols:
        if col not in df.columns:
            df[col] = pd.NA
    df.update(right)
    return df


# %%
spsh_cfg = cfg['spreadsheet']
df_ga = merge_spreadsheet_metadata(df_ga, spsh_cfg['rgcs_and_acs'], spsh_cfg['id_col'], spsh_cfg['sort_col'])
df_bc = merge_spreadsheet_metadata(df_bc, spsh_cfg['bcs'], spsh_cfg['id_col'], spsh_cfg['sort_col'])

# %%
spsh_cfg['bcs']

# %%
import numpy as np
import pandas as pd

for col, dtype in spsh_cfg['bcs'].get('numeric_cols', {}).items():
    df_bc[col] = (
        pd.to_numeric(df_bc[col], errors='coerce')
        .replace([np.inf, -np.inf], np.nan)
        .fillna(-1)
        .astype(dtype)
    )

# %% [markdown]
# # Merge

# %%
df_ga['source'] = 'ACs_and_RGCs'
df_bc['source'] = 'BCs'
df = pd.concat([df_ga, df_bc])

assert df.index.unique().size == df.index.size
print(df.shape)

# %% [markdown]
# # Labels

# %% [markdown]
# ## Consensus labels: cellclass_final and celltype_final
#
# Both `cellclass_final` and `celltype_final` are derived by combining the human label with
# the classifier's prediction(s) using the same four-way decision scheme (see
# `eyewire2_datajoint/utils/labeling.py` for the exact thresholds). Each row gets a `*_final`,
# `*_final_decision`, and `valid_*_final` column.

# %%
add_class_consensus_label(df)
add_type_consensus_label(df)

# %%
df['cellclass_final_decision'].value_counts(dropna=False)

# %%
df['celltype_final_decision'].value_counts(dropna=False)

# %% [markdown]
# # Drop cells that won't be in the paper
#
# Keep only cells with a valid proofreading status that are confidently a neuron (AC/RGC/BC)
# by *both* the classifier (combined probability across the neuron classes) and the human
# label (not one of the non-neuron classes) -- done once, before either feature space is
# computed, so excluded cells never influence the FDA fit or appear in the final output.

# %%
excl_cfg = cfg['exclusion']
# Plain `sum()` (not DataFrame.sum(axis=1)) so a row missing one of these probs yields NaN
# rather than silently treating the missing class as 0 -- NaN > threshold is False, so such
# rows are excluded rather than passing on a partial sum.
neuron_prob = sum(df[f'cellclass_{c}_prob'] for c in excl_cfg['neuron_cellclasses'])
is_confident_neuron = neuron_prob > excl_cfg['neuron_prob_min']
is_excluded_by_human_label = df['cellclass'].isin(excl_cfg['exclude_human_cellclasses'])

keep_mask = df['valid_status'] & is_confident_neuron & ~is_excluded_by_human_label

print(f"Keeping {int(keep_mask.sum())}/{len(df)} cells")
print(f"  dropped for valid_status=False:        {int((~df['valid_status']).sum())}")
print(f"  dropped for low combined neuron prob:   {int((df['valid_status'] & ~is_confident_neuron).sum())}")
print(f"  dropped for non-neuron human label:     {int((df['valid_status'] & is_confident_neuron & is_excluded_by_human_label).sum())}")

df = df[keep_mask].copy()
print(df.shape)

# %% [markdown]
# # All-neurons feature space
#
# One combined embedding over every kept AC/RGC/BC cell. Some celltypes are over-represented
# (BCs especially) -- `subsample.cellclasses` caps each celltype's contribution to the FDA
# *fit* at `n_per_celltype` rows; every row is still transformed into the resulting space
# regardless of its weight.


# %%
def compute_subsample_weights(df, cellclasses, n_per_celltype, seed):
    weights = np.ones(len(df))
    rng = np.random.default_rng(seed)
    mask = (
        df['cellclass_final'].isin(cellclasses).values
        & df['valid_cellclass'].values
        & (df['status'] == 'ok').values
    )
    for celltype in df.loc[mask, 'celltype_final'].dropna().unique():
        pos_idx = np.where(mask & (df['celltype_final'] == celltype).values)[0]
        if len(pos_idx) > n_per_celltype:
            selected = rng.choice(pos_idx, size=n_per_celltype, replace=False)
            weights[pos_idx] = 0
            weights[selected] = 1
    return weights


# %%
sub_cfg = cfg['subsample']
df['fda_weight'] = compute_subsample_weights(
    df, sub_cfg['cellclasses'], sub_cfg['n_per_celltype'], sub_cfg['seed'])
df['fda_weight'].value_counts()

# %%
feat_cfg = cfg['features']['all_neurons']
df, allemb_raw, allemb_norm = compute_combined_features(
    df,
    polar_dens_id=feat_cfg['polar_dens_id'],
    rad_basis=make_basis(feat_cfg.get('rad_basis')),
    theta_basis=make_basis(feat_cfg.get('theta_basis')),
    z_basis=make_basis(feat_cfg.get('z_basis')),
    z_2d_basis=make_basis(feat_cfg.get('z_2d_basis')),
    n_r=feat_cfg.get('n_r', 0), n_t=feat_cfg.get('n_t', 0), n_z=feat_cfg['n_z'],
    n_rt_res=feat_cfg.get('n_rt_res', 0),
    n_rz_res=feat_cfg.get('n_rz_res', 0),
    n_tz_res=feat_cfg.get('n_tz_res', 0),
    weight_col=feat_cfg['weight_col'],
    log_scale_vars=feat_cfg['log_scale_vars'],
    add_features=feat_cfg['add_features'],
    clip_range_pc=tuple(feat_cfg.get('clip_range_pc', (-20, 20))),
    clip_range_scalar=tuple(feat_cfg.get('clip_range_scalar', (-20, 20))),
    prefix=feat_cfg.get('prefix', ''),
    plot=False,
)
print(f"Added {len(allemb_norm)} normalized all-neurons feature columns")
print(df.shape)

# %% [markdown]
# ## All-neurons tSNE
#
# Precomputed here (rather than in `plot_cellclass_embedding.ipynb`) so the figures
# notebook can skip the multi-minute fit by default. Uses the same `fda_weight > 0 &
# valid_cellclass_final` inclusion mask as the notebook.

# %%
from openTSNE import TSNE

tsne_cfg = cfg['tsne']['all_neurons']
include_in_embedding = (df['fda_weight'] > 0) & df['valid_cellclass_final']

all_tsne = TSNE(perplexity=tsne_cfg['perplexity'], random_state=tsne_cfg['random_state'], n_jobs=-1).fit(
    df.loc[include_in_embedding, allemb_norm].values)

df['tsne_d0'] = np.nan
df['tsne_d1'] = np.nan
df.loc[include_in_embedding, 'tsne_d0'] = np.asarray(all_tsne)[:, 0]
df.loc[include_in_embedding, 'tsne_d1'] = np.asarray(all_tsne)[:, 1]

# %% [markdown]
# # BC-only feature space
#
# Recomputed fresh on the final, post-exclusion BC set (rather than reusing
# `celltype_classifier.py`'s `BCemb_` output, which was fit on the pre-consensus BC
# candidate set). Weighted by IPL-depth KDE (same scheme as `bc_classifier_config.yaml`)
# to correct for uneven sampling across depth.

# %%
df_bc_only = df[df['cellclass_final'] == 'BC'].copy()
print(df_bc_only.shape)


# %%
def compute_depth_weights(df, polar_dens_id, weight_cfg):
    strat_depths = df[f"perc_z_050_{polar_dens_id}"]

    kde = gaussian_kde(strat_depths, bw_method=weight_cfg.get('bw_method', 0.1))
    densities = kde(strat_depths)

    fda_weight = 1.0 / (densities + (densities.max() * 0.01))
    vmin = np.percentile(fda_weight, q=weight_cfg.get('vmin_percentile', 0))
    vmax = np.percentile(fda_weight, q=weight_cfg.get('vmax_percentile', 98))
    fda_weight = np.clip((fda_weight - vmin) / (vmax - vmin), 0, 1)
    fda_weight = fda_weight * weight_cfg.get('scale', 3) + weight_cfg.get('offset', 1)

    return np.round(fda_weight).astype(int)


# %%
bc_feat_cfg = cfg['features']['bcs_only']
df_bc_only[bc_feat_cfg['weight_col']] = compute_depth_weights(
    df_bc_only, bc_feat_cfg['polar_dens_id'], cfg['bc_embedding_weights'])
df_bc_only[bc_feat_cfg['weight_col']].describe()

# %%
df_bc_only, bcemb_raw, bcemb_norm = compute_combined_features(
    df_bc_only,
    polar_dens_id=bc_feat_cfg['polar_dens_id'],
    z_basis=make_basis(bc_feat_cfg.get('z_basis')),
    n_r=bc_feat_cfg.get('n_r', 0), n_t=bc_feat_cfg.get('n_t', 0), n_z=bc_feat_cfg['n_z'],
    weight_col=bc_feat_cfg['weight_col'],
    log_scale_vars=bc_feat_cfg['log_scale_vars'],
    add_features=bc_feat_cfg['add_features'],
    clip_range_pc=tuple(bc_feat_cfg.get('clip_range_pc', (-20, 20))),
    clip_range_scalar=tuple(bc_feat_cfg.get('clip_range_scalar', (-20, 20))),
    prefix=bc_feat_cfg.get('prefix', ''),
    plot=False,
)
print(f"Added {len(bcemb_norm)} normalized BC-only feature columns")
print(df_bc_only.shape)

# %% [markdown]
# ## BC-only tSNE
#
# Precomputed here (rather than in `plot_BCs.ipynb`) so the figures notebook can skip the
# multi-minute fit by default. Every BC row gets a weight >= 1 from `compute_depth_weights`,
# so (unlike the all-neurons embedding above) there's no inclusion mask -- every row
# participates. Named `bc_tsne_d0`/`bc_tsne_d1` (rather than `tsne_d0`/`tsne_d1`) since this
# df already carries the all-neurons tSNE under those names.

# %%
bc_tsne_cfg = cfg['tsne']['bcs_only']
bc_tsne = TSNE(perplexity=bc_tsne_cfg['perplexity'], random_state=bc_tsne_cfg['random_state'], n_jobs=-1).fit(
    df_bc_only[bcemb_norm].values)

df_bc_only['bc_tsne_d0'] = np.asarray(bc_tsne)[:, 0]
df_bc_only['bc_tsne_d1'] = np.asarray(bc_tsne)[:, 1]

# %% [markdown]
# ## Add BC-only features back to df
#
# `compute_combined_features` may drop a handful of rows (missing density arrays, residual
# NaNs) -- those rows simply keep NaN in the new columns rather than blocking the merge.

# %%
new_cols = bcemb_raw + bcemb_norm + ['bc_tsne_d0', 'bc_tsne_d1']
for col in new_cols:
    if col not in df.columns:
        df[col] = np.nan
df.update(df_bc_only[new_cols])

# %% [markdown]
# # Hull center

# %%
hull_points_col = cfg['hull_center']['hull_points_col']
hull_center = df[hull_points_col].apply(polygon_centroid)
df['hull_center_x'] = hull_center.apply(lambda xy: xy[0])
df['hull_center_y'] = hull_center.apply(lambda xy: xy[1])

# %% [markdown]
# # Save

# %%
out_cfg = cfg['output']
out_dir = resolve_io_dir(out_cfg)
out_dir.mkdir(parents=True, exist_ok=True)
timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')

df_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)
df.to_pickle(df_path)
print(f"Saved {df.shape} to {df_path}")

# %% [markdown]
# ## Parquet

# %%
df_parquet_path = out_dir / out_cfg['parquet_filename_template'].format(timestamp=timestamp)
df_serialized = serialize_numpy_arrays(df)
df_serialized.to_parquet(df_parquet_path)
print(f"Saved parquet to {df_parquet_path}")

# %% [markdown]
# ### Verify parquet round-trip

# %%
df_restored = restore_numpy_arrays(pd.read_parquet(df_parquet_path))

mismatched_cols = []
for col in df.columns:
    is_equal = np.all(safe_compare_arrays(df[col].values, df_restored[col].values))
    if not is_equal:
        mismatched_cols.append(col)
        print(col)
        print(df[col].iloc[0], df_restored[col].iloc[0])

print(f"{len(mismatched_cols)}/{len(df.columns)} columns mismatched after parquet round-trip: {mismatched_cols}")

# %%
print('done')

# %%
