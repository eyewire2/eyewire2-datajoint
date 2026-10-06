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
from matplotlib import pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

from openTSNE import TSNE, initialization
from openTSNE.affinity import Multiscale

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

# Drop old embedding cols
df_ga = df_ga.drop([c for c in df_ga.columns if 'emb' in c], axis=1)
df_bc = df_bc.drop([c for c in df_bc.columns if 'emb' in c], axis=1)

assert np.all(df_ga.ds == 2)
assert np.all(df_bc.ds == 2)

assert sum(df_ga.index.duplicated()) == 0
assert sum(df_bc.index.duplicated()) == 0

df_ga = df_ga[cfg['keep_cols']].copy()
df_bc = df_bc[[c for c in cfg['keep_cols'] if not 'axon' in c]].copy()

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
# for df in [df_ga, df_bc]:
#     print(df.loc[((df.cellclass != df['Cell Class']) & df['Cell Class'].notnull()), ['cellclass', 'Cell Class']])
#     print(df.loc[((df.celltype != df['Cell Type']) & df['Cell Type'].notnull()), ['celltype', 'Cell Type']])

# %%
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
add_class_consensus_label(df, check_ribbons=True, ribbon_IPL_count_min=35)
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
print('Exclude:', excl_cfg['exclude_human_cellclasses'])
print('Include:', excl_cfg['neuron_cellclasses'])

neuron_prob = sum(df[f'cellclass_{c}_prob'] for c in excl_cfg['neuron_cellclasses'])
is_confident_neuron = neuron_prob > excl_cfg['neuron_prob_min']
is_excluded_by_human_label = df['cellclass_final'].isin(excl_cfg['exclude_human_cellclasses'])
has_hull = df.hull_points.apply(lambda x: x.shape[0] > 0)

keep_mask = df['valid_status'] & is_confident_neuron & ~is_excluded_by_human_label & has_hull

min_hull_diameter = 15
ood_shape_raw = (df.hull_perimeter / (np.pi * df.hull_diameter) - 1).abs()
ood_shape = ood_shape_raw * df.hull_diameter / (df.hull_diameter + min_hull_diameter)

is_good_bc_filter = (df["hull_diameter"] < 80) & (df["hull_perimeter"] < 300) & (df['height'] > 10) & (ood_shape.abs() <= 0.35) & ((df.post_has_soma < 1) | (df.soma_z_um>6))
is_bc = df['cellclass_final'] == 'BC'
keep_mask = keep_mask & (~is_bc | is_good_bc_filter)

n_total = len(df)

def pct(n):
    return f"{n} ({100 * n / n_total:.1f}%)" if n_total else f"{n} (n/a)"

# Sequential breakdown: each stage counts rows that survived all prior stages
# but fail this one, so the counts are mutually exclusive and sum to total dropped.
dropped_invalid = ~df['valid_status']
dropped_low_prob = df['valid_status'] & ~is_confident_neuron
dropped_human_label = df['valid_status'] & is_confident_neuron & is_excluded_by_human_label
dropped_no_hull = df['valid_status'] & is_confident_neuron & ~is_excluded_by_human_label & ~has_hull
dropped_bc_shape = (
    df['valid_status'] & is_confident_neuron & ~is_excluded_by_human_label & has_hull
    & is_bc & ~is_good_bc_filter
)

n_keep = int(keep_mask.sum())
n_drop = n_total - n_keep

print("=" * 60)
print("Cell filtering report")
print("=" * 60)
print(f"Total cells:                               {n_total}")
print(f"Kept:                                      {pct(n_keep)}")
print(f"Dropped (total):                           {pct(n_drop)}")
print("-" * 60)
print("Breakdown of dropped cells by (first) reason:")
print(f"  invalid status:                          {pct(int(dropped_invalid.sum()))}")
print(f"  low combined neuron prob (<= {excl_cfg['neuron_prob_min']}):   {pct(int(dropped_low_prob.sum()))}")
print(f"  excluded human label:                    {pct(int(dropped_human_label.sum()))}")
print(f"  no hull points:                          {pct(int(dropped_no_hull.sum()))}")
print(f"  BC shape filter (diam/perim/height/ood):  {pct(int(dropped_bc_shape.sum()))}")

_accounted = (
    int(dropped_invalid.sum()) + int(dropped_low_prob.sum()) + int(dropped_human_label.sum())
    + int(dropped_no_hull.sum()) + int(dropped_bc_shape.sum())
)
assert _accounted == n_drop, f"breakdown ({_accounted}) doesn't sum to total dropped ({n_drop})"

print("-" * 60)
print(f"BC cells total:                            {int(is_bc.sum())}")
print(f"BC cells passing shape filter:             {int((is_bc & is_good_bc_filter).sum())}")
print("=" * 60)
print("df.shape before filtering:", df.shape)
df = df[keep_mask].copy()
print("df.shape after filtering: ", df.shape)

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

    class_mask = df['cellclass_final'].isin(cellclasses).values
    weights[class_mask] = 0

    mask = (
        class_mask
        & df['valid_cellclass'].values
        & (df['status_alt'] == 'ok').values
    )
    print(f"{sum(mask)=}")

    celltypes = df.loc[mask, 'celltype_final'].dropna().unique()
    print(f"{sorted(celltypes)=}")
    for celltype in df.loc[mask, 'celltype_final'].dropna().unique():
        pos_idx = np.where(mask & (df['celltype_final'] == celltype).values)[0]
        if len(pos_idx) > n_per_celltype:
            selected = rng.choice(pos_idx, size=n_per_celltype, replace=False)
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
    plot=True,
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
include_in_embedding = (df['fda_weight'] > 0) & df['valid_cellclass_final']

df_all = df.loc[include_in_embedding]
X = df.loc[include_in_embedding, allemb_norm].values

required = [
    "-z-PC0",
    "-z-PC1",
    "-z-PC2",
    "-z-PC3",
]

missing = [suffix for suffix in required
           if not any(col.endswith(suffix) for col in allemb_norm)]

if missing:
    raise ValueError(f"Missing embedding components: {missing}")

x_weights = np.ones(len(allemb_norm))
x_weights[[col.endswith(("-z-PC0", "-z-PC1")) for col in allemb_norm]] = 2
x_weights[[col.endswith(("-z-PC2", "-z-PC3")) for col in allemb_norm]] = 1.5

X = X * x_weights

# %%
tsne_cfg = cfg['tsne']['all_neurons']

all_tsne = TSNE(random_state=tsne_cfg['random_state'], early_exaggeration=tsne_cfg['early_exaggeration'], negative_gradient_method="fft", n_jobs=-1)
X_all_tsne = all_tsne.fit(
    affinities=Multiscale(X, perplexities=tsne_cfg['perplexities'], n_jobs=-1),
    initialization=initialization.pca(X),
)

df['tsne_d0'] = np.nan
df['tsne_d1'] = np.nan
df.loc[include_in_embedding, 'tsne_d0'] = np.asarray(X_all_tsne)[:, 0]
df.loc[include_in_embedding, 'tsne_d1'] = np.asarray(X_all_tsne)[:, 1]

# %%
fig, ax = plt.subplots(1, 1, figsize=(8, 8))
sns.scatterplot(ax=ax, data=df, x='tsne_d0', y='tsne_d1', hue='cellclass_final', s=2, ec='none')
ax.set_aspect('equal', 'box')
ax.legend(markerscale=3, bbox_to_anchor=(1, 1), loc='upper left')
plt.show()

# %%
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from openTSNE import TSNE, initialization
# from openTSNE.affinity import Multiscale, PerplexityBasedNN

# # ---------------------------------------------------------------
# # Base data (unweighted) — computed once, weights applied per-run
# # ---------------------------------------------------------------
# required = ["-z-PC0", "-z-PC1", "-z-PC2", "-z-PC3"]
# missing = [suffix for suffix in required
#            if not any(col.endswith(suffix) for col in allemb_norm)]
# if missing:
#     raise ValueError(f"Missing embedding components: {missing}")

# X_base = df_all[allemb_norm].values

# def make_weights(mode, cols):
#     """mode: 'none' | 'mild' | 'orig' | 'strong'"""
#     w = np.ones(len(cols))
#     pc01 = np.array([c.endswith(("-z-PC0", "-z-PC1")) for c in cols])
#     pc23 = np.array([c.endswith(("-z-PC2", "-z-PC3")) for c in cols])
#     if mode == "none":
#         pass  # all ones
#     elif mode == "mild":
#         w[pc01] = 2
#         w[pc23] = 1.5
#     elif mode == "orig":
#         w[pc01] = 5
#         w[pc23] = 2
#     elif mode == "strong":
#         w[pc01] = 10
#         w[pc23] = 3
#     return w

# # ---------------------------------------------------------------
# # Build the 16 parameter sets (4 weighting x 2 affinity x 2 EE)
# # ---------------------------------------------------------------
# weight_modes = ['mild', 'orig']#["none", "mild", "orig", "strong"]
# affinity_modes = ["multiscalev2"]#["multiscale", "single"]   # single = one perplexity
# ee_modes = [4, 12]                          # early_exaggeration

# param_sets = []
# pid = 1
# for w_mode in weight_modes:
#     for aff_mode in affinity_modes:
#         for ee in ee_modes:
#             param_sets.append({
#                 "id": f"P{pid:02d}",
#                 "weight_mode": w_mode,
#                 "affinity_mode": aff_mode,
#                 "early_exaggeration": ee,
#             })
#             pid += 1

# tsne_cfg = cfg['tsne']['all_neurons']

# # ---------------------------------------------------------------
# # Run t-SNE for each parameter set
# # ---------------------------------------------------------------
# results = {}

# for p in param_sets:
#     print(f"Running {p['id']}: {p}")

#     w = make_weights(p["weight_mode"], allemb_norm)
#     X = X_base * w

#     if p["affinity_mode"] == "multiscale":
#         affinities = Multiscale(X, perplexities=[5, 50], n_jobs=-1)
#     if p["affinity_mode"] == "multiscalev2":
#         affinities = Multiscale(X, perplexities=[10, 100], n_jobs=-1)
#     else:
#         affinities = PerplexityBasedNN(X, perplexity=20, n_jobs=-1)

#     tsne = TSNE(
#         random_state=tsne_cfg['random_state'],
#         early_exaggeration=p["early_exaggeration"],
#         negative_gradient_method="fft",
#         n_jobs=-1,
#     )
#     embedding = tsne.fit(
#         affinities=affinities,
#         initialization=initialization.pca(X),
#     )
#     results[p["id"]] = np.asarray(embedding)


# # ---------------------------------------------------------------
# # Plot 4x4 grid
# # ---------------------------------------------------------------
# fig, axes = plt.subplots(4, 4, figsize=(20, 20))

# hue_order = sorted(df_all.loc[df_all['celltype_final'].notnull(), 'celltype_final'].unique())

# for ax, p in zip(axes.flat, param_sets):
#     emb = results[p["id"]]
#     tmp = df_all.copy()
#     tmp['d0'] = emb[:, 0]
#     tmp['d1'] = emb[:, 1]
#     tmp = tmp.sort_values('celltype_final')

#     sns.scatterplot(
#         ax=ax, data=tmp, x='d0', y='d1',
#         hue='celltype_final', hue_order=hue_order,
#         s=2, ec='none', palette='tab20', legend=False,
#         rasterized=True,
#     )
#     ax.set_aspect('equal', 'box')
#     ax.set_xticks([])
#     ax.set_yticks([])
#     ax.set_xlabel('')
#     ax.set_ylabel('')
#     title = (f"{p['id']}: w={p['weight_mode']}, "
#              f"aff={p['affinity_mode']}, ee={p['early_exaggeration']}")
#     ax.set_title(title, fontsize=9)

# # single shared legend
# handles, labels = axes.flat[0].get_legend_handles_labels()
# # need legend=True on one axis to grab handles; simplest: rebuild manually
# from matplotlib.lines import Line2D
# palette = sns.color_palette('tab20', n_colors=len(hue_order))
# handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c, markersize=6)
#            for c in palette]
# fig.legend(handles, hue_order, markerscale=1, bbox_to_anchor=(1.02, 0.5),
#            loc='center left', title='celltype_final', ncols=2)

# plt.tight_layout()
# plt.savefig('all_emb_gird_search_v2.pdf', dpi=300, bbox_inches='tight')
# plt.show()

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
    plot=True,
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
X_bc = df_bc_only[bcemb_norm].values

required = [
    "-z-PC0",
    "-z-PC1",
    "-z-PC2",
    "-z-PC3",
]

missing = [suffix for suffix in required
           if not any(col.endswith(suffix) for col in bcemb_norm)]

if missing:
    raise ValueError(f"Missing embedding components: {missing}")

x_weights = np.ones(len(bcemb_norm))
x_weights[[col.endswith(("-z-PC0", "-z-PC1")) for col in bcemb_norm]] = 2
x_weights[[col.endswith(("-z-PC2", "-z-PC3")) for col in bcemb_norm]] = 1.5

X_bc = X_bc * x_weights

# %%
bc_tsne_cfg = cfg['tsne']['bcs_only']

bc_tsne = TSNE(random_state=bc_tsne_cfg['random_state'], early_exaggeration=bc_tsne_cfg['early_exaggeration'], negative_gradient_method="fft", n_jobs=-1)
X_bc_tsne = bc_tsne.fit(
    affinities=Multiscale(X_bc, perplexities=bc_tsne_cfg['perplexities'], n_jobs=-1),
    initialization=initialization.pca(X_bc),
)

df_bc_only['bc_tsne_d0'] = np.asarray(X_bc_tsne)[:, 0]
df_bc_only['bc_tsne_d1'] = np.asarray(X_bc_tsne)[:, 1]

fig, ax = plt.subplots(1, 1, figsize=(8, 8))
sns.scatterplot(ax=ax, data=df_bc_only.sort_values('celltype_final'), x='bc_tsne_d0', y='bc_tsne_d1', hue='celltype_final', s=2, ec='none', palette='tab20')
ax.set_aspect('equal', 'box')
ax.legend(markerscale=3, bbox_to_anchor=(1, 1), loc='upper left')
plt.show()

# %%
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from openTSNE import TSNE, initialization
# from openTSNE.affinity import Multiscale, PerplexityBasedNN

# # ---------------------------------------------------------------
# # Base data (unweighted) — computed once, weights applied per-run
# # ---------------------------------------------------------------
# required = ["-z-PC0", "-z-PC1", "-z-PC2", "-z-PC3"]
# missing = [suffix for suffix in required
#            if not any(col.endswith(suffix) for col in bcemb_norm)]
# if missing:
#     raise ValueError(f"Missing embedding components: {missing}")

# X_bc_base = df_bc_only[bcemb_norm].values

# def make_weights(mode, cols):
#     """mode: 'none' | 'mild' | 'orig' | 'strong'"""
#     w = np.ones(len(cols))
#     pc01 = np.array([c.endswith(("-z-PC0", "-z-PC1")) for c in cols])
#     pc23 = np.array([c.endswith(("-z-PC2", "-z-PC3")) for c in cols])
#     if mode == "none":
#         pass  # all ones
#     elif mode == "mild":
#         w[pc01] = 2
#         w[pc23] = 1.5
#     elif mode == "orig":
#         w[pc01] = 5
#         w[pc23] = 2
#     elif mode == "strong":
#         w[pc01] = 10
#         w[pc23] = 3
#     return w

# # ---------------------------------------------------------------
# # Build the 16 parameter sets (4 weighting x 2 affinity x 2 EE)
# # ---------------------------------------------------------------
# weight_modes = ["none", "mild", "orig", "strong"]
# affinity_modes = ["multiscale", "single"]   # single = one perplexity
# ee_modes = [4, 12]                          # early_exaggeration

# param_sets = []
# pid = 1
# for w_mode in weight_modes:
#     for aff_mode in affinity_modes:
#         for ee in ee_modes:
#             param_sets.append({
#                 "id": f"P{pid:02d}",
#                 "weight_mode": w_mode,
#                 "affinity_mode": aff_mode,
#                 "early_exaggeration": ee,
#             })
#             pid += 1

# bc_tsne_cfg = cfg['tsne']['bcs_only']

# # ---------------------------------------------------------------
# # Run t-SNE for each parameter set
# # ---------------------------------------------------------------
# results = {}

# for p in param_sets:
#     print(f"Running {p['id']}: {p}")

#     w = make_weights(p["weight_mode"], bcemb_norm)
#     X = X_bc_base * w

#     if p["affinity_mode"] == "multiscale":
#         affinities = Multiscale(X, perplexities=[10, 100], n_jobs=-1)
#     else:
#         affinities = PerplexityBasedNN(X, perplexity=30, n_jobs=-1)

#     tsne = TSNE(
#         random_state=bc_tsne_cfg['random_state'],
#         early_exaggeration=p["early_exaggeration"],
#         negative_gradient_method="fft",
#         n_jobs=-1,
#     )
#     embedding = tsne.fit(
#         affinities=affinities,
#         initialization=initialization.pca(X),
#     )
#     results[p["id"]] = np.asarray(embedding)


# # ---------------------------------------------------------------
# # Plot 4x4 grid
# # ---------------------------------------------------------------
# fig, axes = plt.subplots(4, 4, figsize=(20, 20))

# hue_order = sorted(df_bc_only.loc[df_bc_only['celltype_final'].notnull(), 'celltype_final'].unique())

# for ax, p in zip(axes.flat, param_sets):
#     emb = results[p["id"]]
#     tmp = df_bc_only.copy()
#     tmp['d0'] = emb[:, 0]
#     tmp['d1'] = emb[:, 1]
#     tmp = tmp.sort_values('celltype_final')

#     sns.scatterplot(
#         ax=ax, data=tmp, x='d0', y='d1',
#         hue='celltype_final', hue_order=hue_order,
#         s=2, ec='none', palette='tab20', legend=False,
#     )
#     ax.set_aspect('equal', 'box')
#     ax.set_xticks([])
#     ax.set_yticks([])
#     ax.set_xlabel('')
#     ax.set_ylabel('')
#     title = (f"{p['id']}: w={p['weight_mode']}, "
#              f"aff={p['affinity_mode']}, ee={p['early_exaggeration']}")
#     ax.set_title(title, fontsize=9)

# # single shared legend
# handles, labels = axes.flat[0].get_legend_handles_labels()
# # need legend=True on one axis to grab handles; simplest: rebuild manually
# from matplotlib.lines import Line2D
# palette = sns.color_palette('tab20', n_colors=len(hue_order))
# handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c, markersize=6)
#            for c in palette]
# fig.legend(handles, hue_order, markerscale=1, bbox_to_anchor=(1.02, 0.5),
#            loc='center left', title='celltype_final')

# plt.tight_layout()
# plt.show()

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
# # Simplify feature names

# %%
mapper = {c: c[:-2] if 'total_length_1' not in c else c[:-2].replace('total_length', 'polar_dens_total') for c in df.columns if c.endswith('_1')}
print(mapper)
df = df.rename(mapper, axis=1)

# %% [markdown]
# # Save

# %%
out_cfg = cfg['output']
timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')

out_dir = resolve_io_dir(out_cfg)
print(out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

swc_dir = out_dir / f'swc_{timestamp}'
print(swc_dir)
swc_dir.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Save skeletons

# %%
import os
import shutil
import tqdm

for i, row in tqdm.tqdm(df.iterrows(), total=len(df)):
    src_file = row.skel_file.replace('.npz', '.swc')
    assert os.path.isfile(src_file)
    dst_file = os.path.join(swc_dir, os.path.basename(src_file))
    
    shutil.copyfile(src_file, dst_file)

# %% [markdown]
# ## Save pickle

# %%
[c for c in df.columns if 'file' in c]

# %%
df.drop([c for c in ['mesh_file', 'skel_file'] if c in df.columns], axis=1, inplace=True)

# %%
df_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)
df.to_pickle(df_path)
print(f"Saved {df.shape} to {df_path}")

# %% [markdown]
# ## Parquet

# %%
df_parquet_path = out_dir / out_cfg['parquet_filename_template'].format(timestamp=timestamp)
df_serialized = serialize_numpy_arrays(df)

# %%
df_serialized.to_parquet(df_parquet_path)
print(f"Saved parquet to {df_parquet_path}")


# %% [markdown]
# ### Verify parquet round-trip

# %%
def get_len(x):
    try:
        return len(x)
    except:
        return 0


# %%
df_restored = restore_numpy_arrays(pd.read_parquet(df_parquet_path))

mismatched_cols = []
for col in df.columns:
    v1 = df.loc[df[col].apply(get_len) > 0, col].values
    v2 = df_restored.loc[df_restored[col].apply(get_len) > 0, col].values
    all_equal = safe_compare_arrays(v1, v2, rtol=1, atol=1)
    if not all_equal:
        mismatched_cols.append(col)
        print(col)
        print(v1[0],"\n", v2[0])

print(f"{len(mismatched_cols)}/{len(df.columns)} columns mismatched after parquet round-trip: {mismatched_cols}")

# %%
print('done')

# %%
