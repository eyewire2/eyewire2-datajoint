# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: ew2-morph
#     language: python
#     name: ew2-morph
# ---

# %% [markdown]
# # Setup

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import os

import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib import pyplot as plt
import seaborn as sns

# %%
from eyewire2_morphological_clustering.utils import dataframe, classifier, visualization, embedding, labeling, outliers

# %%
np.random.seed(42)

# %% [markdown]
# # Load data

# %%
cells_dir = f'data/all_neurons'
sorted([f for f in os.listdir(cells_dir) if f.endswith('.pickle')])

# %%
#time_stamp = '2026-03-15-10h' <- Resource paper
#df = pd.read_pickle(f'{cells_dir}/df_all_neurons_{time_stamp}.pickle')

# %%
all_files = sorted([f for f in os.listdir(cells_dir) if f.endswith('.pickle')])
print(all_files)
latest = all_files[-1]
print(latest)

#time_stamp = '2026-03-14-11h' <- Resource paper
df = pd.read_pickle(f'{cells_dir}/{latest}')

# %%
print(df.shape)
df.head()

# %%
embedding_cols = [c for c in df.columns if ('-PC' in c) or c.startswith('norm-')]
print(embedding_cols)

df.drop(columns=embedding_cols, inplace=True)

# %%
plt.hist((df['cellclass_BC_prob']), bins=51);

# %%
# Some cells are just obviously mislabeled, change the label for these "manually"

# Mislabeled ACs
acs = [
]
df.loc[np.array(acs).astype(str), "cellclass"] = 'AC'

# Mislabeled Fragments
fragments = [
]
df.loc[np.array(fragments).astype(str), "cellclass"] = 'Fragment'

# %% [markdown]
# ## Labels

# %%
is_BC_pred_high_conf = (df['cellclass_BC_prob'] > 0.75) & df.valid_status
is_BC_label = (df["cellclass"] == 'BC') & df.valid_status & df.valid_cellclass
classifier_not_strongly_against = df['cellclass_BC_prob'] >= 0.25

is_BC = (is_BC_pred_high_conf | (is_BC_label & classifier_not_strongly_against)) & (df.ribbon_ipl_count > 35)

# %%
df[~is_BC_pred_high_conf & is_BC_label].index.astype(int)

# %%
#np.unique(df[is_BC & ~is_BC_label & df.cellclass.notnull()].index.astype(int))

# %%
polar_dens_id = 4

df = df[
    is_BC
    & df[f"polar_dens_z_{polar_dens_id}"].notnull()  # We currently can't use non-BCs from All BCs as they don't have all the same features
].copy()

df.shape

# %% [markdown]
# ## Inspect data

# %%
all_available_features = dataframe.get_feature_columns(df)

# %%
sorted(dataframe.summarize_features(all_available_features))

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 3), width_ratios=(1, 3))
sns.countplot(data=df, x='ew', ax=axs[0])
sns.countplot(data=df, x='cellclass', ax=axs[1])
plt.tight_layout()
plt.show()

# %%
df["include_in_clustering"] = True

# %% [markdown]
# # fda_weight per IPL depth

# %%
unique_human_labels = ['t1', 'GluMI', 't2', 't3a', 't3b', 't4', 't5i', 't5o', 't5t', 'XBC', 't6', 't7', 't8', 't9', 'RBC']

# %%
fig, axs = plt.subplots(3, 1, figsize=(12, 7))
sns.boxplot(df[df["valid_celltype"]], ax=axs[0], x='celltype', y=f'perc_z_050_{polar_dens_id}', order=unique_human_labels)
sns.boxplot(df[df["valid_celltype"]], ax=axs[1], x='celltype', y=f'perc_z_025_{polar_dens_id}', order=unique_human_labels)
sns.boxplot(df[df["valid_celltype"]], ax=axs[2], x='celltype', y='ipl_hull_diameter', order=unique_human_labels)
plt.tight_layout()

# %%
from scipy.stats import gaussian_kde

strat_depths = df.loc[df["include_in_clustering"], f"perc_z_050_{polar_dens_id}"]

kde = gaussian_kde(strat_depths, bw_method=0.1)
densities = kde(strat_depths)

fda_weight = 1.0 / (densities + (densities.max() * 0.01))

vmin = np.percentile(fda_weight, q=0)
vmax = np.percentile(fda_weight, q=98)
fda_weight = np.clip((fda_weight - vmin) / (vmax - vmin), 0, 1) * 3 + 1
weights_int = np.round(fda_weight).astype(int)

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4))

ax = axs[0]
ax.set_xlabel('Strat depth', fontsize=12)
ax.set_ylabel('Density', fontsize=12)
ax.grid(True, alpha=0.3)
x_range = np.linspace(strat_depths.min(), strat_depths.max(), 1000)
kde_values = kde(x_range)
ax.plot(x_range, kde_values, 'b-', linewidth=2, label='KDE')
ax.twinx().hist(strat_depths, bins=51)

ax = axs[1]
ax.hist(fda_weight)
ax.hist(weights_int, alpha=0.5)

plt.tight_layout()
plt.show()

# %%
df['fda_weight'] = 0
df.loc[df["include_in_clustering"], 'fda_weight'] = weights_int

# %%
fig, ax = plt.subplots(1, 1, figsize=(12, 3))
sns.boxplot(df, x='celltype', y='fda_weight', ax=ax, order=unique_human_labels);

# %% [markdown]
# # Features

# %%
z_dens = np.vstack(df[f'polar_dens_z_{polar_dens_id}'])

# %%
zlim = (-20, 25)
z_edges = np.arange(zlim[0] - 0.5, zlim[1] + 0.51, 1)

z_centers = 0.5 * z_edges[:-1] + z_edges[1:]

# %%
log_scale_vars = [
    f'total_length_{polar_dens_id}',
    #'n_ribbons',
    
    'ipl_hull_diameter',
    'ipl_hull_perimeter',
    'tips',
    'branch_points',
    
    'tortuosity_mean',
    'tortuosity_median',
    'tortuosity_std',

    'radius_mean',
    'radius_median',
    'radius_std',
    'radius_q5',
    'radius_q95',

    'median_intermediate_segment_pl',
    'median_terminal_segment_pl'
]

# %%
add_features = [
    f'log_total_length_{polar_dens_id}',
    
    'log_ipl_hull_diameter',
    'log_ipl_hull_perimeter',

    #'log_n_ribbons',
    #'log_tips',
    #'log_branch_points',
    
    #'log_median_intermediate_segment_pl',
    #'log_median_terminal_segment_pl',
    
    #'log_tortuosity_median',
    
    # 'branch_angle_mean',
    # 'branch_angle_std',
    # 'branch_angle_median',
    # 'branch_angle_q5',
    # 'branch_angle_q95',
    
    # 'path_angle_mean',
    # 'path_angle_std',
    'path_angle_median',
    'path_angle_q5',
    'path_angle_q95',
    
    #'log_radius_mean',
    # 'log_radius_std',
    'log_radius_median',
    'log_radius_q5',
    'log_radius_q95',
]

# %%
import skfda.representation.basis
from eyewire2_morphological_clustering.utils.combine_features import compute_combined_features

df, feat_cols_raw, feat_cols_norm = compute_combined_features(
    df, polar_dens_id=4,
    z_basis=skfda.representation.basis.BSplineBasis(n_basis=50),
    n_r=0, n_t=0, n_z=12,
    weight_col='fda_weight',
    log_scale_vars=log_scale_vars,
    add_features=add_features,
    clip_range_pc=(-10, 10),
    clip_range_scalar=(-10, 10),
    prefix="BCemb_",
    plot=True,
    bin_edges_z=z_edges,
)

# %% [markdown]
# # Embedding

# %%
adata = sc.AnnData(df.loc[df["include_in_clustering"], feat_cols_norm].values)
sc.tl.tsne(adata, perplexity=30, use_rep='X', random_state=42)

# %%
fig, ax = embedding.plot_embedding(
    data=adata.obsm["X_tsne"],
    labels=df["celltype"],
    use_label=df["valid_celltype"],
    annotate=True, palette='tab20', ms=5, figsize=(10, 10), legend_ncols=1)
plt.show()

# %% [markdown]
# # Classifier

# %%
celltypes_all, celltype_counts = np.unique(df["celltype"][df["valid_celltype"]], return_counts=True)

ultra_rare = set(celltypes_all[celltype_counts < 3])

# %%
ignore_types = ultra_rare#.union(['A17'])

ignore_types

# %%
df["include_in_clustering"].mean()

# %%
incl_clf = df["include_in_clustering"] & df["valid_celltype"] & ~df["celltype"].isin(ignore_types)

clf = classifier.train_random_forest(
    X=df.loc[incl_clf, feat_cols_norm].values,
    y=df.loc[incl_clf, "celltype"],
    apply_augmentation=False,
    balance_rare_classes=False,
    augment_ratio=0.5,
    noise_level=0.1,
    class_weight='balanced',
    random_state=100,
    max_depth=8,
    calibrate=True,
    test_size=0.2,
    val_size=0.2,
)

# %%
classifier.plot_feature_importance(clf["base_rf"], feat_cols_raw, nmax=30)

# %%
classifier.plot_confusion_matrix(clf["y_test"], clf["y_test_pred"], figsize=(10, 10));

# %%
df_pred = classifier.predict_top_classes(clf['rf'], df[feat_cols_norm].values, df=df, top_k=3, other_threshold=0.0)

df = pd.concat([df, df_pred[["pred_1", "pred_1_prob", "pred_2", "pred_2_prob", "pred_3", "pred_3_prob"]].rename(columns={
    "pred_1":     "celltype_pred",
    "pred_1_prob":"celltype_pred_prob",
    "pred_2":     "celltype_pred2",
    "pred_2_prob":"celltype_pred2_prob",
    "pred_3":     "celltype_pred3",
    "pred_3_prob":"celltype_pred3_prob",
})], axis=1)

del df_pred

# %% [markdown]
# # Save to pickle

# %%
from datetime import datetime

time_stamp = str(datetime.now().replace(minute=0, second=0, microsecond=0)).split(':')[0].replace(' ', '-') + 'h'
print(time_stamp)

data_dir = f'data/bcs'

os.makedirs(data_dir, exist_ok=True)

df.to_pickle(f'{data_dir}/df_bcs_{time_stamp}.pickle')
pd.DataFrame(columns=feat_cols_norm).to_csv(f'{data_dir}/df_bcs_feat_names_{time_stamp}.csv')

# %%
print('done')

# %% [markdown]
# # Add to DataBase

# %%
from eyewire2_morphological_clustering.utils import bc_database as database

database.connect(
    morph_name='ageuler_eyewire_ii_morph_bcs',
    create_schema=False,
    create_tables=False,
)

# %%
database.CellTypeClassifier()

# %%
from datetime import date

data_stamp = str(date.today())
print(data_stamp)

classifier_ids, classifier_names = database.CellTypeClassifier().fetch('classifier_id', 'classifier_name')

cellclass_cls_name = f'MP-{data_stamp}'

if cellclass_cls_name not in classifier_names:
    cellclass_cls_id = max(classifier_ids) + 1
else:
    cellclass_cls_id = classifier_ids[np.argmax(classifier_names==cellclass_cls_name)]

print(cellclass_cls_id, ':', cellclass_cls_name)

# %%
(database.CellTypeClassifier() & f"classifier_id={cellclass_cls_id}").delete()

# %%
database.CellTypeClassifier().add1(classifier_name=cellclass_cls_name, classifier_id=cellclass_cls_id, valid_cellclass=False)
database.CellTypeClassifier()

# %%
pred_label_mapping = {
    'ew': 'ew',
    'celltype_pred': 'label1',
    'celltype_pred2': 'label2',
    'celltype_pred3': 'label3',
    'celltype_pred_prob': 'label1_prob',
    'celltype_pred2_prob': 'label2_prob',
    'celltype_pred3_prob': 'label3_prob',
}

df_labels = df[list(pred_label_mapping.keys())].rename(columns=pred_label_mapping).assign(classifier_id=cellclass_cls_id)
df_labels = df_labels[df_labels.ew == 2]

# %%
df_labels.head()

# %%
database.CellType().insert(df_labels, allow_direct_insert=True, skip_duplicates=True)

# %%
print('done')

# %% [markdown]
# # Explore clusters

# %%
n_neighbors = 30

print(f"Neighbors ...")
sc.pp.neighbors(adata, n_neighbors=n_neighbors)

print(f"Leiden coarse ...")
sc.tl.leiden(adata, resolution=1, flavor="igraph", n_iterations=2, key_added="leiden_coarse")
df['leiden_coarse'] = adata.obs["leiden_coarse"].astype(int).to_numpy()

# %%
fig, ax = embedding.plot_embedding(
    data=adata.obsm["X_tsne"],
    labels=df["leiden_coarse"],
    use_label=df["leiden_coarse"].notnull(),
    annotate=True, palette='tab20', ms=5, figsize=(10, 10), legend_ncols=1)
plt.show()

# %%
n_neighbors = 15

print(f"Neighbors ...")
sc.pp.neighbors(adata, n_neighbors=n_neighbors)

print(f"Leiden fine ...")
sc.tl.leiden(adata, resolution=3, flavor="igraph", n_iterations=2, key_added="leiden_fine")
df['leiden_fine'] = adata.obs["leiden_fine"].astype(int).to_numpy()

# %%
fig, ax = embedding.plot_embedding(
    data=adata.obsm["X_tsne"],
    labels=df["leiden_fine"],
    use_label=df["leiden_fine"].notnull(),
    annotate=True, palette='tab20', ms=5, figsize=(10, 10), legend_ncols=1)
plt.show()

# %% [markdown]
# ## Links

# %%
from caveclient import CAVEclient

client = CAVEclient(datastack_name='stroeh_mouse_retina')

# %%
from eyewire2_morphological_clustering.utils.neuroglancer import spawn_link

print("=" * 60)

for group, df_group in df.groupby('leiden_fine'):
    if not group in [28, 36, 38]:
        continue
    ids = [list(df_group.index.values)]
    names = [f"L{group}"]

    print(group, names)
    display(spawn_link(
        client=client,
        ids=ids,
        names=names,
        colors=(["Greens", "Reds", "Blues", "Purples"] * 3)[:len(names)],
        visibles=[True] * len(names),
    ))

print("=" * 60)

# %%
from eyewire2_morphological_clustering.utils.neuroglancer import spawn_link

print("=" * 60)

for group, df_group in df.groupby('celltype_pred'):
    ids = []
    names = []

    if len(df_group) < 50:
        continue
    
    groupby = 'leiden_fine'
    
    for cluster, df_cluster in df_group.groupby(groupby):
        if df_cluster.shape[0] > 2:
            ids += [list(df_cluster[df_cluster.index.notnull()].index.values)]
            names.append(f"{group}[sub-{cluster}]")

    if len(names) == 1:
        names = [group]
    
    print(group, names)
    display(spawn_link(
        client=client,
        ids=ids,
        names=names,
        colors=(["Greens", "Reds", "Blues", "Purples"] * 3)[:len(names)],
        visibles=[True] * len(names),
    ))

print("=" * 60)

# %%


