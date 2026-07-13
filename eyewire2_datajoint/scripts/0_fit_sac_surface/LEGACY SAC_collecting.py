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
import os

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
import scanpy as sc

# %%
from eyewire2_morphological_clustering.utils import dataframe, classifier, visualization, embedding, labeling, mosaics, clustering, outliers
from eyewire2_morphological_clustering.utils import database

database.connect(
    morph_name="ageuler_eyewire_ii_morph",
    create_schema=False,
    create_tables=False,
)

# %%
type_classifier_ids, type_classifier_names = database.CellTypeClassifier().fetch('classifier_id', 'classifier_name')
type_classifier_id = int(type_classifier_ids[np.argsort(type_classifier_names)[-1]])

class_classifier_ids, class_classifier_names = database.CellClassClassifier().fetch('classifier_id', 'classifier_name')
class_classifier_id = int(class_classifier_ids[np.argsort(class_classifier_names)[-1]])

print(type_classifier_id, class_classifier_id)

# %% [markdown]
# ## Load data

# %%
database.Spreadsheet()

# %%
spsh_id = 1
(database.Spreadsheet() & dict(spsh_id=spsh_id, ew=2)).fetch1()

# %%
z_dens_id = 1
(database.DensityZParams & dict(z_dens_id=z_dens_id)).fetch1()

# %%
tab = (
    (database.SpreadsheetCell & dict(spsh_id=spsh_id, ew=2))
    * (database.CellType() & f"classifier_id={type_classifier_id} and (label1='ON SAC' or label1='OFF SAC') and (label1_prob > 0.5)")
    * database.MorphoPyStatsV2
    * database.ConvexHull
    * database.SkelFinal.proj('skel_file', 'post_cellclass', 'post_has_soma')
    * database.SkelFinal.Soma
    * (database.DensityZ & f"z_dens_id={z_dens_id}").proj('z_dens')
    * database.PercentilesZ
)
len(tab)

# %%
assert len(np.unique(tab.fetch('cell'))) == len(tab)

# %%
df = tab.fetch(format='frame')
df = df.reset_index().set_index('cell')
df = dataframe.drop_id_cols(df)
df = dataframe.remove_duplicates(df)

print(df.shape)
df.head()

# %% [markdown]
# # Labels

# %% [markdown]
# ## Create label list

# %%
unique_human_labels = ['ON SAC', 'OFF SAC']

# %%
df["is_labelled"] = df['celltype'].isin(unique_human_labels)

# %% [markdown]
# # Inspect data

# %%
all_features = dataframe.get_feature_columns(df)

# %%
sorted(dataframe.summarize_features(all_features))

# %% [markdown]
# # Prepare Features

# %%
z_dens_kws = (database.DensityZParams() & f"z_dens_id={z_dens_id}").fetch1('z_dens_kws')
z_dens_kws

# %%
z_dens = np.stack(df.z_dens)

z_dens_sum = np.sum(z_dens, axis=1)
z_dens_norm = z_dens / (z_dens_sum[:, None] + 1e-9)

# %%
df['z_dens_sum'] = z_dens_sum
df['z_dens_sum'] = np.clip(z_dens_sum, 0, df[df['is_labelled']].z_dens_sum.max()*2)

# %%
sns.violinplot(df, x='z_dens_sum', hue='is_labelled', cut=0)
print(np.percentile(df.loc[df["is_labelled"], 'z_dens_sum'], q=99.9))

# %%
df['height'] = df.z_dens.apply(lambda z: np.sum(z > 0) * z_dens_kws['bin_size'])

sns.violinplot(df, x='height', hue='is_labelled', cut=0)
print(np.percentile(df.loc[df["is_labelled"], 'height'], q=0.01))

# %%
df['include_in_clustering'] = True

# %% [markdown]
# # Embedding

# %%
z_dens.shape

# %% [markdown]
# ## FDA

# %%
import skfda.representation.basis

z_basis = skfda.representation.basis.BSplineBasis(n_basis=50)

# %% [markdown]
# ## PCs

# %%
from eyewire2_morphological_clustering.utils.fda import to_fpcs_weighted # to_fpcs

# %% [markdown]
# ### Z

# %%
fig, axs = plt.subplots(3, 1, figsize=(12, 7))
sns.boxplot(df[df["is_labelled"]], ax=axs[0], x='celltype', y='perc_z_050', order=unique_human_labels)
sns.boxplot(df[df["is_labelled"]], ax=axs[1], x='celltype', y='perc_z_025', order=unique_human_labels)
sns.boxplot(df[df["is_labelled"]], ax=axs[2], x='celltype', y='hull_diameter', order=unique_human_labels)
plt.tight_layout()

# %%
df['weights'] = 1
df.loc[df["include_in_clustering"], 'weights'] = 1

# %%
fig, ax = plt.subplots(1, 1, figsize=(12, 3))
sns.boxplot(df, x='celltype', y='weights', ax=ax, order=unique_human_labels);

# %%
fd_z_norm = skfda.FDataGrid(np.vstack(z_dens_norm))
pcs_z_norm_weighted = to_fpcs_weighted(fd_z_norm, z_basis, n_components=30, weight=df['weights'], plot=True, verbose=True)

# %% [markdown]
# ## Select and combine features

# %%
sorted(all_features)

# %% [markdown]
# ### Other features

# %%
log_scale_vars = [
    'z_dens_sum',
    #'n_ribbons',
    
    'hull_diameter',
    'hull_perimeter',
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

for log_scale_var in log_scale_vars:
    vmin = np.min(df[log_scale_var])

    if np.any(~np.isfinite(df[log_scale_var])):
        print(log_scale_var)
    
    if vmin <= 1e-20 and vmin >= 0:
        offset = 1
    elif vmin <= 1e-20 and vmin < 0:
        offset = 1 + vmin
    else:
        offset = 0
    print(log_scale_var, vmin, offset)
    df[f'log_{log_scale_var}'] = np.log(offset + df[log_scale_var])

# %%
from eyewire2_morphological_clustering.utils import features

add_features = [
    'log_z_dens_sum',
    
    'log_hull_diameter',
    'log_hull_perimeter',

    #'log_n_ribbons',
    'log_tips',
    'log_branch_points',
    
    'log_median_intermediate_segment_pl',
    'log_median_terminal_segment_pl',
    
    'log_tortuosity_median',
    
    'branch_angle_median',
    'branch_angle_mean',
    'branch_angle_std',
    'branch_angle_q5',
    'branch_angle_q95',
    
    'path_angle_median',
    'path_angle_mean',
    'path_angle_std',
    'path_angle_q5',
    'path_angle_q95',
    
    'log_radius_mean',
    'log_radius_median',
    'log_radius_std',
    #'log_radius_q5',
    #'log_radius_q95',
]

other_feats = df[add_features].values
other_feats_norm = np.clip(features.apply_normalization(other_feats, 'zscore'), -20, +20) 

fig, axs = plt.subplots(2, 1, figsize=(np.minimum(len(add_features)*0.7, 12), 3), sharex=True)

for i, ax in enumerate(axs):
    ax.boxplot(other_feats if i == 0 else other_feats_norm);
    ax.axhline(0, color='gray', ls='--')
    ax.set_xticks(1 + np.arange(len(add_features)))
    ax.set_xticklabels(add_features, rotation=90)

# %% [markdown]
# ### Feature reweighting?

# %%
add_features_weights = np.ones(len(add_features))
#add_features_weights[np.argmax(np.array(add_features) == 'log_hull_diameter')] = 3
#add_features_weights[np.argmax(np.array(add_features) == 'log_hull_perimeter')] = 3

# %% [markdown]
# ### FDA

# %%
n_z = 2

# %%
fig, ax = plt.subplots(1, 1, figsize=(np.minimum(n_z*0.7, 12), 2))
ax.boxplot(pcs_z_norm_weighted[:, :n_z]);
ax.axhline(0, color='gray', ls='--')
ax.set_xticks(1 + np.arange(n_z))
ax.set_xticklabels([f"z-PC{i}" for i in range(n_z)] , rotation=90)
plt.show()

# %%
all_feats_norm = np.clip(features.apply_normalization(np.concatenate([
    pcs_z_norm_weighted[:, :n_z],
], axis=1), 'zscore'), -20, +20) 

all_feats_norm = np.concatenate([
    all_feats_norm,
    other_feats_norm,
], axis=1)

# Weights
all_feats_norm[:, -len(add_features_weights):] *= add_features_weights

all_feats = all_feats_norm.copy()
all_feats[:, -other_feats.shape[1]:] = other_feats

all_feat_names = (
    []
    + [f"z-PC{i}" for i in range(n_z)] 
    + add_features
)

assert all_feats_norm.shape[1] == len(all_feat_names)

all_feats_norm.shape

# %%
other_feats.shape

# %%
fig, ax = plt.subplots(1, 1, figsize=(np.minimum(len(all_feats_norm)*0.7, 12), 2))
ax.boxplot(all_feats_norm);
ax.axhline(0, color='gray', ls='--')
ax.set_xticks(1 + np.arange(len(all_feat_names)))
ax.set_xticklabels(all_feat_names, rotation=90)
plt.show()

# %%
new_feat_cols = [f for f in all_feat_names if f not in df.columns]

if new_feat_cols:
    feat_cols = pd.DataFrame(all_feats, columns=all_feat_names, index=df.index)[new_feat_cols]
    df = pd.concat([df, feat_cols], axis=1)

new_norm_cols = [f for f in all_feat_names if 'norm-' + f not in df.columns]

if new_norm_cols:
    norm_cols = pd.DataFrame(all_feats_norm, columns=['norm-' + f for f in all_feat_names], index=df.index)[['norm-' + f for f in new_norm_cols]]
    df = pd.concat([df, norm_cols], axis=1)

# %%
[c for c in df.columns if 'PC' in c]

# %% [markdown]
# ## Embedding

# %%
adata = sc.AnnData(all_feats_norm[df["include_in_clustering"]])
sc.tl.tsne(adata, perplexity=30, use_rep='X', random_state=42)

# %%
df['tsne_d0'] = np.nan
df['tsne_d1'] = np.nan

df.loc[df["include_in_clustering"], 'tsne_d0'] = adata.obsm["X_tsne"][:, 0]
df.loc[df["include_in_clustering"], 'tsne_d1'] = adata.obsm["X_tsne"][:, 1]

# %%
fig, ax = embedding.plot_embedding(
    data=df.loc[df["include_in_clustering"], ['tsne_d0', 'tsne_d1']].values,
    labels=df.loc[df["include_in_clustering"], 'celltype'],
    use_label=df.loc[df["include_in_clustering"], 'is_labelled'],
    annotate=True, figsize=(10, 8), legend_ncols=2, palette='Set2', ms=4)
ax.grid()
plt.show()

# %% [markdown]
# ### Highlight features

# %%
from eyewire2_morphological_clustering.utils.embedding import plot_feats

plot_feats(
    all_feats[df["include_in_clustering"]],
    df.loc[df["include_in_clustering"], ['tsne_d0', 'tsne_d1']].values,
    all_feat_names, nrows=3, ncols=4, stride=1, clip=False, s=5,
    figsize=(12, 8)
);

# %% [markdown]
# # Manual list of uncertain or NON-SACs

# %%
sacs_to_remove = [
    720575940548080262,
    720575940560831950,
    720575940563125436,
    720575940563455827,
    720575940553034691,
    720575940557823246,
    720575940557330738,
    720575940557330738,
    720575940569839467,
    720575940573030657,
    720575940559221141,
    720575940561838571,
    720575940557905368,
    720575940562599422,
    720575940570183275,
    720575940567014140,
    720575940551582463,
    720575940564004927,
    720575940567847062,
    720575940556890358,
    720575940568031500,
    720575940571699489,
    720575940553806167,
    720575940551100711,
    720575940564435300,
    720575940556261738,
    720575940556292474,
    720575940562887119,
    720575940568357392,
    720575940565850653,
    720575940559348269,
    720575940555250202,
    720575940570602049,
    720575940559944284,
    720575940560423560,
    720575940564746853,
    720575940571120274,
    720575940556173956,
    720575940568930984,
    720575940561853134,
    720575940563913441,
    720575940558521125,
    720575940569246495,
    720575940567200587,
    720575940556057476,
    720575940570262418,
    720575940581745534,
    720575940557599612,
    720575940580074421,
    720575940569705384,
    720575940568509425,
    720575940556114915,
    720575940561867726,
    720575940578577362,
    720575940555693032,
    720575940562758679,
    720575940559928419,
    720575940570862738,
    720575940580072592,
    720575940567432289,
    720575940565175396,
    720575940559791253,
    720575940562076842,
    720575940562330782,
    720575940537810099,
    720575940563180699,
    720575940571368635,
    720575940588383380,
    720575940567692556,
    720575940557716726,
    720575940565947631,
    720575940555390234,
    720575940558535947,
    720575940557067534,
    720575940565497076,
    720575940574192969,
    720575940564251961,
    720575940550401319,
    720575940578573609,
    720575940552031560,
    720575940540452216,
    720575940562163020,
    720575940561206686,
    720575940570135995,
    720575940561702350,
    720575940556301800,
    720575940558874123,
    720575940555652590,
    720575940571608625,
    720575940585633334,
    720575940553633304,
    720575940554888746,
    720575940552085064,
    720575940559629915,
    720575940556424826,
    720575940551104086,
    720575940575297149,
    720575940583145083,
    720575940568508015,
    720575940580052593,
    720575940567619334,
    720575940567799541,
    720575940567936775,
    720575940566361822,
    720575940567699210,
    720575940575162105,
    720575940560779027,
    720575940551839552,
    720575940555042578,
    720575940567154488,
    720575940549523259,
    720575940556652338,
    720575940563892025,
    720575940557209439,
    720575940561243984,
    720575940562102092,
    720575940568440687,
    720575940568633199,
    720575940578578280,
    720575940565536622,
    720575940580843373,
    720575940562009994,
    720575940576526205,
    720575940553555863,
    720575940564414365,
    720575940553326531,
    720575940577130437,
    720575940575868881,
    720575940568520626,
    720575940556566504,
    720575940557381622,
    720575940559251434,
    720575940560861157,
    720575940546029555, 
    720575940560377829,
    720575940568879437,
    720575940552928256,
    720575940561328286,
    720575940572633149,
    720575940551366848,
    720575940553514842,
    720575940556672578,
    720575940563424373,
    720575940559305565,
    720575940569628088,
    720575940567013281,
    720575940557291790,
    720575940578497737,
    720575940575760765,
    720575940560733468,
    720575940559524403,
    720575940566632545,
    720575940574168556,
    720575940550369888,
    720575940567115361,
    
]

# %% [markdown]
# # Classifier

# %%
df['label'] = df['celltype'].copy()
df.loc[np.array(sacs_to_remove).astype(str), 'label'] = 'odd-balls' 

# %%
clf_results = classifier.train_random_forest(
    X=df.loc[df["is_labelled"] & df["include_in_clustering"], all_feat_names],
    y=df.loc[df["is_labelled"] & df["include_in_clustering"], "label"],
    apply_augmentation=True,
    balance_rare_classes=False,
    augment_ratio=1,
    noise_level=1,
    class_weight='balanced',
    random_state=100,
    max_depth=8,
    calibrate=False,
    test_size=0.2,
    val_size=0.2,
)

# %%
classifier.plot_feature_importance(clf_results["base_rf"], all_feat_names, nmax=30)

# %%
classifier.plot_confusion_matrix(clf_results["y_test"], clf_results["y_test_pred"], figsize=(8, 8));

# %%
df['label_pred'] = clf_results['rf'].predict(df.loc[df["include_in_clustering"], all_feat_names].values)

# %% [markdown]
# # Clustering

# %%
# remove non-clustering relevant cells for simplicity
df_clustering = df[df["include_in_clustering"]]

# %%
len(unique_human_labels)

# %%
sc.pp.neighbors(adata, n_neighbors=20)
sc.tl.leiden(adata, resolution=0.5, flavor="igraph", n_iterations=2, key_added="leiden")

sc.pp.neighbors(adata, n_neighbors=10)
sc.tl.leiden(adata, resolution=1, flavor="igraph", n_iterations=2, key_added="leiden_fine")

# %%
df['leiden_cluster'] = None
df['leiden_fine_cluster'] = None

df.loc[df["include_in_clustering"], 'leiden_cluster'] = adata.obs["leiden"].astype(int).to_numpy()
df.loc[df["include_in_clustering"], 'leiden_fine_cluster'] = adata.obs["leiden_fine"].astype(int).to_numpy()

# %%
fig, axs = plt.subplots(2, 1, figsize=(12, 5))
sns.countplot(df[df["include_in_clustering"]], x="leiden_cluster", ax=axs[0]);
sns.countplot(df[df["include_in_clustering"]], x="leiden_fine_cluster", ax=axs[1]);

# %%
fig, ax = embedding.plot_embedding(
    data=df.loc[df["include_in_clustering"], ['tsne_d0', 'tsne_d1']].values,
    labels=df.loc[df["include_in_clustering"], 'leiden_cluster'],
    use_label=df.loc[df["include_in_clustering"], 'leiden_cluster'].notnull(),
    annotate=True, figsize=(10, 8), legend_ncols=2, palette='Set2', ms=10)
ax.grid()
plt.show()

# %%
fig, ax = embedding.plot_embedding(
    data=df.loc[df["include_in_clustering"], ['tsne_d0', 'tsne_d1']].values,
    labels=df.loc[df["include_in_clustering"], 'leiden_fine_cluster'],
    use_label=df.loc[df["include_in_clustering"], 'leiden_fine_cluster'].notnull(),
    annotate=True, figsize=(10, 8), legend_ncols=2, palette='Set2', ms=10)
ax.grid()
plt.show()

# %%
fig, ax = embedding.plot_embedding(
    data=df.loc[df["include_in_clustering"], ['tsne_d0', 'tsne_d1']].values,
    labels=df.loc[df["include_in_clustering"], 'label'],
    use_label=df.loc[df["include_in_clustering"], 'is_labelled'],
    annotate=True, figsize=(10, 8), legend_ncols=2, palette='Set2', ms=10)
ax.grid()
plt.show()

# %%
from eyewire2_morphological_clustering.utils.clustering import plot_confusion_matrix

plot_confusion_matrix(
    y_true=df.loc[df["is_labelled"] & df["include_in_clustering"], "label"],
    y_pred=df.loc[df["is_labelled"] & df["include_in_clustering"], "leiden_cluster"],
)

# %%
plot_confusion_matrix(
    y_pred=df.loc[df["is_labelled"] & df["include_in_clustering"], "label"],
    y_true=df.loc[df["is_labelled"] & df["include_in_clustering"], "leiden_cluster"],
)

# %% [markdown]
# # Outlier detection

# %%
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.preprocessing import StandardScaler

# Extract the subset
X = all_feats_norm

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Run all three
results = {}
results["iso_forest"] = IsolationForest(contamination=0.05, random_state=42).fit_predict(X_scaled)
results["lof"]        = LocalOutlierFactor(n_neighbors=20, contamination=0.05).fit_predict(X_scaled)
results["elliptic"]   = EllipticEnvelope(contamination=0.05, random_state=42).fit_predict(X_scaled)

# Count votes: -1 = outlier, 1 = inlier
votes = np.array(list(results.values()))  # shape (3, n_samples)
outlier_votes = (votes == -1).sum(axis=0)  # 0, 1, 2, or 3 votes

# Any index flagged by at least one method
inspection = df.copy()
flagged_idx = inspection.index[outlier_votes >= 1].tolist()

# Summary
print(f"Flagged by 1+ methods : {(outlier_votes >= 1).sum()}")
print(f"Flagged by 2+ methods : {(outlier_votes >= 2).sum()}")
print(f"Flagged by all 3      : {(outlier_votes == 3).sum()}")
print()

# DataFrame for manual inspection, sorted by suspiciousness
inspection["outlier_votes"] = outlier_votes
inspection["iso_forest"]    = results["iso_forest"]
inspection["lof"]           = results["lof"]
inspection["elliptic"]      = results["elliptic"]

to_inspect = (inspection[inspection["outlier_votes"] >= 1]
                .sort_values("outlier_votes", ascending=False))

to_inspect.head()

# %%
set(to_inspect[(to_inspect.outlier_votes > 0) & (to_inspect.label_pred=='ON SAC')].index.astype(int)) - set(sacs_to_remove)

# %%
set(to_inspect[(to_inspect.outlier_votes > 0) & (to_inspect.label_pred=='OFF SAC')].index.astype(int)) - set(sacs_to_remove)

# %%
done_list = []

# %%
from IPython.display import clear_output

for i, sec in enumerate(np.array_split(on_sacs, int(len(on_sacs)/20))):
    if i in done_list:
        continue
    print(i)
    print(sec)
    if input('stop?') == 'y':
        break
    else:
        done_list.append(i)
    clear_output(wait=True)

# %% [markdown]
# # Save to pickle

# %%
from datetime import datetime

time_stamp = str(datetime.now().replace(minute=0, second=0, microsecond=0)).split(':')[0].replace(' ', '-') + 'h'
print(time_stamp)

data_dir = f'data'

os.makedirs(data_dir, exist_ok=True)

df.to_pickle(f'{data_dir}/df_SACs_{time_stamp}.pickle')
pd.DataFrame(columns=all_feat_names).to_csv(f'{data_dir}/df_SACs_feat_names_{time_stamp}.csv')

# %% [markdown]
# # Good SACs

# %%
all_feat_names

# %%
clf_on_off_results = classifier.train_random_forest(
    X=df.loc[df["is_labelled"] & df["include_in_clustering"], ['z-PC0']],
    y=df.loc[df["is_labelled"] & df["include_in_clustering"], "celltype"],
    apply_augmentation=False,
    balance_rare_classes=False,
    augment_ratio=1,
    noise_level=1,
    class_weight='balanced',
    random_state=100,
    max_depth=5,
    calibrate=False,
    test_size=0.2,
    val_size=0.2,
)

df['label_pred_on_off'] = clf_on_off_results['rf'].predict(df[['z-PC0']].values)

# %%
on_sacs = np.array(list(set(df[df.label_pred_on_off=='ON SAC'].index.astype(int)) - set(sacs_to_remove))).astype(str)
print(len(on_sacs))

# %%
off_sacs = np.array(list(set(df[df.label_pred_on_off=='OFF SAC'].index.astype(int)) - set(sacs_to_remove))).astype(str)
print(len(off_sacs))

# %%
fig, axs = plt.subplots(2, 2, figsize=(8, 8))

for i, (name, ids) in enumerate({'ON': on_sacs, 'OFF': off_sacs}.items()):
    
    z_dens = np.vstack(df.loc[ids, 'z_dens'])
    z_mu = np.mean(z_dens, axis=0)
    ccs = np.array([np.corrcoef(zi, z_mu)[0, 1] for zi in z_dens])

    ax = axs[i, 0]
    ax.set_title(name)
    ax.imshow(z_dens[np.argsort(ccs)], interpolation='none', aspect='auto')
    ax = axs[i, 1]
    ax.hist(ccs)
plt.show()

# %%
from datetime import datetime

time_stamp = str(datetime.now().replace(minute=0, second=0, microsecond=0)).split(':')[0].replace(' ', '-') + 'h'
print(time_stamp)

os.makedirs('lists', exist_ok=True)

np.savetxt(f'lists/on_sacs_{time_stamp}.txt', on_sacs.astype(np.uint64), fmt='%i')
np.savetxt(f'lists/off_sacs_{time_stamp}.txt', off_sacs.astype(np.uint64), fmt='%i')

# %% [markdown]
# # Links

# %%
assert False, # not autorun

# %%
from caveclient import CAVEclient

client = CAVEclient(datastack_name='stroeh_mouse_retina')

# %%
from eyewire2_morphological_clustering.utils.neuroglancer import spawn_link

print("=" * 60)

for group, df_group in df.groupby('leiden_cluster'):
    ids = []
    names = []

    if len(df_group) < 5:
        continue
    
    groupby = 'leiden_fine_cluster'
    
    for cluster, df_cluster in df_group.groupby(groupby):
        ids += [list(df_cluster[df_cluster.index.notnull()].index.values)]
        names.append(f"{group}[L{cluster}]")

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
