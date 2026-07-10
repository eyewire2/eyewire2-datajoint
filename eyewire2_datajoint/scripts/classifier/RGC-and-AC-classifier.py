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

# %%
df.drop(columns=embedding_cols, inplace=True)

# %%
df['cellclass_AC_or_RGC_prob'] = df['cellclass_AC_prob'] + df['cellclass_RGC_prob']
plt.hist((df['cellclass_AC_or_RGC_prob']), bins=51);

# %%
# Some cells are just obviously mislabeled, change the label for these "manually"

# Mislabeled BCs
bcs = [720575940545827589, 720575940550870848, 720575940551270216, 720575940562117815, 720575940575879598, 720575940559989128]
df.loc[np.array(bcs).astype(str), "cellclass"] = 'BC'

# Mislabeled Fragments
fragments = [
       720575940545808389, 720575940551582463, 720575940557804836,
       720575940560947947, 720575940561202334, 720575940563400096,
       720575940564592228,
       720575940564726884, 720575940564959732, 720575940565167977,
       720575940565843361, 720575940567870215, 720575940570217525,
       720575940572844185, 720575940573687088, 720575940578475466, 720575940579718257,
       720575940546801804, 720575940548262278, 720575940550176551,
       720575940551541759, 720575940552627546, 720575940553655320,
       720575940556522701, 720575940556591431, 720575940556614631,
       720575940556722381, 720575940557007107, 720575940557288290,
       720575940557737823, 720575940558596397, 720575940559578501,
       720575940559897777, 720575940560084060, 720575940560610256,
       720575940560739920, 720575940562029822, 720575940562307767,
       720575940563011744, 720575940563522871, 720575940563855462,
       720575940564525533, 720575940565226991, 720575940565235695,
       720575940565892318, 720575940566086402, 720575940566535736,
       720575940567392587, 720575940567604630, 720575940568024948,
       720575940569848329, 720575940570235701, 720575940570413236,
       720575940570915181, 720575940576367981, 720575940576800877,
       720575940577252100, 720575940585212694,
       720575940552050133, 720575940554666010, 720575940555163619,
       720575940555700034, 720575940555805050, 720575940556565831,
       720575940559745052, 720575940560078257, 720575940563508976,
       720575940568861003, 720575940569766977,
       720575940548114054, 720575940550094166, 720575940550555305,
       720575940554833116, 720575940555470234, 720575940563667558,
]
df.loc[np.array(fragments).astype(str), "cellclass"] = 'Fragment'

# %% [markdown]
# ## Labels

# %%
is_AC_or_RGC_pred_high_conf = (df['cellclass_AC_or_RGC_prob'] > 0.75) & df.valid_status
is_AC_or_RGC_label = ((df["cellclass"] == 'AC') | (df["cellclass"] == 'RGC')) & df.valid_status & df.valid_cellclass
classifier_not_strongly_against = df['cellclass_AC_or_RGC_prob'] >= 0.25

is_AC_or_RGC = is_AC_or_RGC_pred_high_conf | (is_AC_or_RGC_label & classifier_not_strongly_against)

# %%
df[~is_AC_or_RGC_pred_high_conf & is_AC_or_RGC_label].index.astype(int)

# %%
#np.unique(df[is_AC_or_RGC & ~is_AC_or_RGC_label & df.cellclass.notnull()].index.astype(int))

# %%
for col in ["n_true_end", "n_cant_fix", "n_hits_edge", "axon_total_length", "axon_branch_points"]:
    df[col] = df[col].fillna(0)

# %%
polar_dens_id = 2

df = df[
    is_AC_or_RGC
    & df[f"polar_dens_z_{polar_dens_id}"].notnull()  # We currently can't use non-BCs from All BCs as they don't have all the same features
].copy()

df.shape

# %%
if polar_dens_id == 2:
    r_edges = np.arange(0, 250.1, 25)
    t_edges = np.linspace(-np.pi, np.pi, 8+1)
    z_edges = np.arange(-14.5, 25.001, 1)

# %% [markdown]
# ## Inspect data

# %%
all_available_features = dataframe.get_feature_columns(df)

# %%
#sorted(dataframe.summarize_features(all_available_features))

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 3), width_ratios=(1, 3))
sns.countplot(data=df, x='ew', ax=axs[0])
sns.countplot(data=df, x='cellclass', ax=axs[1])
plt.tight_layout()
plt.show()

# %% [markdown]
# # Features

# %%
from eyewire2_morphological_clustering.utils.features import bimodality_coefficient_pdf

df[[f"z_bc", f"z_skew", f"z_kurt"]] = pd.DataFrame(
    df[f"polar_dens_z_{polar_dens_id}"]
      .apply(bimodality_coefficient_pdf)
      .tolist(),
    index=df.index,
)

df[[f"t_bc", f"t_skew", f"t_kurt"]] = pd.DataFrame(
    df[f"polar_dens_t_{polar_dens_id}"]
      .apply(bimodality_coefficient_pdf)
      .tolist(),
    index=df.index,
)

# %%
log_scale_vars = [
    f'total_length_{polar_dens_id}',
    'tips',
    'branch_points',
    
    'ipl_hull_diameter',
    'ipl_hull_perimeter',
    
    'tortuosity_mean',
    'tortuosity_median',
    'tortuosity_std',
    
    'radius_mean',
    'radius_median',
    'radius_std',
    'radius_q5',
    'radius_q95',

    'median_intermediate_segment_pl',
    'median_terminal_segment_pl',

    # Axon
    'axon_total_length',
    'axon_branch_points',
]

# %%
add_features = [
    f'log_total_length_{polar_dens_id}',
    'soma_z_um',
    'log_tips',
    'log_branch_points',
    
    'log_ipl_hull_diameter',
    'log_ipl_hull_perimeter',
    
    'log_median_intermediate_segment_pl',
    'log_median_terminal_segment_pl',
    
    'log_tortuosity_median',

    'z_bc',
    'z_kurt',
    'z_skew',

    't_bc',
    #'t_kurt',
    #'t_skew',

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
    'log_radius_q5',
    'log_radius_q95',
    
    # RGC vs AC
    'log_axon_total_length',
    'log_axon_branch_points',
]

# %%
for suffix in ['r', 't', 'rt_res', 'rz_res', 'tz_res']:
    print(suffix, df[f'polar_dens_{suffix}_{polar_dens_id}'].iloc[0].shape)

# %%
import skfda.representation.basis
from eyewire2_morphological_clustering.utils.combine_features import compute_combined_features

df, feat_cols_raw, feat_cols_norm = compute_combined_features(
    df, polar_dens_id=polar_dens_id,
    rad_basis = skfda.representation.basis.BSplineBasis(n_basis=7),
    theta_basis = skfda.representation.basis.FourierBasis(n_basis=6),
    z_basis = skfda.representation.basis.BSplineBasis(n_basis=22),
    z_2d_basis = skfda.representation.basis.BSplineBasis(n_basis=11),
    n_r = 4,
    n_t = 2,
    n_z = 12,
    n_rt_res = 3,
    n_rz_res = 3,
    n_tz_res = 3,
    weight_col='fda_weight',
    log_scale_vars=log_scale_vars,
    add_features=add_features,
    clip_range_pc=(-20, 20),
    clip_range_scalar=(-20, 20),
    prefix="ALLemb_",
    plot=True,
    bin_edges_r=r_edges,
    bin_edges_t=t_edges,
    bin_edges_z=z_edges,
)

# %% [markdown]
# # Embedding

# %%
incl_emb = df[feat_cols_norm].notna().all(axis=1)
print(np.mean(incl_emb))

# %%
from openTSNE import TSNE
from openTSNE.affinity import Multiscale
from openTSNE import initialization

X = df.loc[incl_emb, feat_cols_norm].values

aff = Multiscale(X, perplexities=[5, 40], n_jobs=-1)
init = initialization.pca(X)

tsne = TSNE(early_exaggeration=4, n_jobs=-1)
X_tsne = tsne.fit(affinities=aff, initialization=init)

# %%
df.loc[incl_emb, 'tsne_d0'] = np.asarray(X_tsne[:, 0])
df.loc[incl_emb, 'tsne_d1'] = np.asarray(X_tsne[:, 1])

# %%
fig, ax = embedding.plot_embedding(
    data=X_tsne,
    labels=df.loc[incl_emb, "celltype_short"],
    use_label=df.loc[incl_emb, "valid_celltype"],
    annotate=True, palette='tab10', ms=3, figsize=(10, 10), legend_ncols=3, fontsize=8)
plt.show()

# %% [markdown]
# # Classifier

# %%
celltypes_all, celltype_counts = np.unique(df["celltype"][df["valid_celltype"]], return_counts=True)

ultra_rare = set(celltypes_all[celltype_counts < 3])

# %%
ignore_types = ultra_rare.union(['A17', 'A1', 'ON small OFF large', 'Medium-field low in IPL', 'Medium-field low in IPL sustained', 'Medium-field low in IPL transient', 'Medium-field deep in IPL'])

ignore_types

# %%
incl_clf = incl_emb & df["valid_celltype"] & ~df["celltype"].isin(ignore_types)

clf = classifier.train_random_forest(
    X=df.loc[incl_clf, feat_cols_norm].values,
    y=df.loc[incl_clf, "celltype"],
    apply_augmentation=False,
    balance_rare_classes=False,
    augment_ratio=0.5,
    noise_level=0.1,
    class_weight='balanced',
    random_state=100,
    max_depth=7,
    calibrate=True,
    test_size=0.2,
    val_size=0.2,
)

# %%
classifier.plot_feature_importance(clf["base_rf"], ['_'.join(f.split('_')[1:]) for f in feat_cols_raw], nmax=30)

# %%
classifier.plot_confusion_matrix(clf["y_test"], clf["y_test_pred"], figsize=(20, 20));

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

data_dir = f'data/rgcs_and_acs'

os.makedirs(data_dir, exist_ok=True)

df.to_pickle(f'{data_dir}/df_rgcs_and_acs_{time_stamp}.pickle')
pd.DataFrame(columns=feat_cols_norm).to_csv(f'{data_dir}/df_rgcs_and_acs_feat_names_{time_stamp}.csv')

# %% [markdown]
# # Add to DataBase

# %%
from eyewire2_morphological_clustering.utils import database

database.connect(
    morph_name="ageuler_eyewire_ii_morph",
    aug=False,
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
df_labels

# %%
db_cells = (database.CellType().key_source & "ew=2" & f"classifier_id={cellclass_cls_id}").fetch('cell')

# %%
db_cells

# %%
len(db_cells)

# %%
len(list(set(db_cells).intersection(df_labels.index)))

# %%
database.CellType().insert(df_labels.loc[list(set(db_cells).intersection(df_labels.index))], allow_direct_insert=True, skip_duplicates=True)

# %%
print('done')

# %%

# %%
