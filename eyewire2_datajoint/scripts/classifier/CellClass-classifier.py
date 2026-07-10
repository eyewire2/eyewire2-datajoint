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

# %% [markdown]
# ## Non-BCs

# %%
cells_dir = f'../fetch_database_to_dataframe/data/all_cells'
all_files = sorted([f for f in os.listdir(cells_dir) if f.endswith('.pickle')])
print(all_files)
latest = all_files[-1]
print(latest)

#time_stamp = '2026-03-14-11h' <- Resource paper
df_cells = pd.read_pickle(f'{cells_dir}/{latest}')

# %%
print(df_cells.shape)
df_cells.head()

# %% [markdown]
# ## All BCs

# %%
bcs_dir = f'../fetch_database_to_dataframe/data/all_bcs'
all_files = sorted(os.listdir(bcs_dir))
print(all_files)
latest = all_files[-1]
print(latest)

#time_stamp = '2026-03-14-12h'

df_bcs = pd.read_pickle(f'{bcs_dir}/{latest}')

# %%
print(df_bcs.shape)
df_bcs.head()

# %% [markdown]
# # Merge

# %%
df = pd.concat([df_cells, df_bcs])
df = df[~df.index.duplicated(keep='first')]

df = df.drop(['is_labelled'], axis=1)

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
hull_shape_idx = ((df["ipl_hull_perimeter"] + 10) / (df["ipl_hull_diameter"] + 10)) / np.pi - 1
plt.hist(hull_shape_idx[hull_shape_idx.notna()], bins=51);

# %%
hull_shape_idx_thresh = 0.2

# Reject
np.random.choice(df[(df["cellclass"] == 'BC') & (hull_shape_idx > hull_shape_idx_thresh) & (hull_shape_idx < 1.2*hull_shape_idx_thresh)].index.astype(int), 20)

# %%
invalid_bcs = (df["cellclass"] == 'BC') & ~((df["ipl_hull_diameter"] < 80) & (df["ipl_hull_perimeter"] < 300) & (hull_shape_idx < hull_shape_idx_thresh) & (df['height'] > 10))

# %%
# Accept
np.random.choice(df[(df["cellclass"] == 'BC') & ~invalid_bcs].index.astype(int), 20)

# %%
# Reject
np.random.choice(df[(df["cellclass"] == 'BC') & invalid_bcs].index.astype(int), 20)

# %%
valid_classes = ['BC', 'AC', 'RGC', 'HC', 'Nucleus', 'Vascular', 'Glia', 'Fragment']
invalid_types = ['other', 'unknown', 'new-other', 'on-off - subtype unknown', 'motion sensor']

df['valid_status'] = (
    ((df.status == 'ok') | (df.status == 'Complete') | (df.status == 'Complete (cut off)') | (df.status == 'Unknown') | (df.status.isnull()))
    & ~(df.status_alt=='Exclude')
    & ~invalid_bcs
)

df['valid_cellclass'] = (
    df.cellclass.isin(valid_classes)
    & ~(df.celltype_conf=='Low')
    & (df['valid_status'] | (df.status == 'Wrong Type'))
    & ~invalid_bcs
)

df['valid_celltype'] = (
    df.celltype.notnull()
    & ~df.celltype.astype(str).apply(lambda x: x.lower()).isin(invalid_types)
    & ~(df.celltype_conf=='Low')
    & ~df.celltype.str.contains(' OR ', na=False)
    & df['valid_status']
    & ~invalid_bcs
)

# %%
print(f"valid_cellclass={np.mean(df['valid_cellclass']):.0%}")
print(f"valid_celltype={np.mean(df['valid_celltype']):.0%}")

# %%
list(sorted(df.loc[df['valid_cellclass'], 'cellclass'].unique()))

# %%
list(sorted(df.loc[df['valid_celltype'], 'celltype'].unique()))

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
axs[-1].set_ylim(0, 2000)
plt.tight_layout()
plt.show()


# %% [markdown]
# # Weights

# %%
def compute_weights(df, n=300, seed=None):
    weights = np.ones(len(df))
    rng = np.random.default_rng(seed)
    
    bc_mask = ((df['cellclass'] == 'BC') & (df['valid_cellclass']) & (df['status']=='ok')).values
    bc_df = df[bc_mask]
    
    for celltype, group in bc_df.groupby('celltype'):
        # Use positional indices instead of label-based
        pos_idx = np.where((df['cellclass'] == 'BC') & (df['celltype'] == celltype))[0]
        if len(pos_idx) > n:
            selected = rng.choice(pos_idx, size=n, replace=False)
            weights[pos_idx] = 0
            weights[selected] = 1
        # else: all rows keep weight 1
    
    return weights

df['fda_weight'] = compute_weights(df, n=200, seed=42)

# %%
sns.boxplot(df, x='cellclass', y='fda_weight');

# %% [markdown]
# # Features

# %%
polar_dens_id = 1

# %%
if polar_dens_id == 1:  # Hard-coded so we don't have to connect to the database
    r_edges = np.append(0, 10**np.arange(1, 2.7, 0.2))
    t_edges = np.linspace(-np.pi, np.pi, 8+1)
    z_edges = np.arange(-15, 40.001, 2)
elif polar_dens_id == 2:
    r_edges = np.arange(0, 250.1, 25)
    t_edges = np.linspace(-np.pi, np.pi, 8+1)
    z_edges = np.arange(-14.5, 25.001, 1)
else:
    raise 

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
    'median_terminal_segment_pl'
]

# %%
for col in ["n_true_end", "n_cant_fix", "n_hits_edge", "axon_total_length", "axon_branch_points"]:
    df[col] = df[col].fillna(0)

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
    'axon_total_length',
    'axon_branch_points',

    # Fragments
    "n_true_end",
    "n_cant_fix",
    "n_hits_edge",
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
    n_t = 1,
    n_z = 10,
    n_rt_res = 0,
    n_rz_res = 5,
    n_tz_res = 0,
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
incl_emb = (df["fda_weight"] > 0) & df[feat_cols_norm].notna().all(axis=1)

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
    labels=df.loc[incl_emb, "cellclass"],
    use_label=df.loc[incl_emb, "valid_cellclass"],
    annotate=True, palette='tab10', ms=20, figsize=(10, 10), legend_ncols=1)
plt.show()

# %% [markdown]
# # Classifier

# %%
incl_clf = incl_emb & df["valid_cellclass"]

# %%
clf = classifier.train_random_forest(
    X=df.loc[incl_clf, feat_cols_norm].values,
    y=df.loc[incl_clf, 'cellclass'],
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
classifier.plot_confusion_matrix(clf["y_test"], clf["y_test_pred"], figsize=(5, 5));

# %%
y_classes = np.unique(df.loc[incl_clf, 'cellclass'])
y_classes

# %%
df_pred = classifier.predict_top_classes(
    clf['rf'], df[feat_cols_norm].values, df=df, top_k=y_classes.size, other_threshold=0.0)

df['cellclass_pred'] = df_pred["pred_1"]
df['cellclass_pred_prob'] = df_pred["pred_1_prob"]

new_cols = {}
for y_class in y_classes:
    probs = np.zeros(len(df_pred))
    for k in range(1, y_classes.size + 1):
        mask = (df_pred[f'pred_{k}'] == y_class).values
        probs[mask] = df_pred.loc[mask, f'pred_{k}_prob'].values
    new_cols[f'cellclass_{y_class}_prob'] = probs

df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

# %% [markdown]
# # Save to pickle

# %%
from datetime import datetime

time_stamp = str(datetime.now().replace(minute=0, second=0, microsecond=0)).split(':')[0].replace(' ', '-') + 'h'
print(time_stamp)

data_dir = f'data/all_neurons'

os.makedirs(data_dir, exist_ok=True)

df.to_pickle(f'{data_dir}/df_all_neurons_{time_stamp}.pickle')
pd.DataFrame(columns=feat_cols_norm).to_csv(f'{data_dir}/df_all_neurons_feat_names_{time_stamp}.csv')

# %% [markdown]
# # Add to DataBase

# %%
from eyewire2_morphological_clustering.utils import database

database.connect(
    morph_name="ageuler_eyewire_ii_morph",
    create_schema=False,
    create_tables=False,
)

# %%
database.CellClassClassifier()

# %%
from datetime import date

data_stamp = str(date.today())
print(data_stamp)

classifier_ids, classifier_names = database.CellClassClassifier().fetch('classifier_id', 'classifier_name')

cellclass_cls_name = f'MP-{data_stamp}'

if cellclass_cls_name not in classifier_names:
    cellclass_cls_id = max(classifier_ids) + 1
else:
    cellclass_cls_id = classifier_ids[np.argmax(classifier_names==cellclass_cls_name)]

print(cellclass_cls_id, ':', cellclass_cls_name)

# %%
(database.CellClassClassifier() & f"classifier_id={cellclass_cls_id}").delete()

# %%
database.CellClassClassifier().add1(classifier_name=cellclass_cls_name, classifier_id=cellclass_cls_id, valid_cellclass=False)
database.CellClassClassifier()

# %%
pred_label_mapping = {
    'ew': 'ew',
    'pred_1': 'label1',
    'pred_2': 'label2',
    'pred_3': 'label3',
    'pred_1_prob': 'label1_prob',
    'pred_2_prob': 'label2_prob',
    'pred_3_prob': 'label3_prob',
}

from_all_cells = df.index.isin(df_cells.index)

df_labels = df_pred.loc[from_all_cells, list(pred_label_mapping.keys())].rename(columns=pred_label_mapping).assign(classifier_id=cellclass_cls_id)
df_labels = df_labels[df_labels.ew == 2]

# %%
df_labels.head()

# %%
database.CellClass().insert(df_labels, allow_direct_insert=True, skip_duplicates=True)

# %%
print('done')

# %% [markdown]
# # Appendix

# %%
assert False

# %%
sorted(os.listdir('/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/_master/'))

# %%
from caveclient import CAVEclient

client = CAVEclient(datastack_name='stroeh_mouse_retina')

# %%
df_spsh = pd.read_csv("/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/_master/Eyewire II Proofread Cells Main List - All Cells 2026-06-16a.csv", dtype=str)
df_spsh.head()

# %%
from eyewire2_morphological_clustering.utils.neuroglancer import spawn_link
BATCH_SIZE = 30
COLORS = ["Greens", "Reds", "Blues", "Purples", "Oranges", "YlOrBr"]
df_review = df_spsh.loc[
    df_spsh['Latest SegID'].notnull() & df_spsh['Cell Class'].notnull() & (df_spsh['Cell Class'] != df_spsh['Cell Class (machine)']),
    ['Latest SegID', 'Cell Class', 'Cell Class (machine)']
].sort_values(['Cell Class', 'Cell Class (machine)'])  # <-- sort by both
df_review['Cell Class'] = df_review['Cell Class'].fillna('unlabeled')
ids = []
names = []
for cellclass, df_class in df_review.groupby('Cell Class'):
    df_class = df_class.sort_values('Cell Class (machine)')  # <-- ensure order within group
    class_ids = df_class['Latest SegID'].tolist()
    chunks = [class_ids[i:i + BATCH_SIZE] for i in range(0, len(class_ids), BATCH_SIZE)]
    for i, chunk in enumerate(chunks):
        ids.append(chunk)
        suffix = f"_{i+1}" if len(chunks) > 1 else ""
        names.append(f"{cellclass}{suffix}[n={len(chunk)}]")
visibles = [True] + [False] * (len(ids) - 1)
print(f"Total cells: {sum(len(l) for l in ids)} | Layers: {len(ids)}")
display(spawn_link(
    client=client,
    ids=ids,
    names=names,
    colors=(COLORS * 10)[:len(ids)],
    visibles=visibles,
))

# %%
