# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: ew2dj2-morph
#     language: python
#     name: ew2dj2-morph
# ---

# %%
# %load_ext autoreload
# %autoreload 2

# %% [markdown]
# # Imports

# %%
import sys
import os

import numpy as np
import pandas as pd

# %%
sys.path.append('../../../../eyewire2/eyewire2-figures/utils/')

# %%
import data_io

# %% [markdown]
# # Dataframe

# %%
version = "2026-05-15-15h"
df_pickle_file = f"/gpfs01/berens/data/data/Eyewire2/manuscript/df_all_neurons_{version}.pickle"

df = pd.read_pickle(df_pickle_file)

mesh_files = df['mesh_file'].copy()
skel_files = df['skel_file'].copy()

df = df.drop(['mesh_file', 'skel_file'], axis=1)

print(df.shape)

# %%
from eyewire2_morphological_clustering.utils.mosaics import polygon_centroid

hull_center = df.hull_points.apply(polygon_centroid)
df['hull_center_x'] = hull_center.apply(lambda x: x[0])
df['hull_center_y'] = hull_center.apply(lambda x: x[1])

# %%
df_parquet_file = df_pickle_file.replace(".pickle", ".parquet")

df_parquet = data_io.serialize_numpy_arrays(df)
df_parquet.to_parquet(df_parquet_file)

# %% [markdown]
# ## Test parquet vs pickle

# %%
df_parquet = data_io.restore_numpy_arrays(pd.read_parquet(df_parquet_file))

for col in df.columns:
    is_equal = np.all(data_io.safe_compare_arrays(df[col].values, df_restored[col].values))
    if not is_equal:
        print(col)
        print(df[col].iloc[0], df_restored[col].iloc[0])

# %% [markdown]
# ## Copy

# %%
import shutil

shutil.copyfile(src=df_parquet_file, dst=os.path.join("/gpfs01/berens/user/joesterle/github/eyewire2/eyewire2-figures/data", os.path.basename(df_parquet_file)))

# %% [markdown]
# # Export skeletons

# %%
bcs = [720575940584946486, 720575940548323462, 720575940556360242,
       720575940575641789, 720575940556299335, 720575940556607535,
       720575940557968476, 720575940560955472, 
     720575940578358294, 720575940552876357, 720575940573233696,
       720575940562402231, 720575940560802510, 720575940546965845,
       720575940559655189]

rgcs = [720575940572551485, 720575940563523391, 720575940561485291, 720575940551916659, 720575940557716319, 720575940584832054, 720575940562250423, 720575940563564133,
        720575940549300948, 720575940568346228, 720575940559773724, 720575940564423249, 720575940559430037, 720575940540499576, 720575940563644533, 720575940554677724,
        720575940554583314, 720575940557217997, 720575940550011222, 720575940558177239, 720575940562605226, 720575940564572573, 720575940561268174, 720575940568512543]

emb = [
    720575940537038003, 720575940537340595, 720575940541316472,
    720575940547977603, 720575940545977605, 720575940546515205,
    720575940545459029, 720575940545853013, 720575940550115936,
    720575940545977659, 720575940547248354, 720575940548109187,
    720575940545083106, 720575940546845113, 720575940547198528,
    720575940545021781, 720575940548829000, 720575940546771129,
    720575940537745467, 720575940545483763, 720575940540977784,
    720575940537111219, 720575940540887928, 720575940540929656,
    720575940537001651, 720575940537190067, 720575940545518677,
    720575940540958584, 720575940540987000, 720575940546011891,
    720575940547396281, 720575940549376315, 720575940549861346,
    720575940537569971, 720575940541163128, 720575940545348339,
    720575940537434291, 720575940537466547, 720575940540777592,
    720575940550427362, 720575940553553059, 720575940553722711,
]

examples = [
    720575940543904349, 720575940563641563, 720575940573959984, 720575940557940516
]
    
all_plot_cells = bcs + rgcs + emb + examples

all_plot_cells

# %%
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import skeliner as sk
from tqdm import tqdm


OUT_DIR = "/gpfs01/berens/user/joesterle/github/eyewire2/eyewire2-figures/data/swc"
OUT_DIR2 = "/gpfs01/berens/user/joesterle/github/eyewire2/eyewire2-figures/data/swc-examples"
NUM_WORKERS = 30

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(OUT_DIR2, exist_ok=True)

def convert_skel_to_swc(skel_file):
    cell = int(os.path.basename(skel_file).replace(".npz", ""))
    dst = os.path.join(
        OUT_DIR,
        os.path.basename(skel_file).replace(".npz", ".swc"),
    )

    if cell in all_plot_cells:
        dst2 = os.path.join(
            OUT_DIR2,
            os.path.basename(skel_file).replace(".npz", ".swc"),
        )
    else:
        dst2 = None

    if os.path.exists(dst) and (dst2 is None or os.path.exists(dst2)):
        return f"skip: {dst}"
    
    try:
        skel = sk.io.load_npz(skel_file)

        if not os.path.exists(dst):
            skel.to_swc(dst)

        if not (dst2 is None or os.path.exists(dst2)):
            skel.to_swc(dst2)
        
        return f"done: {dst}"
    except Exception as e:
        return f"error: {skel_file} -> {e}"

with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
    futures = [executor.submit(convert_skel_to_swc, f) for f in skel_files]

    for future in tqdm(
        as_completed(futures),
        total=len(futures),
    ):
        result = future.result()
        # optionally print errors:
        if result.startswith("error"):
            print(result)

# %%
