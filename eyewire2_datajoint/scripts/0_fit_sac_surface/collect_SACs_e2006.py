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
# # Gallery
# Type 33 = OFF SAC  
# Type 51 = ON SAC
#
# Type 9 = DSGC

# %%
import os
from datetime import datetime
from pathlib import Path

datestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d')

try:
    OUTPUT_DIR = Path(__file__).resolve().parent / 'sac_lists_e2006' / datestamp
except NameError:
    OUTPUT_DIR = Path.cwd() / 'sac_lists_e2006' / datestamp

print(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# %%
import pandas as pd

df_path = "/gpfs01/berens/data/data/Eyewire2/morphologies-e2006/e2006_mapping.csv"
df = pd.read_csv(df_path)

# %%
df.columns

# %%
from matplotlib import pyplot as plt
import seaborn as sns

fig, ax = plt.subplots(figsize=(6, 12))

sns.countplot(df, y='cell_type', ax=ax, order=sorted(df.loc[df['cell_type'].notnull(), 'cell_type'].unique()));

# %%
# e2006_mapping.csv now has one row per skeleton *tracing* (a cell with several
# redundant tracings repeats across several rows -- see export_e2006_skeletons.py).
# Use skeleton_id, not cell_id: fit_SAC_surface.py pools every tracing's points into
# one surface fit (no per-cell averaging happens there, so including every tracing
# of a SAC cell is fine, just denser sampling of the same surface), and skeleton_id
# is exactly the .swc filename stem it needs -- "203" or "203_a"/"203_b"/... -- so
# no pseudo-id decoding is needed here (unlike Mesh/Skel, this script never touches
# DataJoint's int64 Cell.cell).
off_sacs_filtered = df[df['cell_type'] == "H33"].skeleton_id.values
on_sacs_filtered = df[df['cell_type'] == "H51"].skeleton_id.values

# %%
import numpy as np

os.makedirs(OUTPUT_DIR, exist_ok=True)

np.savetxt(OUTPUT_DIR / f'on_sacs_{datestamp}.txt', np.array(list(on_sacs_filtered), dtype=str), fmt='%s')
np.savetxt(OUTPUT_DIR / f'off_sacs_{datestamp}.txt', np.array(list(off_sacs_filtered), dtype=str), fmt='%s')

# %%
