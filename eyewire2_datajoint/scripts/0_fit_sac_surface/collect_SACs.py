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
# # Collect SACs from spreadsheet

# %%
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
import pandas as pd

# %%
from eyewire2_datajoint.utils import spreadsheet as spsh_utils

EW2_MAIN_DIR = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/main_all_cells/"
MAIN_PREFIX = 'Eyewire II Proofread Cells Main List - All Cells'

SEG_COLS_MAIN = ('Latest SegID', 'Proofread SegID')
NUC_COLS_MAIN = ('Latest NucID', 'Proofread NucID')


def load_main(ew2_main_dir=EW2_MAIN_DIR, verbose=True):
    file_path = spsh_utils.get_latest_csv(ew2_main_dir, MAIN_PREFIX)
    if verbose:
        print(f"Loading main spreadsheet: {file_path}")
    df = pd.read_csv(file_path, dtype=str)
    if verbose:
        print(f"  -> {df.shape[0]} rows, {df.shape[1]} columns")
    return file_path, df


# %%
file_path, df = load_main(ew2_main_dir=EW2_MAIN_DIR, verbose=True)

# %%
is_human_sac = df['Cell Type'].isin(['ON SAC', 'OFF SAC']) & (~(~df['Cell Type (machine)'].isin(['ON SAC', 'OFF SAC']) & df['Confidence Cell Type (machine)'].astype(float) > 0.5)) &  df['Cell Type (machine)'].notna()
is_machine_sac = (df['Cell Type (machine)'].isin(['ON SAC', 'OFF SAC']) & df['Confidence Cell Type (machine)'].astype(float) > 0.8) & (df['Cell Type'].isin(['ON SAC', 'OFF SAC']) | df['Cell Type'].isna())

is_sac = is_human_sac | is_machine_sac

print(f"{sum(is_human_sac)}")
print(f"{sum(is_machine_sac)}")
print(f"{sum(is_sac)}")

# %%
df.loc[is_human_sac, ['Cell Type', 'Cell Type (machine)']]

# %%
df.loc[is_sac, 'Cell Type (machine)'].isna().sum()

# %%
sns.histplot(data=df.loc[is_sac], x='Cell Type', y='Cell Type (machine)')
plt.show()

# %%
is_on_sac = (df['Cell Type (machine)'] == 'ON SAC') & is_sac & df['Latest SegID'].notnull()
is_off_sac = (df['Cell Type (machine)'] == 'OFF SAC') & is_sac & df['Latest SegID'].notnull()

# %%
list(np.unique(df.loc[is_on_sac, 'Latest SegID'].values.astype(int)))

# %% [markdown]
# # TODO:
#
# Create one neuroglancer links for both ON and OFF SACs, each.
# In each link create one layer per batches of 30 SACs.

# %%
