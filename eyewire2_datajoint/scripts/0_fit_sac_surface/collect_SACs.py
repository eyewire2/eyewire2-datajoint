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
df['Confidence Cell Type (machine)'] = df['Confidence Cell Type (machine)'].astype(float)

# %%
is_human_sac = df['Cell Type'].isin(['ON SAC', 'OFF SAC']) & (~(~df['Cell Type (machine)'].isin(['ON SAC', 'OFF SAC']) & df['Confidence Cell Type (machine)'] > 0.5)) &  df['Cell Type (machine)'].notna()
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

# %% [markdown]
# # Create neuroglancer links for ON and OFF SACs
#
# One link per SAC polarity, with one layer per batch of 30 SACs.

# %%
import os
from datetime import datetime
from pathlib import Path

datestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d')

try:
    OUTPUT_DIR = Path(__file__).resolve().parent / 'sac_lists' / datestamp
except NameError:
    OUTPUT_DIR = Path.cwd() / 'sac_lists' / datestamp

print(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# %%
from eyewire2_datajoint.utils.lazy_client import LazyCaveClient
from eyewire2_datajoint.utils.neuroglancer import spawn_link

cave_client = LazyCaveClient(datastack_name='stroeh_mouse_retina')

SAC_BATCH_SIZE = 15

LINKS_FILE = OUTPUT_DIR / f'sac_neuroglancer_links_{datestamp}.txt'

def batched(ids, batch_size=SAC_BATCH_SIZE):
    return [ids[i:i + batch_size] for i in range(0, len(ids), batch_size)]


def make_sac_link(cave_client, seg_ids, label, colormap):
    batches = batched(seg_ids)
    names = [f'{label} batch {i + 1}' for i in range(len(batches))]
    colors = [colormap] * len(batches)
    visibles = [False] * len(batches)
    return spawn_link(cave_client, batches, names, colors, visibles)

print(LINKS_FILE)

# %%
on_sac_ids = (
    df.loc[is_on_sac]
      .sort_values('Confidence Cell Type (machine)', ascending=False)
      ['Latest SegID']
      .drop_duplicates()
      .tolist()
)

off_sac_ids = (
    df.loc[is_off_sac]
      .sort_values('Confidence Cell Type (machine)', ascending=False)
      ['Latest SegID']
      .drop_duplicates()
      .tolist()
)

on_sac_link = make_sac_link(cave_client, on_sac_ids, 'ON SAC', 'autumn')
off_sac_link = make_sac_link(cave_client, off_sac_ids, 'OFF SAC', 'autumn')

print(f"ON SAC link ({len(on_sac_ids)} cells): {on_sac_link}")
print(f"OFF SAC link ({len(off_sac_ids)} cells): {off_sac_link}")

with open(LINKS_FILE, 'w') as f:
    f.write(f"ON SAC link ({len(on_sac_ids)} cells): {on_sac_link}\n")
    f.write(f"OFF SAC link ({len(off_sac_ids)} cells): {off_sac_link}\n")

print(f"Links saved to {LINKS_FILE}")

# %%
non_sacs = [720575940559952435, 720575940563455827, 720575940559420039, 720575940561847013, 720575940563214731, 720575940554051465, 720575940574326589,
            720575940562250634, 720575940550828002, 720575940575305776, 720575940580916661, 720575940568653197, 720575940553034691, 720575940575357433,
            720575940565312413, 720575940576935839]

# %%
on_sacs_filtered = set(on_sac_ids) - set([str(c) for c in non_sacs])
off_sacs_filtered = set(off_sac_ids) - set([str(c) for c in non_sacs])

print(f"{len(on_sac_ids)=}; {len(off_sac_ids)=}")
print(f"{len(on_sacs_filtered)=}; {len(off_sacs_filtered)=}")

# %%
np.savetxt(OUTPUT_DIR / f'on_sacs_{datestamp}.txt', np.array(list(on_sacs_filtered)).astype(np.uint64), fmt='%i')
np.savetxt(OUTPUT_DIR / f'off_sacs_{datestamp}.txt', np.array(list(off_sacs_filtered)).astype(np.uint64), fmt='%i')

# %%
