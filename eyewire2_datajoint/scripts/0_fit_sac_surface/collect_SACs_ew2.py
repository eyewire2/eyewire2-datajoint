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

file_path, df = spsh_utils.load_main(verbose=True)

# %%
df['Confidence Cell Type (machine)'] = df['Confidence Cell Type (machine)'].astype(float)

# %%
# Latest SegID as python ints (float64 would lose precision for 18-digit IDs)
# (object dtype: a None-containing int column would otherwise be upcast to float64)
df['seg_id_int'] = pd.Series(
    [int(x) if pd.notna(x) and str(x).strip() != '' else None for x in df['Latest SegID']],
    index=df.index, dtype=object,
)

is_human_sac = (
    df['Cell Type'].isin(['ON SAC', 'OFF SAC'])
    & ~(~df['Cell Type (machine)'].isin(['ON SAC', 'OFF SAC']) & (df['Confidence Cell Type (machine)'] > 0.5))
    & df['Cell Type (machine)'].notna()
)
is_machine_sac = (
    df['Cell Type (machine)'].isin(['ON SAC', 'OFF SAC'])
    & (df['Confidence Cell Type (machine)'] > 0.9)
    & (df['Cell Type'].isin(['ON SAC', 'OFF SAC']) | df['Cell Type'].isna())
    & (df['Cell Class (machine)'] == 'AC')
)

# %%
# Machine-only SACs are only accepted if manually approved
approved_ids = [
    720575940548394425, 720575940550014011, 720575940551774912, 720575940552031560, 720575940553326531, 720575940553514842, 720575940555652590, 720575940556019427, 720575940556665282, 720575940556672578, 720575940557716726, 720575940558159228, 720575940558213353, 720575940558318946, 720575940558745146, 720575940558933259, 720575940559029464, 720575940559228942, 720575940559294478, 720575940559400932, 720575940560577837, 720575940561822897, 720575940561867726, 720575940562017674, 720575940562330782, 720575940563008229, 720575940563214731, 720575940563455827, 720575940563996571, 720575940565343901, 720575940565497076, 720575940568520626, 720575940568633199, 720575940568646668, 720575940568742541, 720575940569509642, 720575940571120274, 720575940571195457, 720575940571608625, 720575940571633083, 720575940573430684, 720575940574000540, 720575940574091932, 720575940575982153, 720575940576996526, 720575940577471406, 720575940577657109, 720575940578577362, 720575940583981179, 720575940584214334
]

is_approved = df['seg_id_int'].isin(approved_ids)
is_machine_sac_approved = is_machine_sac & ~is_human_sac & is_approved

# %%
# Machine candidates (not human-labelled) that are still awaiting approval
df.loc[is_machine_sac & ~is_human_sac & ~is_approved & df['seg_id_int'].notnull(), ['Cell Type', 'Cell Type (machine)', 'Latest SegID']]

# %%
is_sac = is_human_sac | is_machine_sac_approved

print(f"human: {sum(is_human_sac)}")
print(f"machine (all): {sum(is_machine_sac)}")
print(f"machine (approved, not human): {sum(is_machine_sac_approved)}")
print(f"total: {sum(is_sac)}")

# %%
df.loc[is_human_sac, ['Cell Type', 'Cell Type (machine)', 'Latest SegID']]

# %%
df.loc[is_sac, 'Cell Type (machine)'].isna().sum()

# %%
sns.histplot(data=df.loc[is_sac], x='Cell Type', y='Cell Type (machine)')
plt.show()

# %%
is_on_sac = (df['Cell Type (machine)'] == 'ON SAC') & is_sac & df['seg_id_int'].notnull()
is_off_sac = (df['Cell Type (machine)'] == 'OFF SAC') & is_sac & df['seg_id_int'].notnull()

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
      ['seg_id_int']
      .drop_duplicates()
      .tolist()
)

off_sac_ids = (
    df.loc[is_off_sac]
      .sort_values('Confidence Cell Type (machine)', ascending=False)
      ['seg_id_int']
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
            720575940562250634, 720575940575305776, 720575940580916661, 720575940568653197, 720575940553034691, 720575940575357433,
            720575940565312413, 720575940576935839]

# 720575940550828002, 

# actual SACs, but misplaced 720575940554051465, 720575940576935839

# %%
on_sacs_filtered = set(on_sac_ids) - set(non_sacs)
off_sacs_filtered = set(off_sac_ids) - set(non_sacs)

print(f"{len(on_sac_ids)=}; {len(off_sac_ids)=}")
print(f"{len(on_sacs_filtered)=}; {len(off_sacs_filtered)=}")

# %%
np.savetxt(OUTPUT_DIR / f'on_sacs_{datestamp}.txt', np.array(list(on_sacs_filtered)).astype(np.uint64), fmt='%i')
np.savetxt(OUTPUT_DIR / f'off_sacs_{datestamp}.txt', np.array(list(off_sacs_filtered)).astype(np.uint64), fmt='%i')

# %%
