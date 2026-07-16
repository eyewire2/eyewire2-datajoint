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
# # Manually correct axons

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import os
import datajoint as dj
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
import pandas as pd
import warnings

from tqdm.notebook import tqdm
from IPython.display import clear_output

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import *

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import CONFIG, setup

# %%
morph_schema = setup(create_tables=False)

# %%
diagram = dj.Diagram(
    morph_schema,
)
diagram

# %% [markdown]
# ## Axon correction

# %%
SkelFinal().AxonManual().populate_from_csv()

# %%
keys = (SkelFinal & "post_has_axon=1" & pd.DataFrame(dict(cell=(SpreadsheetCell & "cellclass!='RGC'").to_arrays('cell')))).keys()
#keys = (SkelFinal & "post_has_axon=1" & (SpreadsheetCell & "cellclass='RGC'").proj('cell').to_pandas()).keys()
print(f"{len(keys)}")

# %%
df_hull = ConvexHull().to_pandas()
df_hull['shape_odd'] = df_hull.hull_perimeter / df_hull.hull_diameter - np.pi

# %%
# %matplotlib widget

fig, axs = plt.subplots(1, 2, figsize=(12, 3))
ax = axs[0]
ax.hist(df_hull['shape_odd'], bins=51);

ax = axs[1]
ax.hist(df_hull['hull_perimeter'], bins=51);
plt.show()

df_hull['axon_flag'] = (df_hull['shape_odd'] > 1) & (df_hull['hull_perimeter'] > 500) & (df_hull['hull_perimeter'] < 1000)
print(df_hull['axon_flag'].sum())

# %%
SpreadsheetCell & "cellclass='RGC'" & df_hull[df_hull['axon_flag']]

# %%
keys = (SkelFinal & (SpreadsheetCell & "cellclass='RGC'" & df_hull[df_hull['axon_flag']]).to_pandas()).keys()
len(keys)

# %%
ignore_axon = []
rm_axon = []
m_axon = []
confirm_axon = []
confirm_no_axon = []

# %%
# # %matplotlib widget

# for key in keys:
#     print(key)

#     if key in rm_axon + m_axon + ignore_axon:
#         continue
    
#     SkelFinal().plot1(key)
#     plt.show()
#     i = input()
#     if i == 'r':
#         rm_axon.append(key)
#     elif i == 'm':
#         m_axon.append(key)
#     elif i == 'c':q
#         confirm_axon.append(key)
#     elif i == 'n':
#         confirm_no_axon.append(key)
#     elif i == '':
#         ignore_axon.append(key)
#     elif i == 'q':
#         break
        
#     clear_output()
#     plt.close()

# %%
print(f"{len(rm_axon)}")

# %%
# a batch of AC false positives:
while len(rm_axon) > 0:
    SkelFinal().remove_axons(rm_axon);
SkelFinal().AxonManual().export_csv()

# %%
# a batch of AC false positives:
while len(rm_axon) > 0:
    SkelFinal().remove_axons(rm_axon);
SkelFinal().AxonManual().export_csv()

# %%
print(f"{len(m_axon)}")

# %%
# %matplotlib widget

try:
    corr._close()      # closes the real figure; del alone never does
except NameError:
    pass

key = keys.pop(0)
print(key)
corr = SkelFinal().correct_axon(key)

# %%
SkelFinal().AxonManual().export_csv()
