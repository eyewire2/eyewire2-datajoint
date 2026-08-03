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
# # Populate Cross Schema
# As in `populate_cross_schema.py`, but with more manual control.
#
# Convention: `cell1` = local schema (morph_schema, postsynaptic / target),
# `cell2` = other schema (bc_schema, presynaptic / partner).

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import SpreadsheetCell, SkelFinal

# %%
from eyewire2_datajoint.datajoint.schemas.bc_schema.bc_schema import SpreadsheetCell as BcSpreadsheetCell

# %%
from eyewire2_datajoint.datajoint.schemas.cross_schema.cross_schema import (
    CrossSkelHullOverlap, CrossContactSitesApprox, CrossContactSitesMesh, ContactRibbonMesh,
)

# %%
from eyewire2_datajoint.datajoint.schemas.cross_schema.populate_cross_schema import (
    setup, BC_SPSH_ID, BC_TYPE_LIST, _bc_partner_candidates,
)

# %%
cross_schema = setup(create_tables=True)

# %%
import datajoint as dj
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    diagram = dj.Diagram(cross_schema)
diagram

# %%
# cross_schema.drop()

# %% [markdown]
# # Pick cells to compute

# %%
np.random.seed(42)
off_sacs = np.random.choice((SpreadsheetCell() & SkelFinal() & "celltype='OFF SAC'").fetch('cell'), 13)
off_sacs

# %%
np.random.seed(42)
on_sacs = np.random.choice((SpreadsheetCell() & SkelFinal() & "celltype='ON SAC'").fetch('cell'), 3)
on_sacs

# %%
hcs = [
    720575940550853856, 720575940555429508, 720575940556927047, 720575940558015499, 720575940558252423,
    720575940558605787, 720575940559075989, 720575940559151082, 720575940559367643, 720575940559805019,
    720575940561263595, 720575940562816885, 720575940563382913, 720575940563893605, 720575940564072951,
    720575940564997917, 720575940565156226, 720575940568119815, 720575940568462708, 720575940568696863,
    720575940568883022, 720575940569451627, 720575940572065281, 720575940573850697, 720575940574227504,
    720575940574372310, 720575940577161732, 720575940577598864, 720575940579176088,
]
hcs = [int(h) for h in hcs]

# %%
cells_to_compute = [720575940572159335]
# cells_to_compute = on_sacs
# cells_to_compute = hcs

# %%
bc_spsh_id = BC_SPSH_ID
type_list = BC_TYPE_LIST

# %% [markdown]
# # Compute contacts
#
# Same funnel as `populate_cross_contacts_for_cell()`, spelled out here for
# manual inspection/tweaking between steps.

# %%
# `key2s` is always a plain list[dict] of concrete BC cell IDs, never a
# DataJoint relation built from BcSpreadsheetCell -- its `cell` attribute
# has no FK lineage back to bc_schema.Cell, while BcSkelFinal/BcSkel/
# BcConvexHull's `cell` does, so joining them directly via `&` raises
# DataJointError("different lineages ..."). See _bc_partner_candidates().
for cell1 in cells_to_compute:
    print(cell1)
    key1 = f"cell1='{cell1}'"
    candidate_cells = _bc_partner_candidates(cell1, bc_spsh_id=bc_spsh_id, type_list=type_list)
    key2s = [{'cell2': c} for c in candidate_cells]

    print('=' * 60)
    print(f"CrossSkelHullOverlap ({len(key2s)} candidate(s))")
    CrossSkelHullOverlap().add(key1=key1, key2s=key2s, add_if_empty=False)

    approx_key2s = [
        {'cell2': int(c)} for c in
        (CrossSkelHullOverlap() & key1 & "skel_length_inside>0").fetch('cell2')
    ]
    print('=' * 60)
    print(f"CrossContactSitesApprox ({len(approx_key2s)} candidate(s))")
    CrossContactSitesApprox().add(key1=key1, key2s=approx_key2s, add_if_empty=True)

    mesh_key2s = [
        {'cell2': int(c)} for c in
        (CrossContactSitesApprox() & key1 & "n_sites>0").fetch('cell2')
    ]
    print('=' * 60)
    print(f"CrossContactSitesMesh ({len(mesh_key2s)} candidate(s))")
    CrossContactSitesMesh().add(key1=key1, key2s=mesh_key2s, add_if_empty=True)

# %%
print('=' * 60)
print("ContactRibbonMesh")
ContactRibbonMesh().populate(display_progress=True, processes=5)

# %% [markdown]
# # Plot

# %%
plot_order = ['t1', 'GluMI', 't2', 't3a', 't3b', 't4', 't5o', 't5t', 't5i', 'XBC', 't7', 't6', 't8', 't9', 'RBC']
plot_order

# %%
cmap = plt.colormaps.get_cmap("tab20_r")
palette = {ct: cmap(i / (len(plot_order) - 1)) for i, ct in enumerate(plot_order)}

# %%
# Select a cell to plot
cell1 = cells_to_compute[0]

# %%
CrossSkelHullOverlap().plot_overlaps_to_cell(cell1)

# %%
df_bc_types = (
    BcSpreadsheetCell() & f"spsh_id={bc_spsh_id}"
    & (CrossSkelHullOverlap() & f"cell1='{cell1}'").proj(cell='cell2')
).proj('celltype').fetch(format='frame').reset_index()
bc_type_dict = {row['cell']: row['celltype'] for i, row in df_bc_types.iterrows()}

# %%
df_bc_types.celltype.unique()

# %%
link = ContactRibbonMesh().neuroglancer_contacts_to_cell(
    cell=cell1, groups=bc_type_dict, show_contacts=False, palette=palette)

# %%
ContactRibbonMesh().plot_contact_stats_to_cell(cell=cell1, groups=bc_type_dict, group_order=plot_order, palette=palette);

# %%
fig = ContactRibbonMesh().plot_contact_stats_to_cell(
    cell=cell1, groups=bc_type_dict, group_order=plot_order, palette=palette)[0]
fig.savefig(f'ContactRibbonMesh-{cell1}.svg')

# %%
for cell1 in cells_to_compute:
    print('=' * 60)
    print(cell1)
    df_bc_types = (
        BcSpreadsheetCell() & f"spsh_id={bc_spsh_id}"
        & (CrossSkelHullOverlap() & f"cell1='{cell1}'").proj(cell='cell2')
    ).proj('celltype').fetch(format='frame').reset_index()
    bc_type_dict = {row['cell']: row['celltype'] for i, row in df_bc_types.iterrows()}
    link = ContactRibbonMesh().neuroglancer_contacts_to_cell(cell=cell1, groups=bc_type_dict, show_contacts=False)

# %% [markdown]
# # Compute stats

# %%
df_hcs = (CrossContactSitesMesh() & [f"cell1='{c}'" for c in hcs]).fetch(format='frame')
df_hcs.to_pickle('/gpfs01/berens/data/sharing_files/joesterle/eyewire2/hcs/HC_RBC_contacts.pickle')

# %%
ribbon_sites, areas = (ContactRibbonMesh() * CrossContactSitesMesh()).fetch('ribbon_sites', 'areas')

# %%
ribbon_sites = np.concatenate(ribbon_sites)
areas = np.concatenate(areas)

# %%
df = pd.DataFrame({'ribbon_sites': ribbon_sites, 'areas': areas})

# %%
import seaborn as sns

sns.kdeplot(data=df, x='areas', y='ribbon_sites')
sns.regplot(data=df, x='areas', y='ribbon_sites', order=3)
