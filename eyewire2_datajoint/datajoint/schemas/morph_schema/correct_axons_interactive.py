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
#
# Two failure modes of the auto-detector are handled here:
# 1. **RGC false negatives** -- an RGC where axon detection failed to find (or
#    accept) a real axon.
# 2. **Non-RGC false positives** -- an AC/BC/other cell where the detector
#    mistakenly accepted an axon.
#
# Both candidate lists below are *ranked*, not just filtered, so the highest-yield
# cells come first: for (1) that means the axon detector's own near-misses (see
# `axon_diagnostics()`); for (2) it means flagging the FPs that look most like a
# genuine axon (isolated, unbranched) for a manual look before batch-removing the
# obvious ones.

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
import yaml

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
# ## Setup

# %%
SkelFinal().AxonManual()

# %%
# Also carries annotations over to cells whose SegID changed during proofreading (matched via
# the spreadsheet Index). Carry-overs that no longer fit the new skeleton go to CARRY_REVIEW_YAML,
# which section 4 can review.
CARRY_REVIEW_YAML = os.path.join(os.path.dirname(SkelFinal.AxonManual._axon_cache_csv), 'axons_carry_review.yaml')
SkelFinal().AxonManual().populate_from_csv(review_yaml=CARRY_REVIEW_YAML)

print(len(SkelFinal().AxonManual()))

# %%
PK = SkelFinal.heading.primary_key
# cells that already have a manual annotation (any axon_idx) -- excluded from both
# candidate lists below by default, so already-reviewed cells aren't re-flagged.
REVIEWED = (dj.U(*PK) & SkelFinal.AxonManual()).proj().to_pandas()

ok_cells = set(
    (SpreadsheetCell() &
     "(status_alt IS NULL OR status_alt = 'Include') AND cell IS NOT NULL")
    .to_arrays('cell')
)

RGC_CELLS = pd.DataFrame({
    'cell': (SpreadsheetCell &
             "cellclass = 'RGC' AND ds IN (1, 2)")
            .to_arrays('cell')
})
RGC_CELLS = RGC_CELLS[RGC_CELLS['cell'].isin(ok_cells)]

NON_RGC_CELLS = pd.DataFrame({
    'cell': (SpreadsheetCell &
             "cellclass != 'RGC' AND ds IN (2, 3)")
            .to_arrays('cell')
})
NON_RGC_CELLS = NON_RGC_CELLS[NON_RGC_CELLS['cell'].isin(ok_cells)]

# %% [markdown]
# ## 1) RGCs where axon detection likely failed (false negatives)
#
# `axon_diagnostics()` reads back *why* `postprocess_axon` rejected a candidate for
# each RGC with `post_has_axon=0` (cached to CSV -- only newly-seen cells are
# reloaded from disk on repeat runs). Rejections that carry a gate metric (crowding,
# field diameter, branchiness, AIS distance/z, depth) are ranked by how close they
# came to passing -- the closest misses are the most likely true failures. Cells
# rejected with `'no candidate'` (the deep-z walk never found a subtree to evaluate
# at all) have no such metric; for those we fall back to the dendritic convex-hull
# shape -- a stray, still-unclassified axon shaft skews the "dendrite-only" hull
# into an elongated, non-circular shape.

# %%
rgc_no_axon = (SkelFinal & "post_has_axon=0" & RGC_CELLS) - REVIEWED
print(f"{len(rgc_no_axon)} RGC(s) without an axon, {len(rgc_no_axon - REVIEWED)} not yet reviewed")

diag = SkelFinal().axon_diagnostics(restriction=rgc_no_axon.keys())
print(diag['axon_reject_reason'].value_counts(dropna=False))

# %%
_AXON_PARAMS = dict(
    max_axon_cone_crowding=SkelFinal.max_axon_cone_crowding,
    min_axon_deep_nodes=SkelFinal.min_axon_deep_nodes,
    min_axon_main_path_frac=SkelFinal.min_axon_main_path_frac,
    max_ais_dist_um=SkelFinal.max_ais_dist_um,
    max_ais_dz_um=SkelFinal.max_ais_dz_um,
    min_field_diameter_um=SkelFinal.min_field_diameter_um,
    max_field_diameter_um=SkelFinal.max_field_diameter_um,
)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def gate_margin(row):
    """How far past its gate a rejected candidate fell (smaller = closer miss,
    i.e. higher review priority). NaN for reject reasons with no gate metric to
    compare (those are ranked separately, via convex-hull shape, below)."""
    reason = row['axon_reject_reason']
    p = _AXON_PARAMS
    if reason == 'not isolated':
        return _num(row['axon_cone_crowding']) - p['max_axon_cone_crowding']
    if reason == 'too shallow':
        return p['min_axon_deep_nodes'] - _num(row['axon_n_deep_nodes'])
    if reason == 'too branchy':
        return p['min_axon_main_path_frac'] - _num(row['axon_main_path_frac'])
    if reason == 'AIS gate':
        over_dist = _num(row['ais_dist_um']) - p['max_ais_dist_um']
        over_dz = _num(row['ais_dz_um']) - p['max_ais_dz_um']
        return np.nanmax([over_dist, over_dz])
    if reason == 'field size':
        d = _num(row['field_diameter_um'])
        if np.isnan(d):
            return np.nan
        return min(abs(d - p['min_field_diameter_um']), abs(d - p['max_field_diameter_um']))
    return np.nan


diag['gate_margin'] = diag.apply(gate_margin, axis=1)

GATED_REASONS = ['not isolated', 'too shallow', 'too branchy', 'AIS gate', 'field size']
NO_CANDIDATE_REASONS = ['no candidate', 'too few nodes', 'no soma']

gated = diag[diag['axon_reject_reason'].isin(GATED_REASONS)].sort_values('gate_margin')
no_candidate = diag[diag['axon_reject_reason'].isin(NO_CANDIDATE_REASONS)].copy()

# %% [markdown]
# For the `'no candidate'`-type rows, join the dendritic convex-hull shape (computed
# over ntype 3/4 nodes only, i.e. excluding any already-labelled axon -- irrelevant
# here since these cells have none) and rank by elongation. `shape_odd` is
# perimeter/diameter minus its circular value (0 for a perfect circle); a hull with
# a stray axon shaft sticking out is long and thin, i.e. `shape_odd` is large.

# %%
df_hull = ConvexHull().to_pandas().reset_index()
df_hull['shape_odd'] = df_hull['hull_perimeter'] / df_hull['hull_diameter'] - np.pi

no_candidate = no_candidate.merge(df_hull[PK + ['shape_odd', 'hull_perimeter']], on=PK, how='left')
no_candidate = no_candidate.sort_values('shape_odd', ascending=False)

# %%
# gate near-misses first (most actionable), then hull-shape-flagged 'no candidate' rows.
rgc_miss_ranked = pd.concat([gated, no_candidate], ignore_index=True)
rgc_miss_keys = rgc_miss_ranked[PK].to_dict('records')
print(f"{len(rgc_miss_keys)} RGC(s) ranked for review "
      f"({len(gated)} gate near-misses, {len(no_candidate)} by hull shape)")
rgc_miss_ranked.head(20)

# %% [markdown]
# ## 2) Non-RGCs with a likely false-positive axon
#
# Ground truth is the manual `cellclass` label: any axon on a non-RGC is
# presumptively wrong. Rank by how *confidently* the detector thought it found a
# real axon -- low cone-crowding and high main-path-fraction look like a genuine,
# isolated RGC axon rather than a bushy-AC false positive, so those are worth a
# manual look (in case the cellclass label itself is wrong) before batch-removing
# the rest with `remove_axons()`.

# %%
non_rgc_with_axon = (SkelFinal & "post_has_axon=1" & NON_RGC_CELLS) - REVIEWED
print(f"{len(non_rgc_with_axon)} non-RGC(s) with an axon, not yet reviewed")

fp_diag = SkelFinal().axon_diagnostics(restriction=non_rgc_with_axon.proj())
fp_diag = fp_diag.sort_values(['axon_cone_crowding', 'axon_main_path_frac'],
                              ascending=[True, False])

# %%
# cells whose "FP" axon looks suspiciously like a real one -- review these by hand.
REVIEW_CROWDING_MULT = 2.0
looks_real = fp_diag['axon_cone_crowding'] <= REVIEW_CROWDING_MULT * SkelFinal.max_axon_cone_crowding
fp_review = fp_diag[looks_real]
fp_batch_remove = fp_diag[~looks_real]

print(f"{len(fp_review)} look suspiciously like real axons -> review by hand; "
      f"{len(fp_batch_remove)} are confident FPs -> safe to batch-remove")
fp_diag.head(20)

# %%
# preview before writing anything
SkelFinal().remove_axons(fp_batch_remove[PK].to_dict('records'), dry_run=True)

# %%
SkelFinal().remove_axons(fp_batch_remove[PK].to_dict('records'), note='batch remove: non-RGC FP axon')
SkelFinal().AxonManual().export_csv()

# %% [markdown]
# ## 3) Manual review widget
#
# Reviews the RGC misses (1) and the suspicious non-RGC FPs (2) as one batch.
# Left-click a neurite to add it as an axon (a cell can have more than one --
# click a second, separate neurite for a two-axon RGC); right-click removes just
# the axon nearest the click; **Remove axon** clears all axons on the cell at once.
# **Save** writes the annotation and advances to the next cell automatically;
# **Skip** advances without saving. Keyboard: Left/Right = Prev/Next, Enter = Save,
# Backspace/Delete = Remove axon.

# %%
review_keys = rgc_miss_keys + fp_review[PK].to_dict('records')
print(f"{len(review_keys)} cell(s) queued for manual review")

# %%
# %matplotlib widget

try:
    session.close()
except NameError:
    pass

session = SkelFinal().correct_axon(review_keys)

# %%
SkelFinal().AxonManual().export_csv()

# %% [markdown]
# ## 4) Review a cell list from YAML
#
# Reviews a hand-made list of cells, e.g. the RGCs flagged by the skeleton checks in
# eyewire2-morphological-clustering (`rgc_final/rounds/skeleton_checks/axon_check_list.yaml`).
# Only needs the Setup section above. The file has top-level `ds` and `spsh_id` and a
# `cells` list; each entry has `cell` (SegID) and optionally `index` (spreadsheet row,
# "Index" column), `group` and `reason`. If the entry has an `index`, the cell's current
# SegID is taken from SpreadsheetCell (it changes when the cell is re-proofread); the
# listed `cell` is only used when that current SegID has no SkelFinal row yet.

# %%
def load_review_yaml(path, groups=None):
    """SkelFinal keys for the cells listed in a review YAML, in file order. ``groups``
    keeps only entries whose ``group`` is in it (None = all entries)."""
    with open(path) as f:
        spec = yaml.safe_load(f)
    keys = []
    for entry in spec['cells']:
        if groups is not None and entry.get('group') not in groups:
            continue
        # entries may override the file-level ds/spsh_id (e.g. the carry-over review file)
        ds = int(entry.get('ds', spec.get('ds', 2)))
        spsh_id = int(entry.get('spsh_id', spec.get('spsh_id', 1)))
        cell = int(entry['cell'])
        if entry.get('index') is not None:
            spsh_row = (SpreadsheetCell & {'ds': ds, 'spsh_id': spsh_id, 'row': str(entry['index'])}
                        & 'cell IS NOT NULL')
            new_cell = int(spsh_row.fetch1('cell')) if spsh_row else cell
            if new_cell != cell:
                if SkelFinal & {'cell': new_cell, 'ds': ds}:
                    print(f"cell {cell} (Index {entry['index']}): using new SegID {new_cell}")
                    cell = new_cell
                else:
                    warnings.warn(f"cell {cell} (Index {entry['index']}): new SegID {new_cell} "
                                  f"has no SkelFinal row yet, using the old one")
        cell_keys = (SkelFinal & {'cell': cell, 'ds': ds}).keys()
        if not cell_keys:
            warnings.warn(f"cell {cell} (Index {entry.get('index')}) not in SkelFinal, skipping")
            continue
        if len(cell_keys) > 1:
            warnings.warn(f"cell {cell} has {len(cell_keys)} SkelFinal rows (e.g. several warpers), "
                          f"queueing all of them")
        keys += cell_keys
    return keys


# %%
REVIEW_YAML = "skeleton_checks/axon_check_list.yaml"
# REVIEW_YAML = CARRY_REVIEW_YAML  # annotations that could not be carried over to a new SegID

yaml_keys = load_review_yaml(REVIEW_YAML, groups=None)  # e.g. groups=['confirmed']
print(f"{len(yaml_keys)} cell(s) queued for manual review, "
      f"{len(SkelFinal.AxonManual & yaml_keys)} AxonManual row(s) already exist for them")

# %%
# yaml_keys = [{'cell': 720575940577535548,
#   'ds': 2,
#   'skel_kws_id': 0,
#   'surface_id': 12,
#   'warper_id': 12}]

# %%
# %matplotlib widget

try:
    session.close()
except NameError:
    pass

session = SkelFinal().correct_axon(yaml_keys)

# %%
SkelFinal().AxonManual().export_csv()

# %% [markdown]
# # Delete skels

# %%
assert False

# %%
key = dict(cell=720575940568391309)
#key = dict(cell=720575940564130443)
skel_file = (Skel & key).fetch1('skel_file')
skel_final_file, swc_final_file = (SkelFinal & key).fetch1('skel_file', 'swc_file')
#skel_cal_file = (SkelFinalCal & key).fetch1('swc_cal_file')

for f in [skel_file, skel_final_file, swc_final_file]:
    f = f.full_path
    if os.path.isfile(f):
        os.remove(f)

(Skel & key).delete(prompt=False)

# %%
