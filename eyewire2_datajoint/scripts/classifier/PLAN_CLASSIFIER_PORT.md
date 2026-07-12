# Plan: port classifier notebooks to proper scripts

## STATUS: implemented

The blocker below was resolved — the user ported `dataframe`/`classifier`/
`combine_features`/`fda`/`features` logic into `eyewire2_datajoint/utils/`
(`classifier.py`, `fda.py`, `combine_features.py`, `features.py`). All three
scripts are now written:

- `eyewire2_datajoint/scripts/classifier/cellclass_classifier.py` (+ config)
- `eyewire2_datajoint/scripts/classifier/rgc_ac_classifier.py` (+ config)
- `eyewire2_datajoint/scripts/classifier/bc_classifier.py` (+ config)

Plus `eyewire2_datajoint/utils/classifier_db.py`, a small shared helper for
the classifier-id lookup/creation and label-table insert used identically by
all three scripts' DB-write step. `pyproject.toml` gained `scikit-fda`,
`seaborn`, `matplotlib` (the user had already added `scikit-learn`/`scipy`
themselves).

One correctness note discovered while wiring the DB write: this repo's
`LabelsTemplate.definition` builds its primary key from `-> self.tab_cell`,
whose actual field is `ds` (not `ew`, unlike the original notebooks' `ew`
column) — the scripts use `ds` throughout to match. Also, rather than the
original notebooks' two different cell-validity checks (`df_cells.index`
membership vs. a live `key_source` intersection), all three scripts now use
one shared `classifier_db.filter_valid_cells()` that filters `df_labels` to
cells present in the target schema's `Cell` table for the given `ds` —
equivalent effect, less duplicated logic.

**Not yet run against a live database** — nobody in this session has DB
access. Before trusting the DB-write step, run each script once and verify:
the `df_labels` column set exactly matches what `CellClass`/`CellType`
expect, and that `filter_valid_cells` doesn't unexpectedly drop cells it
shouldn't (or fail to drop cells it should).

## ACTION REQUIRED BEFORE CODING RESUMES (historical — resolved)

This is the one blocker. Everything else below is settled.

The three classifier scripts import `from eyewire2_morphological_clustering.utils import
dataframe, classifier, visualization, embedding, labeling, outliers` and
`combine_features.compute_combined_features`. None of this exists in the
`eyewire2-datajoint` repo, and none of its dependencies (scikit-learn, scanpy,
seaborn, openTSNE, scikit-fda) are declared in `pyproject.toml`.

Of that import list, three things are actually load-bearing for producing the
labels that get written to the database (see audit below):

1. `combine_features.compute_combined_features` — fits spline/Fourier bases to
   the polar-density profile curves + normalizes/clips scalar features, returns
   the feature matrix the classifier trains on. **Real numerical logic, cannot
   be reconstructed from usage alone.**
2. `classifier.train_random_forest` — train/val/test split → RandomForestClassifier
   → CalibratedClassifierCV. Plausibly reimplementable from the call sites
   (augmentation params are always unused), but the exact calibration method is
   a guess.
3. `classifier.predict_top_classes` — turns model + features into the
   `pred_1/pred_2/pred_3` + probability columns written straight into
   `CellClass`/`CellType`. Contract is inferable but has guessable edge cases
   (e.g. `other_threshold` behavior).

**Decide and bring back one of:**

- **Point me at `eyewire2_morphological_clustering`** — local path on this
  machine, or a git URL — so it can be added as a real `uv` dependency and the
  new scripts just import from it (recommended, since DB writes are on by
  default and a subtly-wrong reimplementation would silently write wrong
  labels into production tables).
- **Paste/point me at the actual source** of `compute_combined_features`,
  `train_random_forest`, and `predict_top_classes` so they can be ported
  faithfully into `eyewire2_datajoint/utils/`.

## Decisions already made (do not re-ask)

- **Exploration scope**: pipeline only, fully automated. Strip all
  `plt.show()`/interactive exploration (histograms, t-SNE plots, Leiden
  clustering "Explore clusters" section) and the Appendix
  (`assert False` + neuroglancer link spawning for manual QC). No saved
  diagnostic plots either — just load → features → train → predict → save →
  DB write.
- **DB write step**: kept, **on by default** (no config flag gating it —
  matches original notebook behavior).
- **Script structure**: 3 separate scripts, matching the original notebooks
  1:1, each with its own YAML config (mirrors `export_cell_features.py`'s
  pattern of one script + config, but per-stage since feature lists/
  thresholds/filters genuinely differ):
  - `eyewire2_datajoint/scripts/classifier/cellclass_classifier.py` (+ config)
  - `eyewire2_datajoint/scripts/classifier/rgc_ac_classifier.py` (+ config)
  - `eyewire2_datajoint/scripts/classifier/bc_classifier.py` (+ config)
- Manual mislabel-override cell-ID lists (BC/Fragment/AC) move into each
  script's YAML config as explicit lists, following the same "config over
  hardcoding" precedent as `export_cell_features.py`.

## Complete dependency audit (from the three original notebooks)

Source files read (jupytext `.py`, percent format):
- `eyewire2_datajoint/scripts/classifier/CellClass-classifier.py`
- `eyewire2_datajoint/scripts/classifier/RGC-and-AC-classifier.py`
- `eyewire2_datajoint/scripts/classifier/BC-classifier.py`

### Not needed for labels — drop entirely

- `embedding.plot_embedding` + all `openTSNE`/`scanpy` t-SNE and Leiden
  clustering code — `tsne_d0`/`tsne_d1`/`leiden_*` columns never feed the
  classifier or the DB write.
- `dataframe.get_feature_columns` / `dataframe.summarize_features` — only
  used to print available columns.
- `classifier.plot_feature_importance`, `classifier.plot_confusion_matrix` —
  plots only.
- `outliers`, `visualization` modules — imported in all three files, never
  actually called.
- `labeling` module — imported but never called in these three (it *was*
  used in the old fetch-cell-features notebook; already handled in
  `export_cell_features.py`, which deliberately drops the labeling step).
- The "Appendix" / neuroglancer `spawn_link` sections — manual visual QC,
  gated behind `assert False` in the source anyway.

### Needed for labels, plain pandas/numpy — no missing source needed

- Manual mislabel-override lists (BC/Fragment/AC cell IDs) and the
  `valid_status`/`valid_cellclass`/`valid_celltype`/`invalid_bcs` boolean-mask
  logic (all inline pandas/numpy in the notebooks already).
- `compute_weights()` in CellClass-classifier — already inline, not from the
  missing package.
- The per-class probability column repackaging loop
  (`cellclass_{y_class}_prob`) at the end of CellClass-classifier.

### Needed for labels, requires the missing package (see blocker above)

- `combine_features.compute_combined_features`
- `classifier.train_random_forest`
- `classifier.predict_top_classes`

## Per-script pipeline shape (once the blocker is resolved)

All three follow the same skeleton, matching `export_cell_features.py`'s
`load_config` → `connect`/`load` → `build_dataframe`/transform → `save` →
(here) `write_to_db` structure:

### 1. `cellclass_classifier.py`
Reads `all_cells` + `all_bcs` pickles (outputs of `export_cell_features.py`) →
merges, dedupes → applies mislabel overrides (from config) → computes
`invalid_bcs`/`valid_status`/`valid_cellclass`/`valid_celltype` → computes
`fda_weight` via `compute_weights` → builds features via
`compute_combined_features` (polar_dens_id, basis sizes, log-scale vars,
add-features — all from config) → trains RF via `train_random_forest` →
predicts via `predict_top_classes` → writes `cellclass_pred*` + per-class
prob columns → saves `data/all_neurons/df_all_neurons_{timestamp}.pickle` (+
feature-names CSV) → writes to `CellClassClassifier`/`CellClass` in
morph_schema (schema_name `ageuler_eyewire_ii_morph_v2`, matching
`export_cell_features.py`'s `connect()` for `schema: morph`).

### 2. `rgc_ac_classifier.py`
Reads latest `data/all_neurons` pickle → drops embedding columns → filters to
AC/RGC candidates (`cellclass_AC_or_RGC_prob` threshold logic, from config) →
applies mislabel overrides → builds features via `compute_combined_features`
(different polar_dens_id=2, different basis sizes/add-features, includes
bimodality-coefficient features `z_bc`/`z_skew`/`z_kurt`/`t_bc`/etc. — this
part uses `bimodality_coefficient_pdf`, also from the missing package, add to
blocker list if not already covered by `combine_features`) → trains RF on
`celltype` (with `ignore_types` for ultra-rare types, from config) →
predicts → saves `data/rgcs_and_acs/df_rgcs_and_acs_{timestamp}.pickle` (+
feature-names CSV) → writes to `CellTypeClassifier`/`CellType` in
morph_schema.

### 3. `bc_classifier.py`
Reads latest `data/all_neurons` pickle → drops embedding columns → filters to
BC candidates (`cellclass_BC_prob` threshold + `ribbon_ipl_count > 35`, from
config) → applies mislabel overrides → computes KDE-based `fda_weight` per
IPL depth (plain scipy `gaussian_kde`, no missing package) → builds features
via `compute_combined_features` (polar_dens_id=4, z-only basis) → trains RF on
`celltype` → predicts → saves `data/bcs/df_bcs_{timestamp}.pickle` (+
feature-names CSV) → writes to `CellTypeClassifier`/`CellType` in **bc_schema**
(schema `ageuler_eyewire_ii_morph_bcs` — this one writes to the bc_schema
connection, matching `export_cell_features.py`'s `connect()` for `schema: bc`).

## Additional note spotted while reading RGC-and-AC-classifier.py

It also imports `bimodality_coefficient_pdf` from
`eyewire2_morphological_clustering.utils.features` — another function that
needs the same resolution as the blocker above (dependency vs. port). Flag
this alongside `compute_combined_features`/`train_random_forest`/
`predict_top_classes` when resolving the blocker.

## Config shape sketch (per script, follow export_cell_features.py precedent)

```yaml
input:
  dir: data/all_cells       # or data/all_bcs, data/all_neurons depending on stage
  # + second dir for cellclass_classifier.py's merge step

mislabel_overrides:
  BC: [720575940545827589, ...]
  Fragment: [720575940545808389, ...]
  AC: []   # bc_classifier.py only

filters:
  # per-script threshold logic (e.g. hull_shape_idx_thresh, is_BC_pred_high_conf
  # threshold, polar_dens_id used for filtering/features, ignore_types list)

features:
  polar_dens_id: 1           # or 2, or 4 depending on script
  log_scale_vars: [...]
  add_features: [...]
  basis_sizes: {...}
  clip_range_pc: [-20, 20]
  clip_range_scalar: [-20, 20]

classifier:
  target_col: cellclass      # or celltype
  max_depth: 8
  test_size: 0.2
  val_size: 0.2
  random_state: 100

output:
  dir: data/all_neurons      # or data/rgcs_and_acs, data/bcs
  filename_template: "df_all_neurons_{timestamp}.pickle"

db_write:
  schema: morph              # or bc, for bc_classifier.py
  classifier_table: CellClassClassifier   # or CellTypeClassifier
  label_table: CellClass                  # or CellType
```
