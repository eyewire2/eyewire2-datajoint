# Scripts

Run in order — each stage reads the previous stage's pickle output from `data/`:

```bash
uv run eyewire2_datajoint/scripts/1_export_features/export_cell_features.py --config eyewire2_datajoint/scripts/1_export_features/export_cell_features_morph.yaml
uv run eyewire2_datajoint/scripts/1_export_features/export_cell_features.py --config eyewire2_datajoint/scripts/1_export_features/export_cell_features_bc.yaml

uv run eyewire2_datajoint/scripts/2_cellclass_classifier/cellclass_classifier.py --config eyewire2_datajoint/scripts/2_cellclass_classifier/cellclass_classifier_config.yaml

uv run eyewire2_datajoint/scripts/3_celltype_classifier/celltype_classifier.py --config eyewire2_datajoint/scripts/3_celltype_classifier/rgc_ac_classifier_config.yaml
uv run eyewire2_datajoint/scripts/3_celltype_classifier/celltype_classifier.py --config eyewire2_datajoint/scripts/3_celltype_classifier/bc_classifier_config.yaml
```

`export_cell_features.py` must run for both `morph` and `bc` before `cellclass_classifier.py`. `celltype_classifier.py` reads `cellclass_classifier.py`'s output and is run twice — once per config (`rgc_ac_classifier_config.yaml`, `bc_classifier_config.yaml`) — independently of each other.

## Flags

- `--config PATH` — required-ish; each script defaults to its own config file in the same directory if omitted.
- `--data-dir PATH` — override the base data directory for this run. Every `dir:` path in the config (`all_cells`, `all_neurons`, `bcs`, ...) resolves as a subfolder of this. Default: the repo-root `data/` folder, regardless of your current working directory.
- `--no-save` — skip writing the output pickle (and feature-names CSV, for the classifier scripts). All four scripts have this.
- `--no-db-write` — skip writing predictions to the database. Only on `cellclass_classifier.py` and `celltype_classifier.py` (`export_cell_features.py` doesn't write to the DB).
- `--verbose` — DEBUG-level logging (config dump, per-join/per-step details, class lists, etc.) instead of the INFO-level default.
- `--log-file PATH` — also write logs to this file, in addition to the console.

Combine `--no-save --no-db-write` for a full dry run: it still runs feature engineering and training (so you get the same accuracy/timing output), it just skips both write steps at the end.

## Config files

Each script takes a YAML config (see the existing ones per stage for the full set of keys). To point a script at a different config — a different dataset, different feature/threshold settings, a different output location — copy one of the existing `*_config.yaml` / `*_morph.yaml` / `*_bc.yaml` files and pass it via `--config`.

## Output

Pickles land under `data/<subfolder>/` (repo root), one timestamped file per run:

```
data/all_cells/df_all_cells_{timestamp}.pickle
data/all_bcs/df_all_bcs_{timestamp}.pickle
data/all_neurons/df_all_neurons_{timestamp}.pickle
data/rgcs_and_acs/df_rgcs_and_acs_{timestamp}.pickle
data/bcs/df_bcs_{timestamp}.pickle
```

The classifier scripts always load the *latest* `.pickle` in their input directory — no need to point at a specific file.

## Database writes

`cellclass_classifier.py` and `celltype_classifier.py` write predictions to the DataJoint database (`CellClassClassifier`/`CellClass` or `CellTypeClassifier`/`CellType`) every time they run unless `--no-db-write` is passed.

## Logging

All scripts log to the console via Python's `logging` module (INFO by default, `--verbose` for DEBUG). Pass `--log-file PATH` to also persist that run's log to a file — nothing is written to disk otherwise. There's no automatic log directory; point `--log-file` wherever you want (e.g. `data/logs/cellclass_$(date +%F_%H%M).log`).
