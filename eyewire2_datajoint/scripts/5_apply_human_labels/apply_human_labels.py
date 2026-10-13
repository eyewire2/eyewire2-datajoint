"""
Apply hand-curated cell-type/cell-class labels, grouped by cluster, into the master
Eyewire II spreadsheet.

Unlike apply_explorer_labels.py -- which replays an eyewire2-explorer Labeling-tab
session (DataStore.export_labels() CSV, one row per cell) -- this script's source of
truth is a hand-written YAML file (see new_cell_type_labels.yaml) that groups segment
IDs into named clusters, each assigned a single celltype/cellclass:

    cluster_0:
      is_new_type: true
      celltype: 'm1:3'
      cellclass: 'AC'
      ids: (720575940546393349, ...)

`is_new_type: true` asserts that this celltype is not yet in use anywhere in the
spreadsheet's authoritative "Cell Type" column -- if it already appears there, main()
raises rather than silently applying a label that contradicts the "new type" claim.

A cluster can instead *remove* wrong labels: with `remove_label: true`, `celltype` names the
(wrong) label to clear and `cellclass` is ignored. For each id, "Cell Type" is blanked only if
its current value equals `celltype` (rows holding something else are skipped with a warning, so a
stale list can't wipe a label that has since been corrected). Cell Class and Cell Typer Name are
left untouched. Not allowed in mode "fill" (which by definition never overwrites real labels).

    cluster_remove_H22:
      remove_label: true
      celltype: 'H22'
      ids: (720575940546393349, ...)

Three write modes (--mode, or config's labels.mode):
  - "new":     write into "NEW Cell Type (human)"/"NEW Cell Class (human)", each
               initialized as a full copy of the base "Cell Type"/"Cell Class" column,
               then overwritten for matched rows. Default; leaves the authoritative
               columns untouched for manual review/promotion.
  - "fill":    write directly into "Cell Type"/"Cell Class", but raise if a matched
               row's current value isn't blank or a placeholder (labels.placeholder_values)
               -- a matched row with a real existing label would otherwise be silently
               clobbered.
  - "inplace": write directly into "Cell Type"/"Cell Class", unconditionally.

Whenever a row's celltype value actually changes -- i.e. differs from what was already
there, blank/NaN treated as equal to '' -- its "Cell Typer Name" is updated too: blank ->
set to `labels.typer_name` (e.g. "JO"); non-blank -> appended as "existing, JO", unless
"JO" is already one of the comma-separated entries. Rewriting the same value is not a
change and leaves "Cell Typer Name" untouched. In "new" mode this goes into a
"NEW Cell Typer Name" column (also a full copy of the base column), placed immediately
to the left of "NEW Cell Type (human)" -- so it's only touched when "NEW Cell Type"
ends up differing from the base "Cell Type" it was initialized from.

Usage:
    uv run eyewire2_datajoint/scripts/5_apply_human_labels/apply_human_labels.py --config eyewire2_datajoint/scripts/5_apply_human_labels/apply_human_labels_config.yaml
    uv run eyewire2_datajoint/scripts/5_apply_human_labels/apply_human_labels.py --config eyewire2_datajoint/scripts/5_apply_human_labels/apply_human_labels_config.yaml --labels ../eyewire2-morphological-clustering/notebooks/manuscripts_other/new_human_labels/2026-07-29.yaml --verbose
    uv run eyewire2_datajoint/scripts/5_apply_human_labels/apply_human_labels.py --config eyewire2_datajoint/scripts/5_apply_human_labels/apply_human_labels_config_bc.yaml --labels eyewire2_datajoint/scripts/5_apply_human_labels/new_cell_class_labels.yaml --verbose

"""

import argparse
import ast
import logging

import pandas as pd

from eyewire2_datajoint.utils import spreadsheet as spsh_utils
from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.io import load_config
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_PLACEHOLDER_VALUES = ('', 'nan', 'none', 'unknown', 'other', 'new-other')


def load_spreadsheet(cfg):
    """Load either a prior script's output CSV (e.g. update_spreadsheet.py's
    " with_updates.csv") if `spreadsheet.input_csv` is set, else the raw
    master spreadsheet."""
    spsh_cfg = cfg['spreadsheet']
    input_csv = spsh_cfg.get('input_csv')
    if input_csv:
        logger.info(f"Loading {input_csv}")
        return input_csv, pd.read_csv(input_csv, dtype=str)
    ew2_main_dir = spsh_cfg.get('ew2_main_dir') or spsh_utils.resolve_ew2_main_dir(
        spsh_cfg.get('main_all_dir', 'main_all_cells'))
    return spsh_utils.load_main(
        ew2_main_dir,
        prefix=spsh_cfg.get('filename_prefix', spsh_utils.MAIN_PREFIX),
    )


def parse_ids(raw_ids):
    """Parse a cluster's `ids` field -- a Python tuple literal string, e.g.
    "(720575940546393349, 720575940546872051)" -- into a tuple of str segment ids."""
    if isinstance(raw_ids, (list, tuple)):
        ids = raw_ids
    else:
        ids = ast.literal_eval(str(raw_ids))
    return tuple(str(i) for i in ids)


def load_clusters(cfg):
    """Load the hand-curated cluster label config (see new_cell_type_labels.yaml): a
    mapping of cluster name -> {is_new_type, celltype, cellclass, ids}."""
    path = cfg['labels']['input_path']
    logger.info(f"Loading cluster labels from {path}")
    raw = load_config(path)

    clusters = {}
    for name, spec in raw.items():
        try:
            ids = parse_ids(spec['ids'])
        except (ValueError, SyntaxError) as e:
            raise ValueError(f"Cluster {name!r} has malformed `ids`: {spec.get('ids')!r}") from e
        if not ids:
            raise ValueError(f"Cluster {name!r} has no ids")

        remove_label = bool(spec.get('remove_label', False))
        if remove_label and spec.get('is_new_type'):
            raise ValueError(f"Cluster {name!r}: remove_label and is_new_type are mutually exclusive")
        if remove_label and not spec.get('celltype'):
            raise ValueError(f"Cluster {name!r}: remove_label=true requires `celltype` (the label to remove)")

        clusters[name] = {
            'remove_label': remove_label,
            'is_new_type': bool(spec.get('is_new_type', False)),
            'celltype': spec.get('celltype'),
            'cellclass': spec.get('cellclass'),
            'ids': ids,
        }
        logger.info(
            f"  {name}: {len(ids)} cell(s), celltype={clusters[name]['celltype']!r}, "
            f"cellclass={clusters[name]['cellclass']!r}, is_new_type={clusters[name]['is_new_type']}, "
            f"remove_label={remove_label}"
        )
    return clusters


def check_new_types(df_main, clusters, celltype_col):
    """For every cluster with is_new_type=True, raise if `celltype` already appears
    anywhere in the spreadsheet's authoritative celltype_col -- is_new_type asserts the
    label is not yet in use, so any existing occurrence contradicts that claim."""
    if celltype_col not in df_main.columns:
        raise ValueError(f"Spreadsheet has no {celltype_col!r} column")

    existing = df_main[celltype_col].dropna().astype(str).str.strip()
    for name, spec in clusters.items():
        if not spec['is_new_type']:
            continue
        celltype = spec['celltype']
        if not celltype:
            raise ValueError(f"Cluster {name!r} has is_new_type=true but no `celltype` set")

        match = existing[existing.str.casefold() == celltype.strip().casefold()]
        if not match.empty:
            raise ValueError(
                f"Cluster {name!r} is marked is_new_type=true, but celltype {celltype!r} already "
                f"appears in {len(match)} row(s) of {celltype_col!r} (e.g. row index "
                f"{match.index[:5].tolist()}). Either this isn't actually a new type, or "
                f"{celltype!r} collides with an existing one."
            )
        logger.info(f"Cluster {name!r}: confirmed {celltype!r} is not yet used in {celltype_col!r}")


def _is_placeholder(value, placeholder_values):
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return True
    return str(value).strip().casefold() in placeholder_values


def match_cluster_rows(row_cell, ids, cluster_name):
    """Match a cluster's cell ids to spreadsheet row labels via `row_cell` (row -> cell,
    from build_row_cell_mapping). Returns the list of matched row labels; logs a warning
    for any id with no matching row."""
    cell_to_rows = {}
    for row, cell in row_cell.items():
        cell_to_rows.setdefault(cell, []).append(row)

    matched_rows = []
    unmatched_ids = []
    for cell_id in ids:
        rows = cell_to_rows.get(cell_id)
        if not rows:
            unmatched_ids.append(cell_id)
        else:
            matched_rows.extend(rows)

    if unmatched_ids:
        logger.warning(
            f"Cluster {cluster_name!r}: {len(unmatched_ids)}/{len(ids)} id(s) did not match any "
            f"spreadsheet row: {unmatched_ids}"
        )
    return matched_rows


def _normalize_for_compare(value):
    """Blank/NaN all collapse to '' so e.g. NaN vs. '' vs. '  ' compare as equal."""
    if pd.isna(value):
        return ''
    return str(value).strip()


def apply_cluster(df_main, matched_rows, cluster_name, value, target_col, mode, placeholder_values):
    """Write `value` into `target_col` for `matched_rows`. In `fill` mode, raises if any
    matched row already holds a non-placeholder value in `target_col`. Returns the subset of
    `matched_rows` whose existing value in `target_col` actually differs from `value` (blank/NaN
    normalized to '' before comparing) -- rows that already held an equivalent value are excluded,
    since writing back the same value isn't a real change."""
    if value is None or not matched_rows:
        return []

    if mode == 'fill':
        conflicts = [
            r for r in matched_rows
            if not _is_placeholder(df_main.at[r, target_col], placeholder_values)
        ]
        if conflicts:
            existing = {r: df_main.at[r, target_col] for r in conflicts[:5]}
            raise ValueError(
                f"Cluster {cluster_name!r}: mode='fill' but {len(conflicts)} matched row(s) already "
                f"have a non-placeholder value in {target_col!r} (e.g. {existing}). Use mode='inplace' "
                f"to overwrite, or mode='new' to write into a separate column."
            )

    new_normalized = _normalize_for_compare(value)
    changed_rows = [
        r for r in matched_rows
        if _normalize_for_compare(df_main.at[r, target_col]) != new_normalized
    ]

    df_main.loc[matched_rows, target_col] = value
    return changed_rows


def remove_cluster_labels(df_main, matched_rows, cluster_name, celltype, target_col, mode):
    """Blank `target_col` for the `matched_rows` whose current value equals `celltype`; rows
    holding any other value are left alone (warned about). Returns the cleared rows."""
    if mode == 'fill':
        raise ValueError(
            f"Cluster {cluster_name!r}: remove_label=true is not allowed in mode='fill'. "
            f"Use mode='new' or 'inplace'."
        )
    expected = _normalize_for_compare(celltype)
    cleared = [r for r in matched_rows if _normalize_for_compare(df_main.at[r, target_col]) == expected]
    skipped = [r for r in matched_rows if r not in set(cleared)]
    if skipped:
        found = {r: df_main.at[r, target_col] for r in skipped[:5]}
        logger.warning(
            f"Cluster {cluster_name!r}: {len(skipped)}/{len(matched_rows)} matched row(s) do not hold "
            f"{celltype!r} in {target_col!r} -- left untouched (e.g. {found})"
        )
    df_main.loc[cleared, target_col] = None
    return cleared


def update_typer_name(df_main, matched_rows, typer_target, typer_name):
    """Record `typer_name` in `typer_target` for `matched_rows`: a blank/placeholder
    existing value is replaced outright; a non-blank one gets `typer_name` appended as
    "existing, typer_name", unless `typer_name` is already one of its comma-separated
    entries (avoids "DB, JO, JO" on reruns). Returns the number of rows actually changed."""
    n = 0
    for r in matched_rows:
        existing = df_main.at[r, typer_target]
        if _is_placeholder(existing, ('', 'nan', 'none')):
            df_main.at[r, typer_target] = typer_name
            n += 1
        elif typer_name not in (e.strip() for e in str(existing).split(',')):
            df_main.at[r, typer_target] = f"{existing}, {typer_name}"
            n += 1
    return n


def apply_clusters(df_main, row_cell, clusters, celltype_target, cellclass_target, typer_target,
                    typer_name, mode, placeholder_values, note_col=None):
    """Match every cluster's ids to spreadsheet rows and write celltype/cellclass, record
    the typer name alongside any row whose celltype value actually changed (not merely
    rewritten to the same value), and (if configured) a per-row note recording which
    cluster labeled it."""
    written = {celltype_target: 0, cellclass_target: 0, typer_target: 0}
    for name, spec in clusters.items():
        matched_rows = match_cluster_rows(row_cell, spec['ids'], name)
        if not matched_rows:
            logger.warning(f"Cluster {name!r}: no ids matched a spreadsheet row -- nothing written")
            continue

        if spec['remove_label']:
            cleared = remove_cluster_labels(df_main, matched_rows, name, spec['celltype'], celltype_target, mode)
            written[celltype_target] += len(cleared)
            logger.info(f"Cluster {name!r}: removed {spec['celltype']!r} from {len(cleared)} row(s) in {celltype_target!r}")
            if note_col:
                df_main.loc[cleared, note_col] = name
            continue

        changed_celltype_rows = apply_cluster(df_main, matched_rows, name, spec['celltype'], celltype_target, mode, placeholder_values)
        written[celltype_target] += len(changed_celltype_rows)
        logger.info(f"Cluster {name!r}: wrote {len(changed_celltype_rows)} row(s) into {celltype_target!r}")

        changed_cellclass_rows = apply_cluster(df_main, matched_rows, name, spec['cellclass'], cellclass_target, mode, placeholder_values)
        written[cellclass_target] += len(changed_cellclass_rows)
        logger.info(f"Cluster {name!r}: wrote {len(changed_cellclass_rows)} row(s) into {cellclass_target!r}")

        if changed_celltype_rows:
            n_typer = update_typer_name(df_main, changed_celltype_rows, typer_target, typer_name)
            written[typer_target] += n_typer
            logger.info(f"Cluster {name!r}: recorded typer {typer_name!r} for {n_typer} row(s) in {typer_target!r}")

        if note_col:
            df_main.loc[matched_rows, note_col] = name

    return written


def main(config_path, mode=None, labels_path=None, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")

    if labels_path is not None:
        cfg['labels']['input_path'] = labels_path

    tabs = connect(cfg)
    ds = cfg['dataset']['ds']
    spsh_id = cfg['dataset']['spsh_id']
    expect_nuc = cfg['dataset'].get('expect_nuc', True)
    row_col = cfg['spreadsheet'].get('row_col', 'Index')

    lbl_cfg = cfg['labels']
    if mode is None:
        mode = lbl_cfg.get('mode', 'new')
    if mode not in ('new', 'fill', 'inplace'):
        raise ValueError(f"Unknown mode {mode!r}, expected 'new', 'fill', or 'inplace'")
    celltype_col = lbl_cfg.get('celltype_col', 'Cell Type')
    cellclass_col = lbl_cfg.get('cellclass_col', 'Cell Class')
    typer_col = lbl_cfg.get('typer_col', 'Cell Typer Name')
    typer_name = lbl_cfg.get('typer_name')
    if not typer_name or not str(typer_name).strip():
        raise ValueError("labels.typer_name must be set (e.g. your initials) to record who typed these cells")
    placeholder_values = {
        str(v).strip().casefold() for v in lbl_cfg.get('placeholder_values', DEFAULT_PLACEHOLDER_VALUES)
    }

    file_path, df_main = load_spreadsheet(cfg)
    clusters = load_clusters(cfg)

    check_new_types(df_main, clusters, celltype_col)

    row_cell = spsh_utils.build_row_cell_mapping(
        df_main, tabs.SpreadsheetCell, spsh_id=spsh_id, ds=ds, expect_nuc=expect_nuc, row_col=row_col)

    if mode == 'new':
        # Assignment order determines column order in the output CSV -- the typer-name
        # column must be created first so it lands immediately to the left of the
        # celltype column.
        typer_target = f'NEW {typer_col}'
        df_main[typer_target] = df_main[typer_col].copy()
        celltype_target = f'NEW {celltype_col} (human)'
        df_main[celltype_target] = df_main[celltype_col].copy()
        cellclass_target = f'NEW {cellclass_col} (human)'
        df_main[cellclass_target] = df_main[cellclass_col].copy()
    else:
        typer_target = typer_col
        celltype_target = celltype_col
        cellclass_target = cellclass_col

    apply_clusters(
        df_main, row_cell, clusters, celltype_target, cellclass_target, typer_target,
        typer_name, mode, placeholder_values, note_col=lbl_cfg.get('note_col'),
    )

    out_path = str(file_path).replace('.csv', ' with_human_labels.csv')
    df_main.to_csv(out_path, index=False)
    logger.info(f"Saved: {out_path}")
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Write hand-curated cluster labels (new_cell_type_labels.yaml) into the master spreadsheet.')
    parser.add_argument(
        '--config',
        required=True,
        help='Path to apply_human_labels config YAML file.',
    )
    parser.add_argument(
        '--mode',
        choices=['new', 'fill', 'inplace'],
        default=None,
        help="Write mode: 'new' writes into separate NEW ... (human) columns (default), "
             "'fill' writes into Cell Type/Cell Class directly but errors on non-placeholder "
             "existing values, 'inplace' overwrites Cell Type/Cell Class unconditionally. "
             "Overrides the config file's labels.mode when passed.",
    )
    parser.add_argument(
        '--labels',
        default=None,
        help='Path to a cluster-labels YAML (same format as new_cell_type_labels.yaml: '
             'cluster name -> {is_new_type, celltype, cellclass, ids}). Overrides the config '
             "file's labels.input_path when passed.",
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable DEBUG-level logging.',
    )
    parser.add_argument(
        '--log-file',
        default=None,
        help='Also write logs to this file, in addition to the console.',
    )
    args = parser.parse_args()
    main(args.config, mode=args.mode, labels_path=args.labels, verbose=args.verbose, log_file=args.log_file)


