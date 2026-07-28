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

Usage:
    uv run eyewire2_datajoint/scripts/5_apply_human_labels/apply_human_labels.py --config eyewire2_datajoint/scripts/5_apply_human_labels/apply_human_labels_config.yaml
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

        clusters[name] = {
            'is_new_type': bool(spec.get('is_new_type', False)),
            'celltype': spec.get('celltype'),
            'cellclass': spec.get('cellclass'),
            'ids': ids,
        }
        logger.info(
            f"  {name}: {len(ids)} cell(s), celltype={clusters[name]['celltype']!r}, "
            f"cellclass={clusters[name]['cellclass']!r}, is_new_type={clusters[name]['is_new_type']}"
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


def apply_cluster(df_main, matched_rows, cluster_name, value, target_col, mode, placeholder_values):
    """Write `value` into `target_col` for `matched_rows`. In `fill` mode, raises if any
    matched row already holds a non-placeholder value in `target_col`. Returns the number
    of rows written."""
    if value is None or not matched_rows:
        return 0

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

    df_main.loc[matched_rows, target_col] = value
    return len(matched_rows)


def apply_clusters(df_main, row_cell, clusters, celltype_target, cellclass_target,
                    mode, placeholder_values, note_col=None):
    """Match every cluster's ids to spreadsheet rows and write celltype/cellclass (and,
    if configured, a per-row note recording which cluster labeled it)."""
    written = {celltype_target: 0, cellclass_target: 0}
    for name, spec in clusters.items():
        matched_rows = match_cluster_rows(row_cell, spec['ids'], name)
        if not matched_rows:
            logger.warning(f"Cluster {name!r}: no ids matched a spreadsheet row -- nothing written")
            continue

        for target_col, value in (
            (celltype_target, spec['celltype']),
            (cellclass_target, spec['cellclass']),
        ):
            n = apply_cluster(df_main, matched_rows, name, value, target_col, mode, placeholder_values)
            written[target_col] += n
            logger.info(f"Cluster {name!r}: wrote {n} row(s) into {target_col!r}")

        if note_col:
            df_main.loc[matched_rows, note_col] = name

    return written


def main(config_path, mode=None, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")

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
    placeholder_values = {
        str(v).strip().casefold() for v in lbl_cfg.get('placeholder_values', DEFAULT_PLACEHOLDER_VALUES)
    }

    file_path, df_main = load_spreadsheet(cfg)
    clusters = load_clusters(cfg)

    check_new_types(df_main, clusters, celltype_col)

    row_cell = spsh_utils.build_row_cell_mapping(
        df_main, tabs.SpreadsheetCell, spsh_id=spsh_id, ds=ds, expect_nuc=expect_nuc, row_col=row_col)

    if mode == 'new':
        celltype_target = f'NEW {celltype_col} (human)'
        cellclass_target = f'NEW {cellclass_col} (human)'
        df_main[celltype_target] = df_main[celltype_col].copy()
        df_main[cellclass_target] = df_main[cellclass_col].copy()
    else:
        celltype_target = celltype_col
        cellclass_target = cellclass_col

    apply_clusters(
        df_main, row_cell, clusters, celltype_target, cellclass_target,
        mode, placeholder_values, note_col=lbl_cfg.get('note_col'),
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
    main(args.config, mode=args.mode, verbose=args.verbose, log_file=args.log_file)
