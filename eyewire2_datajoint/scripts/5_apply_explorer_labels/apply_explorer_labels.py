"""
Write an eyewire2-explorer human-labeling session back into the master
Eyewire II spreadsheet, next to the existing "NEW ... (machine)" columns.

eyewire2-explorer's Labeling tab lets an expert assign/clear Cell Type,
Cell Class, and per-cluster approval directly on a precomputed embedding
(DataStore.assign_label() / set_cluster_approval()), then export the rows
actually touched via DataStore.export_labels() to a small CSV keyed by
`cell` ({cell, celltype, cellclass, cluster_approval}).

This script reuses update_spreadsheet.py's row<->cell matching
(spreadsheet.build_row_cell_mapping) and column-sync helper
(spreadsheet.sync_column_from_lookup) to write those decisions into
"NEW ... (human)" columns -- parallel to the "NEW ... (machine)" columns
update_spreadsheet.py already writes -- so a proofreader reviews both side by
side before manually promoting into the authoritative "Cell Type"/
"Cell Class" columns. This deliberately does NOT overwrite those columns
directly, and does NOT touch the DataJoint DB -- there is no manual-label
table in the current schema, and adding one (with proper author/timestamp
provenance) is separate, real work rather than something to bolt on here.

Usage:
    uv run eyewire2_datajoint/scripts/5_apply_explorer_labels/apply_explorer_labels.py --config eyewire2_datajoint/scripts/5_apply_explorer_labels/apply_explorer_labels_config.yaml
"""

import argparse
import logging

import pandas as pd

from eyewire2_datajoint.utils import spreadsheet as spsh_utils
from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.io import load_config
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)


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


def load_labels(cfg):
    """Load eyewire2-explorer's DataStore.export_labels() CSV, indexed by cell id."""
    lbl_cfg = cfg['labels']
    path = lbl_cfg['input_path']
    logger.info(f"Loading human labels from {path}")
    df = pd.read_csv(path, dtype=str)
    cell_col = lbl_cfg.get('cell_col', 'cell')
    if cell_col not in df.columns:
        raise ValueError(f"Labels file {path!r} has no {cell_col!r} column. Available: {list(df.columns)}")
    df = df.set_index(cell_col)
    df.index = df.index.astype(str)
    logger.info(f"Loaded {len(df)} labeled row(s)")
    return df


def load_session_note(cfg):
    """Build a single provenance note from eyewire2-explorer's
    DataStore.export_history() CSV, if configured. The audit trail logs one
    row per *action* (a batch of cell indices), not per cell, so there's no
    per-cell timestamp to recover here -- this is a coarse "labeled during
    this session" marker, not full per-decision provenance."""
    lbl_cfg = cfg['labels']
    path = lbl_cfg.get('audit_trail_path')
    if not path:
        return None
    logger.info(f"Loading audit trail from {path}")
    history = pd.read_csv(path)
    if history.empty:
        return None
    first, last = history.iloc[0], history.iloc[-1]
    return f"{len(history)} action(s), {first['timestamp']} -> {last['timestamp']}"


def apply_labels(df_main, row_cell, df_labels, columns, note_col=None, note=None):
    """Write each labels-CSV column into its configured spreadsheet column,
    for rows that matched a cell. Returns the number of rows written per column."""
    row_to_cell_str = {i: str(c) for i, c in row_cell.items()}
    written = {}
    for label_col, spsh_col in columns.items():
        if label_col not in df_labels.columns:
            logger.warning(f"Labels file has no column {label_col!r} -- skipping {spsh_col!r}")
            continue
        lookup = df_labels[label_col].replace('', pd.NA).dropna()
        n = spsh_utils.sync_column_from_lookup(df_main, row_to_cell_str, lookup, spsh_col)
        logger.info(f"{spsh_col}: wrote {n} row(s)")
        written[spsh_col] = n

    if note_col and note:
        labeled_rows = [i for i, cell in row_to_cell_str.items() if cell in df_labels.index]
        df_main.loc[labeled_rows, note_col] = note
        logger.info(f"{note_col}: wrote {len(labeled_rows)} row(s)")
        written[note_col] = len(labeled_rows)

    return written


def main(config_path, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")

    tabs = connect(cfg)
    ds = cfg['dataset']['ds']
    spsh_id = cfg['dataset']['spsh_id']
    expect_nuc = cfg['dataset'].get('expect_nuc', True)
    row_col = cfg['spreadsheet'].get('row_col', 'Index')

    file_path, df_main = load_spreadsheet(cfg)
    df_labels = load_labels(cfg)
    note = load_session_note(cfg)

    row_cell = spsh_utils.build_row_cell_mapping(
        df_main, tabs.SpreadsheetCell, spsh_id=spsh_id, ds=ds, expect_nuc=expect_nuc, row_col=row_col)

    lbl_cfg = cfg['labels']
    apply_labels(
        df_main, row_cell, df_labels, lbl_cfg['columns'],
        note_col=lbl_cfg.get('note_col'), note=note,
    )

    out_path = str(file_path).replace('.csv', ' with_human_labels.csv')
    df_main.to_csv(out_path, index=False)
    logger.info(f"Saved: {out_path}")
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Write an eyewire2-explorer human-labeling session back into the master spreadsheet.')
    parser.add_argument(
        '--config',
        required=True,
        help='Path to apply_explorer_labels config YAML file.',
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
    main(args.config, verbose=args.verbose, log_file=args.log_file)
