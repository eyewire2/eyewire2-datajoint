"""
Update the Latest SegID/NucID and Soma/Nuc SupervoxID columns of a main spreadsheet from its
Soma/Nuc coordinates. Decoupled from the database and from update_spreadsheet.py.

Every coord is looked up freshly: the supervoxel at the coord is read from the current
segmentation, then its latest root from the chunkedgraph (see utils/seg_id_from_coord.py).
No previously stored supervoxel is reused -- a redraw can orphan one so it points nowhere,
while the coord stays valid.

    Soma Coords -> Soma SupervoxID, Latest SegID
    Nuc Coords  -> Nuc SupervoxID,  Latest NucID

- Latest SegID/NucID are overwritten with the fresh root. Rows without a coord, or whose
  coord failed to resolve, keep their old value (failing coords are listed in the log).
- Missing SupervoxIDs are filled in. Existing ones that differ from the fresh lookup are, by
  default, left untouched and reported in a warning (unless --inplace, see below) -- this
  usually means the stored supervoxel is stale.

By default, results are written into separate "NEW ..." columns, leaving the original
columns untouched for manual review. Pass --inplace to overwrite the original columns
instead (including mismatching SupervoxIDs).

Reads the `spreadsheet` section (and `update.inplace`) of the same config files as
update_spreadsheet.py (update_all_cells.yaml, update_all_bcs.yaml, ...); the rest, e.g. the
database connection, is ignored. Columns the sheet doesn't have (e.g. Nuc Coords in the BC
sheet) are skipped.

Writes a single output CSV with a "with_ids" suffix, plus a per-column report CSV (same name
with a "report" suffix instead) recording how many entries were added (blank -> a value) vs.
changed (a value -> a different value).

Run as a script:

    uv run eyewire2_datajoint/scripts/0_update_spreadsheet/update_seg_ids_from_coords.py --config eyewire2_datajoint/scripts/0_update_spreadsheet/update_all_cells.yaml --verbose --inplace
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from eyewire2_datajoint.utils import seg_id_from_coord as sic
from eyewire2_datajoint.utils import spreadsheet as spsh_utils
from eyewire2_datajoint.utils.io import load_config
from eyewire2_datajoint.utils.script_logging import setup_logging


logger = logging.getLogger(__name__)

# (coord column, supervoxel ID column, latest ID column) of the sheet.
COORD_COLUMNS = (
    ('Nuc Coords', 'Nuc SupervoxID', 'Latest NucID'),
    ('Soma Coords', 'Soma SupervoxID', 'Latest SegID'),
)


def update_ids(df_main, results, row_voxels, overwrite_mismatches=False):
    """Write the lookup `results` into the "NEW ..." SupervoxID and Latest ID columns.
    `row_voxels` maps each coord column to its {row: (x, y, z)}."""
    sv_at = sic.lookup_series(results, 'super_vox_id')
    seg_at = sic.lookup_series(results, 'seg_id')

    for coord_col, sv_col, latest_col in COORD_COLUMNS:
        if coord_col not in row_voxels:
            continue
        row_to_voxel = row_voxels[coord_col]

        n_filled, n_overwritten, n_mismatched = spsh_utils.fill_missing_from_lookup(
            df_main, row_to_voxel, sv_at, f'NEW {sv_col}',
            existing_col=sv_col, warn_label=sv_col,
            overwrite_mismatches=overwrite_mismatches,
        )
        logger.info(f"{sv_col}: filled {n_filled}, overwritten {n_overwritten}, "
                    f"mismatched (left unchanged) {n_mismatched}")

        new_col = f'NEW {latest_col}'
        df_main[new_col] = df_main[latest_col].copy() if latest_col in df_main.columns else pd.NA
        n, _touched = spsh_utils.sync_column_from_lookup(df_main, row_to_voxel, seg_at, new_col, clear_missing=False)
        logger.info(f"{new_col}: wrote {n} rows")

    return df_main


def build_report(df_main):
    """Per-column report of how many entries were added (blank -> a value) vs. changed (a
    value -> a different value), comparing each base column to its NEW counterpart."""
    rows = []
    for _coord_col, sv_col, latest_col in COORD_COLUMNS:
        for base_col in (sv_col, latest_col):
            if f'NEW {base_col}' not in df_main.columns:
                continue
            before = df_main[base_col] if base_col in df_main.columns else pd.Series(pd.NA, index=df_main.index)
            n_added, n_changed = spsh_utils.diff_counts(before, df_main[f'NEW {base_col}'])
            rows.append({'column': base_col, 'n_added': n_added, 'n_changed': n_changed})
            logger.info(f"{base_col}: {n_added} added, {n_changed} changed")
    return pd.DataFrame(rows, columns=['column', 'n_added', 'n_changed'])


def apply_inplace(df_main):
    """Overwrite the base columns from their NEW counterparts and drop the NEW columns."""
    for _coord_col, sv_col, latest_col in COORD_COLUMNS:
        for base_col in (sv_col, latest_col):
            if f'NEW {base_col}' in df_main.columns:
                df_main[base_col] = df_main[f'NEW {base_col}']
                df_main = df_main.drop(columns=[f'NEW {base_col}'])
    return df_main


def main(config_path, inplace=None, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")

    spsh_cfg = cfg['spreadsheet']
    ew2_main_dir = spsh_cfg.get('ew2_main_dir') or spsh_utils.resolve_ew2_main_dir(
        spsh_cfg.get('main_all_dir', 'main_all_cells'))
    filename_prefix = spsh_cfg.get('filename_prefix', spsh_utils.MAIN_PREFIX)
    if inplace is None:
        inplace = cfg.get('update', {}).get('inplace', False)

    file_path, df_main = spsh_utils.load_main(ew2_main_dir, prefix=filename_prefix)

    row_voxels = {}
    for coord_col, _sv_col, _latest_col in COORD_COLUMNS:
        if coord_col in df_main.columns:
            row_voxels[coord_col] = sic.row_to_voxel(df_main, coord_col)
        else:
            logger.info(f"Sheet has no {coord_col!r} column -- skipping it")
    coords = {c for voxels in row_voxels.values() for c in voxels.values()}

    logger.info(f"Resolving {len(coords)} coord(s) to their latest seg id")
    results = sic.resolve_seg_ids(sic.get_cloudvolume(), coords)
    sic.log_failures(results)

    df_main = update_ids(df_main, results, row_voxels, overwrite_mismatches=inplace)

    report_df = build_report(df_main)
    if inplace:
        df_main = apply_inplace(df_main)

    out_path = file_path.replace('.csv', ' with_ids.csv')
    df_main.to_csv(out_path, index=False)
    logger.info(f"Saved: {out_path}")

    report_path = out_path.replace('.csv', ' report.csv')
    report_df.to_csv(report_path, index=False)
    logger.info(f"Saved report: {report_path}")

    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Update Latest SegID/NucID and SupervoxID columns of a main spreadsheet from its coords.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'update_all_cells.yaml'),
        help='Path to update config YAML file (only its spreadsheet/update.inplace sections are used).',
    )
    parser.add_argument(
        '--inplace', action='store_true', default=None,
        help='Overwrite the existing columns (e.g. "Latest SegID") instead of creating separate "NEW ..." '
             'columns, also overwriting SupervoxIDs that differ from the fresh lookup. Overrides the '
             'config file\'s update.inplace when passed.',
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
    main(args.config, inplace=args.inplace, verbose=args.verbose, log_file=args.log_file)
