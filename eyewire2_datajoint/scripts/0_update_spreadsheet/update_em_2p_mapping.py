"""
Update "Latest SegID"/"Latest NucID" in the EM-2p-mapping spreadsheet from its Soma/Nuc
coordinates. Independent of the database.

This is a smaller sibling of update_seg_ids_from_coords.py, scoped to the EM-2p-mapping sheet
(morphologies-ew2/csv/main_em_2p_mapping/), which only has Nuc/Soma Coords, Nuc/Soma
SupervoxID, and Latest NucID/SegID columns -- no Proofread SegID/NucID, no classifier
predictions, no layer-name weights, and no SpreadsheetCell row<->cell matching.

Every Nuc/Soma coord is looked up freshly: the supervoxel at the coord is read from the
current segmentation, then its latest root from the chunkedgraph (see
utils/seg_id_from_coord.py). No previously stored supervoxel is reused -- a redraw can
orphan one so it points nowhere, while the coord stays valid. Rows without a coord, or whose
coord failed to resolve (listed in the log), keep their original Latest SegID/NucID value.

Unlike update_seg_ids_from_coords.py, there's no "NEW ..."/--inplace distinction: Latest
SegID/NucID are always overwritten directly in the output, and the SupervoxID columns are
left untouched.

Writes a single output CSV with a " with updated IDs" suffix, plus a per-column report
CSV (same name with a "report" suffix instead) recording how many entries were added
(blank -> a value) vs. changed (a value -> a different value).

Run as a script:

    uv run eyewire2_datajoint/scripts/0_update_spreadsheet/update_em_2p_mapping.py --config eyewire2_datajoint/scripts/0_update_spreadsheet/update_em_2p_mapping.yaml --verbose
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


# (coord column, latest ID column) of the sheet.
COORD_COLUMNS = (('Nuc Coords', 'Latest NucID'), ('Soma Coords', 'Latest SegID'))
LATEST_ID_COLUMNS = tuple(latest_col for _coord_col, latest_col in COORD_COLUMNS)


def update_latest_ids(df_main):
    """Resolve every Nuc/Soma coord to its latest root and write it into "NEW Latest
    NucID"/"NEW Latest SegID". Rows with no coord, or whose coord failed to resolve, keep
    their original value."""
    logger.info("Updating latest seg/nuc ids from coords")

    row_voxels = {coord_col: sic.row_to_voxel(df_main, coord_col) for coord_col, _ in COORD_COLUMNS}
    coords = {c for voxels in row_voxels.values() for c in voxels.values()}

    logger.info(f"Resolving {len(coords)} coord(s) to their latest seg id")
    results = sic.resolve_seg_ids(sic.get_cloudvolume(), coords)
    sic.log_failures(results)
    seg_at = sic.lookup_series(results, 'seg_id')

    for coord_col, latest_col in COORD_COLUMNS:
        new_col = f'NEW {latest_col}'
        df_main[new_col] = df_main[latest_col].copy() if latest_col in df_main.columns else pd.NA
        n, _touched = spsh_utils.sync_column_from_lookup(
            df_main, row_voxels[coord_col], seg_at, new_col, clear_missing=False)
        logger.info(f"{new_col}: wrote {n} rows")

    return df_main


def build_report(df_main):
    """Build a per-column report of how many entries were added (blank -> a value) vs.
    changed (a value -> a different value), comparing each Latest column to its NEW
    counterpart. Must run before collapse_and_cleanup, which drops the NEW columns
    this reads."""
    logger.info("Building update report")

    rows = []
    for base_col in LATEST_ID_COLUMNS:
        n_added, n_changed = spsh_utils.diff_counts(df_main[base_col], df_main[f'NEW {base_col}'])
        rows.append({'column': base_col, 'n_added': n_added, 'n_changed': n_changed})

    report_df = pd.DataFrame(rows, columns=['column', 'n_added', 'n_changed'])
    for _, r in report_df.iterrows():
        logger.info(f"{r['column']}: {r['n_added']} added, {r['n_changed']} changed")
    return report_df


def collapse_and_cleanup(df_main):
    """Overwrite Latest SegID/NucID from their NEW counterparts and drop the NEW columns --
    the output CSV keeps the sheet's original columns, with Latest SegID/NucID updated
    in place."""
    for base_col in LATEST_ID_COLUMNS:
        df_main[base_col] = df_main[f'NEW {base_col}']
        df_main = df_main.drop(columns=[f'NEW {base_col}'])
    return df_main


def main(config_path, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")

    spsh_cfg = cfg['spreadsheet']
    ew2_main_dir = spsh_cfg.get('ew2_main_dir') or spsh_utils.resolve_ew2_main_dir(
        spsh_cfg.get('main_all_dir', 'main_em_2p_mapping'))
    filename_prefix = spsh_cfg['filename_prefix']

    file_path, df_main = spsh_utils.load_main(ew2_main_dir, prefix=filename_prefix)

    df_main = update_latest_ids(df_main)

    report_df = build_report(df_main)
    df_main = collapse_and_cleanup(df_main)

    out_path = file_path.replace('.csv', ' with updated IDs.csv')
    df_main.to_csv(out_path, index=False)
    logger.info(f"Saved: {out_path}")

    report_path = out_path.replace('.csv', ' report.csv')
    report_df.to_csv(report_path, index=False)
    logger.info(f"Saved report: {report_path}")

    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Update Latest SegID/NucID in the EM-2p-mapping spreadsheet from its Soma/Nuc coords.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'update_em_2p_mapping.yaml'),
        help='Path to update config YAML file.',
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
