"""
Update "Latest SegID"/"Latest NucID" in the EM-2p-mapping spreadsheet from the current
DataJoint database state.

This is a smaller sibling of update_spreadsheet.py, scoped to the EM-2p-mapping sheet
(morphologies-ew2/csv/main_em_2p_mapping/), which only has Nuc/Soma Coords, Nuc/Soma
SupervoxID, and Latest NucID/SegID columns -- no Proofread SegID/NucID, no classifier
predictions, no layer-name weights, and no SpreadsheetCell row<->cell matching.

Pipeline (same underlying logic as update_spreadsheet.py's steps 2-4, minus the
CellCoord backfill, which needs a row<->cell match this sheet doesn't have):
    1. Reformat Nuc/Soma Coords (no backfill of missing values -- there's no
       CellCoord-lineage source to backfill them from without a row<->cell match).
    2. Resolve Nuc/Soma SupervoxID from the current segmentation at the recorded voxel
       coordinates, for rows where it's missing. Existing values are left untouched
       (mismatches are logged as warnings, not overwritten).
    3. Update Latest SegID/NucID from the current lineage root (SupervoxelLineage.
       current_root) of the resolved Soma/Nuc supervoxel. Rows without a resolved
       supervoxel keep their original Latest SegID/NucID value.

Unlike update_spreadsheet.py, there's no "NEW ..."/--inplace distinction: Latest
SegID/NucID are always overwritten directly in the output, since that's the sheet's
only DB-derived data. Intermediate coordinate/supervoxel-ID columns used to get there
are never written out.

Writes a single output CSV with a " with updated IDs" suffix, plus a per-column report
CSV (same name with a "report" suffix instead) recording how many entries were added
(blank -> a value) vs. changed (a value -> a different value).

Run as a script:

    uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_em_2p_mapping.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_em_2p_mapping.yaml --verbose
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from eyewire2_datajoint import utils
from eyewire2_datajoint.utils import spreadsheet as spsh_utils
from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.io import load_config
from eyewire2_datajoint.utils.script_logging import setup_logging


logger = logging.getLogger(__name__)


def reformat_coords(df_main):
    """Step 1: reformat Nuc/Soma Coords into "NEW ..." columns (no backfill of missing
    values -- see module docstring)."""
    logger.info("Step 1: reformatting coordinates")

    df_main['NEW Nuc Coords'] = df_main['Nuc Coords'].apply(spsh_utils.heal_coord)
    df_main['NEW Soma Coords'] = df_main['Soma Coords'].apply(spsh_utils.heal_coord)

    return df_main


def fill_missing_supervoxels(df_main, SupervoxelFromCoord):
    """Step 2: fill missing Nuc/Soma SupervoxID from the current segmentation at the
    recorded voxel coordinates; warn (don't overwrite) on mismatches with existing
    values."""
    logger.info("Step 2: filling missing supervoxel IDs")

    # super_vox_id is a nullable int64 (NULL when a lookup failed) -- restrict to
    # non-null before fetching to pandas, else the mixed-NaN column gets coerced to
    # lossy float64 and every comparison against it below reports a false mismatch.
    df_coord2sv = (SupervoxelFromCoord() & 'super_vox_id IS NOT NULL').to_pandas()
    df_coord2sv['super_vox_id'] = df_coord2sv['super_vox_id'].astype('int64')

    for coord_col, out_prefix, sv_col in [
        ('NEW Nuc Coords', 'nuc_vox', 'Nuc SupervoxID'),
        ('NEW Soma Coords', 'soma_vox', 'Soma SupervoxID'),
    ]:
        utils.parse_coords(df_main, source_col=coord_col, out_prefix=out_prefix)
        x, y, z = f'{out_prefix}_x', f'{out_prefix}_y', f'{out_prefix}_z'

        has_coord = (df_main[x] != -1) & (df_main[y] != -1) & (df_main[z] != -1)
        row_to_voxel = {
            i: (row[x], row[y], row[z])
            for i, row in df_main.loc[has_coord, [x, y, z]].iterrows()
        }

        n_filled, n_overwritten, n_mismatched = spsh_utils.fill_missing_from_lookup(
            df_main, row_to_voxel, df_coord2sv['super_vox_id'], f'NEW {sv_col}',
            existing_col=sv_col, warn_label=sv_col,
        )
        logger.info(f"{sv_col}: filled {n_filled}, overwritten {n_overwritten}, "
                    f"mismatched (left unchanged) {n_mismatched}")

    return df_main


def update_latest_ids(df_main, SupervoxelLineage):
    """Step 3: update "NEW Latest SegID"/"NEW Latest NucID" from the current lineage
    root of the resolved Soma/Nuc supervoxel. Rows with no resolved supervoxel keep
    their original Latest SegID/NucID value."""
    logger.info("Step 3: updating latest seg/nuc ids from supervoxel lineage")

    # super_vox_id is SupervoxelLineage's primary key and current_root is a required
    # (non-nullable) attribute, so this fetch can't hit the nullable-int float64
    # coercion that Step 2 has to guard against.
    df_lineage = SupervoxelLineage().to_pandas()
    df_lineage.index = df_lineage.index.astype(str)
    current_root = df_lineage['current_root'].astype(str)

    for sv_col, latest_col in [
        ('NEW Soma SupervoxID', 'Latest SegID'),
        ('NEW Nuc SupervoxID', 'Latest NucID'),
    ]:
        new_col = f'NEW {latest_col}'
        df_main[new_col] = df_main[latest_col].copy() if latest_col in df_main.columns else pd.NA

        row_to_sv = {
            i: str(v) for i, v in df_main[sv_col].items()
            if pd.notna(v) and str(v).strip() not in ('', 'nan', 'None')
        }
        n, _touched = spsh_utils.sync_column_from_lookup(df_main, row_to_sv, current_root, new_col, clear_missing=False)
        logger.info(f"{new_col}: wrote {n} rows")

    return df_main


LATEST_ID_COLUMNS = ('Latest SegID', 'Latest NucID')
# Intermediate columns used only to resolve the lineage lookup -- never written to the
# output CSV.
INTERMEDIATE_COLUMNS = ('NEW Nuc Coords', 'NEW Soma Coords', 'NEW Nuc SupervoxID', 'NEW Soma SupervoxID')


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
    """Overwrite Latest SegID/NucID from their NEW counterparts, and drop every
    intermediate column -- the output CSV keeps the sheet's original columns, with
    Latest SegID/NucID updated in place."""
    for base_col in LATEST_ID_COLUMNS:
        df_main[base_col] = df_main[f'NEW {base_col}']
        df_main = df_main.drop(columns=[f'NEW {base_col}'])

    df_main = df_main.drop(columns=[c for c in INTERMEDIATE_COLUMNS if c in df_main.columns])
    return df_main


def main(config_path, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")
    tabs = connect(cfg)

    spsh_cfg = cfg['spreadsheet']
    ew2_main_dir = spsh_cfg.get('ew2_main_dir') or spsh_utils.resolve_ew2_main_dir(
        spsh_cfg.get('main_all_dir', 'main_em_2p_mapping'))
    filename_prefix = spsh_cfg['filename_prefix']

    file_path, df_main = spsh_utils.load_main(ew2_main_dir, prefix=filename_prefix)

    df_main = reformat_coords(df_main)
    df_main = fill_missing_supervoxels(df_main, tabs.SupervoxelFromCoord)
    df_main = update_latest_ids(df_main, tabs.SupervoxelLineage)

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
        description='Update Latest SegID/NucID in the EM-2p-mapping spreadsheet from the current database state.')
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
