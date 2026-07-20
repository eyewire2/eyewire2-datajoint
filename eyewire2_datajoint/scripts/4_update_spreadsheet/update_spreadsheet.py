"""
Update the main Eyewire II spreadsheet from the current DataJoint database state.

Works against either morph_schema (all cells) or bc_schema (all bipolar cells) --
see update_all_cells_morph.yaml / update_all_cells_bc.yaml for the config format.

Pipeline:
    1. Match each spreadsheet row to a database `cell` (via SpreadsheetCell), by seg ID,
       then nuc ID, then row index.
    2. Fill in missing Soma Coords from CellCoord candidate/lineage data. There is no
       database source for Nuc Coords, so those are only reformatted (not backfilled).
    3. Fill in missing Nuc/Soma SupervoxID by looking up the current supervoxel at the
       recorded voxel coordinates. Existing values that disagree with the database are
       left untouched and reported in a warning, not overwritten.
    4. Update "NEW Latest SegID"/"NEW Latest NucID" from the current lineage root
       (SupervoxelLineage.current_root) of the recorded Soma/Nuc supervoxel -- proofreading
       merges/splits keep changing which root id a supervoxel currently belongs to. Rows
       without a resolved supervoxel keep their original Latest SegID/NucID value.
    5. Update the "NEW Cell Type/Class (machine)" classifier prediction columns from the
       latest CellType/CellClass classifier run. `clear_missing_predictions` controls
       what happens to cells with no current prediction: leave the existing value in
       place (default) or blank it out.

Writes a single output CSV with a "with_updates" suffix.

Run as a script:

    uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_spreadsheet.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_all_cells_morph.yaml
    uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_spreadsheet.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_all_cells_bc.yaml
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from eyewire2_datajoint import utils
from eyewire2_datajoint.utils import spreadsheet as spsh_utils
from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.io import load_config
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)


def build_row_cell_mapping(df_main, SpreadsheetCell, spsh_id=1, ds=2, expect_nuc=True, row_col='Index',
                           extra_seg_cols=(), extra_nuc_cols=()):
    """Step 1: match each df_main row to a database `cell` via seg ID, then (if
    expect_nuc) nuc ID, then row index (`row_col` -- the sheet's row-identifier
    column, which varies between spreadsheets, e.g. "Index" vs "Index BC Sheet").

    `extra_seg_cols`/`extra_nuc_cols` are tried after the standard SEG_COLS_MAIN/
    NUC_COLS_MAIN columns within their tier -- pass e.g. ("NEW Latest SegID",) on a
    second matching pass (after fill_update_latest_ids) to also match rows whose
    original Latest SegID/NucID was blank or stale but has since been resolved via
    the Soma/Nuc SupervoxID -> SupervoxelLineage chain."""
    logger.info("Step 1: matching spreadsheet rows to database cells")
    logger.debug(f"df_main columns ({len(df_main.columns)}): {list(df_main.columns)}")

    if row_col not in df_main.columns:
        raise ValueError(
            f"df_main has no {row_col!r} column (row-fallback matching needs it). "
            f"Available columns: {list(df_main.columns)}"
        )

    base = SpreadsheetCell() & f"spsh_id={spsh_id} and ds={ds}"
    for c in ('cell', 'nuc', 'row'):
        if c not in base.heading.names:
            raise ValueError(f"SpreadsheetCell frame missing required column: {c}")

    # `cell`/`nuc` are nullable bigint columns; fetching them with NULLs present coerces
    # the whole column to float64, which silently corrupts 18-digit segment/nucleus ids
    # (they can't round-trip through float64 precision). Restrict to non-null before
    # fetching to pandas so DataJoint keeps them as exact int64. A restriction that
    # matches zero rows (e.g. bc_schema, where `nuc` is essentially never populated)
    # makes to_pandas() drop the secondary-attribute columns entirely, so guard on
    # `.empty` rather than indexing into columns that may not exist.
    cell_ref = (base & 'cell IS NOT NULL').to_pandas().reset_index()
    if cell_ref.empty:
        cell_to_cell, row_to_cell = {}, {}
    else:
        cell_ref['cell'] = cell_ref['cell'].astype(str)
        cell_to_cell = {c: c for c in cell_ref['cell']}
        row_to_cell = cell_ref[cell_ref['row'].notna()].drop_duplicates('row', keep='first').set_index('row')['cell'].to_dict()

    seg_cols = tuple(spsh_utils.SEG_COLS_MAIN) + tuple(extra_seg_cols)
    tiers: list[tuple[str, tuple[str, ...], dict]] = [('seg', seg_cols, cell_to_cell)]
    if expect_nuc:
        nuc_ref = (base & 'nuc IS NOT NULL AND cell IS NOT NULL').to_pandas().reset_index()
        if nuc_ref.empty:
            nuc_to_cell = {}
        else:
            nuc_ref['cell'] = nuc_ref['cell'].astype(str)
            nuc_ref['nuc'] = nuc_ref['nuc'].astype(str)
            nuc_to_cell = nuc_ref.drop_duplicates('nuc', keep='first').set_index('nuc')['cell'].to_dict()
        nuc_cols = tuple(spsh_utils.NUC_COLS_MAIN) + tuple(extra_nuc_cols)
        tiers.append(('nuc', nuc_cols, nuc_to_cell))
    else:
        logger.debug("expect_nuc=False: skipping nuc-based matching tier")

    row_cell, match_source, unmatched = spsh_utils.match_rows_to_ids(
        df_main,
        tiers=tiers,
        row_col=row_col,
        row_to_id=row_to_cell,
        id_length=18,
    )

    total = df_main.shape[0]
    src_counts = Counter(match_source.values())
    summary_lines = [f"Total rows:      {total:>5}"]
    for s in ('seg', 'nuc', 'row'):
        summary_lines.append(f"  Matched by {s}: {src_counts.get(s, 0):>5}  ({src_counts.get(s, 0) / total:.1%})")
    summary_lines.append(f"  Matched total:  {len(row_cell):>5}  ({len(row_cell) / total:.1%})")
    summary_lines.append(f"  No match:       {len(unmatched):>5}  ({len(unmatched) / total:.1%})")
    logger.info("\n".join(summary_lines))

    return row_cell


def fill_missing_coords(df_main, row_cell, CellCoord):
    """Step 2: reformat Nuc/Soma Coords, and fill missing Soma Coords from CellCoord
    lineage data (no database source exists for Nuc Coords). `row_cell` may be empty
    (e.g. called before any row<->cell matching has happened yet, just to reformat
    coords for the coord -> supervoxel -> lineage chain) -- the CellCoord backfill is
    then simply skipped, since it has nothing to look up."""
    logger.info("Step 2: filling missing coordinates")

    df_main['NEW Nuc Coords'] = df_main['Nuc Coords'].apply(spsh_utils.heal_coord)
    df_main['NEW Soma Coords'] = df_main['Soma Coords'].apply(spsh_utils.heal_coord)

    if not row_cell:
        logger.debug("row_cell is empty -- skipping CellCoord backfill of missing Soma Coords")
    else:
        df_lin = pd.DataFrame((CellCoord() * CellCoord().Lineage()).fetch())
        df_lin['cell'] = df_lin['cell'].astype(str)
        df_lin = df_lin.sort_values('seg_timestamp').groupby('cell').last()
        df_lin['Soma Coords'] = (
            df_lin['seg_vox_x'].astype(str) + ', '
            + df_lin['seg_vox_y'].astype(str) + ', '
            + df_lin['seg_vox_z'].astype(str)
        )

        row_to_cell_str = {i: str(c) for i, c in row_cell.items()}
        n_filled, n_mismatched = spsh_utils.fill_missing_from_lookup(
            df_main, row_to_cell_str, df_lin['Soma Coords'], 'NEW Soma Coords',
            existing_col='Soma Coords', warn_label='Soma Coords',
        )
        logger.info(f"Soma Coords: filled {n_filled}, mismatched {n_mismatched}")

    df_main['CHANGED Nuc Coords'] = np.where(
        df_main['NEW Nuc Coords'].astype(str) != df_main['Nuc Coords'].astype(str), 'Yes', '')
    df_main['CHANGED Soma Coords'] = np.where(
        df_main['NEW Soma Coords'].astype(str) != df_main['Soma Coords'].astype(str), 'Yes', '')

    logger.info(f"Nuc Coords changed:  {(df_main['CHANGED Nuc Coords'] == 'Yes').sum()}")
    logger.info(f"Soma Coords changed: {(df_main['CHANGED Soma Coords'] == 'Yes').sum()}")

    return df_main


def fill_missing_supervoxels(df_main, SupervoxelFromCoord):
    """Step 3: fill missing Nuc/Soma SupervoxID from the current segmentation at the
    recorded voxel coordinates; warn (without overwriting) on mismatches."""
    logger.info("Step 3: filling missing supervoxel IDs")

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

        n_filled, n_mismatched = spsh_utils.fill_missing_from_lookup(
            df_main, row_to_voxel, df_coord2sv['super_vox_id'], f'NEW {sv_col}',
            existing_col=sv_col, warn_label=sv_col,
        )
        logger.info(f"{sv_col}: filled {n_filled}, mismatched {n_mismatched}")

    return df_main


def fill_update_latest_ids(df_main, SupervoxelLineage):
    """Step 4: update "NEW Latest SegID"/"NEW Latest NucID" from the current lineage
    root of the recorded Soma/Nuc supervoxel. Rows with no resolved supervoxel keep
    their original Latest SegID/NucID value."""
    logger.info("Step 4: updating latest seg/nuc ids from supervoxel lineage")

    # super_vox_id is SupervoxelLineage's primary key and current_root is a required
    # (non-nullable) attribute, so this fetch can't hit the nullable-int float64
    # coercion that Steps 1/3 have to guard against.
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
        n = spsh_utils.sync_column_from_lookup(df_main, row_to_sv, current_root, new_col, clear_missing=False)
        logger.info(f"{new_col}: wrote {n} rows")

    return df_main


def get_latest_classifier_ids(CellTypeClassifier, CellClassClassifier):
    type_ids, type_names = CellTypeClassifier().to_arrays('classifier_id', 'classifier_name')
    type_classifier_id = int(type_ids[np.argsort(type_names)[-1]])

    class_ids, class_names = CellClassClassifier().to_arrays('classifier_id', 'classifier_name')
    class_classifier_id = int(class_ids[np.argsort(class_names)[-1]])

    logger.info(f"Using classifiers: type={type_classifier_id}, class={class_classifier_id}")
    return type_classifier_id, class_classifier_id


def update_classifier_predictions(df_main, row_cell, CellType, CellClass,
                                   type_classifier_id, class_classifier_id, clear_missing=False):
    """Step 5: update the machine-prediction columns from the latest classifier run."""
    logger.info("Step 5: updating classifier predictions")

    row_to_cell_str = {i: str(c) for i, c in row_cell.items()}

    df_type = (CellType() & dict(classifier_id=type_classifier_id)).to_pandas().reset_index().set_index('cell')
    df_type.index = df_type.index.astype(str)
    df_type = df_type[~df_type.index.duplicated(keep='first')]

    n = spsh_utils.sync_column_from_lookup(
        df_main, row_to_cell_str, df_type['label1'], 'NEW Cell Type (machine)', clear_missing=clear_missing)
    logger.info(f"Cell Type: wrote {n} rows")
    n = spsh_utils.sync_column_from_lookup(
        df_main, row_to_cell_str, df_type['label1_prob'], 'NEW Confidence Cell Type (machine)',
        formatter=lambda v: f"{v:.2f}", clear_missing=clear_missing)
    logger.info(f"Cell Type confidence: wrote {n} rows")

    df_class = (CellClass() & dict(classifier_id=class_classifier_id)).to_pandas().reset_index().set_index('cell')
    df_class.index = df_class.index.astype(str)
    df_class = df_class[~df_class.index.duplicated(keep='first')]

    n = spsh_utils.sync_column_from_lookup(
        df_main, row_to_cell_str, df_class['label1'], 'NEW Cell Class (machine)', clear_missing=clear_missing)
    logger.info(f"Cell Class: wrote {n} rows")
    n = spsh_utils.sync_column_from_lookup(
        df_main, row_to_cell_str, df_class['label1_prob'], 'NEW Confidence Cell Class (machine)',
        formatter=lambda v: f"{v:.2f}", clear_missing=clear_missing)
    logger.info(f"Cell Class confidence: wrote {n} rows")

    return df_main


def main(config_path, clear_missing_predictions=None, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")
    tabs = connect(cfg)

    ds = cfg['dataset']['ds']
    spsh_id = cfg['dataset']['spsh_id']
    expect_nuc = cfg['dataset'].get('expect_nuc', True)

    spsh_cfg = cfg['spreadsheet']
    ew2_main_dir = spsh_cfg.get('ew2_main_dir') or spsh_utils.resolve_ew2_main_dir(
        spsh_cfg.get('main_all_dir', 'main_all_cells'))
    filename_prefix = spsh_cfg.get('filename_prefix', spsh_utils.MAIN_PREFIX)
    row_col = spsh_cfg.get('row_col', 'Index')

    if clear_missing_predictions is None:
        clear_missing_predictions = cfg.get('update', {}).get('clear_missing_predictions', False)

    file_path, df_main = spsh_utils.load_main(ew2_main_dir, prefix=filename_prefix)

    # Derive lineage-based Latest SegID/NucID from the raw coords, before any row<->cell
    # matching -- fill_missing_supervoxels/fill_update_latest_ids never use row_cell (they
    # only walk raw coords -> supervoxel -> lineage), so this doesn't need a match to run.
    df_main = fill_missing_coords(df_main, row_cell={}, CellCoord=tabs.CellCoord)
    df_main = fill_missing_supervoxels(df_main, tabs.SupervoxelFromCoord)
    df_main = fill_update_latest_ids(df_main, tabs.SupervoxelLineage)

    # Single matching pass: NEW Latest SegID/NucID are available as extra candidates
    # from the start, resolving rows whose original Latest SegID/NucID was blank or stale.
    row_cell = spsh_utils.build_row_cell_mapping(
        df_main, tabs.SpreadsheetCell, spsh_id=spsh_id, ds=ds, expect_nuc=expect_nuc, row_col=row_col,
        extra_seg_cols=('NEW Latest SegID',), extra_nuc_cols=('NEW Latest NucID',))

    # Finalize: backfill any still-missing coords from CellCoord.Lineage now that cells
    # are known, and re-derive supervoxel ids for the coords that were just backfilled.
    df_main = fill_missing_coords(df_main, row_cell, tabs.CellCoord)
    df_main = fill_missing_supervoxels(df_main, tabs.SupervoxelFromCoord)

    type_classifier_id, class_classifier_id = get_latest_classifier_ids(
        tabs.CellTypeClassifier, tabs.CellClassClassifier)
    df_main = update_classifier_predictions(
        df_main, row_cell, tabs.CellType, tabs.CellClass, type_classifier_id, class_classifier_id,
        clear_missing=clear_missing_predictions)

    out_path = file_path.replace('.csv', ' with_updates.csv')
    df_main.to_csv(out_path, index=False)
    logger.info(f"Saved: {out_path}")
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Update the main spreadsheet from the current database state.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'update_all_cells_morph.yaml'),
        help='Path to update config YAML file.',
    )
    parser.add_argument('--clear-missing-predictions', action='store_true', default=None,
                        help='Blank out NEW Cell Type/Class (machine) columns for cells with no current '
                             'prediction (default: leave existing values in place; overrides the config '
                             'file\'s update.clear_missing_predictions when passed).')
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
    main(args.config, clear_missing_predictions=args.clear_missing_predictions,
         verbose=args.verbose, log_file=args.log_file)
