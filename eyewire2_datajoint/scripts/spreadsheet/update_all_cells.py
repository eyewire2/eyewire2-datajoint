"""
Update the master Eyewire II spreadsheet from the current DataJoint database state.

Pipeline:
    1. Match each spreadsheet row to a database `cell` (via SpreadsheetCell), by seg ID,
       then nuc ID, then row index.
    2. Fill in missing Soma Coords from CellCoord candidate/lineage data. There is no
       database source for Nuc Coords, so those are only reformatted (not backfilled).
    3. Fill in missing Nuc/Soma SupervoxID by looking up the current supervoxel at the
       recorded voxel coordinates. Existing values that disagree with the database are
       left untouched and reported in a warning, not overwritten.
    4. Update the "NEW Cell Type/Class (machine)" classifier prediction columns from the
       latest CellType/CellClass classifier run. `clear_missing_predictions` controls
       what happens to cells with no current prediction: leave the existing value in
       place (default) or blank it out.

Writes a single output CSV with a "with_updates" suffix.

Run as a script:

    uv run update_all_cells.py
    uv run update_all_cells.py --clear-missing-predictions
"""

import numpy as np
import pandas as pd

from eyewire2_datajoint import utils
from eyewire2_datajoint.utils import spreadsheet as spsh_utils
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import setup

EW2_MASTER_DIR = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/main_all_cells/"
MASTER_PREFIX = 'Eyewire II Proofread Cells Main List - All Cells'

SEG_COLS_MASTER = ('Latest SegID', 'Proofread SegID')
NUC_COLS_MASTER = ('Latest NucID', 'Proofread NucID')


def load_master(ew2_master_dir=EW2_MASTER_DIR, verbose=True):
    file_path = spsh_utils.get_latest_csv(ew2_master_dir, MASTER_PREFIX)
    if verbose:
        print(f"Loading master spreadsheet: {file_path}")
    df_master = pd.read_csv(file_path, dtype=str)
    if verbose:
        print(f"  -> {df_master.shape[0]} rows, {df_master.shape[1]} columns")
    return file_path, df_master


def build_row_cell_mapping(df_master, SpreadsheetCell, spsh_id=1, ds=2, verbose=True):
    """Step 1: match each df_master row to a database `cell` via seg ID, then nuc ID,
    then row index."""
    if verbose:
        print("\n--- Step 1: matching spreadsheet rows to database cells ---")

    ref = (SpreadsheetCell() & f"spsh_id={spsh_id} and ew={ds}").fetch(format='frame').reset_index()
    for c in ('cell', 'nuc', 'row'):
        if c not in ref.columns:
            raise ValueError(f"SpreadsheetCell frame missing required column: {c}")

    ref['cell'] = ref['cell'].astype(str)
    ref['nuc'] = ref['nuc'].astype(str)

    cell_to_cell = {c: c for c in ref['cell']}
    nuc_to_cell = ref[ref['nuc'].notna()].drop_duplicates('nuc', keep='first').set_index('nuc')['cell'].to_dict()
    row_to_cell = ref[ref['row'].notna()].drop_duplicates('row', keep='first').set_index('row')['cell'].to_dict()

    row_cell, match_source, unmatched = spsh_utils.match_rows_to_ids(
        df_master,
        tiers=[
            ('seg', SEG_COLS_MASTER, cell_to_cell),
            ('nuc', NUC_COLS_MASTER, nuc_to_cell),
        ],
        row_col='Index',
        row_to_id=row_to_cell,
        id_length=18,
    )

    if verbose:
        total = df_master.shape[0]
        from collections import Counter
        src_counts = Counter(match_source.values())
        print(f"Total rows:          {total}")
        for s in ('seg', 'nuc', 'row'):
            print(f"  Matched by {s}:     {src_counts.get(s, 0):>5}  ({src_counts.get(s, 0) / total:.1%})")
        print(f"  Matched total:     {len(row_cell):>5}  ({len(row_cell) / total:.1%})")
        print(f"  No match:          {len(unmatched):>5}  ({len(unmatched) / total:.1%})")

    return row_cell


def fill_missing_coords(df_master, row_cell, CellCoord, verbose=True):
    """Step 2: reformat Nuc/Soma Coords, and fill missing Soma Coords from CellCoord
    lineage data (no database source exists for Nuc Coords)."""
    if verbose:
        print("\n--- Step 2: filling missing coordinates ---")

    df_master['NEW Nuc Coords'] = df_master['Nuc Coords'].apply(spsh_utils.heal_coord)
    df_master['NEW Soma Coords'] = df_master['Soma Coords'].apply(spsh_utils.heal_coord)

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
        df_master, row_to_cell_str, df_lin['Soma Coords'], 'NEW Soma Coords',
        existing_col='Soma Coords', warn_label='Soma Coords', verbose=verbose,
    )
    if verbose:
        print(f"Soma Coords: filled {n_filled}, mismatched {n_mismatched}")

    df_master['CHANGED Nuc Coords'] = np.where(
        df_master['NEW Nuc Coords'].astype(str) != df_master['Nuc Coords'].astype(str), 'Yes', '')
    df_master['CHANGED Soma Coords'] = np.where(
        df_master['NEW Soma Coords'].astype(str) != df_master['Soma Coords'].astype(str), 'Yes', '')

    if verbose:
        print(f"Nuc Coords changed:  {(df_master['CHANGED Nuc Coords'] == 'Yes').sum()}")
        print(f"Soma Coords changed: {(df_master['CHANGED Soma Coords'] == 'Yes').sum()}")

    return df_master


def fill_missing_supervoxels(df_master, SupervoxelFromCoord, verbose=True):
    """Step 3: fill missing Nuc/Soma SupervoxID from the current segmentation at the
    recorded voxel coordinates; warn (without overwriting) on mismatches."""
    if verbose:
        print("\n--- Step 3: filling missing supervoxel IDs ---")

    df_coord2sv = SupervoxelFromCoord().to_pandas()

    for coord_col, out_prefix, sv_col in [
        ('NEW Nuc Coords', 'nuc_vox', 'Nuc SupervoxID'),
        ('NEW Soma Coords', 'soma_vox', 'Soma SupervoxID'),
    ]:
        utils.parse_coords(df_master, source_col=coord_col, out_prefix=out_prefix)
        x, y, z = f'{out_prefix}_x', f'{out_prefix}_y', f'{out_prefix}_z'

        has_coord = (df_master[x] != -1) & (df_master[y] != -1) & (df_master[z] != -1)
        row_to_voxel = {
            i: (row[x], row[y], row[z])
            for i, row in df_master.loc[has_coord, [x, y, z]].iterrows()
        }

        n_filled, n_mismatched = spsh_utils.fill_missing_from_lookup(
            df_master, row_to_voxel, df_coord2sv['super_vox_id'], f'NEW {sv_col}',
            existing_col=sv_col, warn_label=sv_col, verbose=verbose,
        )
        if verbose:
            print(f"{sv_col}: filled {n_filled}, mismatched {n_mismatched}")

    return df_master


def get_latest_classifier_ids(CellTypeClassifier, CellClassClassifier, verbose=True):
    type_ids, type_names = CellTypeClassifier().fetch('classifier_id', 'classifier_name')
    type_classifier_id = int(type_ids[np.argsort(type_names)[-1]])

    class_ids, class_names = CellClassClassifier().fetch('classifier_id', 'classifier_name')
    class_classifier_id = int(class_ids[np.argsort(class_names)[-1]])

    if verbose:
        print(f"Using classifiers: type={type_classifier_id}, class={class_classifier_id}")
    return type_classifier_id, class_classifier_id


def update_classifier_predictions(df_master, row_cell, CellType, CellClass,
                                   type_classifier_id, class_classifier_id, clear_missing=False, verbose=True):
    """Step 4: update the machine-prediction columns from the latest classifier run."""
    if verbose:
        print("\n--- Step 4: updating classifier predictions ---")

    row_to_cell_str = {i: str(c) for i, c in row_cell.items()}

    df_type = (CellType() & dict(classifier_id=type_classifier_id)).fetch(format='frame').reset_index().set_index('cell')
    df_type.index = df_type.index.astype(str)
    df_type = df_type[~df_type.index.duplicated(keep='first')]

    n = spsh_utils.sync_column_from_lookup(
        df_master, row_to_cell_str, df_type['label1'], 'NEW Cell Type (machine)', clear_missing=clear_missing)
    if verbose:
        print(f"Cell Type: wrote {n} rows")
    n = spsh_utils.sync_column_from_lookup(
        df_master, row_to_cell_str, df_type['label1_prob'], 'NEW Confidence Cell Type (machine)',
        formatter=lambda v: f"{v:.2f}", clear_missing=clear_missing)
    if verbose:
        print(f"Cell Type confidence: wrote {n} rows")

    df_class = (CellClass() & dict(classifier_id=class_classifier_id)).fetch(format='frame').reset_index().set_index('cell')
    df_class.index = df_class.index.astype(str)
    df_class = df_class[~df_class.index.duplicated(keep='first')]

    n = spsh_utils.sync_column_from_lookup(
        df_master, row_to_cell_str, df_class['label1'], 'NEW Cell Class (machine)', clear_missing=clear_missing)
    if verbose:
        print(f"Cell Class: wrote {n} rows")
    n = spsh_utils.sync_column_from_lookup(
        df_master, row_to_cell_str, df_class['label1_prob'], 'NEW Confidence Cell Class (machine)',
        formatter=lambda v: f"{v:.2f}", clear_missing=clear_missing)
    if verbose:
        print(f"Cell Class confidence: wrote {n} rows")

    return df_master


def main(ew2_master_dir=EW2_MASTER_DIR, spsh_id=1, ds=2, clear_missing_predictions=False, verbose=True):
    setup(create_tables=False)
    from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import (
        SpreadsheetCell, CellCoord, SupervoxelFromCoord, CellType, CellClass,
        CellTypeClassifier, CellClassClassifier,
    )

    file_path, df_master = load_master(ew2_master_dir, verbose=verbose)

    row_cell = build_row_cell_mapping(df_master, SpreadsheetCell, spsh_id=spsh_id, ds=ds, verbose=verbose)
    df_master = fill_missing_coords(df_master, row_cell, CellCoord, verbose=verbose)
    df_master = fill_missing_supervoxels(df_master, SupervoxelFromCoord, verbose=verbose)

    type_classifier_id, class_classifier_id = get_latest_classifier_ids(
        CellTypeClassifier, CellClassClassifier, verbose=verbose)
    df_master = update_classifier_predictions(
        df_master, row_cell, CellType, CellClass, type_classifier_id, class_classifier_id,
        clear_missing=clear_missing_predictions, verbose=verbose)

    out_path = file_path.replace('.csv', ' with_updates.csv')
    df_master.to_csv(out_path, index=False)
    if verbose:
        print(f"\nSaved: {out_path}")
    return out_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Update the master spreadsheet from the current database state.')
    parser.add_argument('--ew2-master-dir', default=EW2_MASTER_DIR, help='Directory containing the master spreadsheet CSVs.')
    parser.add_argument('--spsh-id', type=int, default=1, help='Spreadsheet id to match against.')
    parser.add_argument('--ds', type=int, default=2, help='Dataset id to match against.')
    parser.add_argument('--clear-missing-predictions', action='store_true',
                        help='Blank out NEW Cell Type/Class (machine) columns for cells with no current '
                             'prediction (default: leave existing values in place).')
    parser.add_argument('--quiet', action='store_true', help='Suppress progress output.')
    args = parser.parse_args()
    main(ew2_master_dir=args.ew2_master_dir, spsh_id=args.spsh_id, ds=args.ds,
         clear_missing_predictions=args.clear_missing_predictions, verbose=not args.quiet)
