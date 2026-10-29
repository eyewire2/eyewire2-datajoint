"""
Update the main Eyewire II spreadsheet from the current DataJoint database state.

Works against morph_schema (all cells) or bc_schema (all bipolar cells / all glia) --
see update_all_cells.yaml / update_all_bcs.yaml / update_all_glia.yaml for the config
format.

Pipeline (each numbered step can be skipped -- see "Skipping steps" below):
    1. Match each spreadsheet row to a database `cell` (via SpreadsheetCell), by seg ID,
       then nuc ID, then row index.
    2. Fill in missing Soma Coords from CellCoord candidate/lineage data. There is no
       database source for Nuc Coords, so those are only reformatted (not backfilled).
    Steps 3 and 4 share one fresh lookup per Nuc/Soma coord (SegIdFromCoord): the current
    supervoxel at the coord is read from the segmentation, then its latest root from the
    chunkedgraph, both in batches. No previously stored supervoxel is reused -- a redraw
    can orphan one so it points nowhere, while the coord stays valid. Reads Step 2's
    reformatted "NEW Nuc/Soma Coords" columns when available, otherwise falls back to
    the raw Nuc/Soma Coords columns (e.g. when Step 2 is skipped). Results are also
    stored in SegIdFromCoord.
    3. Fill in missing Nuc/Soma SupervoxID with the current supervoxel at the recorded
       voxel coordinates. Existing values that disagree are, by default, left untouched
       and reported in a warning, not overwritten (unless --inplace, see below).
    4. Update "NEW Latest SegID"/"NEW Latest NucID" from the latest root at the recorded
       Soma/Nuc coords -- proofreading merges/splits keep changing which root id a coord
       currently belongs to. Rows without a coord, or whose coord failed to resolve, keep
       their original Latest SegID/NucID value. Independent of the SupervoxID columns.
    5. Update the "NEW Cell Type/Class (machine)" and "NEW Mesh Status (machine)" classifier
       prediction columns from the latest CellType/CellClass/MeshStatus classifier run
       (Mesh Status only for sheets that have that column; skippable via
       --skip-mesh-status-classifier / update.skip_mesh_status_classifier). `clear_missing_predictions` controls
       what happens to cells with no current prediction: leave the existing value in
       place (default) or blank it out. The CellType and CellClass classifiers can each
       be skipped independently of one another (and of the rest of Step 5) via
       --skip-celltype-classifier/--skip-cellclass-classifier or the config's
       update.skip_celltype_classifier/skip_cellclass_classifier -- e.g. glia have no
       CellType classifier run.
    6. (morph_schema only, when the config has a `layer_name` section) Update the "NEW EW
       auto layer type"/"NEW LN weight" columns from LayerNameZmarg, for the configured
       polar_dens_id.

By default, updated/backfilled values are written into separate "NEW ..." columns
(with "CHANGED ..." columns flagging reformatted Nuc/Soma Coords), leaving the original
columns untouched for manual review. Pass --inplace to instead overwrite the existing
columns directly (e.g. "Latest SegID", "Soma Coords") and skip creating the NEW/CHANGED
columns; in this mode, existing values that disagree with the database (step 3) are also
overwritten rather than left untouched, since there's no separate NEW column left for
manual comparison.

Writes a single output CSV with a "with_updates" suffix, plus a per-column report CSV
(same name with a "report" suffix instead) recording how many entries were added
(blank -> a value) vs. changed (a value -> a different value) for each updated column.

Skipping steps:

    --only/--skip select which of the 6 steps above run (mutually exclusive, space-
    separated step numbers). With neither flag, the config file's `update.skip` list is
    used (default: run everything). Skipping Step 1 leaves row<->cell matching empty, so
    Steps 5/6 (which key off the matched cell) have nothing to look up and become no-ops.
    update_all_glia.yaml defaults to skipping 2, 3, 4, 6; update_all_bcs.yaml defaults to
    skipping 6; update_all_cells.yaml skips nothing by default.

    uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_spreadsheet.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_all_glia.yaml --skip 2 3 4 6
    uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_spreadsheet.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_all_bcs.yaml --only 1 2 3 4 5

Run as a script:

    uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_spreadsheet.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_all_cells.yaml --verbose --inplace
    uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_spreadsheet.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_all_bcs.yaml --verbose --inplace
    uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_spreadsheet.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_all_glia.yaml --verbose --inplace
"""

import argparse
import logging
from pathlib import Path
from collections import Counter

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
    column, can vary between spreadsheets, e.g. "Index" vs "Index BC Sheet").

    `extra_seg_cols`/`extra_nuc_cols` are tried after the standard SEG_COLS_MAIN/
    NUC_COLS_MAIN columns within their tier -- pass e.g. ("NEW Latest SegID",) on a
    second matching pass (after fill_update_latest_ids) to also match rows whose
    original Latest SegID/NucID was blank or stale but has since been resolved from
    the Soma/Nuc coords (see resolve_seg_ids)."""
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


def fill_missing_coords(df_main, row_cell, CellCoord, overwrite_mismatches=False):
    """Step 2: reformat Nuc/Soma Coords, and fill missing Soma Coords from CellCoord
    lineage data (no database source exists for Nuc Coords). `row_cell` may be empty
    (e.g. called before any row<->cell matching has happened yet, just to reformat
    coords for the coord -> supervoxel -> lineage chain) -- the CellCoord backfill is
    then simply skipped, since it has nothing to look up. `overwrite_mismatches` (set
    when --inplace) forces Soma Coords entries that disagree with the database to be
    overwritten instead of left untouched -- see fill_missing_from_lookup."""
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
        n_filled, n_overwritten, n_mismatched = spsh_utils.fill_missing_from_lookup(
            df_main, row_to_cell_str, df_lin['Soma Coords'], 'NEW Soma Coords',
            existing_col='Soma Coords', warn_label='Soma Coords',
            overwrite_mismatches=overwrite_mismatches,
        )
        logger.info(f"Soma Coords: filled {n_filled}, overwritten {n_overwritten}, "
                    f"mismatched (left unchanged) {n_mismatched}")

    df_main['CHANGED Nuc Coords'] = np.where(
        df_main['NEW Nuc Coords'].astype(str) != df_main['Nuc Coords'].astype(str), 'Yes', '')
    df_main['CHANGED Soma Coords'] = np.where(
        df_main['NEW Soma Coords'].astype(str) != df_main['Soma Coords'].astype(str), 'Yes', '')

    logger.info(f"Nuc Coords changed:  {(df_main['CHANGED Nuc Coords'] == 'Yes').sum()}")
    logger.info(f"Soma Coords changed: {(df_main['CHANGED Soma Coords'] == 'Yes').sum()}")

    return df_main


COORD_COLS = (('Nuc Coords', 'nuc_vox'), ('Soma Coords', 'soma_vox'))


def _row_to_voxel(df_main, base_coord_col, out_prefix):
    """{row: (x, y, z)} for rows with a parseable coord. Reads Step 2's reformatted
    "NEW <base_coord_col>" column when present, otherwise the raw column (e.g. when
    Step 2 was skipped)."""
    coord_col = f'NEW {base_coord_col}' if f'NEW {base_coord_col}' in df_main.columns else base_coord_col
    utils.parse_coords(df_main, source_col=coord_col, out_prefix=out_prefix)
    x, y, z = df_main[f'{out_prefix}_x'], df_main[f'{out_prefix}_y'], df_main[f'{out_prefix}_z']
    has_coord = (x != -1) & (y != -1) & (z != -1)
    return {
        i: (int(xi), int(yi), int(zi))
        for i, xi, yi, zi in zip(df_main.index[has_coord], x[has_coord], y[has_coord], z[has_coord])
    }


def resolve_seg_ids(df_main, SegIdFromCoord, seg_lookup=None):
    """Look up the current supervoxel and latest root ID at every Nuc/Soma coord in
    df_main, freshly from the segmentation (SegIdFromCoord.update, which also stores
    the result) -- never via a previously stored supervoxel, which a redraw can leave
    stale. Coords already in `seg_lookup` (resolved earlier in this run) are skipped.

    Returns the updated {(x, y, z): {'super_vox_id', 'seg_id', 'error_msg'}} lookup."""
    if not SegIdFromCoord().is_declared:
        raise RuntimeError(
            f"{SegIdFromCoord.__name__} is not declared in this schema yet -- create it once with "
            f"`{SegIdFromCoord.__name__}().declare()` (or run the schema's setup with create_tables=True).")

    seg_lookup = dict(seg_lookup or {})
    coords = {c for base_coord_col, out_prefix in COORD_COLS
              for c in _row_to_voxel(df_main, base_coord_col, out_prefix).values()}
    new_coords = coords - seg_lookup.keys()
    logger.info(f"Resolving {len(new_coords)} coord(s) to their latest seg id "
                f"({len(coords) - len(new_coords)} already resolved this run)")
    if new_coords:
        seg_lookup.update(SegIdFromCoord().update(new_coords))

    failed = [(c, seg_lookup[c]['error_msg']) for c in sorted(coords) if seg_lookup[c]['seg_id'] is None]
    if failed:
        logger.warning(f"{len(failed)} coord(s) could not be resolved to a seg id. "
                       f"First few (coord, error): {failed[:5]}")
    return seg_lookup


def _seg_lookup_series(seg_lookup, field):
    """`field` of each successfully resolved coord as a str Series indexed by (x, y, z) --
    str, like every other column of the dtype=str-loaded spreadsheet."""
    ok = {c: str(r[field]) for c, r in seg_lookup.items() if r[field] is not None}
    if not ok:
        return pd.Series(dtype=str)
    return pd.Series(list(ok.values()), index=pd.MultiIndex.from_tuples(list(ok.keys())))


def fill_missing_supervoxels(df_main, seg_lookup, overwrite_mismatches=False):
    """Step 3: fill missing Nuc/Soma SupervoxID from the current segmentation at the
    recorded voxel coordinates (see resolve_seg_ids); warn on mismatches, or overwrite
    them if `overwrite_mismatches` is set (--inplace)."""
    logger.info("Step 3: filling missing supervoxel IDs")

    sv_at = _seg_lookup_series(seg_lookup, 'super_vox_id')
    for (base_coord_col, out_prefix), sv_col in zip(COORD_COLS, ('Nuc SupervoxID', 'Soma SupervoxID')):
        row_to_voxel = _row_to_voxel(df_main, base_coord_col, out_prefix)
        n_filled, n_overwritten, n_mismatched = spsh_utils.fill_missing_from_lookup(
            df_main, row_to_voxel, sv_at, f'NEW {sv_col}',
            existing_col=sv_col, warn_label=sv_col,
            overwrite_mismatches=overwrite_mismatches,
        )
        logger.info(f"{sv_col}: filled {n_filled}, overwritten {n_overwritten}, "
                    f"mismatched (left unchanged) {n_mismatched}")

    return df_main


def fill_update_latest_ids(df_main, seg_lookup):
    """Step 4: update "NEW Latest SegID"/"NEW Latest NucID" from the latest root at the
    recorded Soma/Nuc coords (see resolve_seg_ids). Rows without a coord, or whose
    coord failed to resolve, keep their original Latest SegID/NucID value."""
    logger.info("Step 4: updating latest seg/nuc ids from coords")

    seg_at = _seg_lookup_series(seg_lookup, 'seg_id')
    for (base_coord_col, out_prefix), latest_col in zip(COORD_COLS, ('Latest NucID', 'Latest SegID')):
        new_col = f'NEW {latest_col}'
        if new_col not in df_main.columns:
            df_main[new_col] = df_main[latest_col].copy() if latest_col in df_main.columns else pd.NA

        row_to_voxel = _row_to_voxel(df_main, base_coord_col, out_prefix)
        n, _touched = spsh_utils.sync_column_from_lookup(df_main, row_to_voxel, seg_at, new_col, clear_missing=False)
        logger.info(f"{new_col}: wrote {n} rows")

    return df_main


# LayerNameZmarg's layer_name/w_l* columns -> the spreadsheet columns they update.
# Only used for morph_schema (see the `layer_name` config section), since LayerNameZmarg
# is only computed there.
LAYER_NAME_COLUMN_MAPPING = {
    'layer_name': 'EW auto layer type',
    'w_l0': 'L0 weight',
    'w_l1': 'L1 weight',
    'w_l2': 'L2 weight',
    'w_l3': 'L3 weight',
    'w_l4': 'L4 weight',
    'w_l5': 'L5 weight',
    'w_l6': 'L6 weight',
    'w_l7': 'L7 weight',
    'w_l8': 'L8 weight',
    'w_l9': 'L9 weight',
    'w_lx': 'L10(X) weight',
    'w_ly': 'L11(Y) weight',
    'w_lz': 'L12(Z) weight',
}


def fill_layer_name_weights(df_main, row_cell, LayerNameZmarg, polar_dens_id, ds):
    """Step 6 (morph_schema only): write LayerNameZmarg's layer_name/w_l* columns, for
    `polar_dens_id`, into the spreadsheet's "EW auto layer type"/"LN weight" columns.
    Rows with no resolved cell or no LayerNameZmarg entry keep their existing value,
    same as fill_update_latest_ids (Step 4)."""
    logger.info("Step 6: updating layer-name weights")

    df_layer = (LayerNameZmarg() & dict(polar_dens_id=polar_dens_id) & f"ds={ds}").to_pandas().reset_index().set_index('cell')
    df_layer.index = df_layer.index.astype(str)
    df_layer = df_layer[~df_layer.index.duplicated(keep='first')]

    row_to_cell_str = {i: str(c) for i, c in row_cell.items()}

    for src_col, base_col in LAYER_NAME_COLUMN_MAPPING.items():
        new_col = f'NEW {base_col}'
        df_main[new_col] = df_main[base_col].copy() if base_col in df_main.columns else pd.NA
        n, _touched = spsh_utils.sync_column_from_lookup(
            df_main, row_to_cell_str, df_layer[src_col], new_col, clear_missing=False)
        logger.info(f"{new_col}: wrote {n} rows")

    return df_main


def _latest_classifier_id(ClassifierTable):
    ids, names = ClassifierTable().to_arrays('classifier_id', 'classifier_name')
    return int(ids[np.argsort(names)[-1]])


def get_latest_classifier_ids(CellTypeClassifier, CellClassClassifier, MeshStatusClassifier,
                              use_celltype=True, use_cellclass=True, use_mesh_status=True):
    """Look up the latest (alphabetically-last classifier_name) classifier_id for each
    classifier table. `use_celltype`/`use_cellclass`/`use_mesh_status` (set False to skip
    a classifier entirely, e.g. glia have no CellType classifier run) skip that table's
    lookup and return None for its id instead -- see update_classifier_predictions."""
    type_classifier_id = _latest_classifier_id(CellTypeClassifier) if use_celltype else None
    class_classifier_id = _latest_classifier_id(CellClassClassifier) if use_cellclass else None
    mesh_classifier_id = None
    if use_mesh_status:
        # MeshStatusClassifier is newer than the other classifiers -- tolerate it not
        # being declared/run yet instead of failing the whole update.
        if not MeshStatusClassifier().is_declared or len(MeshStatusClassifier()) == 0:
            logger.warning("MeshStatusClassifier is missing or empty -- skipping Mesh Status predictions")
        else:
            mesh_classifier_id = _latest_classifier_id(MeshStatusClassifier)

    logger.info(f"Using classifiers: type={type_classifier_id}, class={class_classifier_id}, "
                f"mesh_status={mesh_classifier_id}")
    return type_classifier_id, class_classifier_id, mesh_classifier_id


def update_classifier_predictions(df_main, row_cell, CellType, CellClass, MeshStatus,
                                   type_classifier_id, class_classifier_id, mesh_classifier_id,
                                   clear_missing=False):
    """Step 5: update the machine-prediction columns from the latest classifier run.
    Pass `type_classifier_id`/`class_classifier_id`/`mesh_classifier_id` as None (see
    get_latest_classifier_ids) to skip that classifier entirely -- its "NEW ..." columns
    are then simply not created, same as any other skipped update. The MeshStatus
    prediction is also skipped for sheets without a "Mesh Status (machine)" column.

    Returns (df_main, touched) -- `touched` maps each prediction column's base name (e.g.
    "Cell Type (machine)") to the list of row labels actually written into its NEW column.
    Unlike the other NEW columns, these start out blank rather than a copy of the base
    column (see sync_column_from_lookup), so --inplace needs `touched` to know which rows
    to bring over when collapsing NEW back onto the base column -- untouched rows must
    keep whatever the base column already had, not be blanked out.
    """
    logger.info("Step 5: updating classifier predictions")

    row_to_cell_str = {i: str(c) for i, c in row_cell.items()}
    touched = {}

    if type_classifier_id is not None:
        df_type = (CellType() & dict(classifier_id=type_classifier_id)).to_pandas().reset_index().set_index('cell')
        df_type.index = df_type.index.astype(str)
        df_type = df_type[~df_type.index.duplicated(keep='first')]

        n, touched['Cell Type (machine)'] = spsh_utils.sync_column_from_lookup(
            df_main, row_to_cell_str, df_type['label1'], 'NEW Cell Type (machine)', clear_missing=clear_missing)
        logger.info(f"Cell Type: wrote {n} rows")
        n, touched['Confidence Cell Type (machine)'] = spsh_utils.sync_column_from_lookup(
            df_main, row_to_cell_str, df_type['label1_prob'], 'NEW Confidence Cell Type (machine)',
            formatter=lambda v: f"{v:.2f}", clear_missing=clear_missing)
        logger.info(f"Cell Type confidence: wrote {n} rows")
    else:
        logger.info("Cell Type classifier skipped")

    if class_classifier_id is not None:
        df_class = (CellClass() & dict(classifier_id=class_classifier_id)).to_pandas().reset_index().set_index('cell')
        df_class.index = df_class.index.astype(str)
        df_class = df_class[~df_class.index.duplicated(keep='first')]

        n, touched['Cell Class (machine)'] = spsh_utils.sync_column_from_lookup(
            df_main, row_to_cell_str, df_class['label1'], 'NEW Cell Class (machine)', clear_missing=clear_missing)
        logger.info(f"Cell Class: wrote {n} rows")
        n, touched['Confidence Cell Class (machine)'] = spsh_utils.sync_column_from_lookup(
            df_main, row_to_cell_str, df_class['label1_prob'], 'NEW Confidence Cell Class (machine)',
            formatter=lambda v: f"{v:.2f}", clear_missing=clear_missing)
        logger.info(f"Cell Class confidence: wrote {n} rows")
    else:
        logger.info("Cell Class classifier skipped")

    if mesh_classifier_id is None:
        logger.info("Mesh Status classifier skipped")
    elif 'Mesh Status (machine)' not in df_main.columns:
        logger.info("Mesh Status classifier skipped -- sheet has no 'Mesh Status (machine)' column")
    else:
        df_mesh = (MeshStatus() & dict(classifier_id=mesh_classifier_id)).to_pandas().reset_index().set_index('cell')
        df_mesh.index = df_mesh.index.astype(str)
        df_mesh = df_mesh[~df_mesh.index.duplicated(keep='first')]

        n, touched['Mesh Status (machine)'] = spsh_utils.sync_column_from_lookup(
            df_main, row_to_cell_str, df_mesh['label1'], 'NEW Mesh Status (machine)', clear_missing=clear_missing)
        logger.info(f"Mesh Status: wrote {n} rows")

    return df_main, touched


# NEW-column -> base-column maps used both to build the update report and, under
# --inplace, to collapse NEW columns back onto their base column and drop CHANGED
# columns. "Full copy" NEW columns are always fully populated (a copy of the base column
# with resolved values written on top), so collapsing is a straight overwrite. "Sparse"
# NEW columns (the classifier predictions) start out blank and are only written for rows
# with a fresh prediction -- collapsing must only touch those rows (see `touched` above),
# or untouched rows would be wrongly blanked out.
FULL_COPY_NEW_TO_BASE = {
    'NEW Nuc Coords': 'Nuc Coords',
    'NEW Soma Coords': 'Soma Coords',
    'NEW Nuc SupervoxID': 'Nuc SupervoxID',
    'NEW Soma SupervoxID': 'Soma SupervoxID',
    'NEW Latest SegID': 'Latest SegID',
    'NEW Latest NucID': 'Latest NucID',
    **{f'NEW {base_col}': base_col for base_col in LAYER_NAME_COLUMN_MAPPING.values()},
}
SPARSE_NEW_TO_BASE = {
    'NEW Cell Type (machine)': 'Cell Type (machine)',
    'NEW Confidence Cell Type (machine)': 'Confidence Cell Type (machine)',
    'NEW Cell Class (machine)': 'Cell Class (machine)',
    'NEW Confidence Cell Class (machine)': 'Confidence Cell Class (machine)',
    'NEW Mesh Status (machine)': 'Mesh Status (machine)',
}
CHANGED_COLUMNS = ('CHANGED Nuc Coords', 'CHANGED Soma Coords')


def build_report(df_main, classifier_touched):
    """Build a per-column report of how many entries were added (blank -> a value) vs.
    changed (a value -> a different value), comparing each NEW column to its base column.
    Must run before apply_inplace, which drops the NEW columns this reads."""
    logger.info("Building update report")

    rows = []
    for new_col, base_col in FULL_COPY_NEW_TO_BASE.items():
        if new_col not in df_main.columns:
            continue
        n_added, n_changed = spsh_utils.diff_counts(df_main[base_col], df_main[new_col])
        rows.append({'column': base_col, 'n_added': n_added, 'n_changed': n_changed})

    for new_col, base_col in SPARSE_NEW_TO_BASE.items():
        if new_col not in df_main.columns:
            continue
        touched = classifier_touched.get(base_col, [])
        if touched:
            n_added, n_changed = spsh_utils.diff_counts(df_main.loc[touched, base_col], df_main.loc[touched, new_col])
        else:
            n_added, n_changed = 0, 0
        rows.append({'column': base_col, 'n_added': n_added, 'n_changed': n_changed})

    report_df = pd.DataFrame(rows, columns=['column', 'n_added', 'n_changed'])
    for _, r in report_df.iterrows():
        logger.info(f"{r['column']}: {r['n_added']} added, {r['n_changed']} changed")
    return report_df


def apply_inplace(df_main, classifier_touched):
    """Overwrite base columns from their NEW counterparts and drop the NEW/CHANGED
    columns, so the output CSV has no separate "NEW"/"CHANGED" columns -- the base
    columns themselves carry the update."""
    logger.info("Applying updates in-place: overwriting base columns, dropping NEW/CHANGED columns")

    for new_col, base_col in FULL_COPY_NEW_TO_BASE.items():
        if new_col not in df_main.columns:
            continue
        df_main[base_col] = df_main[new_col]
        df_main = df_main.drop(columns=[new_col])

    for new_col, base_col in SPARSE_NEW_TO_BASE.items():
        if new_col not in df_main.columns:
            continue
        touched = classifier_touched.get(base_col, [])
        if touched:
            df_main.loc[touched, base_col] = df_main.loc[touched, new_col]
        df_main = df_main.drop(columns=[new_col])

    for c in CHANGED_COLUMNS:
        if c in df_main.columns:
            df_main = df_main.drop(columns=[c])

    return df_main


# The 6 numbered pipeline steps described in the module docstring -- selectable via
# --only/--skip (or a config file's update.skip list).
STEPS = (1, 2, 3, 4, 5, 6)


def main(config_path, clear_missing_predictions=None, inplace=None, skip=None, only=None,
         skip_celltype_classifier=None, skip_cellclass_classifier=None, skip_mesh_status_classifier=None,
         verbose=False, log_file=None):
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

    update_cfg = cfg.get('update', {})
    if clear_missing_predictions is None:
        clear_missing_predictions = update_cfg.get('clear_missing_predictions', False)
    if inplace is None:
        inplace = update_cfg.get('inplace', False)
    if skip_celltype_classifier is None:
        skip_celltype_classifier = update_cfg.get('skip_celltype_classifier', False)
    if skip_cellclass_classifier is None:
        skip_cellclass_classifier = update_cfg.get('skip_cellclass_classifier', False)
    if skip_mesh_status_classifier is None:
        skip_mesh_status_classifier = update_cfg.get('skip_mesh_status_classifier', False)

    if only is not None:
        steps_to_run = set(only)
    elif skip is not None:
        steps_to_run = set(STEPS) - set(skip)
    else:
        steps_to_run = set(STEPS) - set(update_cfg.get('skip', []))
    logger.info(f"Steps to run: {sorted(steps_to_run)} (of {list(STEPS)})")

    file_path, df_main = spsh_utils.load_main(ew2_main_dir, prefix=filename_prefix)

    # Derive Latest SegID/NucID from the raw coords, before any row<->cell matching --
    # fill_missing_supervoxels/fill_update_latest_ids never use row_cell (they only walk
    # coords -> current supervoxel -> latest root), so this doesn't need a match to run.
    resolve_coords = 3 in steps_to_run or 4 in steps_to_run
    seg_lookup = {}
    if 2 in steps_to_run:
        df_main = fill_missing_coords(df_main, row_cell={}, CellCoord=tabs.CellCoord, overwrite_mismatches=inplace)
    if resolve_coords:
        seg_lookup = resolve_seg_ids(df_main, tabs.SegIdFromCoord)
    if 3 in steps_to_run:
        df_main = fill_missing_supervoxels(df_main, seg_lookup, overwrite_mismatches=inplace)
    if 4 in steps_to_run:
        df_main = fill_update_latest_ids(df_main, seg_lookup)

    # Single matching pass: NEW Latest SegID/NucID are available as extra candidates
    # from the start, resolving rows whose original Latest SegID/NucID was blank or stale.
    # (Kept as "NEW" columns here regardless of --inplace -- the NEW/base collapse only
    # happens right before writing the CSV, once nothing else needs to read from them.)
    row_cell = {}
    if 1 in steps_to_run:
        row_cell = build_row_cell_mapping(
            df_main, tabs.SpreadsheetCell, spsh_id=spsh_id, ds=ds, expect_nuc=expect_nuc, row_col=row_col,
            extra_seg_cols=('NEW Latest SegID',), extra_nuc_cols=('NEW Latest NucID',))

        # Finalize: backfill any still-missing coords from CellCoord.Lineage now that
        # cells are known, and resolve the coords just backfilled (only those are looked up).
        if 2 in steps_to_run:
            df_main = fill_missing_coords(df_main, row_cell, tabs.CellCoord, overwrite_mismatches=inplace)
            if resolve_coords:
                seg_lookup = resolve_seg_ids(df_main, tabs.SegIdFromCoord, seg_lookup)
            if 3 in steps_to_run:
                df_main = fill_missing_supervoxels(df_main, seg_lookup, overwrite_mismatches=inplace)
            if 4 in steps_to_run:
                df_main = fill_update_latest_ids(df_main, seg_lookup)
    else:
        logger.info("Step 1 skipped -- row<->cell matching is empty, so Steps 5/6 have nothing to look up")

    classifier_touched = {}
    if 5 in steps_to_run:
        type_classifier_id, class_classifier_id, mesh_classifier_id = get_latest_classifier_ids(
            tabs.CellTypeClassifier, tabs.CellClassClassifier, tabs.MeshStatusClassifier,
            use_celltype=not skip_celltype_classifier, use_cellclass=not skip_cellclass_classifier,
            use_mesh_status=not skip_mesh_status_classifier)
        df_main, classifier_touched = update_classifier_predictions(
            df_main, row_cell, tabs.CellType, tabs.CellClass, tabs.MeshStatus,
            type_classifier_id, class_classifier_id, mesh_classifier_id,
            clear_missing=clear_missing_predictions)

    layer_name_cfg = cfg.get('layer_name')
    if 6 in steps_to_run and layer_name_cfg:
        df_main = fill_layer_name_weights(
            df_main, row_cell, tabs.LayerNameZmarg, layer_name_cfg['polar_dens_id'], ds)

    report_df = build_report(df_main, classifier_touched)

    if inplace:
        df_main = apply_inplace(df_main, classifier_touched)

    drop_cols = ['nuc_vox_x', 'nuc_vox_y', 'nuc_vox_z', 'soma_vox_x', 'soma_vox_y', 'soma_vox_z']
    df_main = df_main.drop(columns=drop_cols, errors='ignore')

    out_path = file_path.replace('.csv', ' with_updates.csv')
    df_main.to_csv(out_path, index=False)
    logger.info(f"Saved: {out_path}")

    report_path = out_path.replace('.csv', ' report.csv')
    report_df.to_csv(report_path, index=False)
    logger.info(f"Saved report: {report_path}")

    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Update the main spreadsheet from the current database state.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'update_all_cells.yaml'),
        help='Path to update config YAML file.',
    )
    step_group = parser.add_mutually_exclusive_group()
    step_group.add_argument(
        '--skip', nargs='+', type=int, metavar='STEP', choices=STEPS, default=None,
        help='Steps to skip (space-separated numbers, see the module docstring for the numbered '
             'pipeline). Overrides the config file\'s update.skip when passed.',
    )
    step_group.add_argument(
        '--only', nargs='+', type=int, metavar='STEP', choices=STEPS, default=None,
        help='Only run these steps (space-separated numbers). Overrides the config file\'s '
             'update.skip when passed.',
    )
    parser.add_argument('--clear-missing-predictions', action='store_true', default=None,
                        help='Blank out NEW Cell Type/Class (machine) columns for cells with no current '
                             'prediction (default: leave existing values in place; overrides the config '
                             'file\'s update.clear_missing_predictions when passed).')
    parser.add_argument(
        '--skip-celltype-classifier', action='store_true', default=None,
        help='Skip the CellType classifier within Step 5 (Cell Class predictions still run) -- e.g. '
             'glia have no CellType classifier run. Overrides the config file\'s '
             'update.skip_celltype_classifier when passed.',
    )
    parser.add_argument(
        '--skip-cellclass-classifier', action='store_true', default=None,
        help='Skip the CellClass classifier within Step 5 (Cell Type predictions still run). '
             'Overrides the config file\'s update.skip_cellclass_classifier when passed.',
    )
    parser.add_argument(
        '--skip-mesh-status-classifier', action='store_true', default=None,
        help='Skip the MeshStatus (Fragment) classifier within Step 5. Overrides the config file\'s '
             'update.skip_mesh_status_classifier when passed.',
    )
    parser.add_argument(
        '--inplace', action='store_true', default=None,
        help='Overwrite existing columns (e.g. "Latest SegID", "Soma Coords") directly instead of '
             'creating separate "NEW ..." columns; "CHANGED ..." tracking columns are not created '
             'either. A new CSV is still written (with a "with_updates" suffix), and a per-column '
             '"added"/"changed" report CSV is written alongside it either way. Overrides the config '
             'file\'s update.inplace when passed.',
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
    main(args.config, clear_missing_predictions=args.clear_missing_predictions, inplace=args.inplace,
         skip=args.skip, only=args.only,
         skip_celltype_classifier=args.skip_celltype_classifier,
         skip_cellclass_classifier=args.skip_cellclass_classifier,
         skip_mesh_status_classifier=args.skip_mesh_status_classifier,
         verbose=args.verbose, log_file=args.log_file)
