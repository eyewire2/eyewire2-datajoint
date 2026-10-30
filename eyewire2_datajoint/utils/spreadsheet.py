import logging
import os
import re
from collections import Counter

import pandas as pd

from eyewire2_datajoint.paths import DEFAULT_MORPHOLOGIES_ROOT

logger = logging.getLogger(__name__)


def resolve_ew2_main_dir(subdir: str = "main_all_cells") -> str:
    """Resolve a morphologies-ew2/csv/ subdirectory (e.g. 'main_all_cells', 'main_all_bcs')
    against DEFAULT_MORPHOLOGIES_ROOT (config.yaml's data.morphologies_root, optionally
    overridden by a workspace-level config.yaml, see paths.py), falling back to the
    gpfs01 path if unset."""
    root = DEFAULT_MORPHOLOGIES_ROOT or "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/"
    return os.path.join(root, subdir)


EW2_MAIN_DIR = resolve_ew2_main_dir("main_all_cells")
MAIN_PREFIX = 'Eyewire II Proofread Cells Main List - All Cells'

SEG_COLS_MAIN = ('Latest SegID', 'Proofread SegID')
NUC_COLS_MAIN = ('Latest NucID', 'Proofread NucID')


def load_main(ew2_main_dir=EW2_MAIN_DIR, prefix=MAIN_PREFIX, verbose=True):
    if not os.path.isdir(ew2_main_dir):
        raise FileNotFoundError(f"Eyewire II main spreadsheet directory {ew2_main_dir} does not exist.")
    file_path = get_latest_csv(ew2_main_dir, prefix)
    if verbose:
        print(f"Loading main spreadsheet: {file_path}")
    df = pd.read_csv(file_path, dtype=str)
    if verbose:
        print(f"  -> {df.shape[0]} rows, {df.shape[1]} columns")
    return file_path, df


def get_latest_csv(directory, prefix, suffix='.csv'):
    """Return the path to the lexicographically-last file in `directory` matching
    `prefix`/`suffix`. Assumes filenames encode a sortable date (as in the Eyewire II
    master spreadsheet exports), so the lexicographically-last file is the latest one."""
    files = sorted(f for f in os.listdir(directory) if f.startswith(prefix) and f.endswith(suffix))
    if not files:
        raise FileNotFoundError(f"No files found in {directory} matching prefix={prefix!r}, suffix={suffix!r}")
    return os.path.join(directory, files[-1])


def heal_coord(val):
    """Normalize a "x, y, z" coordinate string: split on whitespace/commas, render whole
    numbers as ints. Returns `val` unchanged if it isn't a well-formed 3-part coordinate."""
    if not isinstance(val, str):
        return val

    parts = re.split(r'[,\s]+', val.strip())
    parts = [p for p in parts if p]

    if len(parts) != 3:
        return val

    cleaned = []
    for p in parts:
        try:
            f = float(p)
        except ValueError:
            return val
        cleaned.append(str(int(f)) if f.is_integer() else str(f))

    return ", ".join(cleaned)


def match_rows_to_ids(df, tiers, row_col=None, row_to_id=None, id_length=None):
    """Match each row of `df` to an id by trying a sequence of tiers in order, falling
    back to a row-index lookup.

    tiers: list of (name, columns, id_map). For each row, tries each column in `columns`
        (in the given order); if the (stripped) cell value is a key in `id_map`, the row
        is matched to `id_map[value]` with match source `name`.
    row_col / row_to_id: final fallback -- match `df[row_col]` against `row_to_id`
        (dict-like), with match source `'row'`.
    id_length: if given, column values are only considered a candidate id if their string
        length equals this (used to filter out obviously malformed ids).

    Returns (row_to_id: dict[index -> id], match_source: dict[index -> tier name or 'row'],
             unmatched: list[index]).
    """
    row_to_matched_id = {}
    match_source = {}
    unmatched = []

    for i, row in df.iterrows():
        matched_id, source = None, None

        for name, columns, id_map in tiers:
            for col in columns:
                if col not in df.columns:
                    continue
                val = str(row[col]).strip()
                if id_length is not None and len(val) != id_length:
                    continue
                if val in id_map:
                    matched_id, source = id_map[val], name
                    break
            if matched_id is not None:
                break

        if matched_id is None and row_col is not None and row_to_id is not None:
            key = row[row_col]
            if key in row_to_id:
                matched_id, source = row_to_id[key], 'row'

        if matched_id is None:
            unmatched.append(i)
        else:
            row_to_matched_id[i] = matched_id
            match_source[i] = source

    return row_to_matched_id, match_source, unmatched


def build_row_cell_mapping(df_main, SpreadsheetCell, spsh_id=1, ds=2, expect_nuc=True, row_col='Index'):
    """Match each df_main row to a database `cell` via seg ID, then (if
    expect_nuc) nuc ID, then row index (`row_col` -- the sheet's row-identifier
    column, which varies between spreadsheets, e.g. "Index" vs "Index BC Sheet").

    Lives here (rather than in the `0_update_spreadsheet` script that
    introduced it) so other scripts -- e.g. `5_apply_human_labels` -- can
    import it directly; `0_update_spreadsheet` isn't a valid Python module
    name for a plain `import` statement.
    """
    logger.info("Matching spreadsheet rows to database cells")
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

    tiers: list[tuple[str, tuple[str, ...], dict]] = [('seg', SEG_COLS_MAIN, cell_to_cell)]
    if expect_nuc:
        nuc_ref = (base & 'nuc IS NOT NULL AND cell IS NOT NULL').to_pandas().reset_index()
        if nuc_ref.empty:
            nuc_to_cell = {}
        else:
            nuc_ref['cell'] = nuc_ref['cell'].astype(str)
            nuc_ref['nuc'] = nuc_ref['nuc'].astype(str)
            nuc_to_cell = nuc_ref.drop_duplicates('nuc', keep='first').set_index('nuc')['cell'].to_dict()
        tiers.append(('nuc', NUC_COLS_MAIN, nuc_to_cell))
    else:
        logger.debug("expect_nuc=False: skipping nuc-based matching tier")

    row_cell, match_source, unmatched = match_rows_to_ids(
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


def fill_missing_from_lookup(df, row_to_key, lookup, target_col, existing_col=None, formatter=None,
                              warn_label=None, verbose=True, overwrite_mismatches=False):
    """Write `lookup[key]` into `df[target_col]` for each row in `row_to_key`, but only
    where the row's `existing_col` value (defaults to `target_col`) is currently
    missing/blank. Rows whose `existing_col` value is already present but differs from
    the looked-up value are, by default, left untouched and reported in a single
    aggregated warning. Pass `overwrite_mismatches=True` to overwrite those rows with
    the database value instead (used by --inplace, where there's no separate NEW column
    left for manual review of the discrepancy); this is reported via a NOTE instead.

    If `target_col` doesn't exist yet, it's created as a copy of `existing_col` (or blank).

    Returns (n_filled, n_overwritten, n_left_unchanged).
    """
    existing_col = existing_col or target_col
    if target_col not in df.columns:
        df[target_col] = df[existing_col].copy() if existing_col in df.columns else pd.NA

    n_filled = 0
    overwritten = []
    unchanged = []
    for i, key in row_to_key.items():
        if key not in lookup.index:
            continue
        value = lookup.loc[key]
        if pd.isna(value):
            continue
        new_value = formatter(value) if formatter else value

        current = df.at[i, existing_col] if existing_col in df.columns else None
        if pd.isna(current) or str(current).strip() in ('', 'nan', 'None'):
            df.at[i, target_col] = new_value
            n_filled += 1
        elif str(current) != str(new_value):
            if overwrite_mismatches:
                df.at[i, target_col] = new_value
                overwritten.append((i, current, new_value))
            else:
                unchanged.append((i, current, new_value))

    label = warn_label or target_col
    if unchanged and verbose:
        print(f"WARNING: {label}: {len(unchanged)} row(s) already have a value that differs "
              f"from the database value; left unchanged. First few (row, existing, database): "
              f"{unchanged[:5]}")
    if overwritten and verbose:
        print(f"NOTE: {label}: {len(overwritten)} row(s) had a value that differs from the "
              f"database value; overwritten with the database value. First few (row, old, new): "
              f"{overwritten[:5]}")
    return n_filled, len(overwritten), len(unchanged)


def sync_column_from_lookup(df, row_to_key, lookup, target_col, formatter=None, clear_missing=False):
    """Overwrite `df[target_col]` with `lookup[key]` for each row in `row_to_key` where a
    value is available. Rows with no value in `lookup` are blanked out if `clear_missing`,
    otherwise left untouched.

    Returns (n_written, touched_index) -- touched_index is the list of row labels actually
    written (filled or cleared), which callers need to know which rows to bring along when
    later collapsing a sparse NEW column back onto its base column (--inplace).
    """
    if target_col not in df.columns:
        df[target_col] = pd.NA

    touched = []
    for i, key in row_to_key.items():
        value = lookup.loc[key] if key in lookup.index else None
        if value is not None and pd.notna(value):
            df.at[i, target_col] = formatter(value) if formatter else value
            touched.append(i)
        elif clear_missing:
            df.at[i, target_col] = pd.NA
            touched.append(i)
    return len(touched), touched


def diff_counts(before, after):
    """Compare two aligned Series and classify per-row differences into 'added' (blank ->
    a value) and 'changed' (a value -> a different value; includes clearing to blank).
    Rows that are blank in both, or unchanged, count as neither.

    Returns (n_added, n_changed).
    """
    def _is_blank(s):
        return s.isna() | s.astype(str).str.strip().isin(['', 'nan', 'None', '<NA>'])

    before_blank = _is_blank(before)
    after_blank = _is_blank(after)
    both_blank = before_blank & after_blank
    same_value = ~both_blank & (before.astype(str).str.strip() == after.astype(str).str.strip())
    differs = ~both_blank & ~same_value

    n_added = int((differs & before_blank).sum())
    n_changed = int((differs & ~before_blank).sum())
    return n_added, n_changed


def read_spreadsheet(spsh_file, cell_col, info_col, info2_col=None,
                     cell_dtype=str, info_dtype=str, info2_dtype=str,
                     read_csv_kws=None, remove_empty_rows=True, remove_none_rows=False):
    if not os.path.isfile(spsh_file):
        raise FileNotFoundError(f"Spreadsheet file {spsh_file} does not exist.")
    if not spsh_file.endswith('.csv'):
        raise ValueError("Spreadsheet file must be a .csv file.")

    read_csv_kws_ = dict(dtype={cell_col: cell_dtype, info_col: info_dtype}, index_col=0)
    if info2_col is not None:
        read_csv_kws_["dtype"][info2_col] = info2_dtype

    if read_csv_kws is not None:
        read_csv_kws_.update(read_csv_kws)

    df = pd.read_csv(spsh_file, **read_csv_kws_)

    if cell_col not in df.columns:
        raise ValueError(f"Column '{cell_col}' not found in the spreadsheet.")
    if info_col not in df.columns:
        raise ValueError(f"Column '{info_col}' not found in the spreadsheet.")
    if info2_col is not None:
        if info2_col not in df.columns:
            raise ValueError(f"Column '{info2_col}' not found in the spreadsheet.")

    if remove_empty_rows:
        df = df[~df[info_col].isin([''])]

    if remove_none_rows:
        df = df[df[info_col].notna()]
        df = df[~df[info_col].isin(['', 'None', 'none', 'NaN', 'nan'])]

    return df