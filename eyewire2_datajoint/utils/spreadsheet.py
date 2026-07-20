import os
import re

import pandas as pd


EW2_MAIN_DIR = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/main_all_cells/"
MAIN_PREFIX = 'Eyewire II Proofread Cells Main List - All Cells'

SEG_COLS_MAIN = ('Latest SegID', 'Proofread SegID')
NUC_COLS_MAIN = ('Latest NucID', 'Proofread NucID')


def load_main(ew2_main_dir=EW2_MAIN_DIR, prefix=MAIN_PREFIX, verbose=True):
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


def fill_missing_from_lookup(df, row_to_key, lookup, target_col, existing_col=None, formatter=None,
                              warn_label=None, verbose=True):
    """Write `lookup[key]` into `df[target_col]` for each row in `row_to_key`, but only
    where the row's `existing_col` value (defaults to `target_col`) is currently
    missing/blank. Rows whose `existing_col` value is already present but differs from
    the looked-up value are left untouched and reported in a single aggregated warning.

    If `target_col` doesn't exist yet, it's created as a copy of `existing_col` (or blank).

    Returns (n_filled, n_mismatched).
    """
    existing_col = existing_col or target_col
    if target_col not in df.columns:
        df[target_col] = df[existing_col].copy() if existing_col in df.columns else pd.NA

    n_filled = 0
    mismatches = []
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
            mismatches.append((i, current, new_value))

    if mismatches and verbose:
        label = warn_label or target_col
        print(f"WARNING: {label}: {len(mismatches)} row(s) already have a value that differs "
              f"from the database value; left unchanged. First few (row, existing, database): "
              f"{mismatches[:5]}")
    return n_filled, len(mismatches)


def sync_column_from_lookup(df, row_to_key, lookup, target_col, formatter=None, clear_missing=False):
    """Overwrite `df[target_col]` with `lookup[key]` for each row in `row_to_key` where a
    value is available. Rows with no value in `lookup` are blanked out if `clear_missing`,
    otherwise left untouched.

    Returns the number of rows written (filled or cleared).
    """
    if target_col not in df.columns:
        df[target_col] = pd.NA

    n_written = 0
    for i, key in row_to_key.items():
        value = lookup.loc[key] if key in lookup.index else None
        if value is not None and pd.notna(value):
            df.at[i, target_col] = formatter(value) if formatter else value
            n_written += 1
        elif clear_missing:
            df.at[i, target_col] = pd.NA
            n_written += 1
    return n_written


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