import os
import warnings
from abc import abstractmethod
from datetime import datetime

import datajoint as dj
import pandas as pd
from IPython.core.display_functions import display

NULL_STRINGS = {'nan', 'NaN', 'None', 'none', 'null', 'Null', ''}


# ------------------------------------------------------------------
# Module-level helpers for row comparison
# ------------------------------------------------------------------

def _is_null(v) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _rows_equal(s1: pd.Series, s2: pd.Series) -> bool:
    """Compare two Series element-wise, treating all null-like values as equal."""
    for col in s1.index:
        v1, v2 = s1[col], s2[col]
        if _is_null(v1) and _is_null(v2):
            continue
        if _is_null(v1) or _is_null(v2):
            return False
        if v1 != v2:
            return False
    return True


class SpreadsheetTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        spsh_id : int8
        -> self.tab_dataset
        ---
        spsh_file: varchar(511)   # URL (Google Sheets) or local CSV path
        is_file: bool             # True = local CSV path, False = URL
        col_dict: <blob>
        latest_csv = "" : varchar(511)  # Path to most-recently downloaded CSV (GSheets); empty for static files
        time_stamp : datetime  # Timestamp of when the Spreadsheet was added
        """
        return definition

    @property
    @abstractmethod
    def tab_dataset(self):
        pass

    def add1(self, ds: int, spsh_file: str = None, col_dict: dict = None,
             is_file: bool = True, spsh_id: int = 1,
             df: pd.DataFrame = None, save_dir: str = None):
        """
        Insert a spreadsheet entry.

        Case 1 — static CSV: pass spsh_file (path) with is_file=True (default).
        Case 2 — Google Sheet URL: pass spsh_file (URL) with is_file=False.
        Case 3 — DataFrame: pass df + save_dir; the DataFrame is auto-saved as a
            timestamped CSV and treated as a static file.

        Args:
            ds: Dataset ID.
            spsh_file: Local CSV path (is_file=True) or Google Sheets URL (is_file=False).
            col_dict: Column-mapping dictionary.
            is_file: True if spsh_file is a local path, False if it is a URL.
            spsh_id: Integer ID for this spreadsheet entry (default 1).
            df: DataFrame to save as CSV (case 3). Requires save_dir.
            save_dir: Directory to write the auto-generated CSV (case 3).
        """
        if df is not None:
            if save_dir is None:
                raise ValueError("save_dir is required when df is given.")
            os.makedirs(save_dir, exist_ok=True)
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            spsh_file = os.path.join(save_dir, f'spreadsheet_{ds}_{spsh_id}_{ts}.csv')
            df.to_csv(spsh_file, index=False)
            print(f"Saved DataFrame to {spsh_file}.")
            is_file = True

        if spsh_file is None:
            raise ValueError("spsh_file is required (or pass df + save_dir).")

        if is_file:
            if not os.path.isfile(spsh_file):
                warnings.warn(f"Spreadsheet file {spsh_file} does not exist.")
            if not spsh_file.endswith('.csv'):
                warnings.warn("Spreadsheet file must be a .csv file.")

        existing_files = list((self & {'ds': ds}).fetch('spsh_file'))
        if spsh_file in existing_files:
            warnings.warn(f"Spreadsheet '{spsh_file}' already exists for ds={ds}.")
            return

        latest_csv = ''

        self.insert1({
            'spsh_id': spsh_id,
            'ds': ds,
            'spsh_file': spsh_file,
            'is_file': int(is_file),
            'col_dict': col_dict,
            'latest_csv': latest_csv,
            'time_stamp': datetime.now(),
        }, skip_duplicates=True)

    def sync_gsheet(self, ds: int, spsh_id: int, save_dir: str,
                    col_dict: dict = None, gsheet_url: str = None,
                    spsh_cell_tab=None, tab_cell=None,
                    sheet_name: str = None, credentials_path: str = None,
                    confirm_deletions: bool = False, local_browser: bool = True):
        """
        Download a Google Sheet and sync the Spreadsheet + SpreadsheetRow tables.

        On each call:
          1. If no (ds, spsh_id) entry exists: inserts it using gsheet_url (requires
             gsheet_url + col_dict to be supplied).
          2. Authenticates via gspread (OAuth2 by default; service account if
             credentials_path is given).
          3. Downloads the sheet to {save_dir}/spreadsheet_{ds}_{spsh_id}_{timestamp}.csv
             (never overwrites previous downloads).
          4. Updates latest_csv in the Spreadsheet entry in-place (no cascade).
          5. If spsh_cell_tab is given: calls spsh_cell_tab._sync_rows() which inserts
             new rows, updates changed rows, and optionally deletes missing rows.
          6. If tab_cell is given (and spsh_cell_tab too): adds any new cell IDs to the
             Cell table (non-destructive).

        Args:
            ds: Dataset ID.
            spsh_id: Integer ID for this spreadsheet entry.
            save_dir: Directory to write timestamped CSV backups.
            col_dict: Column-mapping dict. If the entry already exists in the DB the
                stored col_dict is used; supply here to override or for the first insert.
            gsheet_url: Google Sheets URL or spreadsheet key. Required only when no DB
                entry exists yet (first-time setup).
            spsh_cell_tab: SpreadsheetRow table instance to sync (optional).
            tab_cell: Cell table instance to sync cell IDs into (optional). Requires
                spsh_cell_tab. Always adds new cell IDs; removes cells no longer in
                any spreadsheet for this ds only if confirm_deletions=True.
            sheet_name: Worksheet name; None uses the first worksheet.
            credentials_path: Path to service-account JSON; None uses OAuth2 user flow.
            confirm_deletions: If True, rows present in the DB but absent from the new
                download are deleted. If False (default), they are reported but kept.
            local_browser: If True (default), OAuth2 opens a local browser window.
                Set to False when running over SSH — a URL is printed to the output
                instead and you paste the confirmation code back.
        """
        from eyewire2_datajoint.utils.gsheets import get_gspread_client, download_sheet_as_csv

        key = {'ds': ds, 'spsh_id': spsh_id}
        existing = self & key

        if len(existing) == 0:
            # First-time setup: insert the URL entry
            if gsheet_url is None:
                raise ValueError("gsheet_url is required for the first sync (no DB entry found).")
            if col_dict is None:
                raise ValueError("col_dict is required for the first sync (no DB entry found).")
            self.add1(ds=ds, spsh_file=gsheet_url, col_dict=col_dict,
                      is_file=False, spsh_id=spsh_id)

        # Fetch stored values; allow col_dict override
        stored_url, stored_col_dict = (self & key).fetch1('spsh_file', 'col_dict')
        effective_url = gsheet_url if gsheet_url is not None else stored_url
        effective_col_dict = col_dict if col_dict is not None else stored_col_dict

        # Download with timestamp
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_path = os.path.join(save_dir, f'spreadsheet_{ds}_{spsh_id}_{ts}.csv')

        gc = get_gspread_client(credentials_path, local_browser=local_browser)
        download_sheet_as_csv(gc, effective_url, csv_path, sheet_name)

        self._apply_csv(key, csv_path, effective_col_dict,
                        spsh_cell_tab, tab_cell, confirm_deletions)

    def sync_csv(self, ds: int, spsh_id: int, csv_path: str,
                 col_dict: dict = None, spsh_cell_tab=None, tab_cell=None,
                 confirm_deletions: bool = False, run_if_name_not_new: bool = False):
        """
        Sync the Spreadsheet + SpreadsheetRow tables from a manually downloaded CSV.

        Use this when you download the sheet from your browser instead of letting
        sync_gsheet() do it. Runs the same cascade: updates latest_csv, inserts /
        updates rows in SpreadsheetRow, and optionally syncs Cell.

        Args:
            ds: Dataset ID.
            spsh_id: Integer ID for this spreadsheet entry.
            csv_path: Path to the manually downloaded CSV file.
            col_dict: Column-mapping dict; uses the stored one if not given.
            spsh_cell_tab: SpreadsheetRow table instance to sync (optional).
            tab_cell: Cell table instance to sync cell IDs into (optional). Requires
                spsh_cell_tab. Always adds new cell IDs; removes cells no longer in
                any spreadsheet for this ds only if confirm_deletions=True.
            confirm_deletions: If True, rows absent from the CSV are deleted, and
                stale cells (see tab_cell above) are removed too.
            run_if_name_not_new : If True, runs the sync even if the CSV filename is not newer than the stored latest_csv.
        """
        key = {'ds': ds, 'spsh_id': spsh_id}
        if not len(self & key):
            raise ValueError(f"No Spreadsheet entry found for {key}. Call add1() first.")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        stored_col_dict = (self & key).fetch1('col_dict')
        effective_col_dict = col_dict if col_dict is not None else stored_col_dict

        self._apply_csv(key, csv_path, effective_col_dict,
                        spsh_cell_tab, tab_cell, confirm_deletions, run_if_name_not_new)

    def _apply_csv(self, key: dict, csv_path: str, col_dict: dict,
                   spsh_cell_tab, tab_cell, confirm_deletions: bool, run_if_name_not_new: bool = False):
        """Update latest_csv and run the SpreadsheetRow + Cell sync cascade."""
        old_csv = (self & key).fetch1('latest_csv')

        if old_csv == csv_path and not run_if_name_not_new:
            print(f"CSV path {csv_path} is the same as the stored latest_csv. Skipping sync.")
            return

        self.update1({**key, 'latest_csv': csv_path})
        print(f"Updated latest_csv → {csv_path}")

        if spsh_cell_tab is not None:
            spsh_cell_tab._sync_rows(key, csv_path, col_dict,
                                     confirm_deletions=confirm_deletions)

        if tab_cell is not None and spsh_cell_tab is not None:
            tab_cell.sync_from_spreadsheet(key['ds'], key['spsh_id'], spsh_cell_tab,
                                           remove=confirm_deletions, prompt=False)


class SpreadsheetRowTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        row : varchar(16)       # Row index from spreadsheet (Index column); stable across proofreading
        -> self.tab_spreadsheet
        ---
        cell = NULL : int64  # Neuroglancer segment ID — may change during proofreading
        nuc = NULL : int64  # Neuroglancer segment ID of the nucleus
        link = NULL : varchar(191)  # Link to the cell in the spreadsheet
        status = NULL: varchar(31)  # Raw label from the spreadsheet
        status_alt = NULL: varchar(31)  # Raw label from the spreadsheet
        req_review = NULL: varchar(31)  # Review status from the spreadsheet
        ais = NULL : enum('Annotated', 'No Axon', 'AC', 'N/A')  # Whether the axon initial segment was annotated
        cellclass = NULL: enum('RGC', 'AC', 'BC', 'HC', 'Glia', 'Nucleus', 'Fragment', 'Vascular', 'Other')
        cellclass_alt = NULL: enum('RGC', 'AC', 'BC', 'HC', 'Glia', 'Nucleus', 'Fragment', 'Vascular', 'Other')
        mesh_status = NULL: enum('OK', 'Incomplete', 'Broken', 'Fragment')  # Human mesh-quality label
        mesh_status_alt = NULL: enum('OK', 'Incomplete', 'Broken', 'Fragment')  # Machine mesh-quality label
        celltype = NULL: varchar(63)  # Raw label from the spreadsheet
        celltype_conf = NULL: varchar(8)  # Confidence in the celltype label
        ew2type = NULL: varchar(31)  # Raw label from the spreadsheet
        ew2type_conf = NULL: varchar(8)  # Confidence in the ew2type label
        ew1type = NULL: varchar(31)  # Raw label from the spreadsheet
        ew1type_conf = NULL: varchar(8)  # Confidence in the ew1type label
        celltype_alt = NULL: varchar(63)  # Raw label from the spreadsheet
        soma_annot_x_vox = NULL : int32  # Soma voxel coordinate (from soma_col)
        soma_annot_y_vox = NULL : int32
        soma_annot_z_vox = NULL : int32
        nuc_annot_x_vox = NULL : int32  # Nucleus voxel coordinate (from nuc_coords_col)
        nuc_annot_y_vox = NULL : int32
        nuc_annot_z_vox = NULL : int32
        """
        return definition

    @property
    @abstractmethod
    def tab_spreadsheet(self):
        return

    @property
    def key_source(self):
        try:
            return self.tab_spreadsheet.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key):
        spsh_file, is_file, col_dict, latest_csv = (self.tab_spreadsheet & key).fetch1(
            'spsh_file', 'is_file', 'col_dict', 'latest_csv')

        print(col_dict)

        if is_file:
            csv_path = spsh_file
        else:
            if not latest_csv:
                raise ValueError(
                    f"No local CSV available for GSheet entry {key}. "
                    "Call sync_gsheet() first to download the sheet."
                )
            csv_path = latest_csv

        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Spreadsheet file {csv_path} does not exist.")

        df = pd.read_csv(csv_path, dtype=str)
        print(f"Loaded {df.shape[0]} rows from spreadsheet: {csv_path}.")

        df_processed = self._process_spreadsheet(df, col_dict, key)

        if df_processed.shape[0] == 0:
            print(f"No valid rows found in spreadsheet {csv_path}. Nothing to add.")
            return

        display(df_processed.head())

        dj_rows = df_processed.to_dict('records')
        print(f'Adding n={len(dj_rows)} rows. First row: {dj_rows[0]}')
        self.insert(dj_rows)

    def _sync_rows(self, key: dict, csv_path: str, col_dict: dict,
                   confirm_deletions: bool = False):
        """
        Smart upsert from a downloaded CSV:
          - Insert rows that are new (not yet in the DB).
          - Update rows where any field changed, using update1() — no cascade.
          - Report rows present in the DB but absent from the CSV.
            Delete them only if confirm_deletions=True.

        Args:
            key: DataJoint restriction dict (e.g. {'ds': 2, 'spsh_id': 1}).
            csv_path: Path to the downloaded CSV.
            col_dict: Column-mapping dictionary.
            confirm_deletions: Whether to delete rows missing from the new CSV.
        """
        df = pd.read_csv(csv_path, dtype=str)
        new_df = self._process_spreadsheet(df, col_dict, key)

        existing_records = (self & key).fetch(as_dict=True)
        existing = pd.DataFrame(existing_records)

        if existing.empty:
            if new_df.shape[0] > 0:
                self.insert(new_df.to_dict('records'), allow_direct_insert=True)
                print(f"[sync_rows] Inserted {len(new_df)} rows (table was empty).")
            return

        pk_cols = list(key.keys()) + ['row']
        data_cols = [c for c in new_df.columns if c not in pk_cols]

        existing_row_ids = set(existing['row'].astype(str))
        new_row_ids = set(new_df['row'].astype(str))

        # --- Insert new rows ---
        truly_new_ids = new_row_ids - existing_row_ids
        if truly_new_ids:
            to_insert = new_df[new_df['row'].isin(truly_new_ids)]
            self.insert(to_insert.to_dict('records'), allow_direct_insert=True)
            print(f"[sync_rows] Inserted {len(truly_new_ids)} new rows.")

        # --- Update changed rows (in-place, no cascade) ---
        existing_idx = existing.set_index('row')
        new_idx = new_df.set_index('row')
        common_ids = existing_row_ids & new_row_ids

        n_updated = 0
        for row_id in common_ids:
            old_vals = existing_idx.loc[row_id, data_cols]
            new_vals = new_idx.loc[row_id, data_cols]
            if not _rows_equal(old_vals, new_vals):
                self.update1({**key, 'row': row_id, **new_vals.to_dict()})
                n_updated += 1

        if n_updated:
            print(f"[sync_rows] Updated {n_updated} rows.")

        # --- Handle rows no longer in the sheet ---
        to_delete_ids = existing_row_ids - new_row_ids
        if to_delete_ids:
            sorted_ids = sorted(to_delete_ids)
            max_shown = 20
            ids_str = (
                str(sorted_ids) if len(sorted_ids) <= max_shown
                else f"{sorted_ids[:max_shown]} ... and {len(sorted_ids) - max_shown} more"
            )
            print(f"[sync_rows] {len(to_delete_ids)} rows are in the DB but not in the "
                  f"new download: {ids_str}")
            if confirm_deletions:
                _safemode = dj.config.get('safemode', True)
                dj.config['safemode'] = False
                try:
                    (self & key & [{'row': r} for r in to_delete_ids]).delete()
                finally:
                    dj.config['safemode'] = _safemode
                print(f"[sync_rows] Deleted {len(to_delete_ids)} rows.")
            else:
                print("[sync_rows] Pass confirm_deletions=True to delete them.")

        if not truly_new_ids and not n_updated and not to_delete_ids:
            print("[sync_rows] No changes detected.")

    def _process_spreadsheet(self, df, col_dict, key):
        """
        Process entire spreadsheet in pandas for efficiency.

        Args:
            df: DataFrame loaded from CSV
            col_dict: Column mapping dictionary
            key: Database key to add to all rows

        Returns:
            Processed DataFrame ready for insertion
        """
        # --- Build row PK (stable identifier, not the segment ID) ---
        row_col = col_dict.get('row_col')
        if row_col and row_col in df.columns:
            row_values = df[row_col].astype(str)
        else:
            # Fallback: 1-based positional index as string
            row_values = pd.Series([str(i + 1) for i in range(len(df))], index=df.index)

        row_null_mask = row_values.isin(NULL_STRINGS) | row_values.isnull()
        if row_null_mask.any():
            warnings.warn(f"{row_null_mask.sum()} rows have null row index and will be skipped.")
        df = df[~row_null_mask].copy()
        row_values = row_values[~row_null_mask]

        dup_mask = row_values.duplicated(keep=False)
        if dup_mask.any():
            dup_rows = row_values[dup_mask].unique()
            warnings.warn(
                f"n={len(dup_rows)} duplicate row indices found: {dup_rows}. Keeping first occurrence."
            )
            keep_mask = ~row_values.duplicated(keep='first')
            df = df[keep_mask].copy()
            row_values = row_values[keep_mask]

        print(f"Processing {df.shape[0]} rows from spreadsheet.")

        if df.shape[0] == 0:
            return pd.DataFrame()

        # --- Handle cell IDs (now nullable — segment IDs change during proofreading) ---
        cell_col = col_dict.get('cell_col')
        if cell_col and cell_col in df.columns:
            require_18_digits = key.get('ds', None) == 2

            def is_valid_id(x):
                if pd.isna(x):
                    return False
                s = str(x)
                return s.isdigit() and (not require_18_digits or len(s) == 18)

            cell_ok = df[cell_col].apply(is_valid_id)

            if 'cell_fallback_col' in col_dict:
                fallback_col = col_dict['cell_fallback_col']
                if fallback_col in df.columns:
                    fallback_ok = df.loc[~cell_ok, fallback_col].apply(is_valid_id)
                    print(f"Used fallback cell ID for {fallback_ok.sum()} rows.")
                    df.loc[~cell_ok & fallback_ok, cell_col] = df.loc[~cell_ok & fallback_ok, fallback_col]
                    cell_ok = df[cell_col].apply(is_valid_id)

            if (~cell_ok).any():
                invalid_ids = df[~cell_ok][cell_col].unique()
                warnings.warn(
                    f"{(~cell_ok).sum()} rows have invalid/missing cell IDs; storing as NULL. "
                    f"Values: {invalid_ids}"
                )

            # Parse directly as int to avoid float64 precision loss on 18-digit segment IDs.
            cell_series = df[cell_col].where(cell_ok).apply(
                lambda x: int(x) if pd.notna(x) else pd.NA
            ).astype('Int64')
        else:
            cell_series = pd.Series([pd.NA] * len(df), index=df.index, dtype='Int64')

        # --- Build result DataFrame ---
        result = pd.DataFrame([key] * len(df), index=df.index)
        result['row'] = row_values.values
        result['cell'] = cell_series

        # String fields: (db_col, col_key, max_len)
        string_fields = [
            ('status',        'status_col',        31),
            ('status_alt',    'status_alt_col',    31),
            ('req_review',    'req_review_col',    31),
            ('celltype',      'celltype_col',      63),
            ('celltype_conf', 'celltype_conf_col',  8),
            ('ew2type',       'ew2type_col',       31),
            ('ew2type_conf',  'ew2type_conf_col',   8),
            ('ew1type',       'ew1type_col',       31),
            ('ew1type_conf',  'ew1type_conf_col',   8),
            ('celltype_alt',  'celltype_alt_col',  63),
        ]

        for db_col, col_key, max_len in string_fields:
            result[db_col] = self._process_string_field(
                df, col_dict, col_key, max_len, row_values
            )

        # Enum fields: (db_col, col_key, allowed_values)
        enum_fields = [
            ('ais',           'ais_col',           {'Annotated', 'No Axon', 'AC', 'N/A'}),
            ('cellclass',     'cellclass_col',     {'RGC', 'AC', 'BC', 'HC', 'Glia', 'Nucleus', 'Fragment', 'Vascular', 'Other'}),
            ('cellclass_alt', 'cellclass_alt_col', {'RGC', 'AC', 'BC', 'HC', 'Glia', 'Nucleus', 'Fragment', 'Vascular', 'Other'}),
            ('mesh_status',     'mesh_status_col',     {'OK', 'Incomplete', 'Broken', 'Fragment'}),
            ('mesh_status_alt', 'mesh_status_alt_col', {'OK', 'Incomplete', 'Broken', 'Fragment'}),
        ]

        for db_col, col_key, allowed_values in enum_fields:
            result[db_col] = self._process_enum_field(
                df, col_dict, col_key, allowed_values, row_values
            )

        result['link'] = self._process_link_field(df, col_dict, row_values)

        soma_coords = self._process_coord_field(
            df, col_dict, row_values, coord_key='soma_col', fallback_key='soma_fallback_col'
        )
        result['soma_annot_x_vox'] = soma_coords['x_vox']
        result['soma_annot_y_vox'] = soma_coords['y_vox']
        result['soma_annot_z_vox'] = soma_coords['z_vox']

        nuc_coords = self._process_coord_field(df, col_dict, row_values, coord_key='nuc_coords_col')
        result['nuc_annot_x_vox'] = nuc_coords['x_vox']
        result['nuc_annot_y_vox'] = nuc_coords['y_vox']
        result['nuc_annot_z_vox'] = nuc_coords['z_vox']

        nuc_series = self._process_numeric_field(df, col_dict, 'nuc_col', row_values, integer=True)
        result['nuc'] = nuc_series.astype('Int64')

        return result.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_col(df, col_dict, col_key):
        """Return the column name if it exists in col_dict and df, else None."""
        col = col_dict.get(col_key)
        return col if col and col in df.columns else None

    @staticmethod
    def _nullify_null_strings(series):
        """Replace null-like strings (produced by .astype(str)) with None."""
        return series.where(~series.isin(NULL_STRINGS), other=None)

    # ------------------------------------------------------------------
    # Field processors
    # ------------------------------------------------------------------

    @staticmethod
    def _process_string_field(df, col_dict, col_key, max_len, row_ids):
        """Vectorized processing of optional string fields."""
        col_name = SpreadsheetRowTemplate._get_col(df, col_dict, col_key)
        if col_name is None:
            return pd.Series([None] * len(df), index=df.index)

        result = SpreadsheetRowTemplate._nullify_null_strings(df[col_name].astype(str))

        if max_len:
            long_mask = result.notnull() & (result.str.len() > max_len)
            if long_mask.any():
                for row, value in zip(row_ids[long_mask], result[long_mask]):
                    warnings.warn(
                        f"Value '{value}' in {col_key} exceeds maximum length of {max_len}. "
                        f"Truncating for row {row}."
                    )
                result[long_mask] = result[long_mask].str[:max_len]

        return result

    @staticmethod
    def _process_enum_field(df, col_dict, col_key, allowed_values, row_ids):
        """Vectorized processing of enum fields with validation."""
        col_name = SpreadsheetRowTemplate._get_col(df, col_dict, col_key)
        if col_name is None:
            return pd.Series([None] * len(df), index=df.index)

        result = SpreadsheetRowTemplate._nullify_null_strings(df[col_name].astype(str))

        invalid_mask = result.notnull() & ~result.isin(allowed_values)
        if invalid_mask.any():
            for row, value in zip(row_ids[invalid_mask], result[invalid_mask]):
                warnings.warn(
                    f"Unexpected value '{value}' for {col_key} in row {row}. "
                    f"Expected one of {allowed_values}. Setting to None."
                )
            result[invalid_mask] = None

        return result

    @staticmethod
    def _process_link_field(df, col_dict, row_ids):
        """Processing of link field with length and format validation."""
        col_name = SpreadsheetRowTemplate._get_col(df, col_dict, 'link_col')
        if col_name is None:
            return pd.Series([None] * len(df), index=df.index)

        result = SpreadsheetRowTemplate._nullify_null_strings(df[col_name].astype(str))

        long_mask = result.notnull() & (result.str.len() > 191)
        if long_mask.any():
            warnings.warn("Links exceed maximum length of 191. Setting to 'ERROR: too long'.")
            result[long_mask] = 'ERROR: too long'

        is_http = result.str.startswith('http').eq(True)
        is_spelunker = result.str.startswith('https://spelunker.cave-explorer.org/').eq(True)
        bad_format_mask = is_http & ~is_spelunker
        if bad_format_mask.any():
            for row, link in zip(row_ids[bad_format_mask], result[bad_format_mask]):
                warnings.warn(f"Unexpected link format for row {row}: {link}")

        return result

    @staticmethod
    def _process_coord_field(df, col_dict, row_ids, coord_key='soma_col', fallback_key=None):
        """Processing of XYZ coordinate fields (parse + voxel-to-micron conversion).

        Args:
            coord_key: col_dict key for the coordinate column (e.g. 'soma_col', 'nuc_coords_col').
            fallback_key: col_dict key for a fallback coordinate column, used only for rows
                where coord_key yields no valid coordinate. If not present in col_dict (or
                its column is missing from df), the fallback step is skipped entirely.

        Returns:
            DataFrame with columns 'x_um', 'y_um', 'z_um'.
        """
        result = pd.DataFrame({
            'x_vox': [None] * len(df),
            'y_vox': [None] * len(df),
            'z_vox': [None] * len(df),
        }, index=df.index)

        col_name = SpreadsheetRowTemplate._get_col(df, col_dict, coord_key)
        if col_name is not None:
            coord_raw = SpreadsheetRowTemplate._nullify_null_strings(df[col_name].astype(str))
            valid_mask = coord_raw.notnull()

            for idx in df.index[valid_mask]:
                coord_val = coord_raw.loc[idx]

                if coord_val in ["-", "N/A", "n/a", "0"]:  # Skip known placeholder values, raise warning for unexpected formats
                    continue

                try:
                    x, y, z = SpreadsheetRowTemplate.infer_xyz_vox(coord_val)
                    result.loc[idx, 'x_vox'] = x
                    result.loc[idx, 'y_vox'] = y
                    result.loc[idx, 'z_vox'] = z
                except Exception as e:
                    warnings.warn(
                        f"Failed to parse coords for row {row_ids.loc[idx]} ({coord_key}): {e}"
                    )

        if fallback_key:
            fallback_col = SpreadsheetRowTemplate._get_col(df, col_dict, fallback_key)
            if fallback_col is not None:
                missing_mask = result['x_vox'].isnull()
                if missing_mask.any():
                    fallback_raw = SpreadsheetRowTemplate._nullify_null_strings(
                        df.loc[missing_mask, fallback_col].astype(str)
                    )
                    n_used = 0
                    for idx in fallback_raw.index[fallback_raw.notnull()]:
                        fallback_val = fallback_raw.loc[idx]

                        if fallback_val in ["-", "N/A", "n/a", "0"]:
                            continue

                        try:
                            x, y, z = SpreadsheetRowTemplate.infer_xyz_vox(fallback_val)
                            result.loc[idx, 'x_vox'] = x
                            result.loc[idx, 'y_vox'] = y
                            result.loc[idx, 'z_vox'] = z
                            n_used += 1
                        except Exception as e:
                            warnings.warn(
                                f"Failed to parse fallback coords for row {row_ids.loc[idx]} ({fallback_key}): {e}"
                            )
                    if n_used:
                        print(f"Used fallback coordinate for {n_used} rows.")

        return result

    @staticmethod
    def _process_numeric_field(df, col_dict, col_key, row_ids, integer: bool = False):
        """Vectorized processing of numeric fields.

        Args:
            integer: If True, parse via int() instead of float to avoid float64
                precision loss for large integers (e.g. 18-digit segment IDs).
        """
        col_name = SpreadsheetRowTemplate._get_col(df, col_dict, col_key)
        if col_name is None:
            dtype = 'Int64' if integer else 'float64'
            return pd.Series([None] * len(df), index=df.index, dtype=dtype)

        original = SpreadsheetRowTemplate._nullify_null_strings(df[col_name].astype(str))

        if integer:
            def _safe_int(x):
                if pd.isna(x):
                    return pd.NA
                try:
                    return int(x)
                except (ValueError, TypeError):
                    return pd.NA
            result = original.apply(_safe_int)
        else:
            result = pd.to_numeric(df[col_name], errors='coerce')

        failed_mask = original.notnull() & result.isna()
        if failed_mask.any():
            kind = 'int' if integer else 'float'
            for row, val in zip(row_ids[failed_mask], df[col_name][failed_mask]):
                warnings.warn(
                    f"Could not convert {col_key} to {kind} for row {row}: {val}"
                )

        return result

    # ------------------------------------------------------------------
    # Coordinate parsing
    # ------------------------------------------------------------------

    @staticmethod
    def infer_xyz_vox(coord_raw):
        """
        Parse XYZ voxel coordinates from a comma-separated string.

        Args:
            coord_raw: Comma-separated string of voxel coordinates (e.g., '50000,32000,800')

        Returns:
            Tuple of (x_vox, y_vox, z_vox) as integers
        """
        try:
            x, y, z = coord_raw.split(',')
            return int(float(x)), int(float(y)), int(float(z))
        except (ValueError, AttributeError) as e:
            raise ValueError(f'Failed to parse coordinates from "{coord_raw}"') from e
