import os
import warnings
from abc import abstractmethod
from datetime import datetime

import datajoint as dj
import numpy as np
import pandas as pd
from IPython.core.display_functions import display

NULL_STRINGS = {'nan', 'NaN', 'None', 'none', 'null', 'Null', ''}


class SpreadsheetTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        spsh_id : tinyint unsigned auto_increment
        ds: tinyint unsigned  # Dataset ID, 1 for Eyewire 1, 2 for Eyewire 2, 3 and higher for other datasets
        ---
        spsh_file: varchar(255)
        is_file: tinyint unsigned
        col_dict: <blob>
        time_stamp : timestamp  # Timestamp of when the Spreadsheet was added
        """
        return definition

    def add1(self, ds: int, spsh_file: str, col_dict: dict, is_file: bool = True, spsh_id: int = None):
        if is_file:
            if not os.path.isfile(spsh_file):
                warnings.warn(f"Spreadsheet file {spsh_file} does not exist.")
            if not spsh_file.endswith('.csv'):
                warnings.warn("Spreadsheet file must be a .csv file.")
        if ds < 1 or ds > 255:
            raise ValueError("ds must be between 1 and 255")

        spsh_files = (self & {'ds': ds}).fetch('spsh_file')
        if spsh_file in spsh_files:
            warnings.warn(f"Spreadsheet file {spsh_file} already exists.")
            return

        time_stamp = datetime.now()

        self.insert1({
            'spsh_id': spsh_id,
            'ds': ds,
            'spsh_file': spsh_file,
            'is_file': int(is_file),
            'col_dict': col_dict,
            'time_stamp': time_stamp
        }, skip_duplicates=True)

    def sync_gsheet(self, ds: int, gsheet_url: str, col_dict: dict, spsh_id: int,
                    save_csv_path: str, spsh_cell_tab=None,
                    sheet_name: str = None, credentials_path: str = None):
        """
        Download a private Google Sheet to save_csv_path, update this table entry,
        and optionally re-populate the SpreadsheetCell table.

        On each call:
          1. Authenticate via gspread (OAuth2 by default; service account if credentials_path given)
          2. Download the sheet to save_csv_path (overwrites existing file)
          3. Delete the existing (ds, spsh_id) entry if present (cascades to SpreadsheetCell)
          4. Re-insert via add1()
          5. If spsh_cell_tab is given, call spsh_cell_tab.populate({'ds': ds, 'spsh_id': spsh_id})

        Args:
            ds: Dataset ID.
            gsheet_url: Full Google Sheets URL or spreadsheet key.
            col_dict: Column mapping dict (same as used in add1()).
            spsh_id: Fixed integer ID for this spreadsheet entry.
            save_csv_path: Local path to write the CSV backup (overwritten each call).
            spsh_cell_tab: SpreadsheetCell table instance to re-populate (optional).
            sheet_name: Worksheet name; None uses the first worksheet.
            credentials_path: Path to service-account JSON; None uses OAuth2 user flow.
        """
        from eyewire2_datajoint.utils.gsheets import get_gspread_client, download_sheet_as_csv

        gc = get_gspread_client(credentials_path)
        download_sheet_as_csv(gc, gsheet_url, save_csv_path, sheet_name)

        key = {'ds': ds, 'spsh_id': spsh_id}
        existing = self & key
        if len(existing) > 0:
            _safemode = dj.config.get('safemode', True)
            dj.config['safemode'] = False
            try:
                existing.delete()
            finally:
                dj.config['safemode'] = _safemode

        self.add1(ds=ds, spsh_file=save_csv_path, col_dict=col_dict,
                  spsh_id=spsh_id, is_file=True)

        if spsh_cell_tab is not None:
            spsh_cell_tab.populate(key)


class SpreadsheetCellTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        cell : bigint unsigned  # Neuroglancer segment ID
        -> self.tab_spreadsheet
        ---
        row = NULL : varchar(8)  # Index of the cell in the spreadsheet
        link = NULL : varchar(191)  # Link to the cell in the spreadsheet
        nuc = NULL : bigint unsigned  # Neuroglancer segment ID of the nucleus
        status = NULL: varchar(31)  # Raw label from the spreadsheet
        status_alt = NULL: varchar(31)  # Raw label from the spreadsheet
        req_review = NULL: varchar(31)  # Review status from the spreadsheet
        ais = NULL : enum('Annotated', 'No Axon', 'AC', 'N/A')  # Whether the axon initial segment was annotated
        cellclass = NULL: enum('RGC', 'AC', 'BC', 'HC', 'Glia', 'Nucleus', 'Fragment', 'Vascular', 'Other')
        cellclass_alt = NULL: enum('RGC', 'AC', 'BC', 'HC', 'Glia', 'Nucleus', 'Fragment', 'Vascular', 'Other')
        celltype = NULL: varchar(63)  # Raw label from the spreadsheet
        celltype_conf = NULL: varchar(8)  # Confidence in the celltype label
        ew2type = NULL: varchar(31)  # Raw label from the spreadsheet
        ew2type_conf = NULL: varchar(8)  # Confidence in the ew1type label
        ew1type = NULL: varchar(31)  # Raw label from the spreadsheet
        ew1type_conf = NULL: varchar(8)  # Confidence in the ew1type label
        celltype_alt = NULL: varchar(63)  # Raw label from the spreadsheet
        soma_annot_x_um = NULL : float32
        soma_annot_y_um = NULL : float32
        soma_annot_z_um = NULL : float32
        soma_layer= NULL : varchar(8)  # Layer of soma, e.g. GCL for dACs.
        cutoff_severity = NULL : float32 # Severity of cutoff, if applicable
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
        spsh_file, is_file, col_dict = (self.tab_spreadsheet & key).fetch1(
            'spsh_file', 'is_file', 'col_dict')

        print(col_dict)

        if not is_file:
            raise ValueError("Spreadsheet is not a file")

        if not os.path.isfile(spsh_file):
            raise FileNotFoundError(f"Spreadsheet file {spsh_file} does not exist.")

        df = pd.read_csv(spsh_file, dtype=str)
        print(f"Loaded {df.shape[0]} rows from spreadsheet: {spsh_file}.")

        df_processed = self._process_spreadsheet(df, col_dict, key)

        if df_processed.shape[0] == 0:
            print(f"No valid rows found in spreadsheet {spsh_file}. Nothing to add.")
            return

        display(df_processed.head())

        dj_rows = df_processed.to_dict('records')
        print(f'Adding n={len(dj_rows)} rows. First row: {dj_rows[0]}')
        self.insert(dj_rows)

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
        cell_col = col_dict['cell_col']

        # Validate and filter cell IDs
        cell_ok = df[cell_col].apply(lambda x: len(str(x)) == 18 and str(x).isdigit() if pd.notna(x) else False)

        if 'cell_fallback_col' in col_dict:
            fallback_col = col_dict['cell_fallback_col']
            fallback_ok = df.loc[~cell_ok, fallback_col].apply(
                lambda x: len(str(x)) == 18 and str(x).isdigit() if pd.notna(x) else False
            )
            df.loc[~cell_ok & fallback_ok, cell_col] = df.loc[~cell_ok & fallback_ok, fallback_col]
            cell_ok = df[cell_col].apply(lambda x: len(str(x)) == 18 and str(x).isdigit() if pd.notna(x) else False)

        if np.any(~cell_ok):
            invalid_ids = df[~cell_ok][cell_col].unique()
            warnings.warn(
                f"Some cell IDs do not have 18 characters. These rows will be ignored: {invalid_ids}"
            )

        df_filt = df[(df[cell_col].notnull()) & cell_ok].copy()
        print(f"Filtered to {df_filt.shape[0]} valid rows.")

        # Handle duplicates
        dup_mask = df_filt.duplicated(subset=[cell_col], keep=False)
        if np.any(dup_mask):
            dup_cells = df_filt[dup_mask][cell_col].unique()
            warnings.warn(
                f"n={len(dup_cells)} duplicate cells found in spreadsheet: {dup_cells}. "
                f"Keeping first occurrence."
            )
            df_filt = df_filt.drop_duplicates(subset=[cell_col], keep='first')

        print(f"After removing duplicates, {df_filt.shape[0]} rows remain.")

        if df_filt.shape[0] == 0:
            return pd.DataFrame()

        # Build result DataFrame — fix: broadcast scalar key dict across all rows
        result = pd.DataFrame([key] * len(df_filt), index=df_filt.index)
        result['cell'] = pd.to_numeric(df_filt[cell_col], errors='coerce').astype('Int64')

        # String fields: (db_col, col_key, max_len)
        string_fields = [
            ('row',           'row_col',           8),
            ('status',        'status_col',        31),
            ('status_alt',    'status_alt_col',    31),
            ('req_review',    'req_review_col',    31),
            ('celltype',      'celltype_col',      63),
            ('celltype_conf', 'celltype_conf_col',  8),
            ('ew2type',       'ew2type_col',       31),
            ('ew2type_conf',  'ew2type_conf_col',   8),
            ('ew1type',       'ew1type_col',       31),
            ('ew1type_conf',  'ew1type_conf_col',   8),
            ('soma_layer',    'soma_layer_col',     8),
            ('celltype_alt',  'celltype_alt_col',  63),
        ]

        for db_col, col_key, max_len in string_fields:
            result[db_col] = self._process_string_field(
                df_filt, col_dict, col_key, max_len, result['cell']
            )

        # Enum fields: (db_col, col_key, allowed_values)
        enum_fields = [
            ('ais',           'ais_col',           {'Annotated', 'No Axon', 'AC', 'N/A'}),
            ('cellclass',     'cellclass_col',     {'RGC', 'AC', 'BC', 'HC', 'Glia', 'Nucleus', 'Fragment', 'Vascular', 'Other'}),
            ('cellclass_alt', 'cellclass_alt_col', {'RGC', 'AC', 'BC', 'HC', 'Glia', 'Nucleus', 'Fragment', 'Vascular', 'Other'}),
        ]

        for db_col, col_key, allowed_values in enum_fields:
            result[db_col] = self._process_enum_field(
                df_filt, col_dict, col_key, allowed_values, result['cell']
            )

        result['link'] = self._process_link_field(df_filt, col_dict, result['cell'])

        soma_cols = self._process_soma_field(df_filt, col_dict, result['cell'])
        result['soma_annot_x_um'] = soma_cols['soma_annot_x_um']
        result['soma_annot_y_um'] = soma_cols['soma_annot_y_um']
        result['soma_annot_z_um'] = soma_cols['soma_annot_z_um']

        result['cutoff_severity'] = self._process_numeric_field(
            df_filt, col_dict, 'cutoff_severity_col', result['cell']
        )

        nuc_series = self._process_numeric_field(df_filt, col_dict, 'nuc_col', result['cell'])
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
    def _process_string_field(df, col_dict, col_key, max_len, cell_ids):
        """Vectorized processing of optional string fields."""
        col_name = SpreadsheetCellTemplate._get_col(df, col_dict, col_key)
        if col_name is None:
            return pd.Series([None] * len(df), index=df.index)

        result = SpreadsheetCellTemplate._nullify_null_strings(df[col_name].astype(str))

        if max_len:
            long_mask = result.notnull() & (result.str.len() > max_len)
            if long_mask.any():
                for cell, value in zip(cell_ids[long_mask], result[long_mask]):
                    warnings.warn(
                        f"Value '{value}' in {col_key} exceeds maximum length of {max_len}. "
                        f"Truncating for cell {cell}."
                    )
                result[long_mask] = result[long_mask].str[:max_len]

        return result

    @staticmethod
    def _process_enum_field(df, col_dict, col_key, allowed_values, cell_ids):
        """Vectorized processing of enum fields with validation."""
        col_name = SpreadsheetCellTemplate._get_col(df, col_dict, col_key)
        if col_name is None:
            return pd.Series([None] * len(df), index=df.index)

        result = SpreadsheetCellTemplate._nullify_null_strings(df[col_name].astype(str))

        invalid_mask = result.notnull() & ~result.isin(allowed_values)
        if invalid_mask.any():
            for cell, value in zip(cell_ids[invalid_mask], result[invalid_mask]):
                warnings.warn(
                    f"Unexpected value '{value}' for {col_key} in cell {cell}. "
                    f"Expected one of {allowed_values}. Setting to None."
                )
            result[invalid_mask] = None

        return result

    @staticmethod
    def _process_link_field(df, col_dict, cell_ids):
        """Processing of link field with length and format validation."""
        col_name = SpreadsheetCellTemplate._get_col(df, col_dict, 'link_col')
        if col_name is None:
            return pd.Series([None] * len(df), index=df.index)

        result = SpreadsheetCellTemplate._nullify_null_strings(df[col_name].astype(str))

        long_mask = result.notnull() & (result.str.len() > 191)
        if long_mask.any():
            warnings.warn("Links exceed maximum length of 191. Setting to 'ERROR: too long'.")
            result[long_mask] = 'ERROR: too long'

        is_http = result.str.startswith('http').eq(True)
        is_spelunker = result.str.startswith('https://spelunker.cave-explorer.org/').eq(True)
        bad_format_mask = is_http & ~is_spelunker
        if bad_format_mask.any():
            for cell, link in zip(cell_ids[bad_format_mask], result[bad_format_mask]):
                warnings.warn(f"Unexpected link format for cell {cell}: {link}")

        return result

    @staticmethod
    def _process_soma_field(df, col_dict, cell_ids):
        """Processing of soma coordinate fields (parse + voxel-to-micron conversion)."""
        result = pd.DataFrame({
            'soma_annot_x_um': [None] * len(df),
            'soma_annot_y_um': [None] * len(df),
            'soma_annot_z_um': [None] * len(df),
        }, index=df.index)

        col_name = SpreadsheetCellTemplate._get_col(df, col_dict, 'soma_col')
        if col_name is None:
            return result

        soma_raw = SpreadsheetCellTemplate._nullify_null_strings(df[col_name].astype(str))
        valid_mask = soma_raw.notnull()

        for idx in df.index[valid_mask]:
            try:
                x, y, z = SpreadsheetCellTemplate.infer_soma_xyz(soma_raw.loc[idx])
                result.loc[idx, 'soma_annot_x_um'] = x
                result.loc[idx, 'soma_annot_y_um'] = y
                result.loc[idx, 'soma_annot_z_um'] = z
            except Exception as e:
                warnings.warn(
                    f"Failed to parse soma coordinates for cell {cell_ids.loc[idx]}: {e}"
                )

        return result

    @staticmethod
    def _process_numeric_field(df, col_dict, col_key, cell_ids):
        """Vectorized processing of numeric fields using pd.to_numeric."""
        col_name = SpreadsheetCellTemplate._get_col(df, col_dict, col_key)
        if col_name is None:
            return pd.Series([None] * len(df), index=df.index, dtype='float64')

        result = pd.to_numeric(df[col_name], errors='coerce')

        # Warn on values that were present but failed to convert
        original = SpreadsheetCellTemplate._nullify_null_strings(df[col_name].astype(str))
        failed_mask = original.notnull() & result.isna()
        if failed_mask.any():
            for cell, val in zip(cell_ids[failed_mask], df[col_name][failed_mask]):
                warnings.warn(
                    f"Could not convert {col_key} to float for cell {cell}: {val}"
                )

        return result

    # ------------------------------------------------------------------
    # Coordinate parsing
    # ------------------------------------------------------------------

    @staticmethod
    def infer_soma_xyz(soma_raw, voxel_size_nm=(16, 16, 40)):
        """
        Parse soma coordinates from raw string and convert from voxels to micrometers.

        Args:
            soma_raw: Comma-separated string of voxel coordinates (e.g., '1000,2000,3000')
            voxel_size_nm: Tuple of (x, y, z) voxel sizes in nanometers

        Returns:
            Tuple of (soma_x_um, soma_y_um, soma_z_um)

        Raises:
            ValueError: If soma_raw cannot be parsed
        """
        try:
            soma_x_voxel, soma_y_voxel, soma_z_voxel = soma_raw.split(',')
            soma_x_voxel = float(soma_x_voxel)
            soma_y_voxel = float(soma_y_voxel)
            soma_z_voxel = float(soma_z_voxel)
        except (ValueError, AttributeError) as e:
            raise ValueError(f'Failed to parse soma coordinates from "{soma_raw}"') from e

        soma_x_um = (soma_x_voxel / 1000.0) * voxel_size_nm[0]
        soma_y_um = (soma_y_voxel / 1000.0) * voxel_size_nm[1]
        soma_z_um = (soma_z_voxel / 1000.0) * voxel_size_nm[2]

        return soma_x_um, soma_y_um, soma_z_um
