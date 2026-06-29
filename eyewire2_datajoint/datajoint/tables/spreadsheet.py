import os
import warnings
from abc import abstractmethod
from datetime import datetime

import datajoint as dj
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
        and optionally re-populate the SpreadsheetRow table.

        On each call:
          1. Authenticate via gspread (OAuth2 by default; service account if credentials_path given)
          2. Download the sheet to save_csv_path (overwrites existing file)
          3. Delete the existing (ds, spsh_id) entry if present (cascades to SpreadsheetRow)
          4. Re-insert via add1()
          5. If spsh_cell_tab is given, call spsh_cell_tab.populate({'ds': ds, 'spsh_id': spsh_id})

        Args:
            ds: Dataset ID.
            gsheet_url: Full Google Sheets URL or spreadsheet key.
            col_dict: Column mapping dict (same as used in add1()).
            spsh_id: Fixed integer ID for this spreadsheet entry.
            save_csv_path: Local path to write the CSV backup (overwritten each call).
            spsh_cell_tab: SpreadsheetRow table instance to re-populate (optional).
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


class SpreadsheetRowTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        row : varchar(16)       # Row index from spreadsheet ("Index" column); stable across proofreading
        -> self.tab_spreadsheet
        ---
        cell = NULL : bigint unsigned  # Neuroglancer segment ID — may change during proofreading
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
        ew2type_conf = NULL: varchar(8)  # Confidence in the ew2type label
        ew1type = NULL: varchar(31)  # Raw label from the spreadsheet
        ew1type_conf = NULL: varchar(8)  # Confidence in the ew1type label
        celltype_alt = NULL: varchar(63)  # Raw label from the spreadsheet
        soma_annot_x_um = NULL : float32
        soma_annot_y_um = NULL : float32
        soma_annot_z_um = NULL : float32
        soma_layer = NULL : varchar(8)  # Layer of soma, e.g. GCL for dACs.
        nuc_annot_x_um = NULL : float32  # Nucleus coordinate in µm (from nuc_coords_col)
        nuc_annot_y_um = NULL : float32
        nuc_annot_z_um = NULL : float32
        cutoff_severity = NULL : float32  # Severity of cutoff, if applicable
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
            cell_ok = df[cell_col].apply(
                lambda x: len(str(x)) == 18 and str(x).isdigit() if pd.notna(x) else False
            )

            if 'cell_fallback_col' in col_dict:
                fallback_col = col_dict['cell_fallback_col']
                if fallback_col in df.columns:
                    fallback_ok = df.loc[~cell_ok, fallback_col].apply(
                        lambda x: len(str(x)) == 18 and str(x).isdigit() if pd.notna(x) else False
                    )
                    df.loc[~cell_ok & fallback_ok, cell_col] = df.loc[~cell_ok & fallback_ok, fallback_col]
                    cell_ok = df[cell_col].apply(
                        lambda x: len(str(x)) == 18 and str(x).isdigit() if pd.notna(x) else False
                    )

            if (~cell_ok).any():
                invalid_ids = df[~cell_ok][cell_col].unique()
                warnings.warn(
                    f"{(~cell_ok).sum()} rows have invalid/missing cell IDs; storing as NULL. "
                    f"Values: {invalid_ids}"
                )

            cell_series = pd.to_numeric(df[cell_col].where(cell_ok), errors='coerce').astype('Int64')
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
            ('soma_layer',    'soma_layer_col',     8),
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
        ]

        for db_col, col_key, allowed_values in enum_fields:
            result[db_col] = self._process_enum_field(
                df, col_dict, col_key, allowed_values, row_values
            )

        result['link'] = self._process_link_field(df, col_dict, row_values)

        soma_coords = self._process_coord_field(df, col_dict, row_values, coord_key='soma_col')
        result['soma_annot_x_um'] = soma_coords['x_um']
        result['soma_annot_y_um'] = soma_coords['y_um']
        result['soma_annot_z_um'] = soma_coords['z_um']

        nuc_coords = self._process_coord_field(df, col_dict, row_values, coord_key='nuc_coords_col')
        result['nuc_annot_x_um'] = nuc_coords['x_um']
        result['nuc_annot_y_um'] = nuc_coords['y_um']
        result['nuc_annot_z_um'] = nuc_coords['z_um']

        result['cutoff_severity'] = self._process_numeric_field(
            df, col_dict, 'cutoff_severity_col', row_values
        )

        nuc_series = self._process_numeric_field(df, col_dict, 'nuc_col', row_values)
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
    def _process_coord_field(df, col_dict, row_ids, coord_key='soma_col'):
        """Processing of XYZ coordinate fields (parse + voxel-to-micron conversion).

        Args:
            coord_key: col_dict key for the coordinate column (e.g. 'soma_col', 'nuc_coords_col').

        Returns:
            DataFrame with columns 'x_um', 'y_um', 'z_um'.
        """
        result = pd.DataFrame({
            'x_um': [None] * len(df),
            'y_um': [None] * len(df),
            'z_um': [None] * len(df),
        }, index=df.index)

        col_name = SpreadsheetRowTemplate._get_col(df, col_dict, coord_key)
        if col_name is None:
            return result

        coord_raw = SpreadsheetRowTemplate._nullify_null_strings(df[col_name].astype(str))
        valid_mask = coord_raw.notnull()

        for idx in df.index[valid_mask]:
            try:
                x, y, z = SpreadsheetRowTemplate.infer_xyz_um(coord_raw.loc[idx])
                result.loc[idx, 'x_um'] = x
                result.loc[idx, 'y_um'] = y
                result.loc[idx, 'z_um'] = z
            except Exception as e:
                warnings.warn(
                    f"Failed to parse coords for row {row_ids.loc[idx]} ({coord_key}): {e}"
                )

        return result

    @staticmethod
    def _process_numeric_field(df, col_dict, col_key, row_ids):
        """Vectorized processing of numeric fields using pd.to_numeric."""
        col_name = SpreadsheetRowTemplate._get_col(df, col_dict, col_key)
        if col_name is None:
            return pd.Series([None] * len(df), index=df.index, dtype='float64')

        result = pd.to_numeric(df[col_name], errors='coerce')

        original = SpreadsheetRowTemplate._nullify_null_strings(df[col_name].astype(str))
        failed_mask = original.notnull() & result.isna()
        if failed_mask.any():
            for row, val in zip(row_ids[failed_mask], df[col_name][failed_mask]):
                warnings.warn(
                    f"Could not convert {col_key} to float for row {row}: {val}"
                )

        return result

    # ------------------------------------------------------------------
    # Coordinate parsing
    # ------------------------------------------------------------------

    @staticmethod
    def infer_xyz_um(coord_raw, voxel_size_nm=(16, 16, 40)):
        """
        Parse XYZ voxel coordinates from a comma-separated string and convert to micrometers.

        Args:
            coord_raw: Comma-separated string of voxel coordinates (e.g., '1000,2000,3000')
            voxel_size_nm: Tuple of (x, y, z) voxel sizes in nanometers

        Returns:
            Tuple of (x_um, y_um, z_um)
        """
        try:
            x_vox, y_vox, z_vox = coord_raw.split(',')
            x_vox = float(x_vox)
            y_vox = float(y_vox)
            z_vox = float(z_vox)
        except (ValueError, AttributeError) as e:
            raise ValueError(f'Failed to parse coordinates from "{coord_raw}"') from e

        x_um = (x_vox / 1000.0) * voxel_size_nm[0]
        y_um = (y_vox / 1000.0) * voxel_size_nm[1]
        z_um = (z_vox / 1000.0) * voxel_size_nm[2]

        return x_um, y_um, z_um

    @staticmethod
    def infer_soma_xyz(soma_raw, voxel_size_nm=(16, 16, 40)):
        """Alias for backward compatibility."""
        return SpreadsheetRowTemplate.infer_xyz_um(soma_raw, voxel_size_nm)
