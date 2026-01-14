import os
import warnings
from abc import abstractmethod
from datetime import datetime

import datajoint as dj
import numpy as np
import pandas as pd
from IPython.core.display_functions import display
from tqdm import tqdm


class SpreadsheetTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        spsh_id : tinyint unsigned auto_increment
        ew: tinyint unsigned  # Eyewire version
        ---
        spsh_file: varchar(255)
        is_file: tinyint unsigned
        col_dict: longblob
        time_stamp : timestamp  # Timestamp of when the Spreadsheet was added
        """
        return definition

    def add1(self, ew: int, spsh_file: str, col_dict: dict, is_file: bool = True, spsh_id : int = None):
        if is_file:
            if not os.path.isfile(spsh_file):
                warnings.warn(f"Spreadsheet file {spsh_file} does not exist.")
            if not spsh_file.endswith('.csv'):
                warnings.warn("Spreadsheet file must be a .csv file.")
        if ew not in (1, 2):
            raise ValueError("ew must be either 1 or 2")

        spsh_files = (self & {'ew': ew}).fetch('spsh_file')
        if spsh_file in spsh_files:
            warnings.warn(f"Spreadsheet file {spsh_file} already exists.")
            return

        time_stamp = datetime.now()

        self.insert1({
            'spsh_id': spsh_id,
            'ew': ew,
            'spsh_file': spsh_file,
            'is_file': int(is_file),
            'col_dict': col_dict,
            'time_stamp': time_stamp
        }, skip_duplicates=True)


class SpreadsheetCellTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        cell : varchar(18)  # ID of the cell, e.g. '720575940550422693'
        -> self.tab_spreadsheet
        ---
        row = NULL : varchar(8)  # Index of the cell in the spreadsheet
        link = NULL : varchar(191)  # Link to the cell in the spreadsheet
        nuc = NULL : varchar(18)  # ID of the nucleus, e.g. '720575940550422693'
        status = NULL: varchar(31)  # Raw label from the spreadsheet
        status_alt = NULL: varchar(31)  # Raw label from the spreadsheet
        req_review = NULL: varchar(8)  # Review status from the spreadsheet
        ais = NULL : enum('Annotated', 'No Axon', 'AC', 'N/A')  # Whether the axon initial segment was annotated
        cellclass = NULL: enum('RGC', 'AC', 'BC', 'HC', 'Glia')  # Whether the axon initial segment was annotated
        cellclass_alt = NULL: enum('RGC', 'AC', 'BC', 'HC', 'Glia')  # Whether the axon initial segment was annotated
        celltype = NULL: varchar(63)  # Raw label from the spreadsheet
        celltype_alt = NULL: varchar(63)  # Raw label from the spreadsheet
        celltype_conf = NULL: varchar(8)  # Confidence in the celltype label
        ew1type = NULL: varchar(31)  # Raw label from the spreadsheet
        ew1type_conf = NULL: varchar(8)  # Confidence in the ew1type label
        soma_annot_x_um = NULL : float
        soma_annot_y_um = NULL : float
        soma_annot_z_um = NULL : float
        soma_layer= NULL : varchar(8)  # Layer of soma, e.g. GCL for dACs.
        cutoff_severity = NULL : float # Severity of cutoff, if applicable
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
            raise

        if not os.path.isfile(spsh_file):
            raise FileNotFoundError(f"Spreadsheet file {spsh_file} does not exist.")

        df = pd.read_csv(spsh_file, dtype=str)

        print(f"Loaded {df.shape[0]} rows from spreadsheet: {spsh_file}.")

        cell_ok = df[col_dict['cell_col']].apply(lambda x: len(str(x)) == 18)

        if 'cell_fallback_col' in col_dict:
            df.loc[~cell_ok, col_dict['cell_col']] = df.loc[~cell_ok, col_dict['cell_fallback_col']]
            cell_ok = df[col_dict['cell_col']].apply(lambda x: len(str(x)) == 18)

        if np.any(~cell_ok):
            warnings.warn(f"Some cell IDs do not have 18 characters. These rows will be ignored:"
                          f"{df[~cell_ok][col_dict['cell_col']].unique()}")

        df_filt = df[(df[col_dict['cell_col']].notnull()) & cell_ok]

        print(f"Filtered to {df_filt.shape[0]} valid rows.")

        cells, counts = np.unique(df_filt[col_dict['cell_col']], return_counts=True)
        if np.any(counts > 1):
            dup_cells = cells[counts > 1]
            warnings.warn(f"n={len(dup_cells)} duplicate cells found in spreadsheet: {dup_cells}. Keeping first occurrence.")
            df_filt = df_filt.drop_duplicates(subset=[col_dict['cell_col']], keep='first')

        print(f"After removing duplicates, {df_filt.shape[0]} rows remain.")

        if df_filt.shape[0] == 0:
            print(f"No valid rows found in spreadsheet {spsh_file}. Nothing to add.")
            return

        def filter_strings(v, max_len=63):
            if v.lower() in {'nan', 'none', 'null', ''}:
                return None
            if len(v) > max_len:
                warnings.warn(f"Value {v} exceeds maximum length of {max_len}.")
                return v[:max_len]
            return v

        display(df_filt.head())

        dj_rows = []
        for i, r in tqdm(df_filt.iterrows()):
            try:
                cell = str(r[col_dict['cell_col']])
                if len(cell) != 18 and 'cell_fallback_col' in col_dict:
                    cell = str(r[col_dict['cell_fallback_col']])
                row = str(r[col_dict['row_col']]) if 'row_col' in col_dict else None
                link = str(r[col_dict['link_col']]) if 'link_col' in col_dict else None
                if len(link) > 191:
                    warnings.warn(f"Link\n:{link}\nexceeds maximum length of {len(link)}.")
                    link = 'ERROR: too long'
                if link.startswith('http') and not link.startswith('https://spelunker.cave-explorer.org/'):
                    warnings.warn(f"Is this link correct: {link} for cell {cell}?")
                nuc = filter_strings(str(r[col_dict['nuc_col']]), max_len=18)
                status = filter_strings(str(r[col_dict['status_col']]), max_len=31)
                status_alt = filter_strings(str(r[col_dict.get('status_alt_col', 'status_col')]), max_len=31)
                req_review = filter_strings(str(r[col_dict['req_review_col']]), max_len=8)
                ais = filter_strings(str(r[col_dict['ais_col']]), max_len=12)
                if ais not in {None, 'Annotated', 'No Axon', 'AC', 'N/A'}:
                    warnings.warn(f"Unexpected value for ais: {ais} for cell {cell}. Setting to None.")
                    ais = None
                cellclass = filter_strings(str(r[col_dict['cellclass_col']]), max_len=8)
                if cellclass not in {None, 'RGC', 'AC', 'BC', 'HC', 'Glia'}:
                    warnings.warn(f"Unexpected value for cellclass: {cellclass} for cell {cell}. Setting to None.")
                    cellclass = None
                cellclass_alt = filter_strings(str(r[col_dict['cellclass_alt_col']]), max_len=8)
                if cellclass_alt not in {None, 'RGC', 'AC', 'BC', 'HC', 'Glia'}:
                    warnings.warn(f"Unexpected value for cellclass_alt: {cellclass_alt} for cell {cell}. Setting to None.")
                    cellclass_alt = None

                celltype = filter_strings(str(r[col_dict['celltype_col']]), max_len=63)
                celltype_alt = filter_strings(str(r[col_dict['celltype_alt_col']]), max_len=63)
                celltype_conf = filter_strings(str(r[col_dict['celltype_conf_col']]), max_len=8)

                ew1type = filter_strings(str(r[col_dict['ew1type_col']]), max_len=31)
                ew1type_conf = filter_strings(str(r[col_dict['ew1type_conf_col']]), max_len=8)

                soma_layer = filter_strings(str(r[col_dict['soma_layer_col']]), max_len=8)

                cutoff_severity = float(r[col_dict['cutoff_severity_col']]) if pd.notna(r[col_dict['cutoff_severity_col']]) else None
            except Exception as e:
                raise ValueError(f"Failed to process index {i}: row {r}") from e

            soma_raw = str(r[col_dict['soma_col']])
            soma_x, soma_y, soma_z = None, None, None
            if soma_raw is not None:
                try:
                    soma_x, soma_y, soma_z = self.infer_soma_xyz(soma_raw)
                except:
                    pass

            dj_rows.append({
                **key,
                'cell': cell,
                'row': row,
                'link': link,
                'nuc': nuc,
                'ais': ais,
                'status': status,
                'status_alt': status_alt,
                'req_review': req_review,
                'cellclass': cellclass,
                'cellclass_alt': cellclass_alt,
                'celltype': celltype,
                'celltype_alt': celltype_alt,
                'celltype_conf': celltype_conf,
                'ew1type': ew1type,
                'ew1type_conf': ew1type_conf,
                'soma_annot_x_um': soma_x,
                'soma_annot_y_um': soma_y,
                'soma_annot_z_um': soma_z,
                'soma_layer': soma_layer,
                'cutoff_severity': cutoff_severity,
            })

        print(f'adding n={len(dj_rows)}: {dj_rows[0]} ...')

        self.insert(dj_rows)

    @staticmethod
    def infer_soma_xyz(soma_raw, voxel_size_nm=(16, 16, 40)):
        try:
            soma_x_voxel, soma_y_voxel, soma_z_voxel = soma_raw.split(',')
        except ValueError as e:
            raise ValueError(f'Failed to get soma coords from {soma_raw}') from e
        soma_x_voxel = float(soma_x_voxel)
        soma_y_voxel = float(soma_y_voxel)
        soma_z_voxel = float(soma_z_voxel)

        soma_x_um = (soma_x_voxel / 1000.) * voxel_size_nm[0]
        soma_y_um = (soma_y_voxel / 1000.) * voxel_size_nm[1]
        soma_z_um = (soma_z_voxel / 1000.) * voxel_size_nm[2]

        return soma_x_um, soma_y_um, soma_z_um
