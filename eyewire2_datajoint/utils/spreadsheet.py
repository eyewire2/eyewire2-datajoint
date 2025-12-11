import os

import pandas as pd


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