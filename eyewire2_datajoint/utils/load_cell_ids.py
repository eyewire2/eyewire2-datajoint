import glob
import os
import re
from datetime import date

import numpy as np
import pandas as pd
from eyewire2_datajoint import utils


def load_cell_ids(prefix: str, suffix = "cleaned", ew1 : bool = False) -> pd.DataFrame:
    """
    Loads the cell IDs from a CSV file filtered by the provided prefix and optionally
    switches between different data directories depending on the `ew1` flag.

    :param prefix: The prefix used to filter the relevant CSV file.
    :type prefix: str
    :param ew1: Optional flag to switch between different data paths. Defaults to False.
    :type ew1: bool
    :return: A DataFrame containing the loaded cell information and an additional
             'directory' column indicating the prefix used.
    :rtype: pandas.DataFrame
    """
    data_path = os.path.join(utils.get_data_path(ew1=ew1), 'csv')

    cell_list_filepath = \
        sorted(glob.glob(f"{data_path}/{prefix}-{suffix}-*.csv"),
               key=lambda x: int(x.split("-")[-1].split(".")[0]),
               reverse=True)[0]
    print(f'Loading:', cell_list_filepath)
    df_cells = pd.read_csv(cell_list_filepath)
    df_cells['directory'] = prefix
    df_cells.head()

    return df_cells


def save_df(df_cleaned, prefix, overwrite=False, ew1=False):
    """
    Saves a cleaned DataFrame to a CSV file with a specified prefix. The file will be
    saved in the appropriate directory depending on the provided settings for `ew1`.
    The filename will include today's date in 'YYYYMMDD' format and the specified prefix.
    If the file already exists, it will not overwrite unless the `overwrite` parameter
    is set to `True`.

    :param df_cleaned: The DataFrame that has been cleaned and is to be saved.
    :type df_cleaned: pandas.DataFrame
    :param prefix: The prefix to be used in the filename of the output CSV file.
    :type prefix: str
    :param overwrite: Whether to overwrite the existing CSV file if it exists.
    :type overwrite: bool
    :param ew1: Whether to use the `ew1` directory path for saving the file.
    :type ew1: bool
    :return: None
    """
    output_dir = os.path.join(utils.get_data_path(ew1=ew1), 'csv')
    os.makedirs(output_dir, exist_ok=True)

    # Get today's date as a string in YYYYMMDD format
    today_str = date.today().strftime('%Y%m%d')
    filepath = os.path.join(output_dir, f"{prefix}-{today_str}.csv")

    if os.path.exists(filepath) and not overwrite:
        print(f"File already exists: {filepath}")
    else:
        df_cleaned.to_csv(filepath, index=False)


def split_and_explode(df, cols):
    """
    Splits the values of specified columns in a DataFrame based on CR/LF delimiters
    and expands them into separate rows. Each resulting row corresponds to one value
    from the split column entries, while preserving the other columns. Any missing
    values introduced during the transformation are filled with NaN.

    :param df: The input pandas DataFrame that contains the target columns to be
        split and exploded.
    :type df: pandas.DataFrame
    :param cols: A list of column names in the DataFrame whose values need to be
        split on CR/LF delimiters and expanded into separate rows.
    :type cols: list
    :return: A transformed pandas DataFrame with the specified columns split and
        exploded into multiple rows, while keeping other column data intact.
    :rtype: pandas.DataFrame
    """
    rows = []
    for _, row in df.iterrows():
        # split each target column on CR/LF
        lists = {
            col: [part.strip() for part in re.split(r'[\r\n]+', str(row[col])) if part.strip()]
            for col in cols
        }
        # figure out how many new rows to emit
        max_len = max(len(lst) for lst in lists.values())
        # for any column with only one entry, repeat it; if shorter than max, pad with NaN
        for col, lst in lists.items():
            if len(lst) == 1:
                lists[col] = lst * max_len
            elif len(lst) < max_len:
                lists[col] = lst + [np.nan] * (max_len - len(lst))
        # build one new row per index, preserving other columns if any
        for i in range(max_len):
            new_row = row.to_dict()
            for col in cols:
                new_row[col] = lists[col][i]
            rows.append(new_row)
    return pd.DataFrame(rows)


def get_swc_paths(ew1: bool, kind: str, version_dir='latest', missing='remove', incl_sac=True, incl_gcl=True, to_npz=False):
    if kind == 'norm':
        swc_subdir = 'swc-norm'
    else:
        swc_subdir = 'swc'
    swc_dir = os.path.join(utils.get_data_path(ew1), swc_subdir)
    version_dir = sorted(os.listdir(swc_dir))[-1] if version_dir == 'latest' else version_dir
    swc_dir = os.path.join(swc_dir, version_dir)

    if not os.path.isdir(swc_dir):
        raise FileNotFoundError(f"Directory {swc_dir} does not exist.")

    def clean_list(cell_list):
        if missing == 'remove':
            return [f for f in cell_list if os.path.isfile(f)]
        elif missing in ['error', 'warn']:
            missing_list = [f for f in cell_list if not os.path.isfile(f)]
            if len(missing_list) > 0 and missing == 'error':
                raise FileNotFoundError(f"Missing files: {missing_list}")
            elif len(missing_list) > 0 and missing == 'warn':
                print(f"Warning: Missing files: {missing_list}")
                return [f for f in cell_list if os.path.isfile(f)]
            else:
                return cell_list
        elif missing == 'keep':
            return cell_list
        else:
            raise NotImplementedError(f"{missing=} not implemented. ")

    if incl_sac:
        df_on_sac = utils.load_cell_ids(prefix='sac-on', ew1=ew1)
        df_off_sac = utils.load_cell_ids(prefix='sac-off', ew1=ew1)

        off_path = os.path.join(swc_dir, df_off_sac.directory.iloc[0])
        off_sac_swc_paths = [os.path.join(off_path, f"{cell_id}.swc")
                             for cell_id in df_off_sac['Final SegID']]

        on_path = os.path.join(swc_dir, df_on_sac.directory.iloc[0])
        on_sac_swc_paths = [os.path.join(on_path, f"{cell_id}.swc")
                            for cell_id in df_on_sac['Final SegID']]

        off_sac_swc_paths = clean_list(off_sac_swc_paths)
        on_sac_swc_paths = clean_list(on_sac_swc_paths)
    else:
        off_sac_swc_paths = []
        on_sac_swc_paths = []

    if incl_gcl:
        df_gcl = utils.load_cell_ids(prefix='gcl-calcium' if not ew1 else 'rgc', ew1=ew1)

        gcl_path = os.path.join(swc_dir, df_gcl.directory.iloc[0])
        gcl_swc_paths = [os.path.join(gcl_path, f"{cell_id}.swc")
                             for cell_id in df_gcl['Final SegID']]

        gcl_swc_paths = clean_list(gcl_swc_paths)
    else:
        gcl_swc_paths = []

    if to_npz:
        # Convert SWC paths to NPZ paths
        off_sac_swc_paths = [path.replace('.swc', '.npz') for path in off_sac_swc_paths]
        on_sac_swc_paths = [path.replace('.swc', '.npz') for path in on_sac_swc_paths]
        gcl_swc_paths = [path.replace('.swc', '.npz') for path in gcl_swc_paths]

    return off_sac_swc_paths, on_sac_swc_paths, gcl_swc_paths, swc_dir, version_dir