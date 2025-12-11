import re
from collections import defaultdict

import numpy as np
import pandas as pd


def unpack_array_columns(df, col, keep_columns=('z_dens', )):
    expanded = pd.DataFrame(
        df[col].tolist(),
        index=df.index,  # <-- align indices
        columns=[f"{col}_{i + 1}" for i in range(len(df.iloc[0][col]))])

    if col in keep_columns:
        return pd.concat([df, expanded], axis=1)
    else:
        return pd.concat([df.drop(columns=col), expanded], axis=1)


def unpack_cols(df, keep_columns=('z_dens', )):
    cols = [col for col in df.columns if np.asarray(df.iloc[0][col]).ndim == 1]
    for col in cols:
        if col not in df.columns:
            print(f'Skip {col}. Not in dataframe.')
            continue
        df = unpack_array_columns(df, col=col, keep_columns=keep_columns)
    return df


def filter_fragments(df, min_branch_points=2, min_total_length=25, min_height=5):
    n_before = df.shape[0]
    df = df[df['branch_points'] >= min_branch_points]
    df = df[df['total_length'] >= min_total_length]
    df = df[df['height'] >= min_height]
    print(f"Filtered out {n_before - df.shape[0]} fragments. Remaining: {df.shape[0]}.")
    return df


def remove_duplicates(df):
    n_before = df.shape[0]
    df = df[~df.index.duplicated(keep="first")]
    print(f"Removed {n_before - df.shape[0]} duplicate rows.")
    return df


def drop_id_cols(
        df,
        cols=("spsh_id", "z_dens_id", "surface_id", "warper_id", "xy_dens_id", "skel_kws_id",)
):
    for col in cols:
        if not col in df.columns:
            print(f'Skip {col}. Not in dataframe.')
            continue
        df = df.drop(columns=col, axis=1)
    return df


def unpack_category_cols(df, cols=('ais',), defaults=('N/A',)):
    for col, default in zip(cols, defaults):
        if col not in df.columns:
            print(f'Skip {col}. Not in dataframe.')
            continue
        df.loc[df[col].isna(), col] = 'N/A'
        df[col] = df[col].astype('category')
        df[f'{col}_codes'] = df[col].cat.codes
    return df


def clean_cellclass(df):
    for i, row in df.iterrows():
        if not row['cellclass']:
            if row['celltype_alt'] in ['Glia', 'Muller']:
                df.loc[i, 'cellclass'] = 'Glia'

        if row['cellclass'] == 'Muller':
            df.loc[i, 'cellclass'] = 'Glia'

    return df


def clean_df(df, unpack=True, keep_columns=('z_dens', )):
    df = df.reset_index()
    if 'sample_id' in df.columns:
        df['cell-id'] = df['cell']
        df['cell'] = df['cell'].astype(str) + '-' + df['sample_id'].astype(str)
    df = df.set_index('cell')
    df = drop_id_cols(df)
    df = remove_duplicates(df)
    if unpack:
        df = unpack_cols(df, keep_columns=keep_columns)
        df = unpack_category_cols(df)
    df = filter_fragments(df)
    df = clean_cellclass(df)
    return df


def summarize_features(features):
    """
    Summarize feature list by grouping numbered suffixes into ranges.

    Args:
        features: List of feature names

    Returns:
        List of feature names with numbered entries summarized as ranges
    """
    # Dictionary to group features by their base name
    grouped = defaultdict(list)
    non_numbered = []

    for feature in features:
        # Check if feature ends with an underscore followed by a number
        match = re.match(r'^(.+?)_(\d+)$', feature)
        if match:
            base_name = match.group(1)
            number = int(match.group(2))
            grouped[base_name].append(number)
        else:
            non_numbered.append(feature)

    # Build the summarized list
    result = []

    # Add non-numbered features first (in original order)
    seen_bases = set()
    for feature in features:
        match = re.match(r'^(.+?)_(\d+)$', feature)
        if match:
            base_name = match.group(1)
            if base_name not in seen_bases:
                seen_bases.add(base_name)
                numbers = sorted(grouped[base_name])
                min_num = min(numbers)
                max_num = max(numbers)
                result.append(f'{base_name}_{min_num}-{max_num}')
        else:
            result.append(feature)

    return result
