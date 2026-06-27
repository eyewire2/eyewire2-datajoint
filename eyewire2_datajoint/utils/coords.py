import pandas as pd


def parse_coords(df, source_col, out_prefix, sentinel=-1):
    """Parse a 'x,y,z' string column into three integer columns on `df`.

    Invalid rows get `sentinel` in all three output columns.
    Returns a (n_valid, n_wrong_length, n_non_numeric) tuple.
    """
    parts = (
        df[source_col]
        .fillna("")
        .str.replace(r"\s+", "", regex=True)
        .str.split(",")
    )

    wrong_length = parts.str.len() != 3
    coords = pd.DataFrame(parts.tolist(), index=df.index).reindex(columns=[0, 1, 2])

    x = pd.to_numeric(coords[0], errors="coerce")
    y = pd.to_numeric(coords[1], errors="coerce")
    z = pd.to_numeric(coords[2], errors="coerce")

    non_numeric = ~wrong_length & (x.isna() | y.isna() | z.isna())
    valid = ~wrong_length & ~non_numeric

    df[f"{out_prefix}_x"] = x.where(valid, sentinel).astype(int)
    df[f"{out_prefix}_y"] = y.where(valid, sentinel).astype(int)
    df[f"{out_prefix}_z"] = z.where(valid, sentinel).astype(int)

    return int(valid.sum()), int(wrong_length.sum()), int(non_numeric.sum())