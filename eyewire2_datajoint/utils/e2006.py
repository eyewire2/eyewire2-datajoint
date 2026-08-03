"""Pseudo cell-ID scheme for e2006 (ds=3).

retinal_neuron_data_collection's export_e2006_skeletons.py writes one .swc
file per skeleton *tracing*: `{cell_id}.swc` for a cell with only one
tracing, or `{cell_id}_a.swc`, `{cell_id}_b.swc`, ... for a cell with
several redundant tracings (there is no documented "primary" tracing among
them -- see that script's docstring). DataJoint's `Cell.cell` is an int64
Neuroglancer segment ID, so it can't hold a suffixed id like "203_a"
directly, but each tracing still needs its own Cell/Mesh/Skel row.

The fix: each tracing gets a numeric pseudo id, `cell_id * PSEUDO_ID_SCALE +
suffix_index` (suffix_index 0/1/2/... for a/b/c/...; a single-tracing
cell's only file also gets suffix_index 0), e.g. cell 203's "_a" tracing ->
pseudo id 203000, "_b" -> 203001. `add_pseudo_cell_id` computes this column
for the ingestion side (Spreadsheet/Cell); `resolve_swc_path` inverts it
back to the actual file on disk for Mesh/Skel.
"""
import os

PSEUDO_ID_SCALE = 1000


def _suffix_to_index(suffix: str) -> int:
    if len(suffix) != 1 or not suffix.isalpha():
        raise ValueError(f"Expected a single a-z suffix letter, got {suffix!r}")
    return ord(suffix) - ord('a')


def _index_to_suffix(index: int) -> str:
    if not (0 <= index < 26):
        raise ValueError(
            f"suffix index {index} would need more than one letter -- "
            "that means one cell has >26 redundant tracings, which shouldn't happen"
        )
    return chr(ord('a') + index)


def encode_pseudo_cell_id(cell_id: int, skeleton_id: str) -> int:
    """(203, "203") -> 203000; (203, "203_a") -> 203000; (203, "203_b") -> 203001."""
    cell_id = int(cell_id)
    skeleton_id = str(skeleton_id)
    prefix = str(cell_id)

    if skeleton_id == prefix:
        index = 0
    elif skeleton_id.startswith(prefix + "_"):
        index = _suffix_to_index(skeleton_id[len(prefix) + 1:])
    else:
        raise ValueError(f"skeleton_id {skeleton_id!r} doesn't match cell_id {cell_id}")

    return cell_id * PSEUDO_ID_SCALE + index


def decode_pseudo_cell_id(pseudo_cell_id: int) -> tuple[int, int]:
    """Inverse of encode_pseudo_cell_id's numeric part -> (cell_id, suffix_index)."""
    cell_id, index = divmod(int(pseudo_cell_id), PSEUDO_ID_SCALE)
    return cell_id, index


def swc_filename_candidates(pseudo_cell_id: int) -> list[str]:
    """Candidate .swc filenames for a pseudo cell id, in preference order.

    suffix_index 0 is ambiguous on its own -- it could be the plain
    `{cell_id}.swc` (only one tracing) or `{cell_id}_a.swc` (several
    tracings, this is the first) -- so both are tried for that case.
    """
    cell_id, index = decode_pseudo_cell_id(pseudo_cell_id)
    candidates = [f"{cell_id}.swc"] if index == 0 else []
    candidates.append(f"{cell_id}_{_index_to_suffix(index)}.swc")
    return candidates


def resolve_swc_path(pseudo_cell_id: int, skel_dir: str) -> str:
    """Return the actual .swc path on disk for a pseudo cell id.

    Raises FileNotFoundError if none of the candidate filenames exist.
    """
    for fname in swc_filename_candidates(pseudo_cell_id):
        path = os.path.join(skel_dir, fname)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"No .swc file found for pseudo_cell_id={pseudo_cell_id} in {skel_dir} "
        f"(tried {swc_filename_candidates(pseudo_cell_id)})"
    )


def add_pseudo_cell_id(df, cell_col: str = 'cell_id', skeleton_col: str = 'skeleton_id',
                        out_col: str = 'pseudo_cell_id'):
    """Add a `pseudo_cell_id` column to an e2006_mapping.csv-shaped DataFrame.

    Use the result's `out_col` as the `row_col`/`cell_col` in the COL_DICT
    passed to Spreadsheet().add1()/sync_csv() when ingesting e2006, so each
    tracing (not each cell) becomes its own Cell/SpreadsheetCell row.
    """
    df = df.copy()
    df[out_col] = [
        encode_pseudo_cell_id(cid, sid)
        for cid, sid in zip(df[cell_col], df[skeleton_col])
    ]
    return df
