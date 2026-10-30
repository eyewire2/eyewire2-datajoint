"""
Coords -> latest seg (root) ID, looked up freshly from the segmentation.

Every lookup (1) reads the supervoxel at the coord from the current segmentation (parallel,
1000 coords per batch) and (2) fetches that supervoxel's current root from the chunkedgraph
(batched). No previously stored supervoxel is ever reused: a local segmentation edit
("redraw") can orphan a stored supervoxel so it points nowhere, whereas the coordinate stays
valid. A failing coord gets an error message; it never aborts the run.

Independent of the database -- the spreadsheet scripts in scripts/0_update_spreadsheet use
this directly on the sheet's Nuc/Soma coords.
"""

import logging

import pandas as pd

from eyewire2_datajoint.utils.coords import parse_coords
from eyewire2_datajoint.utils.lazy_client import LazyCloudVolume
from eyewire2_datajoint.utils.spreadsheet import heal_coord

logger = logging.getLogger(__name__)

CV_PATH = "graphene://middleauth+https://minnie.microns-daf.com/segmentation/table/stroeh_mouse_retina/"


def get_cloudvolume():
    """Graphene CloudVolume of the segmentation (created lazily on first use)."""
    return LazyCloudVolume(CV_PATH, use_https=True, progress=False)


def _read_supervoxels(cv, coords, chunk_size, tqdm):
    """{coord: sv_id} and {coord: error} for the given unique (x, y, z) int tuples."""
    sv_at, errors = {}, {}
    chunks = [coords[i:i + chunk_size] for i in range(0, len(coords), chunk_size)]
    for chunk in tqdm(chunks, desc="reading supervoxels"):
        try:
            # Concurrent single-voxel reads at the current mip, i.e. the same voxel
            # cv[x, y, z] reads (scattered_points would instead treat coords as mip 0).
            res = cv.image.download_points(chunk, cv.mip)
            sv_at.update({tuple(int(v) for v in pt): int(sv) for pt, sv in res.items()})
        except Exception:
            # One bad coord (e.g. out of bounds) fails the whole chunk -- isolate it.
            for x, y, z in chunk:
                try:
                    sv_at[(x, y, z)] = int(cv[x, y, z].item())
                except Exception as e:
                    errors[(x, y, z)] = f"supervoxel lookup failed: {e}"

    for coord in [c for c, sv in sv_at.items() if sv == 0]:
        del sv_at[coord]
        errors[coord] = "Supervoxel ID is 0 -- outside segmentation"
    return sv_at, errors


def _get_roots(cv, sv_ids, chunk_size, tqdm):
    """{sv_id: root_id} and {sv_id: error} for the current (latest) roots."""
    sv_ids = sorted(set(sv_ids))
    roots, errors = {}, {}
    chunks = [sv_ids[i:i + chunk_size] for i in range(0, len(sv_ids), chunk_size)]
    for chunk in tqdm(chunks, desc="fetching roots"):
        try:
            roots.update(zip(chunk, (int(r) for r in cv.get_roots(chunk))))
        except Exception:
            for sv_id in chunk:
                try:
                    roots[sv_id] = int(cv.get_roots([sv_id])[0])
                except Exception as e:
                    errors[sv_id] = f"root lookup failed: {e}"

    for sv_id in [s for s, r in roots.items() if r == 0]:
        del roots[sv_id]
        errors[sv_id] = "root lookup returned 0"
    return roots, errors


def resolve_seg_ids(cv, coords, chunk_size: int = 1000, display_progress: bool = True) -> dict:
    """Look up the current supervoxel and latest root ID at each voxel coord.

    Args:
        cv: Graphene CloudVolume (see `get_cloudvolume`).
        coords: Iterable of (x, y, z) voxel coords at the CloudVolume's mip, as cv[x, y, z].
            Duplicates are looked up once.
        chunk_size: Coords per batched supervoxel read (roots are fetched in batches 10x
            this size).
        display_progress: If True (default), show tqdm progress bars.

    Returns:
        {(x, y, z): {'super_vox_id': int | None, 'seg_id': int | None, 'error_msg': str | None}}
    """
    coords = sorted({tuple(int(v) for v in c) for c in coords})
    if not coords:
        return {}

    if display_progress:
        from tqdm import tqdm
    else:
        tqdm = lambda x, **kw: x  # noqa: E731

    sv_at, sv_errors = _read_supervoxels(cv, coords, chunk_size, tqdm)
    roots, root_errors = _get_roots(cv, sv_at.values(), chunk_size * 10, tqdm)

    results = {}
    for coord in coords:
        sv_id = sv_at.get(coord)
        seg_id = roots.get(sv_id) if sv_id is not None else None
        error = sv_errors.get(coord) if sv_id is None else root_errors.get(sv_id)
        results[coord] = {'super_vox_id': sv_id, 'seg_id': seg_id, 'error_msg': error}

    n_ok = sum(r['seg_id'] is not None for r in results.values())
    logger.info(f"{n_ok}/{len(results)} coord(s) resolved to a root ({len(results) - n_ok} failed)")
    return results


def log_failures(results, max_shown: int = 50):
    """Warn with each coord of `results` that could not be resolved, and why."""
    failed = [(c, r['error_msg']) for c, r in sorted(results.items()) if r['seg_id'] is None]
    if not failed:
        return
    lines = "\n".join(f"  {c}: {err}" for c, err in failed[:max_shown])
    more = f"\n  ... and {len(failed) - max_shown} more" if len(failed) > max_shown else ""
    logger.warning(f"{len(failed)} coord(s) could not be resolved to a seg id "
                   f"(rows keep their old values):\n{lines}{more}")


def row_to_voxel(df, coord_col):
    """{row: (x, y, z)} for the rows of `df` whose `coord_col` ("x, y, z" string) parses."""
    tmp = pd.DataFrame({'coord': df[coord_col].apply(heal_coord)})
    parse_coords(tmp, 'coord', 'vox')
    valid = (tmp[['vox_x', 'vox_y', 'vox_z']] != -1).all(axis=1)
    return {
        i: (int(x), int(y), int(z))
        for i, x, y, z in zip(tmp.index[valid], tmp['vox_x'][valid], tmp['vox_y'][valid], tmp['vox_z'][valid])
    }


def lookup_series(results, field):
    """`field` of each successfully resolved coord as a str Series indexed by (x, y, z) --
    str, like every other column of the dtype=str-loaded spreadsheet."""
    ok = {c: str(r[field]) for c, r in results.items() if r[field] is not None}
    if not ok:
        return pd.Series(dtype=str)
    return pd.Series(list(ok.values()), index=pd.MultiIndex.from_tuples(list(ok.keys())))
