"""
Flag rows of the latest main spreadsheet that need human review, and write them to a CSV
that can be uploaded to Google Sheets (ID columns + context columns + the reasons).

Run where the cached neuroglancer JSON states are readable (the JsonState table caches
every link as `{cell}_{row}_{state_id}.json` under morphologies-ew2/json):

    uv run eyewire2_datajoint/scripts/0_update_spreadsheet/find_review_cases.py --config eyewire2_datajoint/scripts/0_update_spreadsheet/find_review_cases.yaml

Checks (one or more reason codes per flagged row):

    bad_coord            Nuc/Soma Coords present but unparseable (e.g. "0", "-") or out of volume bounds
    bad_id               Proofread/Latest Seg/Nuc ID is not a root ID (supervoxel ID, coords, link, 0, ...)
    nuc_eq_soma          (1) nuc and soma coords identical, or Latest/Proofread NucID == SegID
    swapped              (2) NucID of one pair equals SegID of the other (Latest vs Proofread)
    link_outdated        (3) the link's segmentation layers contain outdated root IDs; only kept
                         when the edit size can't be judged (see check_edit_size)
    link_edit_major      the outdated link segment overlaps the current cell/nucleus < edit_min_kept
                         (L2 chunks) in either direction; reason text says where (cached mesh)
    link_not_cached      the link's JSON state is not in the cache (run JsonState first)
    soma_far_from_skel   (4) soma coord > max_soma_skel_dist_um (xy) from the skeleton soma
    nuc_soma_far         (5) nuc and soma coords > max_nuc_soma_dist_um apart
    link_mismatch        (6) Latest SegID not visible in the link, and the link shows neither
                         an outdated Proofread SegID nor an older version of the cell (lineage)
    link_nuc_missing     (5/6) link shows neither Latest nor Proofread NucID
    link_extra_segments  link shows visible segments besides cell and nucleus (non-root IDs named)
    link_soma_mismatch   (4/5) link's soma point > max_link_soma_dist_um from Soma Coords
    annot_soma           (7) link does not have exactly one soma annotation
    annot_ais            (7) "AIS annotated?" == Annotated but link has != 1 AIS annotation

Chunkedgraph calls (skip all with --offline, which disables link_outdated and reduces
link_mismatch to "neither Latest nor Proofread SegID visible"): one batched is_latest_roots
over all visible link segments, plus a per-segment get_latest_roots only for links that show
neither Latest SegID nor an outdated Proofread SegID but do have outdated segments.

Rows marked Exclude are checked too (review.include_excluded, or --skip-excluded).

With --autoheal (or review.autoheal), reliably fixable rows are fixed in the output CSV;
fixed rows get Updater="Auto" and a brief Update comment, the rest is left for human
correctors (see autoheal_rows()). Rows verified against their link (link shows exactly Latest
SegID + Latest NucID and one soma point at Soma Coords; see verify_and_fill_proofread_ids)
get Proofread NucID/SegID filled from the Latest IDs and, if nothing else is flagged, are left
out of the review list and written to `<sheet> review_cases autofixed.csv` instead.

Each code has a severity (SEVERITY, 4 = critical ... 1 = low; override via review.severity);
a row's Severity is the max over its codes, and the output is sorted by it (then by number of
codes, then sheet order).

Writes `<sheet> review_cases.csv` (one row per flagged sheet row) and
`<sheet> review_cases report.csv` (count and severity per reason code) next to the sheet.
"""

import argparse
import glob
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eyewire2_datajoint.paths import DEFAULT_DATA_ROOT, DEFAULT_MORPHOLOGIES_ROOT
from eyewire2_datajoint.utils import json_annots
from eyewire2_datajoint.utils import spreadsheet as spsh_utils
from eyewire2_datajoint.utils.io import load_config
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)

VOXEL_SIZE_UM = np.array([16, 16, 40]) / 1000
VOXEL_BOUNDS = np.array([[0, 0, 0], [81919, 81919, 2064]])
ROOT_ID_RE = re.compile(r'^7205759\d{11}$')

EXCLUDE_COL = 'Exclude (empty will be treated as Include)'
ID_COLS = ['Latest NucID', 'Latest SegID', 'Proofread NucID', 'Proofread SegID']
OUT_COLS = ['Index', 'Nuc Coords', 'Latest NucID', 'Soma Coords', 'Latest SegID',
            'Proofread NucID', 'Proofread SegID', 'Proofread Link', 'Status',
            'Proofreader 1', 'Cell Class', 'AIS annotated?', EXCLUDE_COL]

REASON_TEXT = {
    'bad_coord': 'coords unparseable or out of bounds',
    'bad_id': 'ID column holds no valid root ID',
    'nuc_eq_soma': 'nuc and soma point to the same segment/coord',
    'swapped': 'nuc and seg IDs swapped',
    'link_outdated': 'link shows outdated segments',
    'link_edit_major': 'cell was edited substantially since the link was saved',
    'link_not_cached': 'link JSON not cached',
    'soma_far_from_skel': 'soma coord not at skeleton soma',
    'nuc_soma_far': 'nuc and soma coords far apart (different cells?)',
    'link_mismatch': 'link does not contain the cell',
    'link_nuc_missing': 'link does not show the nucleus',
    'link_extra_segments': 'link shows segments other than cell and nucleus',
    'link_soma_mismatch': 'link soma point differs from Soma Coords',
    'annot_soma': 'link soma annotation count != 1',
    'annot_ais': 'AIS marked Annotated but link AIS count != 1',
}

# 4 critical (row identity/coords broken), 3 high (likely wrong cell), 2 medium (link or
# annotation needs fixing), 1 low (cosmetic / pipeline). A row's Severity is the max over its
# codes. Overridable per code via review.severity in the config.
SEVERITY = {
    'bad_coord': 4, 'bad_id': 4, 'swapped': 4, 'nuc_eq_soma': 4,
    'nuc_soma_far': 3, 'soma_far_from_skel': 3, 'link_mismatch': 3, 'link_edit_major': 3,
    'link_outdated': 2, 'link_soma_mismatch': 2, 'annot_soma': 2, 'annot_ais': 2,
    'link_extra_segments': 1, 'link_nuc_missing': 1, 'link_not_cached': 1,
}


def _progress(items, total, what, every_s=10):
    """Yield from `items`, logging count, rate and ETA at most every `every_s` seconds (and
    at the end). Log lines rather than a tqdm bar so progress also shows in --log-file."""
    t0 = last = time.time()
    logger.info(f"{what}: 0/{total}")
    n = 0
    for n, x in enumerate(items, 1):
        yield x
        now = time.time()
        if now - last >= every_s or n == total:
            rate = n / max(now - t0, 1e-3)
            logger.info(f"{what}: {n}/{total} ({100 * n / max(total, 1):.0f}%), "
                        f"{rate:.1f}/s, elapsed {now - t0:.0f} s, ETA {(total - n) / rate:.0f} s")
            last = now
    if n != total:
        logger.info(f"{what}: done, {n} items in {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def parse_voxels(series):
    """(n, 3) float array of voxel coords; NaN rows for blank/unparseable entries, plus a
    bool mask of entries that are present but unparseable."""
    out = np.full((len(series), 3), np.nan)
    bad = np.zeros(len(series), bool)
    for i, v in enumerate(series):
        if not isinstance(v, str) or not v.strip():
            continue
        parts = [p for p in re.split(r'[,\s()]+', v.strip()) if p]
        try:
            assert len(parts) == 3
            out[i] = [float(p) for p in parts]
        except (AssertionError, ValueError):
            bad[i] = True
    return out, bad


def state_id_from_link(link):
    if not isinstance(link, str):
        return None
    m = re.search(r'/nglstate/api/v1/(\d+)\s*$', link.strip())
    return m.group(1) if m else None


def index_json_cache(json_dir):
    """{state_id: path} of cached JSON states named `{cell}_{row}_{state_id}.json`."""
    logger.info(f"Listing JSON cache {json_dir} ...")
    t0 = time.time()
    files = glob.glob(os.path.join(json_dir, '*.json'))
    cache = {Path(f).stem.rsplit('_', 1)[-1]: f for f in files}
    logger.info(f"JSON cache: {len(cache)} states in {json_dir} (listed in {time.time() - t0:.0f} s)")
    return cache


def load_export(export_path=None, export_dir=None):
    """Skeleton soma per sheet row from the newest loadable all_cells export. Exports can
    be incomplete copies, so older ones are tried if the newest doesn't load."""
    paths = [export_path] if export_path else sorted(
        glob.glob(os.path.join(export_dir, 'df_all_cells_*.pickle')), reverse=True)
    cols = ['rows', 'post_has_soma', 'soma_x_um', 'soma_y_um']
    for p in paths:
        logger.info(f"Loading export {p} ...")
        try:
            df = pd.read_pickle(p)
        except Exception as e:
            logger.warning(f"Could not load export {p}: {e}")
            continue
        logger.info(f"Loaded export {p}")
        df = df.reset_index()[['cell'] + cols]
        df['row'] = df['rows'].str.split(',')
        df = df.explode('row')
        df['row'] = df['row'].str.strip()
        return df.drop_duplicates('row').set_index('row')
    logger.warning("No loadable export -- skipping soma_far_from_skel")
    return None


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------

def check_coords_and_ids(df, flags, extra, max_nuc_soma_dist_um):
    nuc, nuc_bad = parse_voxels(df['Nuc Coords'])
    soma, soma_bad = parse_voxels(df['Soma Coords'])
    for arr, bad, name in [(nuc, nuc_bad, 'Nuc'), (soma, soma_bad, 'Soma')]:
        oob = np.any((arr < VOXEL_BOUNDS[0]) | (arr > VOXEL_BOUNDS[1]), axis=1)
        for i in np.flatnonzero(bad | oob):
            flags[i].append(('bad_coord', f'{name} Coords {df.iloc[i][f"{name} Coords"]!r}'))
        arr[bad | oob] = np.nan

    for c in ID_COLS:
        s = df[c]
        bad = s.notna() & ~s.astype(str).str.strip().str.match(ROOT_ID_RE)
        for i in np.flatnonzero(bad.values):
            v = str(s.iloc[i])
            hint = ' (supervoxel ID?)' if re.fullmatch(r'\d{16,18}', v) else ''
            flags[i].append(('bad_id', f'{c} {v!r}{hint}'))

    ln, ls, pn, ps = (df[c].where(df[c].astype(str).str.match(ROOT_ID_RE)).to_numpy(object) for c in ID_COLS)
    eq_checks = [
        ('nuc_eq_soma', 'Nuc Coords == Soma Coords', np.all(nuc == soma, axis=1)),
        ('nuc_eq_soma', 'Latest NucID == Latest SegID', pd.notna(ln) & (ln == ls)),
        ('nuc_eq_soma', 'Proofread NucID == Proofread SegID', pd.notna(pn) & (pn == ps)),
        ('swapped', 'Latest NucID == Proofread SegID', pd.notna(ln) & (ln == ps) & (ln != ls)),
        ('swapped', 'Latest SegID == Proofread NucID', pd.notna(ls) & (ls == pn) & (ln != ls)),
    ]
    for i in np.flatnonzero(np.any([m for *_, m in eq_checks], axis=0)):
        for code in ('nuc_eq_soma', 'swapped'):
            sub = [text for c, text, m in eq_checks if c == code and m[i]]
            if sub:
                flags[i].append((code, ', '.join(sub)))

    dist = np.linalg.norm((nuc - soma) * VOXEL_SIZE_UM, axis=1)
    extra['nuc_soma_dist_um'] = np.round(dist, 1)
    for i in np.flatnonzero(dist > max_nuc_soma_dist_um):
        flags[i].append(('nuc_soma_far', f'{dist[i]:.0f} um'))
    return soma


def check_skel_soma(df, soma_vox, export, flags, extra, max_soma_skel_dist_um):
    if export is None:
        return
    sk = export.reindex(df['Index'].values)
    soma_xy = soma_vox[:, :2] * VOXEL_SIZE_UM[:2]
    dist = np.linalg.norm(soma_xy - sk[['soma_x_um', 'soma_y_um']].to_numpy(float), axis=1)
    dist[sk['post_has_soma'].to_numpy() != 1] = np.nan  # skeleton without a detected soma
    extra['soma_skel_dist_um'] = np.round(dist, 1)
    for i in np.flatnonzero(dist > max_soma_skel_dist_um):
        flags[i].append(('soma_far_from_skel', f'{dist[i]:.0f} um (xy) from skeleton of {sk["cell"].iloc[i]}'))


def _layer_segments(state):
    """(visible, hidden) segment ID strings over all segmentation layers. Neuroglancer stores
    hidden segments in `segments` too, prefixed with '!'."""
    vis, hid = [], []
    for layer in state.get('layers', []):
        if layer.get('type') != 'segmentation':
            continue
        for s in layer.get('segments', []):
            s = str(s)
            (hid if s.startswith('!') else vis).append(s.lstrip('!'))
    return vis, hid


def _soma_annot_um(state):
    """(x, y, z) in um of the link's soma annotation if there is exactly one, else None.
    Points are stored at 4 nm (inputDimensions) or 16 nm xy, see json_annots."""
    layers = [l for l in state.get('layers', []) if l.get('type') == 'annotation'
              and 'soma' in l.get('name', '').lower() and l.get('annotations')]
    if len(layers) != 1 or len(layers[0]['annotations']) != 1:
        return None
    try:
        pts = json_annots.transform_annotation_coords_to_microns(layers[0])
    except (AssertionError, KeyError, ValueError):
        return None
    return pts[0] if pts.shape == (1, 3) else None


def _root(v):
    return v if isinstance(v, str) and ROOT_ID_RE.match(v) else None


def _summarize_state(path):
    """What the checks need from a cached JSON state (the full states are not kept)."""
    state = json_annots.load_json(path)
    vis, hid = _layer_segments(state)
    return dict(vis=vis, hid=hid, soma_um=_soma_annot_um(state),
                n_soma=json_annots.count_layer_annotations(state, 'soma'),
                n_ais=json_annots.count_layer_annotations(state, 'ais'))


def _latest_roots(client, segs, n_workers):
    """{outdated root: set of its latest roots (str)}: one get_latest_roots per unique root,
    in threads (each is a separate HTTP request)."""
    def one(s):
        try:
            return s, {str(r) for r in client.chunkedgraph.get_latest_roots(int(s))}
        except ValueError:  # not a valid root id (no timestamps); can't resolve
            return s, set()
    with ThreadPoolExecutor(n_workers) as ex:
        return dict(_progress(ex.map(one, sorted(segs)), len(segs), 'Lineage lookups (get_latest_roots)'))


def check_links(df, soma_vox, json_cache, flags, extra, max_link_soma_dist_um, client=None, n_workers=16,
                outdated_out=None):
    """Check each row's current Proofread Link against its cached JSON state.

    A proofread link normally shows two visible segments, the cell and its nucleus, and one
    soma point at Soma Coords. Offline: annotation counts, soma point vs Soma Coords, and
    which of the row's IDs the link shows. With `client`: outdated segments (one batched
    is_latest_roots) and, only for links showing neither Latest nor an outdated Proofread
    SegID, a lineage lookup per unique outdated segment (cell edited after the link was saved).

    JSON states are read, and lineage lookups made, in `n_workers` threads: both are
    latency-bound (network storage / one HTTP request per segment).
    """
    ais_flag = df['AIS annotated?'].eq('Annotated').values
    n_soma, n_ais, d_soma = (np.full(len(df), np.nan) for _ in range(3))
    states = {}  # row position -> (visible, hidden, {id col: root id or None}, link soma point um or None)
    id_vals = {c: df[c].tolist() for c in ID_COLS}

    to_load = {}  # row position -> json path
    for i, link in enumerate(df['Proofread Link']):
        sid = state_id_from_link(link)
        if sid is None:
            continue
        path = json_cache.get(sid)
        if path is None:
            flags[i].append(('link_not_cached', f'state {sid}'))
        else:
            to_load[i] = path

    n_not_cached = sum(any(c == 'link_not_cached' for c, _ in f) for f in flags)
    logger.info(f"Links: {len(to_load)} cached, {n_not_cached} not cached, "
                f"{len(df) - len(to_load) - n_not_cached} rows without a parseable link")
    with ThreadPoolExecutor(n_workers) as ex:
        loaded = list(_progress(ex.map(_summarize_state, to_load.values()),
                                len(to_load), f'Reading JSON states ({n_workers} threads)'))
    summaries = dict(zip(to_load, loaded))

    for i, sm in summaries.items():
        n_soma[i], n_ais[i] = sm['n_soma'], sm['n_ais']
        if n_soma[i] != 1:
            flags[i].append(('annot_soma', f'n_soma={n_soma[i]:.0f}' + (' (no soma layer)' if n_soma[i] == -1 else '')))
        if ais_flag[i] and n_ais[i] != 1:
            flags[i].append(('annot_ais', f'n_ais={n_ais[i]:.0f}' + (' (no AIS layer)' if n_ais[i] == -1 else '')))

        p = sm['soma_um']
        if p is not None and not np.isnan(soma_vox[i]).any():
            d_soma[i] = np.linalg.norm(p - soma_vox[i] * VOXEL_SIZE_UM)
            if d_soma[i] > max_link_soma_dist_um:
                flags[i].append(('link_soma_mismatch', f'link soma point {d_soma[i]:.0f} um from Soma Coords'))

        vis, hid = sm['vis'], sm['hid']
        ids = {c: _root(id_vals[c][i]) for c in ID_COLS}
        id_set = set(ids.values())
        others = [s for s in vis if s not in id_set]
        if others:
            bad = [s for s in others if not ROOT_ID_RE.match(s)]
            flags[i].append(('link_extra_segments', f'{len(others)} other visible segment(s)'
                             + (f', non-root IDs {bad}' if bad else '')))
        nucs = [ids['Latest NucID'], ids['Proofread NucID']]
        if any(nucs) and not any(n in vis for n in nucs if n):
            hidden = ' (hidden)' if any(n in hid for n in nucs if n) else ''
            flags[i].append(('link_nuc_missing', f'neither Latest nor Proofread NucID visible{hidden}'))
        states[i] = (vis, hid, ids, p)

    extra['n_soma_annot'] = n_soma
    extra['n_ais_annot'] = n_ais
    extra['link_soma_dist_um'] = np.round(d_soma, 1)

    is_latest = {}
    if client is not None and states:
        all_segs = np.array(sorted({int(s) for v, *_ in states.values() for s in v if ROOT_ID_RE.match(s)}),
                            dtype=np.uint64)
        chunks = np.array_split(all_segs, max(1, len(all_segs) // 5000))
        for chunk in _progress(chunks, len(chunks), f'is_latest_roots for {len(all_segs)} link segments (batches)'):
            is_latest.update(zip(chunk.tolist(), np.asarray(client.chunkedgraph.is_latest_roots(chunk)).tolist()))

    lineage = {}  # row position -> (outdated visible segments, link_mismatch detail)
    for i, (vis, hid, ids, _p) in states.items():
        outdated = [s for s in vis if ROOT_ID_RE.match(s) and not is_latest.get(int(s), True)]
        if outdated:
            flags[i].append(('link_outdated', f'{len(outdated)}/{len(vis)} visible segments outdated'))
            if outdated_out is not None:
                outdated_out[i] = outdated

        cell, proofread = ids['Latest SegID'], ids['Proofread SegID']
        if cell is None or cell in vis:
            continue
        hidden = ' (cell hidden in link)' if cell in hid else ''
        if client is None:
            if proofread not in vis:  # can't tell an older version of the cell offline
                flags[i].append(('link_mismatch', f'neither Latest nor Proofread SegID visible{hidden} (unverified, offline)'))
            continue
        if proofread in outdated:
            continue  # link shows an older version of the cell; reported as link_outdated
        detail = 'Latest SegID not visible' + hidden
        if proofread in vis:
            detail += ' (link shows a current Proofread SegID that differs from Latest SegID)'
        if outdated:
            lineage[i] = (outdated, detail)  # resolved below, batched over rows
        else:
            flags[i].append(('link_mismatch', detail))

    if lineage:
        segs = {s for o, _ in lineage.values() for s in o}
        logger.info(f"Lineage lookups needed for {len(lineage)} rows: {len(segs)} unique outdated segments")
        latest = _latest_roots(client, segs, n_workers)
        for i, (outdated, detail) in lineage.items():
            if not any(states[i][2]['Latest SegID'] in latest[s] for s in outdated):
                flags[i].append(('link_mismatch', detail))
    return states


def _l2_leaves(client, roots, n_workers=16):
    """{root: sorted uint64 array of its L2 chunk IDs}; failed lookups are left out."""
    def one(r):
        try:
            return r, np.sort(np.asarray(client.chunkedgraph.get_leaves(int(r), stop_layer=2), dtype=np.uint64))
        except Exception as e:
            logger.warning(f"get_leaves failed for {r}: {e}")
            return r, None
    with ThreadPoolExecutor(n_workers) as ex:
        res = dict(_progress(ex.map(one, sorted(roots)), len(roots), 'L2 leaves (get_leaves)'))
    return {r: a for r, a in res.items() if a is not None and len(a)}


def _edit_location(mesh_dir, old, new, far_nm=2000):
    """Where the cell was edited, from the cached meshes (read only, nothing is downloaded):
    share of old-mesh vertices far from the new mesh (removed) and vice versa (added), with
    their centroids in voxel coords. Mesh vertices are in nm."""
    from scipy.spatial import cKDTree
    paths = [os.path.join(mesh_dir, f'{r}.npz') for r in (old, new)]
    if not all(os.path.exists(p) for p in paths):
        return 'no cached mesh for location'
    try:
        vo, vn = (np.load(p)['vertices'].astype(float) for p in paths)
        vo, vn = vo[::max(1, len(vo) // 20000)], vn[::max(1, len(vn) // 20000)]  # subsample: speed
        gone = vo[cKDTree(vn).query(vo)[0] > far_nm]
        came = vn[cKDTree(vo).query(vn)[0] > far_nm]
    except Exception as e:
        return f'mesh comparison failed ({e})'
    vox = np.array([16, 16, 40])
    parts = [f'{what} {len(v) / len(base):.0%} of mesh around voxel {tuple(np.round(v.mean(0) / vox).astype(int))}'
             for what, v, base in [('removed', gone, vo), ('added', came, vn)] if len(v) > 0.005 * len(base)]
    return '; '.join(parts) or 'mesh differences < 0.5%'


def check_edit_size(df, states, outdated_by_row, flags, extra, client, mesh_dir=None,
                    min_kept=0.95, n_workers=16):
    """Replace link_outdated by an edit-size verdict, from the L2 chunks shared between each
    outdated link segment and the row's current Latest SegID / Latest NucID.

    Every outdated link segment is assigned to the cell or the nucleus by overlap (kept_old =
    shared / old chunks, kept_new = shared / current chunks). If each of them overlaps one of
    the two Latest segments at >= `min_kept` both ways, the edits since the link was saved are
    minor: link_outdated is dropped and the segment is counted as the Latest segment (so the
    row can be verified against the link). Otherwise (large edit, no overlap, or two old
    segments for one role) the row stays flagged: link_edit_major with the numbers and, if
    meshes are cached, where the cell changed; unrelated segments stay plain link_outdated.
    """
    rows = {i: o for i, o in outdated_by_row.items()
            if o and _root(df.at[i, 'Latest SegID']) and _root(df.at[i, 'Latest NucID'])}
    extra['edit_cell_kept_old'] = np.full(len(df), np.nan)
    extra['edit_cell_kept_new'] = np.full(len(df), np.nan)
    if not rows:
        return
    roots = {s for i, o in rows.items() for s in o} | {_root(df.at[i, c]) for i in rows
                                                       for c in ('Latest SegID', 'Latest NucID')}
    leaves = _l2_leaves(client, roots, n_workers)
    n_minor = n_major = 0
    major = {}  # row -> (reason parts, mesh job)
    for i, outdated in rows.items():
        targets = {'cell': _root(df.at[i, 'Latest SegID']), 'nuc': _root(df.at[i, 'Latest NucID'])}
        if any(t not in leaves for t in targets.values()) or any(o not in leaves for o in outdated):
            continue
        assign, unrelated = {}, []
        for o in outdated:
            ov = {role: len(np.intersect1d(leaves[o], leaves[t], assume_unique=True)) for role, t in targets.items()}
            role = max(ov, key=ov.get)
            if ov[role] == 0:
                unrelated.append(o)
                continue
            assign.setdefault(role, []).append((o, ov[role] / len(leaves[o]), ov[role] / len(leaves[targets[role]])))
        if 'cell' in assign:
            extra['edit_cell_kept_old'][i] = round(min(a[1] for a in assign['cell']), 3)
            extra['edit_cell_kept_new'][i] = round(min(a[2] for a in assign['cell']), 3)
        if unrelated or not assign:
            continue  # keeps plain link_outdated: human looks (segments unrelated to the cell)
        dupes = any(len(v) > 1 for v in assign.values())
        worst = min(min(a[1], a[2]) for v in assign.values() for a in v)
        if worst >= min_kept and not dupes:
            flags[i][:] = [(c, d) for c, d in flags[i] if c != 'link_outdated']
            vis, hid, ids, p = states[i]
            swap = {o: targets[role] for role, v in assign.items() for o, *_ in v}
            states[i] = ([swap.get(s, s) for s in vis], hid, ids, p)
            n_minor += 1
            continue
        parts, job = [], None
        for role, v in assign.items():
            for o, ko, kn in v:
                parts.append(f'{role} {o}: {ko:.0%} of the old segment is in the current one, '
                             f'{kn:.0%} of the current one was in the old one')
                if (ko < min_kept or kn < min_kept) and role == 'cell' and mesh_dir:
                    job = (o, targets['cell'])
        if dupes:
            parts.append('several old segments map to one current segment (merged/split?)')
        major[i] = (parts, job)
        n_major += 1

    logger.info(f"Edit size of {len(rows)} rows with outdated links: {n_minor} minor (link_outdated cleared), "
                f"{n_major} major (link_edit_major)")
    jobs = {i: j for i, (_, j) in major.items() if j}
    if jobs:  # where the cell changed, from cached meshes (read only): file reads in threads
        with ThreadPoolExecutor(min(n_workers, 8)) as ex:
            locs = dict(zip(jobs, _progress(ex.map(lambda j: _edit_location(mesh_dir, *j), jobs.values()),
                                            len(jobs), 'Edit locations (cached meshes)')))
    else:
        locs = {}
    for i, (parts, _job) in major.items():
        if i in locs:
            parts.append(locs[i])
        flags[i][:] = [(c, d) for c, d in flags[i] if c != 'link_outdated'] + [('link_edit_major', '; '.join(parts))]


# ----------------------------------------------------------------------------
# Auto-heal
# ----------------------------------------------------------------------------

# Rows with these flags are left to humans when filling Proofread IDs from the link: the
# link's "other" segment can't be trusted to be the missing cell/nucleus.
_NO_ID_HEAL = {'nuc_eq_soma', 'swapped', 'link_mismatch', 'link_extra_segments'}


def _valid_coord(v):
    arr, bad = parse_voxels(pd.Series([v]))
    a = arr[0]
    return not bad[0] and not np.isnan(a).any() and bool(np.all((a >= VOXEL_BOUNDS[0]) & (a <= VOXEL_BOUNDS[1])))


def _l2_sizes(client, roots, n_workers=16):
    """{root: number of L2 chunks}; roots whose lookup fails are left out."""
    def one(r):
        try:
            return r, len(client.chunkedgraph.get_leaves(int(r), stop_layer=2))
        except Exception as e:
            logger.warning(f"get_leaves failed for {r}: {e}")
            return r, None
    with ThreadPoolExecutor(n_workers) as ex:
        res = dict(_progress(ex.map(one, sorted(roots)), len(roots), 'L2 sizes (get_leaves)'))
    return {r: s for r, s in res.items() if s}


def verify_and_fill_proofread_ids(df, flags, states, client, comments, min_size_ratio=3.0):
    """Rows whose link fully agrees with the Latest columns get Proofread NucID/SegID set to
    Latest NucID/SegID, and the flags that this resolves are removed from `flags` (in place).
    Needs `client` (to know the link's segments are current).

    A row is verified when all of these hold:
      - Latest NucID/SegID are distinct root IDs, Nuc/Soma Coords are valid, not identical, not
        far apart, and the soma coord is at the skeleton soma (when there is one) -- i.e. no
        flag other than the Proofread-column ones below, annot_ais (unrelated) and
        nuc_eq_soma/bad_id/swapped/link_nuc_missing that only concern Proofread columns;
      - the link shows exactly two visible segments, Latest SegID and Latest NucID, both current;
      - the link has exactly one soma annotation, within max_link_soma_dist_um of Soma Coords.
    The remaining ambiguity is which of the two is the cell. Latest SegID is at Soma Coords,
    so this only matters if the coords were swapped; when the update would also swap
    Proofread IDs the nucleus must be `min_size_ratio` times smaller (L2 chunks) than the cell.
    """
    if client is None:
        logger.info("Verified-row ID fill needs chunkedgraph; skipped (--offline)")
        return
    resolvable = {'swapped', 'link_nuc_missing'}
    cand = {}  # row -> (ln, ls)
    for i, (vis, _hid, _ids, p) in states.items():
        ln, ls = _root(df.at[i, 'Latest NucID']), _root(df.at[i, 'Latest SegID'])
        if not ln or not ls or ln == ls or p is None or sorted(vis) != sorted((ln, ls)):
            continue
        ok = True
        for code, detail in flags[i]:
            if code in resolvable or code == 'annot_ais':
                continue
            if code == 'bad_id' and detail.startswith('Proofread'):
                continue
            if code == 'nuc_eq_soma' and 'Nuc Coords == Soma Coords' not in detail \
                    and 'Latest NucID == Latest SegID' not in detail:
                continue
            ok = False
            break
        if ok:
            cand[i] = (ln, ls)

    risky = {i for i, (ln, ls) in cand.items()
             if _root(df.at[i, 'Proofread NucID']) == ls or _root(df.at[i, 'Proofread SegID']) == ln}
    size = _l2_sizes(client, {r for i in risky for r in cand[i]}) if risky else {}

    n = 0
    for i, (ln, ls) in cand.items():
        if i in risky and not (size.get(ls) and size.get(ln) and size[ls] >= min_size_ratio * size[ln]):
            continue
        parts = []
        for col, new in [('Proofread NucID', ln), ('Proofread SegID', ls)]:
            cur = df.at[i, col]
            if _root(cur) != new:
                parts.append(f'{col} {cur!r} -> {new}' if pd.notna(cur) else f'{col} -> {new}')
                df.at[i, col] = new
        if parts:
            comments[i].append('verified: link shows exactly Latest SegID + NucID with one soma point '
                               'at Soma Coords; ' + ', '.join(parts))
            n += 1
        flags[i][:] = [(c, d) for c, d in flags[i] if c == 'annot_ais']
    logger.info(f"Verified rows: {len(cand)} candidates, {n} with Proofread IDs filled from Latest IDs")


def autoheal_rows(df, flags, states, client=None, min_size_ratio=3.0):
    """Fix the cases that can be fixed reliably, in place on `df`. Returns one comment list
    per row (empty = untouched). Fixes, in order:

    0. Rows verified against the link (see verify_and_fill_proofread_ids) get Proofread IDs =
       Latest IDs; if nothing else is flagged they drop out of the review list.
    1. Coords/a link typed into a Proofread ID column are moved to Soma/Nuc Coords or
       Proofread Link when that column is empty.
    2. Malformed/moved Proofread SegID/NucID are taken from the link when it shows exactly
       two visible root segments and one of them is the row's other (nuc/seg) ID.
    3. Bad Soma Coords are replaced by the link's single soma point when the link shows the
       cell (Latest SegID needs a rerun of update_seg_ids_from_coords afterwards).
    4. Full swaps (Latest NucID == Proofread SegID and Latest SegID == Proofread NucID; needs
       `client`): the smaller segment (L2 chunk count) is the nucleus. If the soma coord sits
       on it, the coords are swapped (and the Latest IDs with them), else the Proofread IDs.
       Skipped unless the sizes differ by `min_size_ratio`.
    """
    comments = [[] for _ in range(len(df))]
    verify_and_fill_proofread_ids(df, flags, states, client, comments, min_size_ratio)
    codes = [{c for c, _ in f} for f in flags]
    moved = set()

    # 1) values in the wrong column
    for col, target in [('Proofread SegID', 'Soma Coords'), ('Proofread NucID', 'Nuc Coords')]:
        for i in range(len(df)):
            v = df.at[i, col]
            if 'bad_id' not in codes[i] or not isinstance(v, str):
                continue
            if 'http' in v and pd.isna(df.at[i, 'Proofread Link']):
                df.at[i, 'Proofread Link'], df.at[i, col] = v.strip(), pd.NA
                comments[i].append(f'moved link from {col} to Proofread Link')
                moved.add((i, col))
            elif ',' in v and _valid_coord(v) and not _valid_coord(df.at[i, target]):
                df.at[i, target], df.at[i, col] = spsh_utils.heal_coord(v), pd.NA
                comments[i].append(f'moved coords from {col} to {target}')
                moved.add((i, col))

    # 2) Proofread IDs from the link
    for i, (vis, _hid, _ids, _p) in states.items():
        vis = [s for s in vis if ROOT_ID_RE.match(s)]
        if len(vis) != 2 or codes[i] & _NO_ID_HEAL:
            continue
        for col, partners in [('Proofread SegID', ('Proofread NucID', 'Latest NucID')),
                              ('Proofread NucID', ('Proofread SegID', 'Latest SegID'))]:
            cur = df.at[i, col]
            if _root(cur) or not (isinstance(cur, str) or (i, col) in moved):
                continue
            partner = next((p for p in (_root(df.at[i, pc]) for pc in partners) if p in vis), None)
            if partner is None:
                continue
            new = next(s for s in vis if s != partner)
            df.at[i, col] = new
            old = '' if (i, col) in moved else f' {cur!r} ->'
            comments[i].append(f'{col}{old} {new} from link')

    # 3) Soma Coords from the link's soma point
    for i, (vis, _hid, _ids, p) in states.items():
        soma_flagged = any(c == 'bad_coord' and d.startswith('Soma Coords') for c, d in flags[i])
        if not soma_flagged or _valid_coord(df.at[i, 'Soma Coords']):
            continue
        if not any(_root(df.at[i, c]) in vis for c in ('Proofread SegID', 'Latest SegID')):
            continue
        if p is None:
            continue
        x, y, z = np.floor(p / VOXEL_SIZE_UM).astype(int)
        old = df.at[i, 'Soma Coords']
        df.at[i, 'Soma Coords'] = f'{x}, {y}, {z}'
        comments[i].append(f'Soma Coords {old!r} -> link soma point (rerun seg ID update)')

    # 4) full swaps, decided by segment size
    ln, ls, pn, ps = (df[c].map(_root) for c in ID_COLS)
    full = [i for i in range(len(df)) if 'swapped' in codes[i] and ln[i] and ls[i]
            and ln[i] != ls[i] and ln[i] == ps[i] and ls[i] == pn[i]]
    if full and client is None:
        logger.info(f"{len(full)} full swaps not healed (needs chunkedgraph; run without --offline)")
    elif full:
        roots = sorted({r for i in full for r in (ln[i], ls[i])})
        logger.info(f"L2 sizes of {len(roots)} segments for {len(full)} full swaps")
        size = _l2_sizes(client, roots)
        for i in full:
            s_soma, s_nuc = size.get(ls[i]), size.get(ln[i])  # segments at soma / nuc coord
            if not s_soma or not s_nuc:
                continue
            if s_soma * min_size_ratio <= s_nuc:  # soma coord sits on the nucleus
                df.at[i, 'Nuc Coords'], df.at[i, 'Soma Coords'] = df.at[i, 'Soma Coords'], df.at[i, 'Nuc Coords']
                df.at[i, 'Latest NucID'], df.at[i, 'Latest SegID'] = ls[i], ln[i]
                comments[i].append(f'swapped Nuc/Soma Coords + Latest IDs (soma coord on nucleus; L2 {s_soma} vs {s_nuc})')
            elif s_nuc * min_size_ratio <= s_soma:  # coords fine, Proofread IDs swapped
                df.at[i, 'Proofread NucID'], df.at[i, 'Proofread SegID'] = ps[i], pn[i]
                comments[i].append(f'swapped Proofread NucID/SegID (L2 nuc {s_nuc} vs cell {s_soma})')

    # clear the flags the fixes above resolved (re-evaluated on the healed values)
    ln, ls, pn, ps = (df[c].map(_root) for c in ID_COLS)
    n_cleared = 0
    for i in range(len(df)):
        if not comments[i]:
            continue
        still_swapped = bool(ln[i] and ln[i] != ls[i] and (ln[i] == ps[i] or ls[i] == pn[i]))
        keep = [(c, d) for c, d in flags[i]
                if not (c == 'swapped' and not still_swapped)
                and not (c == 'bad_id' and any(d.startswith(col) and _root(df.at[i, col]) for col in ID_COLS))]
        n_cleared += len(flags[i]) - len(keep)
        flags[i][:] = keep
    logger.info(f"Cleared {n_cleared} flags resolved by the heal steps")

    n = sum(bool(c) for c in comments)
    logger.info(f"Auto-healed {n} rows")
    return comments


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main(config_path, include_excluded=None, offline=False, autoheal=None, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    spsh_cfg, rev_cfg = cfg['spreadsheet'], cfg.get('review', {})
    if include_excluded is None:
        include_excluded = rev_cfg.get('include_excluded', True)

    ew2_main_dir = spsh_cfg.get('ew2_main_dir') or spsh_utils.resolve_ew2_main_dir(
        spsh_cfg.get('main_all_dir', 'main_all_cells'))
    file_path, df = spsh_utils.load_main(ew2_main_dir, prefix=spsh_cfg.get('filename_prefix', spsh_utils.MAIN_PREFIX))
    if not include_excluded:
        df = df[df[EXCLUDE_COL].ne('Exclude')]
        logger.info(f"{len(df)} rows after dropping Exclude")
    df = df.reset_index(drop=True)

    json_dir = rev_cfg.get('json_dir') or os.path.join(
        os.path.dirname(os.path.normpath(DEFAULT_MORPHOLOGIES_ROOT)), 'json')
    export_dir = rev_cfg.get('export_dir') or os.path.join(DEFAULT_DATA_ROOT, 'all_cells')

    flags = [[] for _ in range(len(df))]
    extra = {}
    logger.info(f"[1/4] Checking coords and IDs of {len(df)} rows")
    soma_vox = check_coords_and_ids(df, flags, extra, rev_cfg.get('max_nuc_soma_dist_um', 15))
    logger.info("[2/4] Checking Soma Coords against skeleton somas")
    check_skel_soma(df, soma_vox, load_export(rev_cfg.get('export_path'), export_dir),
                    flags, extra, rev_cfg.get('max_soma_skel_dist_um', 20))

    client = None
    if not offline:
        logger.info("Connecting to CAVE (stroeh_mouse_retina)")
        from caveclient import CAVEclient
        client = CAVEclient(datastack_name='stroeh_mouse_retina')
    logger.info("[3/4] Checking links" + (' (offline)' if offline else ''))
    states = {}
    if os.path.isdir(json_dir):
        outdated_by_row = {}
        states = check_links(df, soma_vox, index_json_cache(json_dir), flags, extra,
                             rev_cfg.get('max_link_soma_dist_um', 10), client=client,
                             n_workers=rev_cfg.get('io_workers', 16), outdated_out=outdated_by_row)
        if client is not None:
            mesh_dir = rev_cfg.get('mesh_dir') or os.path.join(os.path.dirname(os.path.normpath(json_dir)), 'mesh')
            check_edit_size(df, states, outdated_by_row, flags, extra, client,
                            mesh_dir=mesh_dir if os.path.isdir(mesh_dir) else None,
                            min_kept=rev_cfg.get('edit_min_kept', 0.95), n_workers=rev_cfg.get('io_workers', 16))
    else:
        logger.warning(f"JSON cache {json_dir} not found -- skipping all link checks")

    if autoheal is None:
        autoheal = rev_cfg.get('autoheal', False)
    logger.info(f"[4/4] Writing output{' (with auto-heal)' if autoheal else ''}; "
                f"{sum(map(bool, flags))} rows flagged so far")
    if autoheal:
        comments = autoheal_rows(df, flags, states, client=client,
                                 min_size_ratio=rev_cfg.get('swap_min_size_ratio', 3.0))

    out = df[[c for c in OUT_COLS if c in df.columns]].copy()
    for k, v in extra.items():
        out[k] = v
    if autoheal:
        out['Updater'] = ['Auto' if c else '' for c in comments]
        out['Update comment'] = ['; '.join(c) for c in comments]
    severity = {**SEVERITY, **(rev_cfg.get('severity') or {})}
    flags = [sorted(f, key=lambda cd: -severity[cd[0]]) for f in flags]  # stable: keeps check order within a level
    out['Severity'] = [max((severity[c] for c, _ in f), default=0) for f in flags]
    out['Review Codes'] = ['; '.join(dict.fromkeys(c for c, _ in f)) for f in flags]
    out['Review Reasons'] = ['; '.join(f'{REASON_TEXT[c]}: {d}' for c, d in f) for f in flags]
    out['_n_codes'] = [len({c for c, _ in f}) for f in flags]
    if autoheal:  # rows fixed and verified against the link: no review needed, just apply
        fixed = out[(out['Review Codes'] == '') & (out['Updater'] == 'Auto')]
        if len(fixed):
            fixed_path = file_path.replace('.csv', ' review_cases autofixed.csv')
            fixed.drop(columns=['_n_codes', 'Severity', 'Review Codes', 'Review Reasons']).to_csv(fixed_path, index=False)
            logger.info(f"Saved {len(fixed)} auto-fixed, verified rows (not in review list): {fixed_path}")
    out = out[out['Review Codes'] != '']
    out = (out.assign(_pos=np.arange(len(out)))
           .sort_values(['Severity', '_n_codes', '_pos'], ascending=[False, False, True])
           .drop(columns=['_n_codes', '_pos']))
    first = ['Index', 'Severity', 'Review Codes', 'Review Reasons']
    out = out[first + [c for c in out.columns if c not in first]]
    logger.info(f"Flagged rows per severity: {out['Severity'].value_counts().sort_index(ascending=False).to_dict()}")

    out_path = file_path.replace('.csv', ' review_cases.csv')
    out.to_csv(out_path, index=False)
    logger.info(f"Saved {len(out)} flagged rows: {out_path}")

    counts = pd.Series([c for f in flags for c in dict.fromkeys(c for c, _ in f)]).value_counts()
    report = counts.rename_axis('code').reset_index(name='n_rows')
    report['severity'] = report['code'].map(severity)
    report['meaning'] = report['code'].map(REASON_TEXT)
    report = report.sort_values(['severity', 'n_rows'], ascending=False)[['code', 'severity', 'n_rows', 'meaning']]
    report_path = out_path.replace('.csv', ' report.csv')
    report.to_csv(report_path, index=False)
    logger.info(f"Reason counts:\n{report.to_string(index=False)}")
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Flag main spreadsheet rows that need human review.')
    parser.add_argument('--config', default=str(Path(__file__).parent / 'find_review_cases.yaml'))
    parser.add_argument('--skip-excluded', action='store_false', dest='include_excluded', default=None,
                        help='Skip rows marked Exclude (checked by default). Overrides review.include_excluded.')
    parser.add_argument('--offline', action='store_true',
                        help='No chunkedgraph calls (skips link_outdated and link_mismatch).')
    parser.add_argument('--autoheal', action='store_true', default=None,
                        help='Fix reliably fixable rows in the output CSV and mark them with '
                             'Updater=Auto + Update comment. Overrides review.autoheal.')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--log-file', default=None)
    args = parser.parse_args()
    main(args.config, include_excluded=args.include_excluded, offline=args.offline,
         autoheal=args.autoheal, verbose=args.verbose, log_file=args.log_file)
