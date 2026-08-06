"""
Copy the latest dated spreadsheets and database exports from the server (mounted on
Windows at e.g. Y:\\data\\Eyewire2) down to this machine's local data folder.

Deliberately narrow: only the server subfolders listed in sync_server_data_config.yaml
are touched. Two selection modes exist, set per group via that config's `mode` key:

- `latest` (the default, for spreadsheets/database exports): see "Latest selection"
  below.
- `id_list` (for skel/skel_final): copies only the hand-picked cells listed in
  cell_ids.yaml -- there are far too many skeletons/meshes on the server to ever sync
  all of them, so nothing here ever lists a `skel`/`skel_final` directory (each packs
  every cell in a dataset -- ~22k for EW2 -- into one directory, so even listing it
  once is expensive over a network share). Instead, for each id this constructs the
  exact candidate path(s) directly -- `<server_subdir>/<subfolder>/<id_bucket_by_
  subfolder[subfolder]>/<id><suffix>`, for each of the group's `id_file_suffixes` --
  and copies whichever of those exact paths exist, via one stat call each. The bucket
  sub-path (the pipeline-config-hash directory pair real files sit under, e.g.
  "ad494f8b7ec74a8c93bc1e81af36499a/197572403d25843e47aacdafefbf1fed" for
  morphologies-ew2/skel_final) is confirmed by hand and hardcoded in
  sync_server_data_config.yaml, never searched for -- if it changes, update that
  config value. Add an id to cell_ids.yaml (shared across every id_list group) to
  sync more cells; other scripts are expected to append to that file as they
  identify cells worth having local skeleton data for.

"Latest" selection
------------------
Within each configured subfolder (non-recursive -- subdirectories like an `archive/` or
`WIP backup/` sitting inside a spreadsheet folder are ignored), files are grouped by the
date token embedded at the end of their name, e.g.:

    ... 2026-07-31.csv          -> token "2026-07-31"
    ... 2026-07-31a.csv         -> token "2026-07-31a"   (a same-day revision, newer)
    ... 2026-07-31b.csv         -> token "2026-07-31b"   (newer still)
    df_all_neurons_2026-07-31-10h.pickle -> token "2026-07-31-10h"

Only "plain" files count as candidates: the token must be immediately followed by the
file extension, with nothing else in between. A file like
"... 2026-07-31 with_updates.csv" or "... 2026-07-31a with_human_labels.csv" has a
descriptive suffix after its token and is never picked, no matter how new its date --
only the bare dated file is synced.

Token strings compare correctly with plain string ordering (ISO dates sort
chronologically; a same-day letter suffix sorts after the bare date; an "-NNh" hour
suffix sorts after an earlier hour) so the newest token is just max(tokens). Every file
in the folder that shares that single newest token gets copied -- this naturally copies
a pickle + its feat_names csv together when they share a timestamp, without needing to
know about that pairing explicitly.

A destination file is only overwritten if its size differs from the source; otherwise
it's assumed already in sync and left untouched.

Usage:
    uv run eyewire2_datajoint/scripts/0_sync_data_from_server/sync_server_data.py
    uv run eyewire2_datajoint/scripts/0_sync_data_from_server/sync_server_data.py --dry-run
    uv run eyewire2_datajoint/scripts/0_sync_data_from_server/sync_server_data.py --server-root D:/Eyewire2
"""

import argparse
import logging
import re
import shutil
from pathlib import Path

import yaml

from eyewire2_datajoint import paths
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).with_name('sync_server_data_config.yaml')
DEFAULT_CELL_IDS_PATH = Path(__file__).with_name('cell_ids.yaml')

# A date token, optionally followed by an hour marker or a single same-day revision
# letter -- e.g. "2026-07-31", "2026-07-31a", "2026-07-31-10h".
TOKEN_RE = re.compile(r'\d{4}-\d{2}-\d{2}(?:-\d{2}h)?[a-z]?$')


def _morphologies_ew2_root():
    return Path(paths.DEFAULT_MORPHOLOGIES_ROOT).parent if paths.DEFAULT_MORPHOLOGIES_ROOT else None


LOCAL_ROOT_DEFAULTS = {
    'data_root': lambda: paths.DEFAULT_DATA_ROOT,
    'morphologies_root': lambda: paths.DEFAULT_MORPHOLOGIES_ROOT,
    'morphologies_ew2_root': _morphologies_ew2_root,
}


def load_config(config_path):
    """Load a YAML config file into a dict.

    A local copy of eyewire2_datajoint.utils.io.load_config -- that module pulls in
    skeliner/trimesh/morphopy/pywarper just for skeleton/mesh processing, none of which
    this script needs (and pywarper's import-time warning print crashes under Windows'
    default console encoding). Not worth that dependency chain for one yaml.safe_load.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def latest_plain_files(directory: Path):
    """Return (newest_token, file(s)) for the file(s) directly inside *directory* that
    share the newest date token, considering only "plain" files -- ones whose token is
    immediately followed by the file extension (see module docstring). Returns
    (None, []) if the directory doesn't exist or has no plain dated files."""
    if not directory.is_dir():
        logger.warning(f"Server folder does not exist, skipping: {directory}")
        return None, []

    by_token = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        m = TOKEN_RE.search(path.stem)
        if not m:
            continue
        by_token.setdefault(m.group(0), []).append(path)

    if not by_token:
        logger.warning(f"No plain dated files found in {directory}")
        return None, []

    newest_token = max(by_token)
    return newest_token, by_token[newest_token]


def load_cell_ids(cell_ids_path) -> list:
    """Load the shared list of cell (segment) ids from cell_ids.yaml, as strings."""
    cfg = load_config(cell_ids_path)
    return [str(cell_id) for cell_id in (cfg.get('ids') or [])]


DEFAULT_ID_FILE_SUFFIXES = ['.npz']


def id_direct_files(directory: Path, ids: list, suffixes: list = DEFAULT_ID_FILE_SUFFIXES,
                     bucket_path: str = ''):
    """Return every file matching one of *ids* (+ one of *suffixes*) that actually
    exists at `directory/bucket_path/{id}{suffix}`, checked with one direct stat call
    per candidate -- no directory listing, no discovery, nothing else touched.

    `bucket_path` is a fixed sub-path (e.g. the pipeline-config-hash directory pair
    real skel_final files sit under) confirmed by hand and configured per subfolder
    via `id_bucket_by_subfolder` in sync_server_data_config.yaml -- not derived or
    searched for here. If it ever changes, update that config value; this function
    doesn't try to figure it out on its own, on purpose (an id_list subfolder holds
    every cell in a dataset -- tens of thousands of entries -- so *any* kind of
    listing or "peek" over it, even a supposedly cheap one, risks becoming the same
    multi-minute hang this replaced)."""
    base = directory / bucket_path if bucket_path else directory
    if not base.is_dir():
        logger.warning(f"Server folder does not exist, skipping: {base}")
        return []

    matches = [
        candidate
        for cell_id in ids
        for suffix in suffixes
        if (candidate := base / f"{cell_id}{suffix}").is_file()
    ]
    return sorted(matches)


def resolve_local_root(group: dict) -> Path:
    explicit = group.get('local_root')
    if explicit:
        return Path(explicit)

    default_key = group['local_root_default']
    if default_key not in LOCAL_ROOT_DEFAULTS:
        raise ValueError(
            f"Group {group['name']!r}: unknown local_root_default {default_key!r}, "
            f"expected one of {sorted(LOCAL_ROOT_DEFAULTS)}"
        )
    default_root = LOCAL_ROOT_DEFAULTS[default_key]()
    if not default_root:
        raise ValueError(
            f"Group {group['name']!r}: no local_root set and paths.{default_key.upper()} "
            "isn't configured either -- set data.root / data.morphologies_root in "
            "config.yaml, or set this group's local_root explicitly."
        )
    return Path(default_root)


def sync_file(src: Path, dst: Path, dry_run: bool) -> str:
    """Copy src -> dst if dst is missing or a different size. Returns 'copied',
    'overwritten', or 'up-to-date'."""
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return 'up-to-date'

    action = 'overwritten' if dst.exists() else 'copied'
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return action


def sync_group(group: dict, server_root: Path, dry_run: bool, ids: list) -> dict:
    local_root = resolve_local_root(group)
    server_dir = server_root / group['server_subdir']
    counts = {'copied': 0, 'overwritten': 0, 'up-to-date': 0}
    mode = group.get('mode', 'latest')

    for subfolder in group['subfolders']:
        src_dir = server_dir / subfolder
        dst_dir = local_root / subfolder

        if mode == 'id_list':
            suffixes = group.get('id_file_suffixes', DEFAULT_ID_FILE_SUFFIXES)
            bucket_path = group.get('id_bucket_by_subfolder', {}).get(subfolder, '')
            files = id_direct_files(src_dir, ids, suffixes, bucket_path)
            if not files:
                continue
            logger.info(f"{group['name']}/{subfolder}: {len(files)} file(s) for {len(ids)} cell id(s)")
        elif mode == 'latest':
            token, files = latest_plain_files(src_dir)
            if not files:
                continue
            logger.info(f"{group['name']}/{subfolder}: latest token {token!r}, {len(files)} file(s)")
        else:
            raise ValueError(f"Group {group['name']!r}: unknown mode {mode!r}, expected 'latest' or 'id_list'")

        for src in files:
            # Preserve src's path relative to src_dir (not just its filename) -- id_list
            # matches sit under a configured bucket_path (see id_direct_files), and the
            # local mirror needs to reproduce that same relative layout for downstream
            # code that rewrites a server-absolute path onto the local root (e.g.
            # pair_ratings' CLUSTER_EYEWIRE2_PREFIX substitution) to resolve to the right
            # file. A no-op for 'latest' mode, where src is always already a direct
            # child of src_dir.
            dst = dst_dir / src.relative_to(src_dir)
            action = sync_file(src, dst, dry_run)
            counts[action] += 1
            prefix = '[dry-run] would be' if dry_run and action != 'up-to-date' else ''
            logger.info(f"  {action}{' (' + prefix + ')' if prefix else ''}: {src.name}")
            logger.debug(f"    {src} -> {dst}")

    return counts


def main(config_path, server_root=None, cell_ids_path=DEFAULT_CELL_IDS_PATH, dry_run=False, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)

    root = Path(server_root) if server_root else Path(cfg['server_root'])
    if not root.is_dir():
        raise FileNotFoundError(
            f"Server root not found: {root}. Is the share mounted? Pass --server-root "
            "to point at the right drive letter/path."
        )

    ids = load_cell_ids(cell_ids_path) if any(g.get('mode') == 'id_list' for g in cfg['groups']) else []

    total = {'copied': 0, 'overwritten': 0, 'up-to-date': 0}
    for group in cfg['groups']:
        counts = sync_group(group, root, dry_run, ids)
        for key in total:
            total[key] += counts[key]

    logger.info(
        f"Done{' (dry-run, nothing written)' if dry_run else ''}: "
        f"{total['copied']} new, {total['overwritten']} updated, {total['up-to-date']} already up-to-date"
    )
    return total


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Copy the latest dated spreadsheets/database exports, plus '
                     'hand-picked skel/skel_final cells, from the server data share to '
                     'the local data folder.')
    parser.add_argument(
        '--config',
        default=str(DEFAULT_CONFIG_PATH),
        help='Path to sync_server_data_config.yaml (default: the copy next to this script).',
    )
    parser.add_argument(
        '--server-root',
        default=None,
        help="Override the config file's server_root (e.g. a different drive letter).",
    )
    parser.add_argument(
        '--cell-ids',
        default=str(DEFAULT_CELL_IDS_PATH),
        help='Path to cell_ids.yaml, the shared list of cell ids to sync skel/skel_final '
             'for (default: the copy next to this script).',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Log what would be copied without writing anything.',
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable DEBUG-level logging.',
    )
    parser.add_argument(
        '--log-file',
        default=None,
        help='Also write logs to this file, in addition to the console.',
    )
    args = parser.parse_args()
    main(
        args.config,
        server_root=args.server_root,
        cell_ids_path=args.cell_ids,
        dry_run=args.dry_run,
        verbose=args.verbose,
        log_file=args.log_file,
    )
