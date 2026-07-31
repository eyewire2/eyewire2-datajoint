"""
Copy the latest dated spreadsheets and database exports from the server (mounted on
Windows at e.g. Y:\\data\\Eyewire2) down to this machine's local data folder.

Deliberately narrow: only the server subfolders listed in sync_server_data_config.yaml
are touched, and skeletons/meshes are never in scope -- there are far too many of those
to sync file-by-file, and nothing here walks into a `skel`, `skel_final`, or `mesh`
directory.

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

# A date token, optionally followed by an hour marker or a single same-day revision
# letter -- e.g. "2026-07-31", "2026-07-31a", "2026-07-31-10h".
TOKEN_RE = re.compile(r'\d{4}-\d{2}-\d{2}(?:-\d{2}h)?[a-z]?$')

LOCAL_ROOT_DEFAULTS = {
    'data_root': lambda: paths.DEFAULT_DATA_ROOT,
    'morphologies_root': lambda: paths.DEFAULT_MORPHOLOGIES_ROOT,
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


def sync_group(group: dict, server_root: Path, dry_run: bool) -> dict:
    local_root = resolve_local_root(group)
    server_dir = server_root / group['server_subdir']
    counts = {'copied': 0, 'overwritten': 0, 'up-to-date': 0}

    for subfolder in group['subfolders']:
        src_dir = server_dir / subfolder
        dst_dir = local_root / subfolder
        token, files = latest_plain_files(src_dir)
        if not files:
            continue

        logger.info(f"{group['name']}/{subfolder}: latest token {token!r}, {len(files)} file(s)")
        for src in files:
            dst = dst_dir / src.name
            action = sync_file(src, dst, dry_run)
            counts[action] += 1
            prefix = '[dry-run] would be' if dry_run and action != 'up-to-date' else ''
            logger.info(f"  {action}{' (' + prefix + ')' if prefix else ''}: {src.name}")
            logger.debug(f"    {src} -> {dst}")

    return counts


def main(config_path, server_root=None, dry_run=False, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)

    root = Path(server_root) if server_root else Path(cfg['server_root'])
    if not root.is_dir():
        raise FileNotFoundError(
            f"Server root not found: {root}. Is the share mounted? Pass --server-root "
            "to point at the right drive letter/path."
        )

    total = {'copied': 0, 'overwritten': 0, 'up-to-date': 0}
    for group in cfg['groups']:
        counts = sync_group(group, root, dry_run)
        for key in total:
            total[key] += counts[key]

    logger.info(
        f"Done{' (dry-run, nothing written)' if dry_run else ''}: "
        f"{total['copied']} new, {total['overwritten']} updated, {total['up-to-date']} already up-to-date"
    )
    return total


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Copy the latest dated spreadsheets/database exports from the '
                     'server data share to the local data folder (no skeletons/meshes).')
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
        dry_run=args.dry_run,
        verbose=args.verbose,
        log_file=args.log_file,
    )
