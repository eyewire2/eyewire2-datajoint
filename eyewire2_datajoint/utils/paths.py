import os
from pathlib import Path

import datajoint as dj

# eyewire2_datajoint/utils/paths.py -> repo root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def set_data_dir(path):
    """Override the base directory resolve_data_dir() resolves relative paths against.

    Intended for a script's `--data-dir` CLI flag, called once before any
    resolve_data_dir() lookups happen.
    """
    global DATA_DIR
    DATA_DIR = Path(path)


def resolve_data_dir(subpath) -> Path:
    """Resolve a script's data directory against the base data directory.

    Scripts under eyewire2_datajoint/scripts/**/ read/write pickles via YAML
    config values like `dir: all_cells`. Resolving those against a fixed base
    directory (rather than the process's current working directory) means a
    script behaves the same no matter where it's invoked from. Defaults to
    the repo-root `data/` folder; override with set_data_dir() (e.g. from a
    `--data-dir` CLI flag) to point at a different location. Absolute paths
    always pass through unchanged.
    """
    subpath = Path(subpath)
    return subpath if subpath.is_absolute() else DATA_DIR / subpath


def print_tree(startpath, prefix=""):
    """Recursively prints a tree structure starting from startpath."""
    entries = sorted(os.listdir(startpath))
    entries_count = len(entries)

    for i, entry in enumerate(entries):
        path = os.path.join(startpath, entry)
        connector = "└── " if i == entries_count - 1 else "├── "
        print(prefix + connector + entry)

        if os.path.isdir(path):
            extension = "    " if i == entries_count - 1 else "│   "
            print_tree(path, prefix + extension)



def get_data_dir(ds, kind: str):
    """Build and validate the {kind} directory for the given dataset."""
    _accepted_kinds = {'mesh', 'skel', 'json', 'skel_final', 'skel_aug'}
    if kind not in _accepted_kinds:
        raise ValueError(f"Invalid kind: {kind}. Must be one of {_accepted_kinds}.")

    data_root = dj.config.get_store_spec('data')['location']
    data_dir = os.path.join(data_root, f'morphologies-ew{ds}', kind)
    return data_dir