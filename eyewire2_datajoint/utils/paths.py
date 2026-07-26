import os
from pathlib import Path

import datajoint as dj
import yaml

# eyewire2_datajoint/utils/paths.py -> repo root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _load_project_config() -> dict:
    cfg = {}
    # config.local.yaml is gitignored; each user can add one to override
    # values (e.g. data.root) from the committed config.yaml.
    for name in ("config.yaml", "config.local.yaml"):
        path = PROJECT_ROOT / name
        if path.exists():
            with open(path) as f:
                _deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


PROJECT_CFG = _load_project_config()
DEFAULT_DATA_ROOT = PROJECT_CFG.get("data", {}).get("root")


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


def resolve_io_dir(cfg_section, dir_key='dir') -> Path:
    """Resolve an input/output directory from a script's config section.

    The directory is ``root / cfg[dir_key]``, where `root` is (in order of
    precedence) the section's own `root` (an explicit per-script override),
    else `data.root` from the project-root config.yaml/config.local.yaml
    (see utils/paths.py's _load_project_config()). If neither is set, it
    falls back to resolve_data_dir(), i.e. the repo-root ``data/`` folder,
    overridable via set_data_dir() / a `--data-dir` CLI flag.

    `dir_key` selects which key inside the section holds the subdirectory name
    (e.g. 'all_cells_dir' for sections that reference several directories).
    """
    subdir = cfg_section[dir_key]
    root = cfg_section.get('root') or DEFAULT_DATA_ROOT
    if root:
        return Path(root) / subdir
    return resolve_data_dir(subdir)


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