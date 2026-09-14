import os
from pathlib import Path

import datajoint as dj
import yaml

# eyewire2_datajoint/paths.py -> repo root is one level up.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def _deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _workspace_config_candidates():
    # The workspace root (containing all sibling eyewire2-* repos) isn't itself
    # a git repo, so a config.yaml placed there is inherently untracked/local.
    # PROJECT_ROOT is wrong when this package is installed as a dependency into
    # another repo's venv (it then points inside that venv's site-packages), so
    # `Path.cwd().parent` covers running from that other repo's own root instead.
    seen = set()
    for base in (PROJECT_ROOT.parent, Path.cwd().parent):
        base = base.resolve()
        if base not in seen:
            seen.add(base)
            yield base / "config.yaml"


def _load_project_config() -> dict:
    cfg = {}
    repo_cfg = PROJECT_ROOT / "config.yaml"
    if repo_cfg.exists():
        with open(repo_cfg) as f:
            _deep_merge(cfg, yaml.safe_load(f) or {})
    # A workspace-level config.yaml, if present, overrides the repo-local one.
    for ws_cfg in _workspace_config_candidates():
        if ws_cfg.exists():
            with open(ws_cfg) as f:
                _deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


PROJECT_CFG = _load_project_config()
DEFAULT_DATA_ROOT = PROJECT_CFG.get("data", {}).get("root")
# Root of the morphologies-ew2/csv/ tree (spreadsheet exports), distinct from
# DEFAULT_DATA_ROOT (which points at database-exports/). See spreadsheet.py's EW2_MAIN_DIR.
DEFAULT_MORPHOLOGIES_ROOT = PROJECT_CFG.get("data", {}).get("morphologies_root")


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
    else `data.root` from config.yaml, optionally overridden by a workspace-level
    config.yaml (see paths.py's _load_project_config()). If neither is set, it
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
    _accepted_kinds = {'mesh', 'mesh_preproc', 'skel', 'skel_preproc', 'json', 'skel_final', 'skel_aug', 'skel_source', 'bulb'}
    if kind not in _accepted_kinds:
        raise ValueError(f"Invalid kind: {kind}. Must be one of {_accepted_kinds}.")

    data_root = dj.config.get_store_spec('data')['location']

    if ds in [1, 2]: 
        subdir = f'morphologies-ew{ds}'
    elif ds == 3:
        subdir = 'morphologies-e2006'
    else:
        raise ValueError(f"Unsupported dataset: {ds}. Only ds=1,2,3 are supported.")

    data_dir = os.path.join(data_root, subdir, kind)
    return data_dir