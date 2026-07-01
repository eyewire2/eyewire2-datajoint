import os
import datajoint as dj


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