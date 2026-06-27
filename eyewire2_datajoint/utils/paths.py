import os


def get_data_path(ew1=None, ds=None):
    if ds is not None:
        ds = int(ds)
        if ew1 is not None:
            raise ValueError("Specify either ds or ew1, not both.")
        ew1 = ds == 1
    else:
        if ew1 is None:
            raise ValueError("Specify either ds or ew1, not both.")

    if ew1:
        server_path = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew1/"
        local_path = "Y:/data/Eyewire2/morphologies-ew1/"
    else:
        server_path = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/"
        local_path = "Y:/data/Eyewire2/morphologies-ew2/"
        
    if os.path.isdir(server_path):
        return server_path
    elif os.path.isdir(local_path):
        return local_path
    else:
        raise IOError("Path does not exist")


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

