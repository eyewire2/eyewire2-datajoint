import os

import datajoint as dj


class SACSurfaceTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        surface_id : tinyint unsigned
        ds: tinyint unsigned  # Dataset ID, 1 for Eyewire 1, 2 for Eyewire 2, 3 and higher for other datasets
        ---
        surface_path: varchar(255)  # Path to the surface file
        global_map_path: varchar(255)  # Path to the global map file
        """
        return definition

    def add1(self, surface_id: int, ds: int, surface_path: str, global_map_path: str):
        if ds < 1 or ds > 255:
            raise ValueError("ds must be between 1 and 255")
        if not os.path.isfile(global_map_path):
            raise FileNotFoundError(f"Global map file {global_map_path} does not exist.")
        if not os.path.isfile(surface_path):
            raise FileNotFoundError(f"Surface file {surface_path} does not exist.")

        self.insert1({
            'surface_id': surface_id,
            'ds': ds,
            'surface_path': surface_path,
            'global_map_path': global_map_path
        }, skip_duplicates=True)
