import os

import datajoint as dj


class SACSurfaceTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        surface_id : tinyint unsigned
        ew: tinyint unsigned  # Eyewire version
        ---
        surface_path: varchar(255)  # Path to the surface file
        global_map_path: varchar(255)  # Path to the global map file
        """
        return definition

    def add1(self, surface_id: int, ew: int, surface_path: str, global_map_path: str):
        if ew not in (1, 2):
            raise ValueError("ew must be either 1 or 2")
        if not os.path.isfile(global_map_path):
            raise FileNotFoundError(f"Global map file {global_map_path} does not exist.")
        if not os.path.isfile(surface_path):
            raise FileNotFoundError(f"Surface file {surface_path} does not exist.")

        self.insert1({
            'surface_id': surface_id,
            'ew': ew,
            'surface_path': surface_path,
            'global_map_path': global_map_path
        }, skip_duplicates=True)
