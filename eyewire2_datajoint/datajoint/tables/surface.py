import os
from abc import abstractmethod

import datajoint as dj


class SACSurfaceTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        surface_id : int8
        -> self.tab_dataset
        ---
        surface_path: varchar(255)  # Path to the surface file
        global_map_path: varchar(255)  # Path to the global map file
        """
        return definition

    @property
    @abstractmethod
    def tab_dataset(self):
        pass

    def add1(self, surface_id: int, ds: int, surface_path: str, global_map_path: str):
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
