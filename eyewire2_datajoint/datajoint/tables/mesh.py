import os
from abc import abstractmethod

import datajoint as dj
from eyewire2_datajoint.utils import get_data_path


class MeshTemplate(dj.Computed):
    database = ""
    _cv = None

    @property
    def definition(self):
        definition = f"""
        -> self.tab_cell
        ---
        mesh_file : varchar(255)
        """
        return definition

    @property
    @abstractmethod
    def tab_cell(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_cell.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False, download_missing=True):
        cell, ew = (self.tab_cell & key).fetch1('cell', 'ew')

        location = os.path.join(get_data_path(ew=ew), 'mesh')
        if not os.path.isdir(location):
            raise FileNotFoundError(f"Data path {location} does not exist.")

        mesh_file = os.path.join(location, f"{cell}.obj")

        if ew == 2:
            if os.path.exists(mesh_file):
                if verbose:
                    print(f"Skip: {mesh_file}; already exists.")
            elif download_missing:
                if verbose:
                    print(f"Download: {mesh_file}:")

                try:
                    mesh = self._cv.mesh.get(cell, remove_duplicate_vertices=True)
                    mesh_obj = mesh[int(cell)].to_obj()
                except KeyboardInterrupt:
                    raise KeyboardInterrupt

                with open(mesh_file, 'wb') as f:
                    f.write(mesh_obj)
            else:
                return
        else:
            if not os.path.exists(mesh_file):
                raise FileNotFoundError(f"Mesh file {mesh_file} does not exist for cell {cell} with ew {ew}")

        self.insert1({
            **key,
            'mesh_file': mesh_file
        }, skip_duplicates=True)
