from abc import abstractmethod

import datajoint as dj
import skeliner as sk

from eyewire2_datajoint.utils.io import load_mesh
from eyewire2_datajoint.utils.stem_finder import find_axon_stem_coordinate


class CellCoordTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_mesh
        -> self.tab_skel
        ---
        seg_vox_x : int unsigned
        seg_vox_y : int unsigned
        seg_vox_z : int unsigned
        """
        return definition

    @property
    @abstractmethod
    def tab_mesh(self):
        pass

    @property
    @abstractmethod
    def tab_skel(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_skel.proj() * self.tab_mesh.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def load_skel(path, target_unit='nm'):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        return skel

    def make(self, key):
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file')
        skel_file = (self.tab_skel & key).fetch1('skel_file')

        mesh = load_mesh(mesh_file)
        skel = self.load_skel(skel_file, target_unit='nm')

        best_centroid, results = find_axon_stem_coordinate(
            mesh=mesh, skel=skel, k_steps=10, z_step=100, verbose=False)

        row = {**key, 'seg_vox_x': int(best_centroid[0]), 'seg_vox_y': int(best_centroid[1]),
               'seg_vox_z': int(best_centroid[2])}
        self.insert1(row)
