from abc import abstractmethod
from datetime import datetime, timezone

import datajoint as dj
import numpy as np
import skeliner as sk

from eyewire2_datajoint.utils.io import load_mesh
from eyewire2_datajoint.utils.stem_finder import find_axon_stem_coordinate


class CellCoordTemplate(dj.Computed):
    database = ""
    _voxel_size = np.array([16, 16, 40])  # in nm
    _voxel_bounds = np.array([[0, 0, 0], [81919, 81919, 2064]])  # in nm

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

        best_centroid_nm, results = find_axon_stem_coordinate(
            mesh=mesh, skel=skel, k_steps=10, z_step=100, verbose=False)

        best_centroid_vox = best_centroid_nm / self._voxel_size

        if self._voxel_bounds is not None:
            for i in range(3):
                best_centroid_vox[i] = np.clip(
                    best_centroid_vox[i], self._voxel_bounds[0][i], self._voxel_bounds[1][i])

        row = {
            **key,
            'seg_vox_x': int(best_centroid_vox[0]),
            'seg_vox_y': int(best_centroid_vox[1]),
            'seg_vox_z': int(best_centroid_vox[2])}
        self.insert1(row)


class SupervoxelTemplate(dj.Computed):
    database = ""
    _cv = None

    @property
    def definition(self):
        return """
        -> self.tab_coord
        ---
        super_vox_id : varchar(18)
        """

    @property
    @abstractmethod
    def tab_coord(self):
        pass

    def make(self, key):
        seg_vox_x, seg_vox_y, seg_vox_z = (self.tab_coord & key).fetch1(
            'seg_vox_x', 'seg_vox_y', 'seg_vox_z'
        )

        # CloudVolume expects voxel coords, returns supervoxel ID
        sv_id = self._cv[seg_vox_x, seg_vox_y, seg_vox_z].item()

        self.insert1({**key, 'super_vox_id': str(sv_id)})


class LineageTemplate(dj.Computed):
    database = ""
    _client = None

    @property
    def definition(self):
        definition = """
        -> self.tab_supervoxel
        seg_id : varchar(18)        # root ID (each edit creates a new one)
        ---
        seg_timestamp : datetime    # when this root ID was created
        """
        return definition

    @property
    @abstractmethod
    def tab_supervoxel(self):
        pass

    def make(self, key):
        sv_id = int((self.tab_supervoxel & key).fetch1('super_vox_id'))
        current_root = self._client.chunkedgraph.get_root_id(sv_id)
        lineage = self._client.chunkedgraph.get_lineage_graph(current_root)

        rows = []
        for node in lineage['nodes']:
            ts = datetime.fromtimestamp(node['timestamp'], tz=timezone.utc)
            rows.append({
                **key,
                'seg_id': str(node['id']),
                'seg_timestamp': ts,
            })

        self.insert(rows)
