import hashlib
import json
from abc import abstractmethod

import datajoint as dj
import pywarper


class WarperTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_surface
        warper_id : tinyint unsigned
        ---
        pywarper_version: varchar(31)
        warper_kws: longblob
        warper_hash: varchar(32)
        """
        return definition

    @property
    @abstractmethod
    def tab_surface(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_surface.proj()
        except (AttributeError, TypeError):
            pass

    def add1(self, surface_id: int, warper_id: int, ew: int, **kwargs):
        warper_kws = {**kwargs}
        pywarper_version = pywarper.__version__

        hash_dict = warper_kws.copy()
        hash_dict['pywarper_version'] = pywarper_version
        hash_dict['warper_id'] = warper_id
        hash_dict['surface_id'] = surface_id
        hash_dict['ew'] = ew

        warper_hash = hashlib.md5(json.dumps(hash_dict, sort_keys=True).encode('utf-8')).hexdigest()
        row = {
            'surface_id': surface_id,
            'warper_id': warper_id,
            'ew': ew,
            'pywarper_version': pywarper_version,
            'warper_kws': warper_kws,
            'warper_hash': warper_hash
        }
        self.insert1(row, skip_duplicates=True)
