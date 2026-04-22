from abc import abstractmethod

import skeliner as sk
import datajoint as dj

class HitsBorderTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel
        ---
        hits_border : int # number of nodes hitting the border
        """
        return definition

    @property
    @abstractmethod
    def tab_skel(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_skel.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def load_skel(path, target_unit='um'):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        return skel

    def make(self, key):
        skel_path, ew = (self.tab_skel & key).fetch1('skel_file', 'ew')
        skel = self.load_skel(skel_path)

        # TODO: Define what "hitting the border" means in this context

        self.insert1({**key, 'hits_border': hits_border_count})