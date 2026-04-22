from abc import abstractmethod

import datajoint as dj

class RibbonCountsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_cell
        ---
        ipl_count_z25 : int unsigned  # number of ribbon synapses in the inner plexiform layer (IPL) below z=25
        ipl_count_z30 : int unsigned  # number of ribbon synapses in the inner plexiform layer (IPL) below z=30
        total_count : int unsigned  # total number of ribbon synapses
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
