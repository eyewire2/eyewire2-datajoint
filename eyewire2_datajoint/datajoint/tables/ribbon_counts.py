from abc import abstractmethod

import datajoint as dj

class RibbonCountsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_cell
        --- 
        ribbon_count : int unsigned  # total number of ribbons
        ribbon_ipl_count : int unsigned  # number of ribbons in the IPL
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
