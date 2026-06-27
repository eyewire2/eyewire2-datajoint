from abc import abstractmethod

import datajoint as dj


class SACTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_cell
        ---
        -> self.tab_spreadsheet
        sac: enum('on', 'off')
        """
        return definition

    @property
    @abstractmethod
    def tab_spreadsheet(self):
        pass

    @property
    @abstractmethod
    def tab_cell(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_spreadsheet.proj() * self.tab_cell.proj()
        except (AttributeError, TypeError):
            pass

    def _add1_prepare(self, cell: int, spsh_file: str, sac: str):
        spsh_id, ds = (self.tab_spreadsheet & {'spsh_file': spsh_file}).fetch1('spsh_id', 'ds')
        row = {'spsh_id': spsh_id, 'cell': cell, 'ds': ds, 'sac': sac}
        return row

    def add1(self, cell: int, spsh_file: str, sac: str):
        row = self._add1_prepare(cell=cell, spsh_file=spsh_file, sac=sac)
        self.insert1(row, skip_duplicates=True)

    def add(self, cells: list[int], spsh_file: str, sac: str):
        row0 = self._add1_prepare(cell=cells[0], spsh_file=spsh_file, sac=sac)
        del row0["cell"]
        rows = [dict(**row0, cell=cell) for cell in cells]
        self.insert(rows=rows, skip_duplicates=True)
