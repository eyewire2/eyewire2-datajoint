from abc import abstractmethod

import datajoint as dj
import numpy as np


class CellTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        cell : int64  # Neuroglancer segment ID, e.g. 720575940550422693
        -> self.tab_dataset
        """
        return definition

    @property
    @abstractmethod
    def tab_dataset(self):
        pass

    @staticmethod
    def _add1_prepare(cell: int, ds: int):
        if not isinstance(cell, int):
            raise TypeError(f"cell must be an int, not {cell} of type {type(cell)}")
        if not isinstance(ds, int):
            raise TypeError(f"ds must be an integer, not {ds} of type {type(ds)}")
        if cell < 0:
            raise ValueError(f"cell must be a non-negative integer, got {cell}")

        row = {'cell': cell, 'ds': ds}
        return row

    def add1(self, cell: int, ds: int):
        row = self._add1_prepare(cell, ds)
        self.insert1(row, skip_duplicates=True)

    def add(self, cells: list[int], ds: int):
        rows = [self._add1_prepare(cell, ds) for cell in cells]
        self.insert(rows=rows, skip_duplicates=True)

    def sync_from_spreadsheet(self, ds: int, spsh_id: int, spreadsheet_cell_tab) -> int:
        """
        Insert all unique cell IDs from spreadsheet_cell_tab for the given ds.
        Non-destructive: uses skip_duplicates=True, never removes existing cells.
        Returns the number of newly inserted rows.
        """
        cells = np.unique((spreadsheet_cell_tab & {'ds': ds, 'spsh_id': spsh_id} & 'cell IS NOT NULL').fetch('cell'))
        rows = [{'cell': int(c), 'ds': ds} for c in cells]
        before = len(self & {'ds': ds})
        self.insert(rows, skip_duplicates=True)
        after = len(self & {'ds': ds})
        n_new = after - before
        print(f"sync_from_spreadsheet: {n_new} new cells added (total {after} for ds={ds})")
        return n_new


