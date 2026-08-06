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

    def add_from_spreadsheet(self, ds: int, spsh_id: int, spreadsheet_cell_tab) -> int:
        """
        Insert all unique cell IDs from spreadsheet_cell_tab for the given ds/spsh_id.
        Non-destructive: uses skip_duplicates=True, never removes existing cells.
        Returns the number of newly inserted rows.
        """
        cells = np.unique((spreadsheet_cell_tab & {'ds': ds, 'spsh_id': spsh_id} & 'cell IS NOT NULL').fetch('cell'))
        rows = [{'cell': int(c), 'ds': ds} for c in cells]
        before = len(self & {'ds': ds})
        self.insert(rows, skip_duplicates=True)
        after = len(self & {'ds': ds})
        n_new = after - before
        print(f"add_from_spreadsheet: {n_new} new cells added (total {after} for ds={ds})")
        return n_new

    def remove_not_in_spreadsheet(self, ds: int, spreadsheet_cell_tab, prompt: bool = True) -> int:
        """
        Delete cells for the given ds that no longer appear in ANY spreadsheet
        entry (across all spsh_id) of spreadsheet_cell_tab.

        Destructive — cascades to everything downstream of Cell (SpreadsheetCell,
        Mesh, Skel, ...) for the removed cell(s).

        Args:
            ds: Dataset ID.
            spreadsheet_cell_tab: SpreadsheetRow table class (unrestricted; restricted
                internally to ds, across all spsh_id — a cell is only considered stale
                if it is absent from every spreadsheet for this ds).
            prompt: If True (default), uses DataJoint's standard delete prompt and
                waits for interactive confirmation before deleting. If False, deletes
                without asking.

        Returns:
            Number of cells actually removed.
        """
        spreadsheet_cells = set(
            int(c) for c in (spreadsheet_cell_tab & {'ds': ds} & 'cell IS NOT NULL').fetch('cell')
        )
        existing_cells = set(int(c) for c in (self & {'ds': ds}).fetch('cell'))
        stale_cells = existing_cells - spreadsheet_cells

        if not stale_cells:
            print(f"remove_not_in_spreadsheet: no stale cells for ds={ds}")
            return 0

        sorted_cells = sorted(stale_cells)
        max_shown = 20
        cells_str = (
            str(sorted_cells) if len(sorted_cells) <= max_shown
            else f"{sorted_cells[:max_shown]} ... and {len(sorted_cells) - max_shown} more"
        )
        print(f"remove_not_in_spreadsheet: {len(stale_cells)} cell(s) no longer in any "
              f"spreadsheet for ds={ds}: {cells_str}")

        before = len(self & {'ds': ds})
        (self & [{'cell': c, 'ds': ds} for c in stale_cells]).delete(prompt=prompt)
        after = len(self & {'ds': ds})
        n_removed = before - after
        print(f"remove_not_in_spreadsheet: removed {n_removed} cell(s) for ds={ds}")
        return n_removed

    def sync_from_spreadsheet(self, ds: int, spsh_id: int, spreadsheet_cell_tab,
                               add: bool = True, remove: bool = True, prompt: bool = True) -> int:
        """
        Sync this table against a spreadsheet: add new cells and/or remove stale ones.

        Args:
            ds: Dataset ID.
            spsh_id: Spreadsheet ID used for the add step.
            spreadsheet_cell_tab: SpreadsheetRow table class.
            add: If True (default), insert cells found in spreadsheet_cell_tab for
                (ds, spsh_id) that aren't in this table yet. See add_from_spreadsheet().
            remove: If True (default), delete cells for `ds` that are no longer
                referenced by ANY spreadsheet (any spsh_id) in spreadsheet_cell_tab.
                See remove_not_in_spreadsheet().
            prompt: Passed to remove_not_in_spreadsheet() — whether to wait for
                interactive confirmation before deleting. Ignored if remove=False.

        Returns:
            Number of newly inserted rows (0 if add=False).
        """
        n_new = 0
        if add:
            n_new = self.add_from_spreadsheet(ds, spsh_id, spreadsheet_cell_tab)
        if remove:
            self.remove_not_in_spreadsheet(ds, spreadsheet_cell_tab, prompt=prompt)
        return n_new


