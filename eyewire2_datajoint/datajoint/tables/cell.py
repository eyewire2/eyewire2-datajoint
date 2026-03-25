import datajoint as dj

class CellTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        cell : varchar(31)  # ID of the cell, e.g. '720575940550422693'
        ew: tinyint unsigned  # Eyewire version
        """
        return definition

    @staticmethod
    def _add1_prepare(cell: str, ew: int):
        if not isinstance(cell, str):
            raise TypeError(f"cell must be a string, not {cell} of type {type(cell)}")
        if not isinstance(ew, int):
            raise TypeError(f"ew must be an integer, not {ew} of type {type(ew)}")
        if ew not in (1, 2):
            raise ValueError(f"ew must be either 1 or 2, not {ew} of type {type(ew  )}")

        if (' ' in cell) or ('\t' in cell) or ('\n' in cell) or ('.' in cell) or (',' in cell):
            raise ValueError(f"cell must not contain whitespace characters, got '{cell}'")

        if ew == 2:
            if not cell.startswith("7205"):
                raise ValueError(f'Unexpected EW2 cell ID prefix for "{cell}". Expected prefix "7205".')
            if len(cell) != 18:
                raise ValueError(f'Unexpected EW2 cell ID length for "{cell}".')
        else:
            if len(cell) != 5:
                raise ValueError(f'Unexpected cell="{cell}" for Eyewire 1.')

        # check if cell is a digit:
        if not cell.isdigit():
            raise ValueError(f'Unexpected cell="{cell}". Cell must be a digit.')

        row = {'cell': cell, 'ew': ew}
        return row

    def add1(self, cell: str, ew: int):
        row = self._add1_prepare(cell, ew)
        self.insert1(row, skip_duplicates=True)


    def add(self, cells: list[str], ew: int):
        rows = [self._add1_prepare(cell, ew) for cell in cells]
        self.insert(rows=rows, skip_duplicates=True)


