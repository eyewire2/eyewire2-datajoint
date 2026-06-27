import datajoint as dj

class CellTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        cell : bigint unsigned  # Neuroglancer segment ID, e.g. 720575940550422693
        ds: tinyint unsigned  # Dataset ID, 1 for Eyewire 1, 2 for Eyewire 2, 3 and higher for other datasets
        """
        return definition

    @staticmethod
    def _add1_prepare(cell: int, ds: int):
        if not isinstance(cell, int):
            raise TypeError(f"cell must be an int, not {cell} of type {type(cell)}")
        if not isinstance(ds, int):
            raise TypeError(f"ds must be an integer, not {ds} of type {type(ds)}")
        if ds < 1 or ds > 255:
            raise ValueError(f"ds must be between 1 and 255, got {ds}")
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


