import datajoint as dj


class DatasetTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        return """
        ds : int8  # Dataset ID
        ---
        ds_name : varchar(63)  # Short name, e.g. 'ew2'
        ds_description = '' : varchar(255)
        """

    def add1(self, ds: int, ds_name: str, ds_description: str = ''):
        if ds < 1 or ds > 255:
            raise ValueError(f"ds must be between 1 and 255, got {ds}")
        self.insert1({'ds': ds, 'ds_name': ds_name, 'ds_description': ds_description},
                     skip_duplicates=True)
