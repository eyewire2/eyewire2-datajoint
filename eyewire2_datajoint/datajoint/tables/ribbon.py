from abc import abstractmethod

import datajoint as dj
import numpy as np
import pandas as pd

from eyewire2_datajoint.utils import voxel_to_volume, pixel_to_coord, get_segID_for_point, coord_to_pixel


class RibbonTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = """
        rb_id : varchar(31)  # ID of the ribbon, e.g. '72057594'
        ew: tinyint unsigned     # Eyewire version

        ---
        rb_centroid_x: float     # Centroid x pos in mirco meter 
        rb_centroid_y: float     # Centroid y pos in mirco meter 
        rb_centroid_z: float     # Centroid z pos in mirco meter 
        rb_bbox_min_x: float     # bbox min x pos in mirco meter 
        rb_bbox_min_y: float     # bbox min y pos in mirco meter 
        rb_bbox_min_z: float     # bbox min z pos in mirco meter 
        rb_bbox_max_x: float     # bbox max x pos in mirco meter 
        rb_bbox_max_y: float     # bbox max y pos in mirco meter 
        rb_bbox_max_z: float     # bbox max z pos in mirco meter 
        size: float              # ribbon size in mircro meter
        """
        return definition

    @staticmethod
    def prepare_check_columns(df):
        """
        Check if all required columns are present in the DataFrame.
        Raises ValueError if any column is missing.
        """

        raw_columns = ['cleft_segid', 'size', 'centroid_x', 'centroid_y', 'centroid_z',
                       'bbox_bx', 'bbox_by', 'bbox_bz', 'bbox_ex', 'bbox_ey', 'bbox_ez']

        missing = [col for col in raw_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def prepare_rename_columns(self, df: pd.DataFrame):
        """Rename columns of the orignial dataframe to macht morph_schema conventions"""

        df = df.rename(columns={'cleft_segid': 'rb_id',
                                'centroid_x': 'rb_centroid_x',
                                'centroid_y': 'rb_centroid_y',
                                'centroid_z': 'rb_centroid_z',
                                'bbox_bx': 'rb_bbox_min_x',
                                'bbox_by': 'rb_bbox_min_y',
                                'bbox_bz': 'rb_bbox_min_z',
                                'bbox_ex': 'rb_bbox_max_x',
                                'bbox_ey': 'rb_bbox_max_y',
                                'bbox_ez': 'rb_bbox_max_z'})

        return df

    def prepare_filter_by_size(self, df: pd.DataFrame,
                               size_filter: tuple):
        """Remove all ribbons that are too small to too big"""

        size_min, size_max = size_filter

        df = df.query(f'size > {size_min} and size < {size_max}')

        return df

    def prepare_convert_units(self, df: pd.DataFrame,
                              converter=(16, 16, 40)):
        """Convert pixel values from raw dataframe into microm meter to match morph_schema convention"""

        px_xy = converter[0] / 1000
        px_z = converter[2] / 1000

        df['size'] = voxel_to_volume(df['size'], unit='microm')  # voxel to volume cubic micrometer

        df = pixel_to_coord(df, ['rb_centroid_x', 'rb_bbox_min_x', 'rb_bbox_max_x'])  # centroid in pixel to micrometer
        df = pixel_to_coord(df, ['rb_centroid_y', 'rb_bbox_min_y',
                                 'rb_bbox_max_y'])  # bbox min point in pixel to micrometer
        df = pixel_to_coord(df, ['rb_centroid_z', 'rb_bbox_min_z',
                                 'rb_bbox_max_z'])  # bbox max point in pixel to micrometer

        return df

    def add(self, df, size_filter):
        # check if all columns are there
        self.prepare_check_columns(df)

        # rename the columns
        df = self.prepare_rename_columns(df)

        # filter by size
        df = self.prepare_filter_by_size(df, size_filter)

        # change the units 
        df = self.prepare_convert_units(df)

        # insert
        self.insert(rows=df, skip_duplicates=True)


class RibbonRegionTemplate(dj.Computed):
    database = ""

    @property
    @abstractmethod
    def tab_ribbon(self):
        """Return the upstream table class."""
        pass

    @property
    def definition(self):
        definition = f"""
        -> {self.tab_ribbon.__name__}

        ---
        region : enum('0', '1', '2', '3', '4', '5', '12')  # imaging field in which the ribbon is located 
    
        """
        return definition

    def assign_region(self, x, y, z):
        """
        Determine region based on xyz coordinates.
        """
        # TODO load bboxes 
        # TODO clip ribbons inside bboxes
        # TODO return adjusted key

        return "0"

    def make(self, key):
        ribbon = (self.tab_ribbon & key).fetch1()

        region = self.assign_region(
            ribbon['rb_centroid_x'],
            ribbon['rb_centroid_y'],
            ribbon['rb_centroid_z'],
        )

        row = dict(
            **key,
            region=region)

        self.insert1(row)


class RibbonCellTemplate(dj.Computed):
    database = ""

    @property
    @abstractmethod
    def tab_ribbon(self):
        """Return the upstream table class."""
        pass

    @property
    def definition(self):
        definition = f"""
        -> {self.tab_ribbon.__name__}

        ---
        cell : varchar(31)  # ID of the cell in which the ribbon is located, e.g. '720575940550422693'
    
        """
        return definition

    def make(self, key):
        ribbon = (self.tab_ribbon & key).fetch1()
        centroid_cols = ['rb_centroid_x', 'rb_centroid_y', 'rb_centroid_z']
        point = np.array([ribbon[c] for c in centroid_cols])
        pix = coord_to_pixel(point)

        cell = get_segID_for_point(pix)

        # TODO: if cell == 0, drop it

        row = dict(
            **key,
            cell=cell)

        self.insert1(row)
