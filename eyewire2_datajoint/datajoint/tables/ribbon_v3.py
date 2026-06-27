from abc import abstractmethod

import datajoint as dj
import pandas as pd
import numpy as np 
import enum
import pywarper
import datetime

from eyewire2_datajoint.utils import voxel_to_volume, pixel_to_coord, get_segID_for_point, coord_to_pixel


## this is for the schema that had RibbonCell intitially computed from the coordinates -- deprecated because I cannot add any new tables due to its size
## keeing this for the moment but will be removed eventually



class RibbonTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):

        definition = """
        rb_id : varchar(31)  # ID of the ribbon, e.g. '72057594'
        ds: tinyint unsigned     # Dataset ID, 1 for Eyewire 1, 2 for Eyewire 2, 3 and higher for other datasets

        ---
        rb_centroid_x: float32     # Centroid x pos in mirco meter
        rb_centroid_y: float32     # Centroid y pos in mirco meter
        rb_centroid_z: float32     # Centroid z pos in mirco meter
        rb_centroid_x_warped: float32     # Centroid x pos in mirco meter warped
        rb_centroid_y_warped: float32     # Centroid y pos in mirco meter warped
        rb_centroid_z_warped: float32     # Centroid z pos in mirco meter warped
        rb_bbox_min_x: float32     # bbox min x pos in mirco meter
        rb_bbox_min_y: float32     # bbox min y pos in mirco meter
        rb_bbox_min_z: float32     # bbox min z pos in mirco meter
        rb_bbox_max_x: float32     # bbox max x pos in mirco meter
        rb_bbox_max_y: float32     # bbox max y pos in mirco meter
        rb_bbox_max_z: float32     # bbox max z pos in mirco meter
        size: float32              # ribbon size in mircro meter
        region : enum('0', '1', '2', '3', '4', '01', '100')  # imaging field in which the ribbon is located, 100 means in no field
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
        


    def prepare_rename_columns(self,df: pd.DataFrame):

        """Rename columns of the orignial dataframe to macht schema conventions"""

        df = df.rename(columns = {  'cleft_segid' : 'rb_id',
                                    'centroid_x'  : 'rb_centroid_x',
                                    'centroid_y'  : 'rb_centroid_y',
                                    'centroid_z'  : 'rb_centroid_z',
                                    'centroid_x_microm_warped'  : 'rb_centroid_x_warped',
                                    'centroid_y_microm_warped'  : 'rb_centroid_y_warped',
                                    'centroid_z_microm_warped'  : 'rb_centroid_z_warped',
                                    'bbox_bx'     : 'rb_bbox_min_x',
                                    'bbox_by'     : 'rb_bbox_min_y',
                                    'bbox_bz'     : 'rb_bbox_min_z',
                                    'bbox_ex'     : 'rb_bbox_max_x',
                                    'bbox_ey'     : 'rb_bbox_max_y',
                                    'bbox_ez'     : 'rb_bbox_max_z',
                                    'region'     : 'region'})
        
        return df
    


    def prepare_filter_by_size(self, df: pd.DataFrame,
                                     size_filter: tuple):

        """Remove all ribbons that are too small to too big"""


        size_min, size_max = size_filter

        df = df.query(f'size > {size_min} and size < {size_max}')

        return df 
    


    
    def prepare_convert_units(self, df: pd.DataFrame, 
                                    converter = (16,16,40)):

        """Convert pixel values from raw dataframe into microm meter to match schema convention"""

        px_xy = converter[0]/1000
        px_z = converter[2]/1000

        df['size'] = voxel_to_volume(df['size'], unit = 'microm') # voxel to volume cubic micrometer
        
        df = pixel_to_coord(df,['rb_centroid_x', 'rb_centroid_y','rb_centroid_z']) # centroid in pixel to micrometer 
        df = pixel_to_coord(df,['rb_bbox_min_x', 'rb_bbox_min_y','rb_bbox_min_z']) # bbox min point in pixel to micrometer 
        df = pixel_to_coord(df,['rb_bbox_max_x', 'rb_bbox_max_y','rb_bbox_max_z']) # bbox max point in pixel to micrometer 

        return df
        
         
    def add(self, df, size_filter):

        # check if all columns are there
        self.prepare_check_columns(df)

        # rename the columns
        df = self.prepare_rename_columns(df)
        
        # filter by size
        df = self.prepare_filter_by_size(df, size_filter)

        # change the units 
        df =  self.prepare_convert_units(df)

        # insert
        self.insert(rows=df, skip_duplicates=True)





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
            cell = cell)
        

        
        self.insert1(row)



    
class RibbonCellUpdateTemplate(dj.Computed):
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
        vdate : varchar(31) # date of the update for versioning 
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
            cell = cell)
        

        
        self.insert1(row)









class RibbonFinalTemplate(dj.Manual):
    database = ""

         
    @property
    @abstractmethod
    def tab_warper(self):
        """Return the upstream table class."""
        pass

    @property
    @abstractmethod
    def tab_ribbon(self):
        pass

    
    @property
    def definition(self):
        definition = f"""
         -> {self.tab_ribbon.__name__}
         -> self.tab_warper         
        ---

        rb_id : varchar(31)  # ID of the ribbon, e.g. '72057594'
        ds: tinyint unsigned     # Dataset ID, 1 for Eyewire 1, 2 for Eyewire 2, 3 and higher for other datasets

        ---
        rb_centroid_x_warped: float32     # Centroid x pos in mirco meter warped
        rb_centroid_y_warped: float32     # Centroid y pos in mirco meter warped
        rb_centroid_z_warped: float32     # Centroid z pos in mirco meter warped
        """
        return definition


    def prepare_rename_columns(self,df: pd.DataFrame):
        
        """Rename columns of the orignial dataframe to macht schema conventions"""
        
        df = df.rename(columns = {  'cleft_segid' : 'rb_id',
                                    'centroid_x'  : 'rb_centroid_x',
                                'centroid_y'  : 'rb_centroid_y',
                                'centroid_z'  : 'rb_centroid_z',
                                'centroid_x_microm_warped'  : 'rb_centroid_x_warped',
                                'centroid_y_microm_warped'  : 'rb_centroid_y_warped',
                                'centroid_z_microm_warped'  : 'rb_centroid_z_warped',
                                'bbox_bx'     : 'rb_bbox_min_x',
                                'bbox_by'     : 'rb_bbox_min_y',
                                'bbox_bz'     : 'rb_bbox_min_z',
                                'bbox_ex'     : 'rb_bbox_max_x',
                                'bbox_ey'     : 'rb_bbox_max_y',
                                'bbox_ez'     : 'rb_bbox_max_z',
                                'region'     : 'region'})
    
        return df 


        
    def prepare_filter_by_size(self, df: pd.DataFrame,
                                     size_filter: tuple):

        """Remove all ribbons that are too small to too big"""


        size_min, size_max = size_filter

        df = df.query(f'size > {size_min} and size < {size_max}')

        return df 
    

           
    def prepare_convert_units(self, df: pd.DataFrame, 
                                    converter = (16,16,40)):
    
        """Convert pixel values from raw dataframe into microm meter to match schema convention"""
    
        px_xy = converter[0]/1000
        px_z = converter[2]/1000
    
        df['size'] = voxel_to_volume(df['size'], unit = 'microm') # voxel to volume cubic micrometer
        
        df = pixel_to_coord(df,['rb_centroid_x', 'rb_centroid_y','rb_centroid_z']) # centroid in pixel to micrometer 
        df = pixel_to_coord(df,['rb_bbox_min_x', 'rb_bbox_min_y','rb_bbox_min_z']) # bbox min point in pixel to micrometer 
        df = pixel_to_coord(df,['rb_bbox_max_x', 'rb_bbox_max_y','rb_bbox_max_z']) # bbox max point in pixel to micrometer 
    
        return df


    def warp_points(self, df, global_map): 

        centroid_cols = ['rb_centroid_x', 'rb_centroid_y', 'rb_centroid_z']
        ribbons = df[centroid_cols].to_numpy()

        on_sac_pos = 0.0
        off_sac_pos = 12.0


        warped_nodes, med_z_on, med_z_off  = pywarper.warpers.warp_nodes(ribbons,global_map)             # warp 
        normalized_nodes = pywarper.warpers.normalize_nodes(                                           # normalize to ON and OFF SAC surface 
            warped_nodes,
            med_z_on=med_z_on,
            med_z_off=med_z_off,
            on_sac_pos=on_sac_pos,
            off_sac_pos=off_sac_pos,
        )      

        return normalized_nodes
        

    def add(self, df, warper_key, size_filter):

        
       
        ### set up warper
        warper_kws, pywarper_version = (self.tab_warper & warper_key).fetch1('warper_kws', 'pywarper_version')
        if pywarper_version != pywarper.__version__:
            if verbose:
                warnings.warn(
                    f"Pywarper version mismatch: expected {pywarper.__version__}, got {pywarper_version}.")

        global_map_path = (self.tab_warper.tab_surface & warper_key).fetch1('global_map_path')
        with np.load(global_map_path, allow_pickle=True) as data:
            global_map = dict(data)
        
        
        w = pywarper.Warper(verbose=False)               # make warper
        w.mapping = global_map                           # add mapping from warper
        
        
    
      


        # prepare df and warp points
           
        df = self.prepare_rename_columns(df)
        df = self.prepare_filter_by_size(df, size_filter)
        df = self.prepare_convert_units(df)

        normalized_nodes = self.warp_points(df, global_map)        
        

        # isolate relevant df
        df = df[["rb_id","ew", "rb_centroid_x_warped", "rb_centroid_y_warped", "rb_centroid_z_warped"]]  
            
        # add rewrite warped
        df["rb_centroid_x_warped"] = pd.Series(normalized_nodes[:,0], index=df.index)
        df["rb_centroid_y_warped"] = pd.Series(normalized_nodes[:,1], index=df.index)
        df["rb_centroid_z_warped"] = pd.Series(normalized_nodes[:,2], index=df.index)
        
        df['surface_id'] = warper_key['surface_id']
        df['warper_id'] = warper_key['warper_id']

        # insert
        self.insert(rows=df, skip_duplicates=True)


