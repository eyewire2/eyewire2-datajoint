
import time
import numpy as np
import pandas as pd 
from typing import Literal
from caveclient import CAVEclient
from cloudvolume import CloudVolume, Bbox


client = CAVEclient(datastack_name='stroeh_mouse_retina')
auth = client.auth
token = auth.token

ts = int(time.time())

cv = CloudVolume("graphene://middleauth+https://minnie.microns-daf.com/segmentation/table/stroeh_mouse_retina/", mip=[16,16,40], use_https=True, agglomerate=True, secrets=token)


def voxel_to_volume(num_voxels: int,
                    unit: Literal ['nm', 'um'] = 'um',
                    voxel_size_nm: tuple[float, float, float] =(16, 16, 40)):
    """
    Convert number of voxels to volume.
    
    Parameters:
    -----------
    num_voxels : int or float
        Number of voxels
    unit: str 
        Desired output unit
    voxel_size_nm : tuple of (x, y, z), optional
        Size of each voxel in nanometers (default: (16, 16, 40))
    
    Returns:
    --------
    float
        Volume in cubic micrometers (μm³)
    """
    # Calculate volume of one voxel in nm³
    voxel_volume_nm3 = voxel_size_nm[0] * voxel_size_nm[1] * voxel_size_nm[2]

    # Convert to μm³ (1 μm = 1000 nm, so 1 μm³ = 1000³ nm³)
    voxel_volume_um3 = voxel_volume_nm3 / (1000 ** 3)
    
    # Calculate total volume
    if unit == 'microm':
        total_volume = num_voxels * voxel_volume_um3
    if unit == 'nm':
        total_volume = num_voxels * voxel_volume_nm3

    
    return total_volume




# convert volume to pixel 
def volume_to_voxel(volume: float,
                    unit: Literal ['nm', 'um'] = 'um',
                    voxel_size_nm: tuple[float, float, float] =(16, 16, 40)):

    """
    Convert volume into voxel.
    
    Parameters:
    -----------
    volume : int or float
        Volume in given unit
    unit: str 
         Volume unit
    voxel_size_nm : tuple of (x, y, z), optional
        Size of each voxel in nanometers (default: (16, 16, 40))
    
    Returns:
    --------
    int
        Number of voxels
    """
    # Calculate volume of one voxel in nm³
    voxel_volume_nm3 = voxel_size_nm[0] * voxel_size_nm[1] * voxel_size_nm[2]

    # Convert to μm³ (1 μm = 1000 nm, so 1 μm³ = 1000³ nm³)
    voxel_volume_um3 = voxel_volume_nm3 / (1000 ** 3)
    
    # Calculate total volume
    if unit == 'um':
        num_voxels = int(volume / voxel_volume_um3)
    if unit == 'nm':
        num_voxels = int(volume / voxel_volume_nm3)

    
    return num_voxels

 


def pixel_to_coord(
    df: pd.DataFrame,
    colnames: list,
    pixel_size: tuple[float, float, float] = (16.0, 16.0, 40.0),
    unit: Literal ['nm', 'um'] = 'um'
) -> pd.DataFrame:
    
    """
    Convert 3D point coordinates from pixels to nanometers or micrometers.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the 3D point coordinates in pixels.
   colnames: list
        Name of the columns containing x,y,z coordinates.
    pixel_size : tuple[float, float, float], optional
        Size of pixels in nanometers as (x_size, y_size, z_size).
        Default is (16.0, 16.0, 40.0).
    unit : {'nm', 'um'}, optional
        Target unit for conversion. Either 'nm' (nanometers) or 'um' (micrometers).
        Default is 'um'.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with converted coordinates. Original columns are overwritten.
    
    Raises
    ------
    ValueError
        If required columns are not present in the DataFrame or if unit is invalid.
    
   
    """
    # Check if columns exist
    missing = [col for col in colnames if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Validate unit
    if unit not in ['nm', 'um']:
        raise ValueError(f"Invalid unit '{unit}'. Must be 'nm' or 'um'.")
    
    # extract colnames
    [x_col, y_col, z_col] = colnames

    # Convert to nanometers first
    df[x_col] = df[x_col] * pixel_size[0]
    df[y_col] = df[y_col] * pixel_size[1]
    df[z_col] = df[z_col] * pixel_size[2]
    
    # Convert to micrometers if requested
    if unit == 'um':
        df[x_col] = df[x_col] / 1000.0
        df[y_col] = df[y_col] / 1000.0
        df[z_col] = df[z_col] / 1000.0
    
    return df




def coord_to_pixel(
    point: np.array,
    pixel_size: tuple[float, float, float] = (16.0, 16.0, 40.0),
    unit: Literal ['nm', 'um'] = 'um'
) -> np.array:
    
    """
    Convert 3D point coordinates from nanometers or micrometers to pixel.
   
    """
    pixel = point.copy()
    if unit == 'um':
        pixel[0] = point[0] * 1000.0
        pixel[1] = point[1] * 1000.0
        pixel[2] = point[2] * 1000.0


    
    # Convert to nanometers first
    pixel[0] = pixel[0] / pixel_size[0]
    pixel[1] = pixel[1] / pixel_size[1]
    pixel[2] = pixel[2] / pixel_size[2]
    
    
    return pixel





def get_segID_for_point(point, ts):

    """
    Query the segmentation ID at a given 3D point.

    Parameters
    ----------
    point : list or tuple of length 3
        Coordinates of the point in dataset space.

    Returns
    -------
    segID : int
        Segmentation ID corresponding to the provided point.
    """
    
    bbx = Bbox.from_delta(point,1)
    seg = cv.download(bbx, timestamp=ts)
    segID = seg[0][0][0][0]
    
    return segID