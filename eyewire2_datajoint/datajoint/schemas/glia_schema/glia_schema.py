import datajoint as dj
import numpy as np

from eyewire2_datajoint.datajoint import tables
from eyewire2_datajoint.utils.lazy_client import LazyCaveClient, LazyCloudVolume

glia_schema = dj.Schema()

cave_client = LazyCaveClient(
    datastack_name='stroeh_mouse_retina')
cv = LazyCloudVolume(
    "graphene://middleauth+https://minnie.microns-daf.com/segmentation/table/stroeh_mouse_retina/",
    use_https=True, progress=False)


CELL_ZLIM = (-25, 25)
CELL_RLIM = None

##########################################################################
# Cells, infos and meshes
##########################################################################

@glia_schema
class Dataset(tables.DatasetTemplate):
    pass


@glia_schema
class Cell(tables.CellTemplate):
    tab_dataset = Dataset


@glia_schema
class Spreadsheet(tables.SpreadsheetTemplate):
    tab_dataset = Dataset


@glia_schema
class SpreadsheetCell(tables.SpreadsheetRowTemplate):
    tab_spreadsheet = Spreadsheet


@glia_schema
class Mesh(tables.MeshTemplate):
    _cv = cv
    tab_cell = Cell


##########################################################################
# Classifier
##########################################################################

@glia_schema
class CellClassClassifier(tables.ClassifierTemplate):
    pass


@glia_schema
class CellClass(tables.LabelsTemplate):
    tab_classifier = CellClassClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


@glia_schema
class MeshStatusClassifier(tables.ClassifierTemplate):
    pass


@glia_schema
class MeshStatus(tables.LabelsTemplate):
    tab_classifier = MeshStatusClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


##########################################################################
# Skeletons
##########################################################################

@glia_schema
class SkelParams(tables.SkelParamsTemplate):
    pass


@glia_schema
class Skel(tables.SkelTemplate):
    tab_mesh = Mesh
    tab_skel_params = SkelParams
    tab_soma_annotated = SpreadsheetCell

    class SomaCheck(tables.SkelTemplate.SomaCheck):
        pass


@glia_schema
class SACSurface(tables.SACSurfaceTemplate):
    tab_dataset = Dataset


@glia_schema
class Warper(tables.WarperTemplate):
    tab_surface = SACSurface


@glia_schema
class SkelFinal(tables.SkelFinalTemplate):
    tab_warper = Warper
    tab_mesh = Mesh
    tab_skel = Skel

    class Soma(tables.SkelFinalTemplate.Soma):
        pass

    class AxonManual(tables.SkelFinalTemplate.AxonManual):
        _axon_cache_csv = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/axons/axons.csv"
        tab_spreadsheet_cell = SpreadsheetCell


##########################################################################
# Coord finder
##########################################################################

@glia_schema
class CellCoord(tables.CellCoordTemplate):
    _cv = cv
    _client = cave_client
    tab_mesh = Mesh
    tab_skel = Skel
    _voxel_size: np.ndarray = np.array([16, 16, 40])  # nm per voxel
    _voxel_bounds: np.ndarray = np.array(  # voxel space
        [[0, 0, 0], [81919, 81919, 2064]]
    )
    _axon_direction = 'down'
    _z_step = 150

    class Lineage(tables.SupervoxelLineageTemplate.Lineage):
        pass


##########################################################################
# Feature tables
##########################################################################

@glia_schema
class ConvexHull(tables.ConvexHullTemplate):
    _zlim = CELL_ZLIM
    tab_skel_final = SkelFinal


@glia_schema
class MorphoPyStat(tables.MorphoPyStatTemplate):
    _zlim = CELL_ZLIM
    _rlim = CELL_RLIM 
    _r_center = 'tree'
    _radius_metric = 'trim'
    tab_skel_final = SkelFinal


@glia_schema
class DensityPolarParams(tables.DensityPolarParamsTemplate):
    pass


@glia_schema
class DensityPolarMarginals(tables.DensityPolarMarginalsTemplate):
    tab_polar_dens_params = DensityPolarParams
    tab_skel_final = SkelFinal
    
    
@glia_schema
class PercentilesZmarg(tables.PercentilesZTemplate):
    _z_dens_key = 'polar_dens_z'
    _z_edges_key = 'z_edges'
    _z_min_key = None
    _z_max_key = None
    
    tab_z_limits = DensityPolarParams
    tab_z_dens = DensityPolarMarginals
