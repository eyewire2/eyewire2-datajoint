import datajoint as dj
import numpy as np

from eyewire2_datajoint.datajoint import tables
from eyewire2_datajoint.utils.lazy_client import LazyCaveClient, LazyCloudVolume

bc_schema = dj.Schema()

cave_client = LazyCaveClient(
    datastack_name='stroeh_mouse_retina')
cv = LazyCloudVolume(
    "graphene://middleauth+https://minnie.microns-daf.com/segmentation/table/stroeh_mouse_retina/",
    use_https=True, progress=False)


CELL_ZLIM = (-25, 25)
CELL_IPL_ZLIM = (-12, 22)
CELL_RLIM = None

##########################################################################
# Cells, infos and meshes
##########################################################################

@bc_schema
class Dataset(tables.DatasetTemplate):
    pass


@bc_schema
class Cell(tables.CellTemplate):
    tab_dataset = Dataset


@bc_schema
class Spreadsheet(tables.SpreadsheetTemplate):
    tab_dataset = Dataset


@bc_schema
class SpreadsheetCell(tables.SpreadsheetRowTemplate):
    tab_spreadsheet = Spreadsheet


@bc_schema
class JsonState(tables.JsonStateTemplate):
    _cave_client = cave_client
    tab_spreadsheet_cell = SpreadsheetCell


@bc_schema
class JsonAnnots(tables.JsonAnnotsTemplate):
    tab_json_state = JsonState


@bc_schema
class RibbonCounts(tables.RibbonCountsTemplate):
    tab_cell = Cell


@bc_schema
class Mesh(tables.MeshTemplate):
    _cv = cv
    tab_cell = Cell


@bc_schema
class SupervoxelFromCoord(tables.SupervoxelFromCoordTemplate):
    _cv = cv
    _sv_cache_csv = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/lineage/coords_to_supervoxel_lookup.csv"


@bc_schema
class SupervoxelLineage(tables.SupervoxelLineageTemplate):
    _client = cave_client
    _lineage_cache_csv = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/lineage/supervoxel_lineage_lookup.csv"
    _lineage_max_age_days = 122  # ~4 months: keep the DB part table slim; the CSV cache keeps everything
    _lineage_max_n = 10  # keep at most the 10 newest seg_ids per supervoxel (plus current root) in the DB
    tab_sv = SupervoxelFromCoord

    class Lineage(tables.SupervoxelLineageTemplate.Lineage):
        pass


##########################################################################
# Classifier
##########################################################################

@bc_schema
class CellTypeClassifier(tables.ClassifierTemplate):
    pass


@bc_schema
class CellType(tables.LabelsTemplate):
    tab_classifier = CellTypeClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


@bc_schema
class CellClassClassifier(tables.ClassifierTemplate):
    pass


@bc_schema
class CellClass(tables.LabelsTemplate):
    tab_classifier = CellClassClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


@bc_schema
class MeshStatusClassifier(tables.ClassifierTemplate):
    pass


@bc_schema
class MeshStatus(tables.LabelsTemplate):
    tab_classifier = MeshStatusClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


##########################################################################
# Skeletons
##########################################################################

@bc_schema
class SkelParams(tables.SkelParamsTemplate):
    pass


@bc_schema
class Skel(tables.SkelTemplate):
    tab_mesh = Mesh
    tab_skel_params = SkelParams
    tab_soma_annotated = SpreadsheetCell

    class SomaCheck(tables.SkelTemplate.SomaCheck):
        pass


@bc_schema
class SACSurface(tables.SACSurfaceTemplate):
    tab_dataset = Dataset


@bc_schema
class Warper(tables.WarperTemplate):
    tab_surface = SACSurface


@bc_schema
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

@bc_schema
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

@bc_schema
class ConvexHull(tables.ConvexHullTemplate):
    _zlim = CELL_ZLIM
    tab_skel_final = SkelFinal


@bc_schema
class MorphoPyStat(tables.MorphoPyStatTemplate):
    _zlim = CELL_ZLIM
    _rlim = CELL_RLIM 
    _r_center = 'tree'
    _radius_metric = 'trim'
    tab_skel_final = SkelFinal


@bc_schema
class DensityPolarParams(tables.DensityPolarParamsTemplate):
    pass


@bc_schema
class DensityPolarMarginals(tables.DensityPolarMarginalsTemplate):
    tab_polar_dens_params = DensityPolarParams
    tab_skel_final = SkelFinal
    
    
@bc_schema
class PercentilesZmarg(tables.PercentilesZTemplate):
    _z_dens_key = 'polar_dens_z'
    _z_edges_key = 'z_edges'
    _z_min_key = None
    _z_max_key = None
    
    tab_z_limits = DensityPolarParams
    tab_z_dens = DensityPolarMarginals


@bc_schema
class TightHull(tables.TightHullTemplate):
    _reach: float = 3
    _zlim = CELL_ZLIM
    _z_marginal_col: str = "polar_dens_z"
    _only_deepest_hdr: bool = True
    _hdr_mass: float = 0.5
    _dz_per_hdr : float | None = 3
    tab_z_marginal = DensityPolarMarginals
    tab_z_marginal_params  = DensityPolarParams
    tab_skel_final = SkelFinal
