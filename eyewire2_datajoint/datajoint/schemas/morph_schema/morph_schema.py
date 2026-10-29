import datajoint as dj
import numpy as np

from eyewire2_datajoint.datajoint import tables
from eyewire2_datajoint.utils.lazy_client import LazyCaveClient, LazyCloudVolume

morph_schema = dj.Schema()

cave_client = LazyCaveClient(
    datastack_name='stroeh_mouse_retina')
cv = LazyCloudVolume(
    "graphene://middleauth+https://minnie.microns-daf.com/segmentation/table/stroeh_mouse_retina/",
    use_https=True, progress=False)


CELL_ZLIM = None
CELL_IPL_ZLIM = (-12, 22)
CELL_RLIM = None

##########################################################################
# Cells, infos and meshes
##########################################################################

@morph_schema
class Dataset(tables.DatasetTemplate):
    pass


@morph_schema
class Cell(tables.CellTemplate):
    tab_dataset = Dataset


@morph_schema
class Spreadsheet(tables.SpreadsheetTemplate):
    tab_dataset = Dataset


@morph_schema
class SpreadsheetCell(tables.SpreadsheetRowTemplate):
    tab_spreadsheet = Spreadsheet


@morph_schema
class JsonState(tables.JsonStateTemplate):
    _cave_client = cave_client
    tab_spreadsheet_cell = SpreadsheetCell


@morph_schema
class JsonAnnots(tables.JsonAnnotsTemplate):
    tab_json_state = JsonState


@morph_schema
class Mesh(tables.MeshTemplate):
    _cv = cv
    tab_cell = Cell


@morph_schema
class MeshPreprocParams(tables.MeshPreprocParamsTemplate):
    pass


@morph_schema
class MeshPreproc(tables.MeshPreprocTemplate):
    tab_mesh = Mesh
    tab_mesh_preproc_params = MeshPreprocParams


@morph_schema
class SupervoxelFromCoord(tables.SupervoxelFromCoordTemplate):
    _cv = cv
    _sv_cache_csv = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/lineage/coords_to_supervoxel_lookup.csv"


@morph_schema
class SupervoxelLineage(tables.SupervoxelLineageTemplate):
    _client = cave_client
    _lineage_cache_csv = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/lineage/supervoxel_lineage_lookup.csv"
    _lineage_max_age_days = 122  # ~4 months: keep the DB part table slim; the CSV cache keeps everything
    _lineage_max_n = 10  # keep at most the 10 newest seg_ids per supervoxel (plus current root) in the DB
    tab_sv = SupervoxelFromCoord

    class Lineage(tables.SupervoxelLineageTemplate.Lineage):
        pass


@morph_schema
class SegIdFromCoord(tables.SegIdFromCoordTemplate):
    _cv = cv


##########################################################################
# Classifier
##########################################################################

@morph_schema
class CellTypeClassifier(tables.ClassifierTemplate):
    pass


@morph_schema
class CellType(tables.LabelsTemplate):
    tab_classifier = CellTypeClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


@morph_schema
class CellClassClassifier(tables.ClassifierTemplate):
    pass


@morph_schema
class CellClass(tables.LabelsTemplate):
    tab_classifier = CellClassClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


# Mesh-status (Fragment vs. OK) predictions -- kept separate from CellClass since a
# cell can be both a Fragment and e.g. an RGC.
@morph_schema
class MeshStatusClassifier(tables.ClassifierTemplate):
    pass


@morph_schema
class MeshStatus(tables.LabelsTemplate):
    tab_classifier = MeshStatusClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


# Reference-dataset celltype classifiers: trained on a historical, exhaustively
# labeled dataset (ew1 = ds1, e2006 = ds3) and used to predict celltype for ds=2
# (ew2) cells. Kept separate from CellTypeClassifier/CellType (which trains on
# ds=2's own partial manual labels) since the two reference datasets use their
# own celltype naming conventions (ew1type, e2006 celltype/Hxx ids).
@morph_schema
class Ew1CellTypeClassifier(tables.ClassifierTemplate):
    pass


@morph_schema
class Ew1CellType(tables.LabelsTemplate):
    tab_classifier = Ew1CellTypeClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


@morph_schema
class E2006CellTypeClassifier(tables.ClassifierTemplate):
    pass


@morph_schema
class E2006CellType(tables.LabelsTemplate):
    tab_classifier = E2006CellTypeClassifier
    tab_cell = Cell
    tab_cellclass = SpreadsheetCell


##########################################################################
# Skeletons
##########################################################################

@morph_schema
class SkelParams(tables.SkelParamsTemplate):
    pass


@morph_schema
class Skel(tables.SkelTemplate):
    tab_mesh = Mesh
    tab_skel_params = SkelParams
    tab_soma_annotated = SpreadsheetCell

    class SomaCheck(tables.SkelTemplate.SomaCheck):
        pass


@morph_schema
class SkelPreprocParams(tables.SkelParamsTemplate):
    pass


@morph_schema
class SkelPreproc(tables.SkelPreprocTemplate):
    tab_mesh_preproc = MeshPreproc
    tab_skel_params = SkelPreprocParams


@morph_schema
class SACSurface(tables.SACSurfaceTemplate):
    tab_dataset = Dataset


@morph_schema
class Warper(tables.WarperTemplate):
    tab_surface = SACSurface


@morph_schema
class SkelFinal(tables.SkelFinalTemplate):
    tab_warper = Warper
    tab_mesh = Mesh
    tab_skel = Skel

    # ds==3 (e2006) has no mesh-derived soma radius -- fix it at the ew2 median
    # soma_rad_um (~5 um) instead of the auto-estimated max disconnected-gap
    # radius, which could blow up to whatever primary neurite happened to be
    # farthest from the soma and merge unrelated nodes into it.
    connect_soma_radius_nm = 5000.0

    class Soma(tables.SkelFinalTemplate.Soma):
        pass

    class AxonManual(tables.SkelFinalTemplate.AxonManual):
        _axon_cache_csv = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/axons/axons.csv"
        tab_spreadsheet_cell = SpreadsheetCell

    _axon_diagnostics_csv = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/axons/axon_diagnostics.csv"


@morph_schema
class SkelFinalCal(tables.SkelFinalCalTemplate):
    tab_skel_final = SkelFinal
    tab_mesh = Mesh
    _client = cave_client


##########################################################################
# Coord finder
##########################################################################

@morph_schema
class CellCoord(tables.CellCoordTemplate):
    _cv = cv
    _client = cave_client
    tab_mesh = Mesh
    tab_skel = Skel
    _voxel_size: np.ndarray = np.array([16, 16, 40])  # nm per voxel
    _voxel_bounds: np.ndarray = np.array(  # voxel space
        [[0, 0, 0], [81919, 81919, 2064]]
    )
    _axon_direction = 'auto'
    _z_step = 300

    class Lineage(tables.SupervoxelLineageTemplate.Lineage):
        pass


##########################################################################
# Feature tables
##########################################################################

@morph_schema
class ConvexHull(tables.ConvexHullTemplate):
    _zlim = CELL_ZLIM
    tab_skel_final = SkelFinal


@morph_schema
class ConvexHullIPL(tables.ConvexHullTemplate):
    _zlim = CELL_IPL_ZLIM
    tab_skel_final = SkelFinal


@morph_schema
class ConvexHullONOFF(tables.ConvexHullONOFFTemplate):
    tab_skel_final = SkelFinal
    _zlim_on = (-12, 5)
    _zlim_off = (5, 22)


@morph_schema
class HitsEdge(tables.HitsEdgeTemplate):
    _min_distance = 10
    _min_distance_z = 4
    _boundary_file = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/boundaries/volume_boundary_2026-06-10.npz"
    tab_skel = SkelFinal


@morph_schema
class MorphoPyStat(tables.MorphoPyStatTemplate):
    _zlim = CELL_ZLIM
    _rlim = CELL_RLIM 
    _r_center = 'soma'
    _radius_metric = 'trim'
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyStatPruned(tables.MorphoPyStatTemplate):
    _zlim = CELL_ZLIM
    _rlim = CELL_RLIM 
    _r_center = 'soma'
    _radius_metric = 'trim'
    _remove_tiny_neurites: bool = True
    _tiny_neurite_max_len_um: float = 10
    _tiny_neurite_prune_steps: int = 2
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyStatXYZ(tables.MorphoPyStatXYZTemplate):
    _zlim = CELL_ZLIM
    _rlim = CELL_RLIM 
    _r_center = 'soma'
    tab_skel_final = SkelFinal


@morph_schema
class DendriteWaviness(tables.DendriteWavinessTemplate):
    _zlim = CELL_ZLIM
    _rlim = CELL_RLIM
    _r_center = 'soma'
    tab_skel_final = SkelFinal


@morph_schema
class DendriteAsymmetry(tables.DendriteAsymmetryTemplate):
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyStatAxon(tables.MorphoPyStatAxonTemplate):
    _zlim = CELL_ZLIM
    _rlim = CELL_RLIM 
    _r_center = 'soma'
    _radius_metric = 'trim'
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyStatCalibratedRadii(tables.MorphoPyStatRadiiTemplate):
    _zlim = CELL_ZLIM
    _rlim = CELL_RLIM
    _r_center = 'soma'
    tab_skel_final_cal = SkelFinalCal


@morph_schema
class BulbDetection(tables.BulbDetectionTemplate):
    _client = cave_client
    tab_skel_final_cal = SkelFinalCal


@morph_schema
class BulbProfileParams(tables.DensityPolarParamsTemplate):
    pass


@morph_schema
class BulbProfile(tables.BulbProfileTemplate):
    tab_polar_dens_params = BulbProfileParams
    tab_bulb_detection = BulbDetection
    tab_skel_final_cal = SkelFinalCal


@morph_schema
class DensityPolarParams(tables.DensityPolarParamsTemplate):
    pass


@morph_schema
class DensityPolarMarginals(tables.DensityPolarMarginalsTemplate):
    tab_polar_dens_params = DensityPolarParams
    tab_skel_final = SkelFinal


@morph_schema
class DensityPolarVolumeMarginals(tables.DensityPolarVolumeMarginalsTemplate):
    tab_polar_dens_params = DensityPolarParams
    tab_skel_final_cal = SkelFinalCal


@morph_schema
class PercentilesZmarg(tables.PercentilesZTemplate):
    _z_dens_key = 'polar_dens_z'
    _z_edges_key = 'z_edges'
    _z_min_key = None
    _z_max_key = None
    
    tab_z_limits = DensityPolarParams
    tab_z_dens = DensityPolarMarginals


@morph_schema
class LayerNameZmarg(tables.LayerNameTemplate):
    _z_dens_key = 'polar_dens_z'
    _z_edges_key = 'z_edges'
    _z_min_key = None
    _z_max_key = None
   
    tab_z_limits = DensityPolarParams
    tab_z_dens = DensityPolarMarginals


@morph_schema
class MorphoPySholl(tables.MorphoPyShollTemplate):
    _kind = 'dendrites'
    _radii = np.arange(20, 260.1, 20)
    _zlim = CELL_ZLIM
    tab_skel_final = SkelFinal


@morph_schema
class TightHull(tables.TightHullTemplate):
    _zlim = CELL_ZLIM
    _z_marginal_col: str = "polar_dens_z"
    tab_z_marginal = DensityPolarMarginals
    tab_z_marginal_params  = DensityPolarParams
    tab_skel_final = SkelFinal


# @morph_schema
# class DensityXYParams(tables.DensityXYParamsTemplate):
#     pass


# @morph_schema
# class DensityXY(tables.DensityXYTemplate):
#     tab_xy_dens_params = DensityXYParams
#     tab_skel_final = SkelFinal


# @morph_schema
# class GaussXY(tables.GaussXYTemplate):
#     tab_xy_dens = DensityXY
#     tab_skel_final = SkelFinal


# @morph_schema
# class GaussXYStats(tables.GaussXYStatsTemplate):
#     tab_gauss_xy = GaussXY
#     tab_skel_final = SkelFinal


# @morph_schema
# class DensityZParams(tables.DensityZParamsTemplate):
#     pass


# @morph_schema
# class DensityZ(tables.DensityZTemplate):
#     tab_z_dens_params = DensityZParams
#     tab_skel_final = SkelFinal


# @morph_schema
# class SplineZ(tables.SplineZTemplate):
#     tab_z_dens = DensityZ
#     tab_skel_final = SkelFinal


# @morph_schema
# class PercentilesZ(tables.PercentilesZTemplate):
#    tab_z_dens = DensityZ


# @morph_schema
# class LayerName(tables.LayerNameTemplate):
#    tab_z_dens = DensityZ


# @morph_schema
# class DensityXYZParams(tables.DensityXYZParamsTemplate):
#     pass


# @morph_schema
# class DensityXYZ(tables.DensityXYZTemplate):
#     tab_xyz_dens_params = DensityXYZParams
#     tab_skel_final = SkelFinal


# @morph_schema
# class MorphoPyStats(tables.MorphoPyStatsTemplate):
#     _zlim = None
#     tab_skel_final = SkelFinal


# @morph_schema
# class MorphoPyStatsV2(tables.MorphoPyStatsV2Template):
#     _zlim = None
#     tab_skel_final = SkelFinal


# @morph_schema
# class MorphoPyDists(tables.MorphoPyDistsTemplate):
#     _kind = 'dendrites'
#     tab_skel_final = SkelFinal




