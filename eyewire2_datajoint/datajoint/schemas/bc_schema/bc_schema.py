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

BC_ZLIM = (-20, 25)
BC_RLIM = (0, 100)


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
class Mesh(tables.MeshTemplate):
    _cv = cv
    tab_cell = Cell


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
class RibbonCounts(tables.RibbonCountsTemplate):
    tab_cell = Cell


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


@bc_schema
class AxonStemCoord(tables.CellCoordTemplate):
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


@bc_schema
class Supervoxel(tables.SupervoxelFromCoordTemplate):
    _cv = cv


@bc_schema
class SupervoxelLineage(tables.SupervoxelLineageTemplate):
    _client = cave_client
    tab_sv = Supervoxel

    class Lineage(tables.SupervoxelLineageTemplate.Lineage):
        pass


@bc_schema
class SACSurface(tables.SACSurfaceTemplate):
    pass


@bc_schema
class Warper(tables.WarperTemplate):
    tab_surface = SACSurface


@bc_schema
class SkelFinal(tables.SkelFinalTemplate):
    tab_warper = Warper
    tab_mesh = Mesh
    tab_skel = Skel
    tab_soma_annotated = SpreadsheetCell

    class Soma(tables.SkelFinalTemplate.Soma):
        pass


@bc_schema
class SkelFinalCal(tables.SkelFinalCalTemplate):
    tab_skel_final = SkelFinal
    tab_mesh = Mesh


##########################################################################
# Feature tables
##########################################################################

@bc_schema
class ConvexHull(tables.ConvexHullTemplate):
    _zlim = BC_ZLIM
    tab_skel_final = SkelFinal


@bc_schema
class ConvexHullIPL(tables.ConvexHullTemplate):
    _zlim = (-12, 22)
    tab_skel_final = SkelFinal
    

@bc_schema
class HitsEdge(tables.HitsEdgeTemplate):
    _min_distance = 10
    _min_distance_z = 4
    _boundary_file = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/boundaries/volume_boundary_2026-06-10.npz"
    tab_skel = SkelFinal


@bc_schema
class MorphoPyStatAll(tables.MorphoPyStatAllTemplate):
    _zlim = BC_ZLIM
    _rlim = BC_RLIM 
    _r_center = 'soma'
    _radius_metric = 'trim'
    tab_skel_final = SkelFinal


@bc_schema
class MorphoPyStatCalibratedRadii(tables.MorphoPyStatRadiiTemplate):
    _zlim = BC_ZLIM
    _rlim = BC_RLIM
    _r_center = 'soma'
    _radius_metric = 'calibrated'
    tab_skel_final = SkelFinal
    tab_skel_final_cal = SkelFinalCal

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj() & self.tab_skel_final_cal().proj()
        except (AttributeError, TypeError):
            pass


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
class LayerNameZmarg(tables.LayerNameTemplate):
    _z_dens_key = 'polar_dens_z'
    _z_edges_key = 'z_edges'
    _z_min_key = None
    _z_max_key = None
   
    tab_z_limits = DensityPolarParams
    tab_z_dens = DensityPolarMarginals

# @bc_schema
# class DensityXYParams(tables.DensityXYParamsTemplate):
#     pass


# @bc_schema
# class DensityXY(tables.DensityXYTemplate):
#     tab_xy_dens_params = DensityXYParams
#     tab_skel_final = SkelFinal


# @bc_schema
# class GaussXY(tables.GaussXYTemplate):
#     tab_xy_dens = DensityXY
#     tab_skel_final = SkelFinal


# @bc_schema
# class GaussXYStats(tables.GaussXYStatsTemplate):
#     tab_gauss_xy = GaussXY
#     tab_skel_final = SkelFinal


# @bc_schema
# class DensityZParams(tables.DensityZParamsTemplate):
#     pass


# @bc_schema
# class DensityZ(tables.DensityZTemplate):
#     tab_z_dens_params = DensityZParams
#     tab_skel_final = SkelFinal


# @bc_schema
# class SplineZ(tables.SplineZTemplate):
#     tab_z_dens = DensityZ
#     tab_skel_final = SkelFinal


# @bc_schema
# class PercentilesZ(tables.PercentilesZTemplate):
#     tab_z_dens = DensityZ


# @bc_schema
# class DensityPolar(tables.DensityPolarTemplate):
#     tab_polar_dens_params = DensityPolarParams
#     tab_skel_final = SkelFinal


# @bc_schema
# class MorphoPyStatsBCs(tables.MorphoPyStatsV2Template):
#     _zlim = (-20, 25)
#     _use_dendrites = True
#     tab_skel_final = SkelFinal


# @bc_schema
# class HullOverlap(eyewire2_datajoint.datajoint.tables.pairwise_dist.HullOverlapTemplate):
#     tab_hull = ConvexHullBCs


# @bc_schema
# class MorphoPySholl(tables.MorphoPyShollTemplate):
#    _use_dendrites = True
#    _radii = 10 ** np.arange(0.1, 3 + 0.1, 0.2)
#    tab_skel_final = SkelFinal
