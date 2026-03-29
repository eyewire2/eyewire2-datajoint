import datajoint as dj
import numpy as np

import eyewire2_datajoint.datajoint.tables.pairwise_dist
from eyewire2_datajoint.datajoint import tables
from eyewire2_datajoint.utils.lazy_client import LazyCaveClient, LazyCloudVolume

morph_schema = dj.Schema()

cave_client = LazyCaveClient(
    datastack_name='stroeh_mouse_retina')
cv = LazyCloudVolume(
    "graphene://middleauth+https://minnie.microns-daf.com/segmentation/table/stroeh_mouse_retina/",
    use_https=True, progress=False)


##########################################################################
# Cells, infos and meshes
##########################################################################

@morph_schema
class Cell(tables.CellTemplate):
    pass


@morph_schema
class Spreadsheet(tables.SpreadsheetTemplate):
    pass


@morph_schema
class SpreadsheetCell(tables.SpreadsheetCellTemplate):
    tab_spreadsheet = Spreadsheet


@morph_schema
class JsonState(tables.JsonStateTemplate):
    _cave_client = cave_client
    tab_spreadsheet_cell = SpreadsheetCell


# @morph_schema
# class Ais(tables.AisTemplate):
#     tab_json_state = JsonState


@morph_schema
class Mesh(tables.MeshTemplate):
    _cv = cv
    tab_cell = Cell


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


@morph_schema
class RibbonCounts(tables.RibbonCountsTemplate):
    tab_cell = Cell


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


@morph_schema
class RawDensityPolarParams(tables.DensityPolarParamsTemplate):
    pass


@morph_schema
class RawDensityPolar(tables.DensityPolarTemplate):
    _metric = 'histogram'
    tab_polar_dens_params = RawDensityPolarParams
    tab_skel_final = Skel


@morph_schema
class AxonStemCoord(tables.AxonStemCoordTemplate):
    _cv = cv
    _client = cave_client
    tab_mesh = Mesh
    tab_skel = Skel
    _voxel_size: np.ndarray = np.array([16, 16, 40])  # nm per voxel
    _voxel_bounds: np.ndarray = np.array(  # voxel space
        [[0, 0, 0], [81919, 81919, 2064]]
    )


@morph_schema
class SACSurface(tables.SACSurfaceTemplate):
    pass


@morph_schema
class Warper(tables.WarperTemplate):
    tab_surface = SACSurface


@morph_schema
class SkelFinal(tables.SkelFinalTemplate):
    tab_warper = Warper
    tab_mesh = Mesh
    tab_spsh_cell = SpreadsheetCell
    tab_skel = Skel
    tab_cellclass = CellClass

    class Soma(tables.SkelFinalTemplate.Soma):
        pass

    class CalibratedRadii(tables.SkelFinalTemplate.CalibratedRadii):
        pass


##########################################################################
# Feature tables
##########################################################################

@morph_schema
class DensityXYParams(tables.DensityXYParamsTemplate):
    pass


@morph_schema
class DensityXY(tables.DensityXYTemplate):
    tab_xy_dens_params = DensityXYParams
    tab_skel_final = SkelFinal


@morph_schema
class GaussXY(tables.GaussXYTemplate):
    tab_xy_dens = DensityXY
    tab_skel_final = SkelFinal


@morph_schema
class GaussXYStats(tables.GaussXYStatsTemplate):
    tab_gauss_xy = GaussXY
    tab_skel_final = SkelFinal


@morph_schema
class DensityZParams(tables.DensityZParamsTemplate):
    pass


@morph_schema
class DensityZ(tables.DensityZTemplate):
    tab_z_dens_params = DensityZParams
    tab_skel_final = SkelFinal


@morph_schema
class SplineZ(tables.SplineZTemplate):
    tab_z_dens = DensityZ
    tab_skel_final = SkelFinal


@morph_schema
class PercentilesZ(tables.PercentilesZTemplate):
    tab_z_dens = DensityZ


@morph_schema
class DensityXYZParams(tables.DensityXYZParamsTemplate):
    pass


@morph_schema
class DensityXYZ(tables.DensityXYZTemplate):
    tab_xyz_dens_params = DensityXYZParams
    tab_skel_final = SkelFinal


@morph_schema
class DensityPolarParams(tables.DensityPolarParamsTemplate):
    pass


@morph_schema
class DensityPolar(tables.DensityPolarTemplate):
    _metric = 'histogram'
    tab_polar_dens_params = DensityPolarParams
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyStats(tables.MorphoPyStatsTemplate):
    _zlim = None
    _use_dendrites = True
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyStatsV2(tables.MorphoPyStatsV2Template):
    _zlim = None
    _use_dendrites = True
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyStatsBCs(tables.MorphoPyStatsV2Template):
    _zlim = (-20, 25)
    _use_dendrites = True
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyDists(tables.MorphoPyDistsTemplate):
    _use_dendrites = True
    tab_skel_final = SkelFinal


@morph_schema
class ConvexHull(tables.ConvexHullTemplate):
    _zlim = None
    tab_skel_final = SkelFinal


@morph_schema
class ConvexHullBCs(tables.ConvexHullTemplate):
    _zlim = (-20, 25)
    tab_skel_final = SkelFinal


@morph_schema
class HullOverlap(eyewire2_datajoint.datajoint.tables.pairwise_dist.HullOverlapTemplate):
    tab_hull = ConvexHull


@morph_schema
class MorphoPySholl(tables.MorphoPyShollTemplate):
    _use_dendrites = True
    _radii = 10 ** np.arange(0.1, 3 + 0.1, 0.2)
    tab_skel_final = SkelFinal


@morph_schema
class MorphoPyShollNF(tables.MorphoPyShollTemplate):
    _use_dendrites = True
    _radii = np.array([5, 10, 20, 30, 40, 50, 60, 80, 100, 130, 160, 200])
    tab_skel_final = SkelFinal


@morph_schema
class HitsEdge(tables.HitsEdgeTemplate):
    _min_distance = 50
    _min_distance_z = 10
    _boundary_file = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/boundaries/volume_boundary_2026-03-25.npz"
    tab_skel = SkelFinal


@morph_schema
class ContactSitesApprox(tables.ContactSitesApproxTemplate):
    _client = cave_client
    _tol_nm = 54.0
    tab_skel = Skel


@morph_schema
class ContactSitesMesh(tables.ContactSitesMeshTemplate):
    _client = cave_client
    _aspect_max = 6.0
    _roundness_min = 0.25
    _normal_opposition_max = -0.2
    _faces_min = 3
    _normal_dispersion_max = 0.8
    tab_skel = Skel
    tab_mesh = Mesh
