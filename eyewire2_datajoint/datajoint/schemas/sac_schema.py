import datajoint as dj

from eyewire2_datajoint.datajoint import tables
from eyewire2_datajoint.utils.lazy_client import LazyCaveClient, LazyCloudVolume

sac_schema = dj.Schema()

cv = LazyCloudVolume(
    "graphene://middleauth+https://minnie.microns-daf.com/segmentation/table/stroeh_mouse_retina/",
     use_https=True, progress=False)

@sac_schema
class Cell(tables.CellTemplate):
    pass


@sac_schema
class Spreadsheet(tables.SpreadsheetTemplate):
    pass


@sac_schema
class SpreadsheetCell(tables.SpreadsheetCellTemplate):
    tab_spreadsheet = Spreadsheet


@sac_schema
class SAC(tables.SACTemplate):
    tab_spreadsheet = Spreadsheet
    tab_cell = Cell


@sac_schema
class Mesh(tables.MeshTemplate):
    _cv = cv
    tab_cell = Cell


@sac_schema
class SkelParams(tables.SkelParamsTemplate):
    pass


@sac_schema
class Skel(tables.SkelTemplate):
    tab_skel_params = SkelParams
    tab_mesh = Mesh
    tab_soma_annotated = SpreadsheetCell


@sac_schema
class Soma(tables.SomaTemplate):
    tab_skel = Skel


@sac_schema
class SACSurface(tables.SACSurfaceTemplate):
    pass


@sac_schema
class Warper(tables.WarperTemplate):
    tab_surface = SACSurface


@sac_schema
class SkelFlat(tables.SkelFlatTemplate):
    tab_warper = Warper
    tab_skel = Skel


@sac_schema
class SomaFlat(tables.SomaTemplate):
    tab_skel = SkelFlat


# Features
@sac_schema
class DensityZParams(tables.DensityZParamsTemplate):
    pass


@sac_schema
class DensityZ(tables.DensityZTemplate):
    tab_z_dens_params = DensityZParams
    tab_skel_final = SkelFlat


@sac_schema
class MorphoPyStats(tables.MorphoPyStatsTemplate):
    _use_dendrites = True
    tab_skel_final = SkelFlat


@sac_schema
class ConvexHull(tables.ConvexHullTemplate):
    tab_skel_final = SkelFlat


@sac_schema
class MorphoPySholl(tables.MorphoPyShollTemplate):
    _use_dendrites = True
    tab_skel_final = SkelFlat
