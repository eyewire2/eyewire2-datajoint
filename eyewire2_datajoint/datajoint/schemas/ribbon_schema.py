import datajoint as dj

from eyewire2_datajoint.datajoint import tables

ribbon_schema = dj.Schema()


@ribbon_schema
class Ribbon(tables.RibbonTemplate):
    pass


@ribbon_schema
class RibbonRegion(tables.RibbonRegionTemplate):
    tab_ribbon = Ribbon


@ribbon_schema
class RibbonCell(tables.RibbonCellTemplate):
    tab_ribbon = Ribbon
