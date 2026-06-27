#int unsigned: a 32-bit positive integer, ranging from 0 to 4,294,967,295.
import datajoint as dj

from eyewire2_datajoint.datajoint import tables

ribbon_schema = dj.Schema()


## this is for the schema that had RibbonCell intitially computed from the coordinates -- deprecated because I cannot add any new tables due to its size
## keeing this for the moment but will be removed eventually



@ribbon_schema
class Ribbon(tables.RibbonTemplate):
    pass



@ribbon_schema
class RibbonCell(tables.RibbonCellTemplate):
    tab_ribbon = Ribbon



@ribbon_schema
class RibbonCellUpdate(tables.RibbonCellUpdateTemplate):
    tab_ribbon = Ribbon



#### COPIED FROM morph_schema
@ribbon_schema
class SACSurface(tables.SACSurfaceTemplate):
    pass

    
@ribbon_schema
class Warper(tables.WarperTemplate):
    tab_surface = SACSurface
    
####


@ribbon_schema
class RibbonFinal(tables.RibbonFinalTemplate):
    tab_ribbon = Ribbon
    tab_warper = Warper




