"""
Cross-schema contact computation.

This schema computes contact sites between cells that live in *different*
schemas — for example, postsynaptic cells from ``bc_schema`` and
presynaptic cells from ``sac_schema``.

Convention
----------
cell1 : local schema cell  (bc_schema — target / postsynaptic)
cell2 : other schema cell  (sac_schema   — partner / presynaptic)
"""

import datajoint as dj

from eyewire2_datajoint.datajoint import tables
from eyewire2_datajoint.datajoint.schemas.bc_schema.bc_schema import (
    Skel as BcSkel,
    Mesh as BcMesh,
    ConvexHullBCs as BcConvexHull,
)
# -- Import concrete tables from the two schemas we bridge -----------------
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import (
    Skel,
    SkelFinal,
    Mesh,
    ConvexHull,
    cave_client,
)

cross_schema = dj.Schema()


@cross_schema
class CrossHullOverlap(tables.CrossHullOverlapTemplate):
    tab_hull1 = ConvexHull  # local schema hull table
    tab_hull2 = BcConvexHull  # other schema hull table


@cross_schema
class CrossSkelHullOverlap(tables.CrossSkelHullOverlapTemplate):
    tab_skel1 = SkelFinal  # local schema hull table
    tab_hull2 = BcConvexHull  # other schema hull table


# --------------------------------------------------------------------------
# Approximate (skeleton-only) contact sites
# --------------------------------------------------------------------------

@cross_schema
class CrossContactSitesApprox(tables.CrossContactSitesApproxTemplate):
    _client = cave_client
    _tol_nm = 54.0
    tab_skel1 = Skel  # local  (postsynaptic)
    tab_skel2 = BcSkel  # other  (presynaptic)


# --------------------------------------------------------------------------
# Mesh-based contact sites
# --------------------------------------------------------------------------

@cross_schema
class CrossContactSitesMesh(tables.CrossContactSitesMeshTemplate):
    _client = cave_client
    _aspect_max = 5.0
    _roundness_min = 0.4
    _normal_opposition_max = -0.2
    _faces_min = 5
    _normal_dispersion_max = 0.8
    tab_skel1 = Skel  # local  (postsynaptic)
    tab_skel2 = BcSkel  # other  (presynaptic)
    tab_mesh1 = Mesh  # local
    tab_mesh2 = BcMesh  # other


# --------------------------------------------------------------------------
# Contact ↔ Ribbon association
# --------------------------------------------------------------------------

@cross_schema
class ContactRibbonMesh(tables.ContactRibbonTemplate):
    """Closest ribbon for each *mesh-based* cross-schema contact site."""
    _client = cave_client
    _max_ribbon_dist = 0.35  # µm
    _ribbon_file = '/gpfs01/berens/data/data/Eyewire2/ribbons/2026-02-24_ribbon_from_ribbon_schema_v3.pickle'
    _ribbon_cell_file = '/gpfs01/berens/data/data/Eyewire2/ribbons/2026-02-24_ribbon_cell_from_ribbon_schema_v3.pickle'
    tab_contact = CrossContactSitesMesh
