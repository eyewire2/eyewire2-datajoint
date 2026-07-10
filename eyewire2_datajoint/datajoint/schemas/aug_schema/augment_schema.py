import datajoint as dj

from eyewire2_datajoint.datajoint import tables
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import SkelFinal

aug_schema = dj.Schema()


@aug_schema
class AugmentParams(tables.AugmentParamsTemplate):
    pass


@aug_schema
class AugmentSeed(tables.AugmentSeedTemplate):
    tab_aug_params = AugmentParams
    tab_skel_final = SkelFinal


@aug_schema
class AugmentSkel(tables.AugmentSkelTemplate):
    tab_aug_params = AugmentParams
    tab_aug_seed = AugmentSeed
    tab_skel_final = SkelFinal

    class Soma(tables.AugmentSkelTemplate.Soma):
        pass


##########################################################################
# Feature tables
##########################################################################


#@aug_schema
#class AugDensityXY(tables.DensityXYTemplate):
#    tab_xy_dens_params = DensityXYParams
#    tab_skel_final = AugmentSkel
#
#
#@aug_schema
#class AugGaussXY(tables.GaussXYTemplate):
#    tab_xy_dens = AugDensityXY
#    tab_skel_final = AugmentSkel
#
#
#@aug_schema
#class AugGaussXYStats(tables.GaussXYStatsTemplate):
#    tab_gauss_xy = AugGaussXY
#    tab_skel_final = AugmentSkel
#
#
#@aug_schema
#class AugDensityZ(tables.DensityZTemplate):
#    tab_z_dens_params = DensityZParams
#    tab_skel_final = AugmentSkel
#
#
#@aug_schema
#class AugSplineZ(tables.SplineZTemplate):
#    tab_z_dens = AugDensityZ
#    tab_skel_final = AugmentSkel
#
#
#@aug_schema
#class AugPercentilesZ(tables.PercentilesZTemplate):
#    tab_z_dens = AugDensityZ


@aug_schema
class AugMorphoPyStats(tables.MorphoPyStatsTemplate):
    _use_dendrites = True
    tab_skel_final = AugmentSkel


@aug_schema
class AugMorphoPyDists(tables.MorphoPyDistsTemplate):
    _use_dendrites = True
    tab_skel_final = AugmentSkel


@aug_schema
class AugConvexHull(tables.ConvexHullTemplate):
    tab_skel_final = AugmentSkel


@aug_schema
class AugMorphoPySholl(tables.MorphoPyShollTemplate):
    _use_dendrites = True
    tab_skel_final = AugmentSkel
