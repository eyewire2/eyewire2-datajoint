import os

from eyewire2_datajoint.datajoint.schemas.augment_schema import *
from eyewire2_datajoint.datajoint.schemas.morph_schema import *


def connect(
        config_file=f'{os.path.expanduser("~")}/datajoint/dj_{os.environ.get("USER")}_conf.json',
        create_schema=False, create_tables=False,
        morph=True, aug=False,
        morph_name="ageuler_eyewire_ii_morph",
        aug_name="ageuler_eyewire_ii_morph_aug",
):
    assert os.path.isfile(config_file), f'Set the path to your config file: {config_file}'
    dj.config.load(config_file)
    dj.conn()

    if morph:
        morph_schema.activate(schema_name=morph_name,
                              create_schema=create_schema, create_tables=create_tables)
    if aug:
        aug_schema.activate(schema_name=aug_name,
                            create_schema=create_schema, create_tables=create_tables)

    if morph and not aug:
        return morph_schema
    elif aug and not morph:
        return aug_schema
    elif morph and aug:
        return morph_schema, aug_schema
    else:
        return None


def get_tab_soma(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()
    soma_tab = SkelFinal.Soma if not aug else AugmentSkel.Soma
    tab_soma = soma_tab().proj(
        "soma_z_um",
        "soma_rad_a_um",
        "soma_rad_b_um",
        "soma_rad_c_um",
    ) & restriction
    return tab_soma


def get_tab_gauss_xy(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()
    tab_gauss_xy = GaussXY if not aug else AugGaussXY
    tab_gauss_xy = tab_gauss_xy().proj(
        "xy_gauss_qi",
        "xy_gauss_area_um2",
        "xy_gauss_diameter_um",
        "xy_gauss_log_axis_ratio",
    ) & restriction
    return tab_gauss_xy


def get_tab_dens_z(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()
    tab_dens_z = DensityZ if not aug else AugDensityZ
    tab_dens_z = tab_dens_z().proj(
        "z_dens"
    ) & restriction
    return tab_dens_z


def get_tab_hull(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()
    tab_hull = ConvexHull if not aug else AugConvexHull
    tab_hull = tab_hull().proj(
        "hull_diameter",
        "hull_perimeter",
        "hull_area",
    ) & restriction
    return tab_hull


def get_tab_morphopy_dists(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()
    tab_morphopy_dists = MorphoPyDists if not aug else AugMorphoPyDists
    tab_morphopy_dists = tab_morphopy_dists().proj(
        "branch_order",
        "strahler_order",
        "branch_angle",
        "path_angle",
        "root_angle",
        "thickness",
        "segment_length",
        "path_length",
        "radial_dist",
    ) & restriction
    return tab_morphopy_dists


def get_tab_morphopy_stats(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()

    tab_morphopy_stats = MorphoPyStats if not aug else AugMorphoPyStats
    tab_morphopy_stats = tab_morphopy_stats().proj(
        "branch_points",
        "width",
        "depth",
        "height",
        "tips",
        "stems",
        "total_length",
        "avg_thickness",
        "max_thickness",
        "total_surface",
        "total_volume",
        "max_branch_order",
        "max_path_angle",
        "min_path_angle",
        "median_path_angle",
        "max_segment_path_length",
        "median_intermediate_segment_pl",
        "median_terminal_segment_pl",
        "log_max_tortuosity",
        "log_min_tortuosity",
        "log_median_tortuosity",
        "max_branch_angle",
        "min_branch_angle",
        "mean_branch_angle",
        "max_degree",
        "tree_asymmetry",
        "max_path_dist_to_soma",
        "mean_soma_exit_angle",
    ) & restriction
    return tab_morphopy_stats


def get_tab_sholl(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()
    tab_sholl = MorphoPySholl if not aug else AugMorphoPySholl
    tab_sholl = tab_sholl().proj(
        "sholl_profile",
    ) & restriction
    return tab_sholl


def get_tab_spline_z(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()
    tab_spline_z = SplineZ if not aug else AugSplineZ
    tab_spline_z = tab_spline_z().proj(
        "z_spline_coef",
        "z_spline_qi",
    ) & restriction
    return tab_spline_z


def get_tab_percentiles_z(restriction=None, aug=False):
    if restriction is None:
        restriction = dict()
    tab_percentiles_z = PercentilesZ if not aug else AugPercentilesZ
    tab_percentiles_z = tab_percentiles_z() & restriction
    return tab_percentiles_z


def get_tab_spreadsheet_cell(restriction=None):
    if restriction is None:
        restriction = dict()
    tab_spreadsheet_cell = SpreadsheetCell() & restriction
    return tab_spreadsheet_cell


def get_tab_features(
        restr_soma=None,
        restr_gauss_xy=None,
        restr_dens_z=None,
        restr_percentiles_z=None,
        restr_spline_z=None,
        restr_morphopy_dists=None,
        restr_morphopy_stats=None,
        restr_sholl=None,
        restr_hull=None,
        restr_spreadsheet_cell=None,
        aug=False,
):
    tab_soma = get_tab_soma(restriction=restr_soma, aug=aug)
    tab_gauss_xy = get_tab_gauss_xy(restriction=restr_gauss_xy, aug=aug)
    tab_dens_z = get_tab_dens_z(restriction=restr_dens_z, aug=aug)
    tab_percentiles_z = get_tab_percentiles_z(restriction=restr_percentiles_z, aug=aug)
    tab_spline_z = get_tab_spline_z(restriction=restr_spline_z, aug=aug)
    tab_morphopy_dists = get_tab_morphopy_dists(restriction=restr_morphopy_dists, aug=aug)
    tab_morphopy_stats = get_tab_morphopy_stats(restriction=restr_morphopy_stats, aug=aug)
    tab_sholl = get_tab_sholl(restriction=restr_sholl, aug=aug)
    tab_hull = get_tab_hull(restriction=restr_hull, aug=aug)
    tab_spreadsheet_cell = get_tab_spreadsheet_cell(restriction=restr_spreadsheet_cell)

    print(f"Number of cells in each table:")
    print(f"{tab_spreadsheet_cell.table_name}: {len(tab_spreadsheet_cell)}")
    print(f"{tab_dens_z.table_name}: {len(tab_dens_z)}")
    print(f"{tab_percentiles_z.table_name}: {len(tab_percentiles_z)}")
    print(f"{tab_spline_z.table_name}: {len(tab_spline_z)}")
    print(f"{tab_gauss_xy.table_name}: {len(tab_gauss_xy)}")
    print(f"{tab_soma.table_name}: {len(tab_soma)}")
    print(f"{tab_morphopy_dists.table_name}: {len(tab_morphopy_dists)}")
    print(f"{tab_morphopy_stats.table_name}: {len(tab_morphopy_stats)}")
    print(f"{tab_sholl.table_name}: {len(tab_sholl)}")
    print(f"{tab_hull.table_name}: {len(tab_hull)}")

    tab_features = (
            tab_spreadsheet_cell
            * tab_dens_z
            * tab_spline_z
            * tab_percentiles_z
            * tab_gauss_xy
            * tab_soma
            * tab_morphopy_dists
            * tab_morphopy_stats
            * tab_sholl
            * tab_hull
    )
    return tab_features
