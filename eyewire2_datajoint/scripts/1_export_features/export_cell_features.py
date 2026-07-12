"""
Export a merged cell-features dataframe from morph_schema or bc_schema to a pickle file.

Ported from the original fetch-cell-features notebook (which targeted a sibling
project's database module). All export parameters — schema, dataset, which
optional tables to join, density/percentile ids, output path — come from a
YAML config file; see export_cell_features_morph.yaml / export_cell_features_bc.yaml
for examples.

Usage:
    uv run eyewire2_datajoint/scripts/1_export_features/export_cell_features.py --config eyewire2_datajoint/scripts/1_export_features/export_cell_features_morph.yaml
    uv run eyewire2_datajoint/scripts/1_export_features/export_cell_features.py --config eyewire2_datajoint/scripts/1_export_features/export_cell_features_bc.yaml
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path

import yaml

from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.paths import resolve_data_dir, set_data_dir
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)

POLAR_DENS_KEYS = [
    'total_length',
    'polar_dens_r', 'polar_dens_t', 'polar_dens_z',
    'polar_dens_rt_res', 'polar_dens_rz_res', 'polar_dens_tz_res',
    'var_expl_z1d', 'var_expl_1d', 'var_expl_2d',
    'polar_center_x_um', 'polar_center_y_um',
]

Z_PERCENTILE_KEYS = [
    'layer_name',
    'perc_z_002', 'perc_z_005', 'perc_z_025', 'perc_z_050', 'perc_z_075', 'perc_z_095', 'perc_z_098',
]

HULL_KEYS = ['hull_perimeter', 'hull_area', 'hull_diameter', 'hull_points']

AXON_KEYS = [
    'branch_points', 'total_length',
    'path_angle_median', 'path_angle_mean', 'path_angle_std', 'path_angle_q5', 'path_angle_q95',
    'max_path_dist_to_soma',
]


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def _get_table(tabs, join_name, attr_name):
    table = getattr(tabs, attr_name, None)
    if table is None:
        raise ValueError(
            f"joins.{join_name} is enabled but {tabs.__name__} has no {attr_name} table. "
            f"Disable joins.{join_name} in the config for this schema."
        )
    return table


def build_dataframe(tabs, cfg):
    ds = cfg['dataset']['ds']
    spsh_ids = cfg['dataset']['spsh_ids']
    spsh_restriction = ' OR '.join(f"spsh_id={i}" for i in spsh_ids)
    joins = cfg.get('joins', {})

    base = (
        (tabs.SpreadsheetCell & spsh_restriction & f"ds={ds}")
        * tabs.MorphoPyStatAll
        * tabs.Mesh().proj('mesh_file')
        * tabs.SkelFinal().proj('skel_file', 'post_cellclass', 'post_has_soma')
        * tabs.SkelFinal.Soma.proj(
            'soma_x_um', 'soma_y_um', 'soma_z_um',
            'soma_rad_a_um', 'soma_rad_b_um', 'soma_rad_c_um',
        )
    )
    if joins.get('hits_edge'):
        logger.debug("Joining HitsEdge")
        base *= _get_table(tabs, 'hits_edge', 'HitsEdge')
    if joins.get('ribbon_counts'):
        logger.debug("Joining RibbonCounts")
        base *= _get_table(tabs, 'ribbon_counts', 'RibbonCounts')

    logger.info(f"Base query rows: {len(base)}")
    df = base.fetch(format='frame')

    base_cols = set(df.reset_index().columns)
    index_names = list(df.index.names)

    def left_join(df, query):
        right = query.fetch(format='frame').reset_index()
        keys = [c for c in right.columns if c in base_cols]
        return df.reset_index().merge(right, on=keys, how='left').set_index(index_names)

    density_cfg = cfg.get('density', {})
    for i in density_cfg.get('polar_dens_ids', []):
        logger.debug(f"Left-joining DensityPolarMarginals for polar_dens_id={i}")
        q = (tabs.DensityPolarMarginals & dict(polar_dens_id=i)).proj(
            **{f"{k}_{i}": k for k in POLAR_DENS_KEYS})
        df = left_join(df, q)

    for i in density_cfg.get('z_percentile_polar_dens_ids', []):
        logger.debug(f"Left-joining PercentilesZmarg/LayerNameZmarg for polar_dens_id={i}")
        q = ((tabs.PercentilesZmarg * tabs.LayerNameZmarg()) & dict(polar_dens_id=i)).proj(
            **{f"{k}_{i}": k for k in Z_PERCENTILE_KEYS})
        df = left_join(df, q)

    if joins.get('convex_hull_ipl'):
        logger.debug("Left-joining ConvexHullIPL")
        q = tabs.ConvexHullIPL().proj(**{f"ipl_{k}": k for k in HULL_KEYS})
        df = left_join(df, q)
    if joins.get('convex_hull'):
        logger.debug("Left-joining ConvexHull")
        q = tabs.ConvexHull().proj(**{k: k for k in HULL_KEYS})
        df = left_join(df, q)

    if joins.get('json_annots'):
        logger.debug("Left-joining JsonAnnots")
        table = _get_table(tabs, 'json_annots', 'JsonAnnots')
        df = left_join(df, table & spsh_restriction)

    if joins.get('axon_stats'):
        logger.debug("Left-joining MorphoPyStatAxon")
        table = _get_table(tabs, 'axon_stats', 'MorphoPyStatAxon')
        q = table().proj(**{f"axon_{k}": k for k in AXON_KEYS})
        df = left_join(df, q)

    if joins.get('sholl'):
        logger.debug("Left-joining MorphoPySholl")
        table = _get_table(tabs, 'sholl', 'MorphoPySholl')
        df = left_join(df, table())

    df['soma_rad_um'] = (df.soma_rad_a_um * df.soma_rad_b_um * df.soma_rad_c_um) ** (1. / 3.)

    logger.info(f"Final dataframe shape: {df.shape}")
    return df


def save_dataframe(df, cfg):
    out_cfg = cfg['output']
    out_dir = resolve_data_dir(out_cfg['dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')
    out_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)
    df.to_pickle(out_path)
    logger.info(f"Saved {df.shape} dataframe to {out_path}")
    return out_path


def main(config_path, data_dir=None, no_save=False, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    if data_dir:
        set_data_dir(data_dir)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")
    tabs = connect(cfg)
    df = build_dataframe(tabs, cfg)
    if no_save:
        logger.info("--no-save set, skipping pickle write")
    else:
        save_dataframe(df, cfg)
    logger.info("done")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export cell features from a DataJoint schema to a pickle file.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'export_cell_features_morph.yaml'),
        help='Path to export config YAML file.',
    )
    parser.add_argument(
        '--data-dir',
        default=None,
        help='Override the base data directory (default: repo-root data/ folder).',
    )
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Skip writing the output pickle (dry run).',
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable DEBUG-level logging.',
    )
    parser.add_argument(
        '--log-file',
        default=None,
        help='Also write logs to this file, in addition to the console.',
    )
    args = parser.parse_args()
    main(args.config, args.data_dir, args.no_save, args.verbose, args.log_file)
