"""
Export a merged cell-features dataframe from morph_schema or bc_schema to a pickle file.

Ported from the original fetch-cell-features notebook (which targeted a sibling
project's database module). All export parameters — schema, dataset, which
optional tables to join, density/percentile ids, output path — come from a
YAML config file; see export_cell_features_morph.yaml / export_cell_features_bc.yaml
for examples.

Usage:
    uv run eyewire2_datajoint/scripts/export_cell_features.py --config eyewire2_datajoint/scripts/export_cell_features_morph.yaml
    uv run eyewire2_datajoint/scripts/export_cell_features.py --config eyewire2_datajoint/scripts/export_cell_features_bc.yaml
"""

import argparse
from datetime import datetime
from pathlib import Path

import yaml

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


def connect(cfg):
    schema = cfg['connection']['schema']
    if schema == 'morph':
        from eyewire2_datajoint.datajoint.schemas.morph_schema import populate_morph_schema as pop
        schema_name = cfg['connection'].get('schema_name', 'ageuler_eyewire_ii_morph_v2')
        pop.setup(schema_name=schema_name, create_schema=False, create_tables=False)
        from eyewire2_datajoint.datajoint.schemas.morph_schema import morph_schema as tabs
    elif schema == 'bc':
        from eyewire2_datajoint.datajoint.schemas.bc_schema import populate_bc_schema as pop
        pop.setup()
        from eyewire2_datajoint.datajoint.schemas.bc_schema import bc_schema as tabs
    else:
        raise ValueError(f"Unknown connection.schema {schema!r}, expected 'morph' or 'bc'")
    return tabs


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
        base *= _get_table(tabs, 'hits_edge', 'HitsEdge')
    if joins.get('ribbon_counts'):
        base *= _get_table(tabs, 'ribbon_counts', 'RibbonCounts')

    print(f"Base query rows: {len(base)}")
    df = base.fetch(format='frame')

    base_cols = set(df.reset_index().columns)
    index_names = list(df.index.names)

    def left_join(df, query):
        right = query.fetch(format='frame').reset_index()
        keys = [c for c in right.columns if c in base_cols]
        return df.reset_index().merge(right, on=keys, how='left').set_index(index_names)

    density_cfg = cfg.get('density', {})
    for i in density_cfg.get('polar_dens_ids', []):
        q = (tabs.DensityPolarMarginals & dict(polar_dens_id=i)).proj(
            **{f"{k}_{i}": k for k in POLAR_DENS_KEYS})
        df = left_join(df, q)

    for i in density_cfg.get('z_percentile_polar_dens_ids', []):
        q = ((tabs.PercentilesZmarg * tabs.LayerNameZmarg()) & dict(polar_dens_id=i)).proj(
            **{f"{k}_{i}": k for k in Z_PERCENTILE_KEYS})
        df = left_join(df, q)

    if joins.get('convex_hull_ipl'):
        q = tabs.ConvexHullIPL().proj(**{f"ipl_{k}": k for k in HULL_KEYS})
        df = left_join(df, q)
    if joins.get('convex_hull'):
        q = tabs.ConvexHull().proj(**{k: k for k in HULL_KEYS})
        df = left_join(df, q)

    if joins.get('json_annots'):
        table = _get_table(tabs, 'json_annots', 'JsonAnnots')
        df = left_join(df, table & spsh_restriction)

    if joins.get('axon_stats'):
        table = _get_table(tabs, 'axon_stats', 'MorphoPyStatAxon')
        q = table().proj(**{f"axon_{k}": k for k in AXON_KEYS})
        df = left_join(df, q)

    if joins.get('sholl'):
        table = _get_table(tabs, 'sholl', 'MorphoPySholl')
        df = left_join(df, table())

    df['soma_rad_um'] = (df.soma_rad_a_um * df.soma_rad_b_um * df.soma_rad_c_um) ** (1. / 3.)

    print(f"Final dataframe shape: {df.shape}")
    return df


def save_dataframe(df, cfg):
    out_cfg = cfg['output']
    out_dir = Path(out_cfg['dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')
    out_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)
    df.to_pickle(out_path)
    print(f"Saved {df.shape} dataframe to {out_path}")
    return out_path


def main(config_path):
    cfg = load_config(config_path)
    tabs = connect(cfg)
    df = build_dataframe(tabs, cfg)
    save_dataframe(df, cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export cell features from a DataJoint schema to a pickle file.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'export_cell_features_morph.yaml'),
        help='Path to export config YAML file.',
    )
    args = parser.parse_args()
    main(args.config)
