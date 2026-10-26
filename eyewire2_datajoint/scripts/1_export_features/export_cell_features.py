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
    uv run eyewire2_datajoint/scripts/1_export_features/export_cell_features.py --config eyewire2_datajoint/scripts/1_export_features/export_cell_features_glia.yaml
"""

import argparse
import logging
import warnings
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np


from eyewire2_datajoint.paths import resolve_io_dir
from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.io import load_config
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
    'perc_z_002', 'perc_z_005', 'perc_z_025', 'perc_z_050', 'perc_z_075', 'perc_z_095', 'perc_z_098',
]

LAYER_NAME_KEYS = [
    'layer_name', 'w_l0', 'w_l1', 'w_l2', 'w_l3', 'w_l4', 'w_l5', 'w_l6', 'w_l7', 'w_l8', 'w_l9', 'w_lx', 'w_ly', 'w_lz']
                   

HULL_KEYS = ['hull_perimeter', 'hull_area', 'hull_diameter', 'hull_points']
ONOFF_HULL_KEYS = [f'{layer}_{k}' for layer in ('on', 'off') for k in HULL_KEYS]

AXON_KEYS = [
    'branch_points', 'total_length',
    'path_angle_median', 'path_angle_mean', 'path_angle_std', 'path_angle_q5', 'path_angle_q95',
    'max_path_dist_to_soma',
]

BULB_STATS_KEYS = ['n_bulbs', 'span_length_um_mean', 'span_length_um_median', 'span_length_um_std']

BULB_PROFILE_KEYS = [
    'total_bulb_mass',
    'bulb_dens_r', 'bulb_dens_t', 'bulb_dens_z',
    'bulb_dens_rt_res', 'bulb_dens_rz_res', 'bulb_dens_tz_res',
    'var_expl_z1d', 'var_expl_1d', 'var_expl_2d',
]

# LabelsTemplate's label1/2/3 (+ probs) -> a more descriptive suffix, used when
# joining a reference_classifier.py output table (Ew1CellType/E2006CellType).
REF_CELLTYPE_PRED_MAPPING = {
    'label1': 'pred', 'label2': 'pred2', 'label3': 'pred3',
    'label1_prob': 'pred_prob', 'label2_prob': 'pred2_prob', 'label3_prob': 'pred3_prob',
}


def _get_table(tabs, join_name, attr_name):
    table = getattr(tabs, attr_name, None)
    if table is None:
        raise ValueError(
            f"joins.{join_name} is enabled but {tabs.__name__} has no {attr_name} table. "
            f"Disable joins.{join_name} in the config for this schema."
        )
    return table


def _latest_classifier_id(classifier_table):
    """Return the highest classifier_id in *classifier_table* (the most recently
    registered classifier run, per get_or_create_classifier_id's id-assignment),
    or None if the table is empty."""
    ids = classifier_table().to_arrays('classifier_id')
    return int(ids.max()) if len(ids) else None


def left_join(df, query, index_names, base_cols, label=None, col_prefix: str | None = None, verbose: bool = True):
    right = query.to_pandas().reset_index()
    if verbose:
        logger.info(f"  {label or 'left join'}: {len(right)} rows")
    keys = [c for c in right.columns if c in base_cols]
    if col_prefix:
        right.columns = [c if c in keys else f"{col_prefix}_{c}" for c in right.columns]
    return df.reset_index().merge(right, on=keys, how='left').set_index(index_names)


def build_dataframe(tabs, cfg, verbose=True):
    def vprint(label, table):
        if verbose:
            logger.info(f"  {label}: {len(table)} rows")

    ds = cfg['dataset']['ds']
    spsh_ids = cfg['dataset']['spsh_ids']
    spsh_restriction = ' OR '.join(f"spsh_id={i}" for i in spsh_ids)
    joins = cfg.get('joins', {})

    # SpreadsheetCell.cell is a nullable *secondary* attribute (not a primary key),
    # so it cannot be natural-joined against tables where `cell` is a primary key
    # (DataJoint raises a lineage error). Instead, fetch it to pandas, collapse to one
    # row per cell, and merge on `cell` further down. Restrict to non-null cells first
    # so the 18-digit segment IDs stay int64 rather than being coerced to lossy float64.
    spreadsheet_cell = tabs.SpreadsheetCell & spsh_restriction & f"ds={ds}"
    vprint("SpreadsheetCell (restricted)", spreadsheet_cell)

    spsh_df = (spreadsheet_cell & 'cell IS NOT NULL').to_pandas()
    if spsh_df.shape[0] == 0:
        raise ValueError(f"{spsh_df=}")
    spsh_index_names = list(spsh_df.index.names)
    spsh_df = spsh_df.reset_index()

    # to_pandas() upcasts `nuc` to float64 whenever any row is NULL, silently
    # truncating the 18-digit segment IDs (float64 cannot represent integers that
    # large exactly). Refetch it as raw Python objects and store it with pandas'
    # nullable Int64 dtype, which keeps full int64 precision alongside NA values.
    print(f"{spsh_index_names=}")
    *key_arrays, nuc_array = (spreadsheet_cell & 'cell IS NOT NULL').to_arrays(*spsh_index_names, 'nuc')
    nuc_lookup = pd.DataFrame(dict(zip(spsh_index_names, key_arrays)))
    nuc_lookup['nuc'] = pd.array(nuc_array, dtype='Int64')
    spsh_df = spsh_df.drop(columns='nuc').merge(nuc_lookup, on=spsh_index_names, how='left')

    spsh_base_cols = set(spsh_df.columns)
    # All spreadsheet `row` PKs that map to each cell, joined into one comma-separated string.
    rows_per_cell = spsh_df.groupby('cell')['row'].apply(lambda s: ','.join(map(str, s)))
    # Keep the first occurrence of each cell (drops duplicate segment IDs)...
    spsh_df = spsh_df.set_index('cell')
    spsh_df = spsh_df[~spsh_df.index.duplicated(keep='first')].copy()
    # ...but preserve the full row list in a new `rows` column.
    spsh_df['rows'] = rows_per_cell
    spsh_df = spsh_df.reset_index()
    if verbose:
        logger.info(f"  SpreadsheetCell collapsed to {len(spsh_df)} unique cells")

    if joins.get('json_annots'):
        logger.debug("Left-joining JsonAnnots")
        table = _get_table(tabs, 'json_annots', 'JsonAnnots') & spsh_restriction
        spsh_df = left_join(spsh_df, table, spsh_index_names, spsh_base_cols, label="JsonAnnots")

    vprint("Mesh", tabs.Mesh())
    vprint("SkelFinal", tabs.SkelFinal())
    
    base = (
        tabs.Mesh().proj('mesh_file')
        * tabs.SkelFinal().proj('skel_file', 'post_has_soma', 'post_has_axon', 'n_nodes', 'n_edges')
        * tabs.SkelFinal.Soma.proj('soma_x_um', 'soma_y_um', 'soma_z_um', 'soma_rad_um')
    ) & f"ds={ds}"

    logger.info(f"Base query rows: {len(base)}")
    base_frame = base.to_pandas()
    index_names = list(base_frame.index.names)

    # Attach the collapsed spreadsheet on `cell` (+ `ds`); inner join keeps only cells
    # that have both spreadsheet metadata and morphology, matching the old table join.
    merge_keys = [c for c in ('cell', 'ds') if c in base_frame.index.names and c in spsh_df.columns]
    df = base_frame.reset_index().merge(spsh_df, on=merge_keys, how='inner').set_index(index_names)
    logger.info(f"Rows after spreadsheet merge: {len(df)}")

    base_cols = set(df.reset_index().columns)

    density_cfg = cfg.get('density', {})
    for i in density_cfg.get('polar_dens_ids', []):
        logger.debug(f"Left-joining DensityPolarMarginals for polar_dens_id={i}")
        q = (tabs.DensityPolarMarginals & dict(polar_dens_id=i)).proj(
            **{f"{k}_{i}": k for k in POLAR_DENS_KEYS}, **{f"polar_dens_id_{i}": "polar_dens_id"}) & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label=f"DensityPolarMarginals[polar_dens_id={i}]")

    if joins.get('dens_volume'):
        for i in density_cfg.get('polar_dens_ids', []):
            logger.debug(f"Left-joining DensityPolarVolumeMarginals for polar_dens_id={i}")
            q = (tabs.DensityPolarVolumeMarginals & dict(polar_dens_id=i)).proj(
                **{f"{k}_{i}": k for k in POLAR_DENS_KEYS}, **{f"polar_dens_id_{i}": "polar_dens_id"}) & f"ds={ds}"
            df = left_join(df, q, index_names, base_cols, label=f"DensityPolarVolumeMarginals[polar_dens_id={i}]")

    for i in density_cfg.get('z_percentile_polar_dens_ids', []):
        logger.debug(f"Left-joining PercentilesZmarg for polar_dens_id={i}")
        q = (tabs.PercentilesZmarg & dict(polar_dens_id=i)).proj(
            **{f"{k}_{i}": k for k in Z_PERCENTILE_KEYS}, **{f"polar_dens_id_{i}": "polar_dens_id"}) & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label=f"PercentilesZmarg[polar_dens_id={i}]")

    if joins.get('layer_name'):
        for i in density_cfg.get('layer_name_polar_dens_ids', []):
            logger.debug(f"Left-joining LayerNameZmarg for polar_dens_id={i}")
            q = (tabs.LayerNameZmarg() & dict(polar_dens_id=i)).proj(
                **{f"{k}_{i}": k for k in LAYER_NAME_KEYS}, **{f"polar_dens_id_{i}": "polar_dens_id"}) & f"ds={ds}"
            df = left_join(df, q, index_names, base_cols, label=f"LayerNameZmarg[polar_dens_id={i}]")
    
    if joins.get('morph_stats'):
        logger.debug("Left-joining MorphoPyStat")
        q = _get_table(tabs, 'morph_stats', 'MorphoPyStat') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="MorphoPyStat")

    if joins.get('morph_stats_pruned'):
        logger.debug("Left-joining MorphoPyStatPruned")
        q = _get_table(tabs, 'morph_stats_pruned', 'MorphoPyStatPruned') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, col_prefix='pruned', label="MorphoPyStatPruned")

    if joins.get('morph_stats_xyz'):
        logger.debug("Left-joining MorphoPyStatXYZ")
        q = _get_table(tabs, 'morph_stats_xyz', 'MorphoPyStatXYZ') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="MorphoPyStatXYZ")

    if joins.get('dendrite_waviness'):
        logger.debug("Left-joining DendriteWaviness")
        q = _get_table(tabs, 'dendrite_waviness', 'DendriteWaviness') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, col_prefix='wavy', label="DendriteWaviness")

    if joins.get('dendrite_asymmetry'):
        logger.debug("Left-joining DendriteAsymmetry")
        q = _get_table(tabs, 'dendrite_asymmetry', 'DendriteAsymmetry') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, col_prefix='asym', label="DendriteAsymmetry")

    if joins.get('morph_stats_cal'):
        logger.debug("Left-joining MorphoPyStatCalibratedRadii")
        q = _get_table(tabs, 'morph_stats_cal', 'MorphoPyStatCalibratedRadii') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="MorphoPyStatCalibratedRadii")

    if joins.get('axon_stats'):
        logger.debug("Left-joining MorphoPyStatAxon")
        q = _get_table(tabs, 'axon_stats', 'MorphoPyStatAxon').proj(
            **{f"axon_{k}": k for k in AXON_KEYS}) & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="MorphoPyStatAxon")

    if joins.get('convex_hull_ipl'):
        logger.debug("Left-joining ConvexHullIPL")
        q = _get_table(tabs, 'convex_hull_ipl', 'ConvexHullIPL').proj(
            **{f"ipl_{k}": k for k in HULL_KEYS}) & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="ConvexHullIPL")
    
    if joins.get('convex_hull'):
        logger.debug("Left-joining ConvexHull")
        q = _get_table(tabs, 'convex_hull', 'ConvexHull').proj(
            **{k: k for k in HULL_KEYS}) & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="ConvexHull")

    if joins.get('convex_hull_onoff'):
        logger.debug("Left-joining ConvexHullONOFF")
        q = _get_table(tabs, 'convex_hull_onoff', 'ConvexHullONOFF').proj(
            *ONOFF_HULL_KEYS) & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="ConvexHullONOFF")

    if joins.get('sholl'):
        logger.debug("Left-joining MorphoPySholl")
        q = _get_table(tabs, 'sholl', 'MorphoPySholl') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="MorphoPySholl")

    if joins.get('hits_edge'):
        logger.debug("Joining HitsEdge")
        q = _get_table(tabs, 'hits_edge', 'HitsEdge') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="HitsEdge")
    
    if joins.get('ribbon_counts'):
        logger.debug("Joining RibbonCounts")
        q = _get_table(tabs, 'ribbon_counts', 'RibbonCounts') & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="RibbonCounts")

    if joins.get('bulb_stats'):
        logger.debug("Left-joining BulbDetection")
        q = _get_table(tabs, 'bulb_stats', 'BulbDetection').proj(
            **{f"bulb_stats_{k}": k for k in BULB_STATS_KEYS}) & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="BulbDetection")

    if joins.get('bulb_profile'):
        logger.debug("Left-joining BulbProfile")
        q = _get_table(tabs, 'bulb_profile', 'BulbProfile').proj(
            **{f"bulb_profile_{k}": k for k in BULB_PROFILE_KEYS}, bulb_profile_polar_dens_id="polar_dens_id") & f"ds={ds}"
        df = left_join(df, q, index_names, base_cols, label="BulbProfile")

    if joins.get('ew1_celltype'):
        logger.debug("Left-joining Ew1CellType")
        classifier_id = _latest_classifier_id(_get_table(tabs, 'ew1_celltype', 'Ew1CellTypeClassifier'))
        if classifier_id is None:
            logger.warning("joins.ew1_celltype is enabled but Ew1CellTypeClassifier has no entries yet — skipping")
        else:
            q = (_get_table(tabs, 'ew1_celltype', 'Ew1CellType') & {'classifier_id': classifier_id}).proj(
                **{f"ew1type_{v}": k for k, v in REF_CELLTYPE_PRED_MAPPING.items()}) & f"ds={ds}"
            df = left_join(df, q, index_names, base_cols, label="Ew1CellType")

    if joins.get('e2006_celltype'):
        logger.debug("Left-joining E2006CellType")
        classifier_id = _latest_classifier_id(_get_table(tabs, 'e2006_celltype', 'E2006CellTypeClassifier'))
        if classifier_id is None:
            logger.warning("joins.e2006_celltype is enabled but E2006CellTypeClassifier has no entries yet — skipping")
        else:
            q = (_get_table(tabs, 'e2006_celltype', 'E2006CellType') & {'classifier_id': classifier_id}).proj(
                **{f"e2006celltype_{v}": k for k, v in REF_CELLTYPE_PRED_MAPPING.items()}) & f"ds={ds}"
            df = left_join(df, q, index_names, base_cols, label="E2006CellType")

    logger.info(f"Final dataframe shape: {df.shape}")
    return df


def save_dataframe(df, cfg):
    out_cfg = cfg['output']
    out_dir = resolve_io_dir(out_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')
    out_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)

    # Convert all datajoint paths to strings
    for col in df.columns:
        if df[col].dtype == 'object' and df[col].notnull().any():
            v0 = df.loc[df[col].notnull(), col].iloc[0]
            if hasattr(v0, "full_path"):
                df[col] = df[col].apply(lambda x: x.full_path if x is not None else None)
            elif isinstance(v0, (str, np.ndarray, list, tuple, dict)):
                pass
            else:
                warnings.warn(f"Column {col} has object type {type(v0)}, but is not a datajoint.objectref.ObjectRef. Leaving as-is.")

    df.to_pickle(out_path)
    logger.info(f"Saved {df.shape} dataframe to {out_path}")
    return out_path


def main(config_path, no_save=False, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")
    tabs = connect(cfg)
    df = build_dataframe(tabs, cfg, verbose=verbose)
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
    main(args.config, args.no_save, args.verbose, args.log_file)
