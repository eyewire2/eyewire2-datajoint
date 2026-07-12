"""
Train a BC celltype classifier from the "all_neurons" pickle produced by
cellclass_classifier.py, predict celltype for BC candidates, save the labeled
dataframe, and write predictions into CellTypeClassifier/CellType in bc_schema.

Ported from the original BC-classifier notebook (which targeted a sibling
project's database module and utils). All interactive plotting/exploration —
including the "Explore clusters" Leiden section and the neuroglancer-link
appendix — was dropped; see PLAN_CLASSIFIER_PORT.md for the audit of what was
and wasn't load-bearing for the labels.

Usage:
    uv run eyewire2_datajoint/scripts/3_celltype_classifier/bc_classifier.py --config eyewire2_datajoint/scripts/3_celltype_classifier/bc_classifier_config.yaml
"""

import argparse
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import skfda.representation.basis
import yaml
from scipy.stats import gaussian_kde

from eyewire2_datajoint.utils.classifier import predict_top_classes, train_random_forest
from eyewire2_datajoint.utils.classifier_db import filter_valid_cells, write_predictions
from eyewire2_datajoint.utils.combine_features import compute_combined_features
from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.paths import resolve_data_dir, set_data_dir

BASIS_TYPES = {
    'bspline': skfda.representation.basis.BSplineBasis,
    'fourier': skfda.representation.basis.FourierBasis,
}


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def _latest_pickle(directory):
    directory = resolve_data_dir(directory)
    files = sorted(p for p in directory.iterdir() if p.suffix == '.pickle')
    if not files:
        raise FileNotFoundError(f"No .pickle files found in {directory}")
    return files[-1]


def _make_basis(spec):
    if spec is None:
        return None
    return BASIS_TYPES[spec['type']](n_basis=spec['n_basis'])


def load_data(cfg):
    path = _latest_pickle(cfg['input']['dir'])
    print(f"Loading {path}")
    df = pd.read_pickle(path)
    drop_prefixes = tuple(cfg['input'].get('drop_prefixes', []))
    if drop_prefixes:
        df = df.drop(columns=[c for c in df.columns if c.startswith(drop_prefixes)])
    print(f"Loaded dataframe shape: {df.shape}")
    return df


def apply_mislabel_overrides(df, cfg):
    for cellclass, cell_ids in cfg.get('mislabel_overrides', {}).items():
        if not cell_ids:
            continue
        df.loc[np.array(cell_ids).astype(str), 'cellclass'] = cellclass
    return df


def filter_candidates(df, cfg):
    filt = cfg['filters']
    polar_dens_id = cfg['features']['polar_dens_id']

    is_BC_pred_high_conf = (df['cellclass_BC_prob'] > filt['high_conf_thresh']) & df['valid_status']
    is_BC_label = (df['cellclass'] == 'BC') & df['valid_status'] & df['valid_cellclass']
    classifier_not_strongly_against = df['cellclass_BC_prob'] >= filt['not_strongly_against_thresh']
    is_BC = (
        is_BC_pred_high_conf | (is_BC_label & classifier_not_strongly_against)
    ) & (df['ribbon_ipl_count'] > filt['ribbon_ipl_count_min'])

    df = df[is_BC & df[f"polar_dens_z_{polar_dens_id}"].notnull()].copy()
    df['include_in_clustering'] = True
    print(f"BC candidate rows: {df.shape}")
    return df


def compute_depth_weights(df, cfg):
    weight_cfg = cfg['weights']
    polar_dens_id = cfg['features']['polar_dens_id']
    strat_depths = df.loc[df['include_in_clustering'], f"perc_z_050_{polar_dens_id}"]

    kde = gaussian_kde(strat_depths, bw_method=weight_cfg.get('bw_method', 0.1))
    densities = kde(strat_depths)

    fda_weight = 1.0 / (densities + (densities.max() * 0.01))
    vmin = np.percentile(fda_weight, q=weight_cfg.get('vmin_percentile', 0))
    vmax = np.percentile(fda_weight, q=weight_cfg.get('vmax_percentile', 98))
    fda_weight = np.clip((fda_weight - vmin) / (vmax - vmin), 0, 1)
    fda_weight = fda_weight * weight_cfg.get('scale', 3) + weight_cfg.get('offset', 1)
    weights_int = np.round(fda_weight).astype(int)

    df['fda_weight'] = 0
    df.loc[df['include_in_clustering'], 'fda_weight'] = weights_int
    return df


def engineer_features(df, cfg):
    feat_cfg = cfg['features']
    df, feat_cols_raw, feat_cols_norm = compute_combined_features(
        df,
        polar_dens_id=feat_cfg['polar_dens_id'],
        z_basis=_make_basis(feat_cfg.get('z_basis')),
        n_r=feat_cfg.get('n_r', 0), n_t=feat_cfg.get('n_t', 0), n_z=feat_cfg['n_z'],
        weight_col='fda_weight',
        log_scale_vars=feat_cfg['log_scale_vars'],
        add_features=feat_cfg['add_features'],
        clip_range_pc=tuple(feat_cfg.get('clip_range_pc', (-10, 10))),
        clip_range_scalar=tuple(feat_cfg.get('clip_range_scalar', (-10, 10))),
        prefix=feat_cfg.get('prefix', ''),
        plot=False,
    )
    print(f"Engineered {len(feat_cols_norm)} normalized feature columns")
    return df, feat_cols_norm


def train_and_predict(df, feat_cols_norm, cfg):
    clf_cfg = cfg['classifier']
    target_col = clf_cfg['target_col']

    celltypes_all, celltype_counts = np.unique(df[target_col][df['valid_celltype']], return_counts=True)
    ignore_types = set(celltypes_all[celltype_counts < clf_cfg.get('ultra_rare_min_count', 3)])
    ignore_types = ignore_types.union(clf_cfg.get('ignore_types_extra', []))

    incl_clf = df['include_in_clustering'] & df['valid_celltype'] & ~df[target_col].isin(ignore_types)

    clf = train_random_forest(
        X=df.loc[incl_clf, feat_cols_norm].values,
        y=df.loc[incl_clf, target_col],
        apply_augmentation=clf_cfg.get('apply_augmentation', False),
        balance_rare_classes=clf_cfg.get('balance_rare_classes', False),
        augment_ratio=clf_cfg.get('augment_ratio', 0.5),
        noise_level=clf_cfg.get('noise_level', 0.1),
        class_weight=clf_cfg.get('class_weight', 'balanced'),
        random_state=clf_cfg.get('random_state', 100),
        max_depth=clf_cfg.get('max_depth', 8),
        calibrate=clf_cfg.get('calibrate', True),
        test_size=clf_cfg.get('test_size', 0.2),
        val_size=clf_cfg.get('val_size', 0.2),
    )

    df_pred = predict_top_classes(
        clf['rf'], df[feat_cols_norm].values, df=df,
        top_k=clf_cfg.get('top_k', 3), other_threshold=clf_cfg.get('other_threshold', 0.0))

    df = pd.concat([df, df_pred[[
        'pred_1', 'pred_1_prob', 'pred_2', 'pred_2_prob', 'pred_3', 'pred_3_prob',
    ]].rename(columns={
        'pred_1': 'celltype_pred', 'pred_1_prob': 'celltype_pred_prob',
        'pred_2': 'celltype_pred2', 'pred_2_prob': 'celltype_pred2_prob',
        'pred_3': 'celltype_pred3', 'pred_3_prob': 'celltype_pred3_prob',
    })], axis=1)

    return df


def save_outputs(df, feat_cols_norm, cfg):
    out_cfg = cfg['output']
    out_dir = resolve_data_dir(out_cfg['dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')

    df_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)
    df.to_pickle(df_path)
    feat_path = out_dir / out_cfg['feat_names_filename_template'].format(timestamp=timestamp)
    pd.DataFrame(columns=feat_cols_norm).to_csv(feat_path)

    print(f"Saved {df.shape} dataframe to {df_path}")
    return df_path


def write_to_db(df, cfg):
    db_cfg = cfg['db_write']
    tabs = connect({'connection': db_cfg['connection']})
    classifier_table = getattr(tabs, db_cfg['classifier_table'])
    label_table = getattr(tabs, db_cfg['label_table'])
    ds = db_cfg.get('ds', 2)

    classifier_name = f"{db_cfg['classifier_name_prefix']}-{date.today()}"

    pred_label_mapping = {
        'ds': 'ds',
        'celltype_pred': 'label1', 'celltype_pred2': 'label2', 'celltype_pred3': 'label3',
        'celltype_pred_prob': 'label1_prob', 'celltype_pred2_prob': 'label2_prob', 'celltype_pred3_prob': 'label3_prob',
    }
    df_labels = (
        df.reset_index()[['cell'] + list(pred_label_mapping.keys())]
        .rename(columns=pred_label_mapping)
        .set_index('cell')
    )
    df_labels = df_labels[df_labels['ds'] == ds]
    df_labels = filter_valid_cells(df_labels, tabs.Cell, ds)

    classifier_id = write_predictions(
        classifier_table, label_table, classifier_name,
        valid_cellclass=db_cfg.get('valid_cellclass', False),
        df_labels=df_labels,
    )
    print(f"Wrote {len(df_labels)} predictions under classifier_id={classifier_id} ({classifier_name})")


def main(config_path, data_dir=None):
    if data_dir:
        set_data_dir(data_dir)
    cfg = load_config(config_path)
    df = load_data(cfg)
    df = apply_mislabel_overrides(df, cfg)
    df = filter_candidates(df, cfg)
    df = compute_depth_weights(df, cfg)
    df, feat_cols_norm = engineer_features(df, cfg)
    df = train_and_predict(df, feat_cols_norm, cfg)
    save_outputs(df, feat_cols_norm, cfg)
    write_to_db(df, cfg)
    print('done')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train BC celltype classifier and write predictions to CellType.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'bc_classifier_config.yaml'),
        help='Path to classifier config YAML file.',
    )
    parser.add_argument(
        '--data-dir',
        default=None,
        help='Override the base data directory (default: repo-root data/ folder).',
    )
    args = parser.parse_args()
    main(args.config, args.data_dir)
