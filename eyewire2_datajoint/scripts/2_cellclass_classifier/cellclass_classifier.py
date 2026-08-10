"""
Train a cellclass (BC/AC/RGC/HC/.../Fragment) classifier from exported cell-feature
pickles, predict cellclass for every cell, save the labeled dataframe, and write
predictions into CellClassClassifier/CellClass.

Feeds into rgc_ac_classifier.py and bc_classifier.py, which both read this
script's "all_neurons" pickle output.

Ported from the original CellClass-classifier notebook (which targeted a
sibling project's database module and utils). All interactive
plotting/exploration was dropped — see PLAN_CLASSIFIER_PORT.md for the audit
of what was and wasn't load-bearing for the labels.

Usage:
    uv run eyewire2_datajoint/scripts/2_cellclass_classifier/cellclass_classifier.py --verbose
"""

import argparse
import logging
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from eyewire2_datajoint.paths import resolve_io_dir, set_data_dir
from eyewire2_datajoint.utils.classifier import make_basis, predict_top_classes, train_random_forest
from eyewire2_datajoint.utils.classifier_db import filter_valid_cells, write_predictions
from eyewire2_datajoint.utils.combine_features import compute_combined_features
from eyewire2_datajoint.utils.io import latest_pickle, load_config
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)


def load_data(cfg):
    in_cfg = cfg['input']
    cells_path = latest_pickle(resolve_io_dir(in_cfg, 'all_cells_dir'))
    bcs_path = latest_pickle(resolve_io_dir(in_cfg, 'all_bcs_dir'))
    glia_path = latest_pickle(resolve_io_dir(in_cfg, 'all_glia_dir'))
    
    logger.info(f"Loading {cells_path}")
    df_cells = pd.read_pickle(cells_path)
    logger.debug(f"all_cells shape: {df_cells.shape}")
    
    logger.info(f"Loading {bcs_path}")
    df_bcs = pd.read_pickle(bcs_path)
    logger.debug(f"all_bcs shape: {df_bcs.shape}")

    logger.info(f"Loading {glia_path}")
    df_glia = pd.read_pickle(glia_path)
    logger.debug(f"all_glia shape: {df_glia.shape}")

    logger.debug(
        f"df_cells index dtype: {df_cells.index.dtype}, name: {df_cells.index.name}, "
        f"sample: {df_cells.index[:3].tolist()} ({[type(x).__name__ for x in df_cells.index[:3]]})"
    )
    logger.debug(
        f"df_bcs index dtype: {df_bcs.index.dtype}, name: {df_bcs.index.name}, "
        f"sample: {df_bcs.index[:3].tolist()} ({[type(x).__name__ for x in df_bcs.index[:3]]})"
    )
    logger.debug(
        f"df_glia index dtype: {df_glia.index.dtype}, name: {df_glia.index.name}, "
        f"sample: {df_glia.index[:3].tolist()} ({[type(x).__name__ for x in df_glia.index[:3]]})"
    )

    df = pd.concat([df_cells, df_bcs, df_glia])
    n_dupes = df.index.duplicated(keep='first').sum()
    df = df[~df.index.duplicated(keep='first')]
    logger.info(f"Merged dataframe shape: {df.shape} ({n_dupes} duplicate index entries dropped)")
    logger.debug(
        f"Merged index dtype: {df.index.dtype}, name: {df.index.name}, "
        f"sample: {df.index[:3].tolist()} ({[type(x).__name__ for x in df.index[:3]]})"
    )
    return df


def apply_mislabel_overrides(df, cfg):
    for cellclass, cell_ids in cfg.get('mislabel_overrides', {}).items():
        if not cell_ids:
            continue
        cell_ids_arr = np.array(cell_ids, dtype=df.index.dtype)
        logger.debug(
            f"[{cellclass}] df.index dtype: {df.index.dtype}; "
            f"cell_ids_arr dtype: {cell_ids_arr.dtype}, "
            f"sample: {cell_ids_arr[:3].tolist()} ({[type(x).__name__ for x in cell_ids_arr[:3]]})"
        )
        missing = [c for c in cell_ids_arr if c not in df.index]
        if missing:
            logger.warning(f"[{cellclass}] {len(missing)}/{len(cell_ids_arr)} mislabel_override cell_ids not found in df.index: {missing}")
        present = [c for c in cell_ids_arr if c in df.index]
        df.loc[present, 'cellclass'] = cellclass
    return df


def compute_validity_masks(df, cfg):
    filt = cfg['filters']
    hull_shape_idx = ((df['hull_perimeter'] + 10) / (df['hull_diameter'] + 10)) / np.pi - 1
    invalid_bcs = (df['cellclass'] == 'BC') & ~(
        (df['hull_diameter'] < filt['bc_hull_diameter_max'])
        & (df['hull_perimeter'] < filt['bc_hull_perimeter_max'])
        & (hull_shape_idx < filt['bc_hull_shape_idx_thresh'])
        & (df['height'] > filt['bc_height_min'])
    )

    df['valid_status'] = (
        df['status'].isin(filt['valid_statuses']) | df['status'].isnull()
    ) & ~(df['status_alt'] == 'Exclude') & ~invalid_bcs

    df['valid_cellclass'] = (
        df['cellclass'].isin(filt['valid_classes'])
        & ~(df['celltype_conf'] == 'Low')
        & ~df['cellclass'].str.startswith('(', na=False)
        & (df['valid_status'] | (df['status'] == 'Wrong Type'))
        & ~invalid_bcs
    )

    invalid_types = [t.lower() for t in filt['invalid_types']]
    df['valid_celltype'] = (
        df['celltype'].notnull()
        & ~df['celltype'].astype(str).str.lower().isin(invalid_types)
        & ~(df['celltype_conf'] == 'Low')
        & ~df['celltype'].str.contains(' OR ', na=False)
        & ~df['celltype'].str.startswith('(', na=False)
        & df['valid_status']
        & ~invalid_bcs
    )
    logger.info(
        f"valid_cellclass={np.mean(df['valid_cellclass']):.0%}  valid_celltype={np.mean(df['valid_celltype']):.0%} "
        f"(invalid_bcs={int(invalid_bcs.sum())})")
    return df


def compute_weights(df, n=300, seed=None):
    weights = np.ones(len(df))
    rng = np.random.default_rng(seed)
    bc_mask = ((df['cellclass'] == 'BC') & df['valid_cellclass'] & (df['status'] == 'ok')).values
    bc_df = df[bc_mask]
    for celltype, _ in bc_df.groupby('celltype'):
        pos_idx = np.where((df['cellclass'] == 'BC') & (df['celltype'] == celltype))[0]
        if len(pos_idx) > n:
            selected = rng.choice(pos_idx, size=n, replace=False)
            weights[pos_idx] = 0
            weights[selected] = 1
    return weights


def engineer_features(df, cfg):
    feat_cfg = cfg['features']
    for col in feat_cfg.get('fillna_zero', []):
        df[col] = df[col].fillna(0)

    df['fda_weight'] = compute_weights(
        df, n=feat_cfg['weight_n_per_celltype'], seed=feat_cfg.get('weight_seed', 42))
    logger.debug(f"fda_weight: {int((df['fda_weight'] > 0).sum())}/{len(df)} rows have nonzero weight")

    df, feat_cols_raw, feat_cols_norm = compute_combined_features(
        df,
        polar_dens_id=feat_cfg['polar_dens_id'],
        rad_basis=make_basis(feat_cfg.get('rad_basis')),
        theta_basis=make_basis(feat_cfg.get('theta_basis')),
        z_basis=make_basis(feat_cfg.get('z_basis')),
        z_2d_basis=make_basis(feat_cfg.get('z_2d_basis')),
        n_r=feat_cfg['n_r'], n_t=feat_cfg['n_t'], n_z=feat_cfg['n_z'],
        n_rt_res=feat_cfg.get('n_rt_res', 0),
        n_rz_res=feat_cfg.get('n_rz_res', 0),
        n_tz_res=feat_cfg.get('n_tz_res', 0),
        weight_col='fda_weight',
        log_scale_vars=feat_cfg['log_scale_vars'],
        add_features=feat_cfg['add_features'],
        clip_range_pc=tuple(feat_cfg.get('clip_range_pc', (-20, 20))),
        clip_range_scalar=tuple(feat_cfg.get('clip_range_scalar', (-20, 20))),
        prefix=feat_cfg.get('prefix', ''),
        plot=False,
    )
    logger.info(f"Engineered {len(feat_cols_norm)} normalized feature columns")

    return df, feat_cols_norm


def train_and_predict(df, feat_cols_norm, cfg):
    clf_cfg = cfg['classifier']
    target_col = clf_cfg['target_col']

    incl_features = (df['fda_weight'] > 0) & df[feat_cols_norm].notna().all(axis=1)
    incl_clf = incl_features & df['valid_cellclass']
    logger.info(f"Training on {int(incl_clf.sum())}/{len(df)} rows (target={target_col!r})")

    label_counts = pd.DataFrame({
        'total': df[target_col].value_counts(dropna=False),
        'in_train_set': df.loc[incl_clf, target_col].value_counts(),
    }).fillna(0).astype(int).sort_values('total', ascending=False)
    logger.info(f"Label counts (total vs. in train set):\n{label_counts}")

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

    y_classes = np.unique(df.loc[incl_clf, target_col])
    logger.info(f"Predicting over {y_classes.size} classes: {list(y_classes)}")
    df_pred = predict_top_classes(
        clf['rf'], df[feat_cols_norm].values, df=df,
        top_k=int(y_classes.size), other_threshold=clf_cfg.get('other_threshold', 0.0))

    df['cellclass_pred'] = df_pred['pred_1']
    df['cellclass_pred_prob'] = df_pred['pred_1_prob']

    new_cols = {}
    for y_class in y_classes:
        probs = np.zeros(len(df_pred))
        for k in range(1, y_classes.size + 1):
            mask = (df_pred[f'pred_{k}'] == y_class).values
            probs[mask] = df_pred.loc[mask, f'pred_{k}_prob'].values
        new_cols[f'cellclass_{y_class}_prob'] = probs
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    return df, df_pred


def save_outputs(df, feat_cols_norm, cfg):
    out_cfg = cfg['output']
    out_dir = resolve_io_dir(out_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')

    df_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)
    df.to_pickle(df_path)
    feat_path = out_dir / out_cfg['feat_names_filename_template'].format(timestamp=timestamp)
    pd.DataFrame(columns=feat_cols_norm).to_csv(feat_path)

    logger.info(f"Saved {df.shape} dataframe to {df_path}")
    return df_path


def write_to_db(df, df_pred, cfg):
    from eyewire2_datajoint.utils.dj_connect import connect

    pred_label_mapping = {
        'ds': 'ds',
        'pred_1': 'label1', 'pred_2': 'label2', 'pred_3': 'label3',
        'pred_1_prob': 'label1_prob', 'pred_2_prob': 'label2_prob', 'pred_3_prob': 'label3_prob',
    }

    for db_cfg in cfg['db_write']:
        schema = db_cfg['connection']['schema']
        ds = db_cfg.get('ds', 2)
        logger.info(f"Writing predictions to {schema!r} schema (ds={ds})")

        tabs = connect({'connection': db_cfg['connection']})
        classifier_table = getattr(tabs, db_cfg['classifier_table'])
        label_table = getattr(tabs, db_cfg['label_table'])

        classifier_name = f"{db_cfg['classifier_name_prefix']}-{date.today()}"

        df_labels = (
            df_pred.reset_index()[['cell'] + list(pred_label_mapping.keys())]
            .rename(columns=pred_label_mapping)
            .set_index('cell')
        )
        df_labels = df_labels[df_labels['ds'] == ds]
        logger.debug(f"[{schema}] {len(df_labels)} label rows before Cell-existence filter")
        df_labels = filter_valid_cells(df_labels, tabs.Cell, ds)

        write_predictions(
            classifier_table, label_table, classifier_name,
            valid_cellclass=db_cfg.get('valid_cellclass', False),
            df_labels=df_labels,
        )


def main(config_path, data_dir=None, no_save=False, no_db_write=False, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    if data_dir:
        set_data_dir(data_dir)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")
    df = load_data(cfg)
    df = apply_mislabel_overrides(df, cfg)
    df = compute_validity_masks(df, cfg)
    df, feat_cols_norm = engineer_features(df, cfg)
    df, df_pred = train_and_predict(df, feat_cols_norm, cfg)

    if no_save:
        logger.info("--no-save set, skipping pickle write")
    else:
        save_outputs(df, feat_cols_norm, cfg)

    if no_db_write:
        logger.info("--no-db-write set, skipping database write")
    else:
        write_to_db(df, df_pred, cfg)

    logger.info("done")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train cellclass classifier and write predictions to CellClass.')
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'cellclass_classifier_config.yaml'),
        help='Path to classifier config YAML file.',
    )
    parser.add_argument(
        '--data-dir',
        default=None,
        help='Override the base data directory (default: repo-root data/ folder).',
    )
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Skip writing the output pickle/feature-names CSV (dry run).',
    )
    parser.add_argument(
        '--no-db-write',
        action='store_true',
        help='Skip writing predictions to the database (dry run).',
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
    main(args.config, args.data_dir, args.no_save, args.no_db_write, args.verbose, args.log_file)
