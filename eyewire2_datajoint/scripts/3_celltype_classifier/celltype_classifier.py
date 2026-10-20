"""
Train a celltype classifier from the "all_neurons" pickle produced by
cellclass_classifier.py, predict celltype for a config-defined cellclass
subset (e.g. BC, or AC/RGC), save the labeled dataframe, and write
predictions into CellTypeClassifier/CellType.

Unifies what used to be two near-identical scripts (bc_classifier.py and
rgc_ac_classifier.py) into one, driven entirely by the config file:
- `filters.cellclasses` selects which cellclass label(s) count as candidates
  (and are summed for the probability threshold), e.g. `["BC"]` or
  `["AC", "RGC"]`.
- `filters.ribbon_ipl_count_min` (optional) adds a ribbon-count filter.
- `filters.fillna_zero` (optional) fills NaNs in the listed columns before
  filtering.
- Cells with `valid_mesh == False` (bad human Mesh Status, set by
  cellclass_classifier.py) are excluded from training but still predicted.
- `weights` (optional) recomputes a depth-stratified `fda_weight` column via
  KDE; if omitted, the `fda_weight` column already present in the input
  pickle (from cellclass_classifier.py) is used as-is.

Ported from the original BC- and RGC-and-AC-classifier notebooks (which
targeted a sibling project's database module and utils). All interactive
plotting/exploration was dropped; see PLAN_CLASSIFIER_PORT.md for the audit
of what was and wasn't load-bearing for the labels.

Usage:
    uv run eyewire2_datajoint/scripts/3_celltype_classifier/celltype_classifier.py --config eyewire2_datajoint/scripts/3_celltype_classifier/bc_classifier_config.yaml --verbose
    uv run eyewire2_datajoint/scripts/3_celltype_classifier/celltype_classifier.py --config eyewire2_datajoint/scripts/3_celltype_classifier/rgc_ac_classifier_config.yaml --verbose
"""

import argparse
import logging
from datetime import date, datetime

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from eyewire2_datajoint.paths import resolve_io_dir, set_data_dir
from eyewire2_datajoint.utils.classifier import (
    cross_fit_predict_proba, make_basis, predict_top_classes, save_classifier_report_pdf, top_classes_from_proba, train_random_forest,
)
from eyewire2_datajoint.utils.classifier_db import filter_valid_cells, write_predictions
from eyewire2_datajoint.utils.combine_features import compute_combined_features
from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.features import bimodality_coefficient_pdf
from eyewire2_datajoint.utils.io import latest_pickle, load_config
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)


def load_data(cfg):
    path = latest_pickle(resolve_io_dir(cfg['input']))
    logger.info(f"Loading {path}")
    df = pd.read_pickle(path)
    drop_prefixes = tuple(cfg['input'].get('drop_prefixes', []))
    if drop_prefixes:
        dropped_cols = [c for c in df.columns if c.startswith(drop_prefixes)]
        logger.debug(f"Dropping {len(dropped_cols)} leftover columns with prefixes {drop_prefixes}")
        df = df.drop(columns=dropped_cols)
    logger.info(f"Loaded dataframe shape: {df.shape}")
    return df


def apply_mislabel_overrides(df, cfg):
    for cellclass, cell_ids in cfg.get('mislabel_overrides', {}).items():
        if not cell_ids:
            continue
        cell_ids_arr = np.array(cell_ids, dtype=df.index.dtype)
        present = [c for c in cell_ids_arr if c in df.index]
        missing = len(cell_ids_arr) - len(present)
        if missing:
            logger.warning(f"[{cellclass}] {missing}/{len(cell_ids_arr)} mislabel_override cell_ids not found in df.index")
        if present:
            df.loc[present, 'cellclass'] = cellclass
    return df


def filter_candidates(df, cfg):
    filt = cfg['filters']
    polar_dens_id = cfg['features']['polar_dens_id']
    cellclasses = filt['cellclasses']

    combined_prob = sum(df[f'cellclass_{c}_prob'] for c in cellclasses)
    is_pred_high_conf = (combined_prob > filt['high_conf_thresh']) & df['valid_status']
    is_label = df['cellclass'].isin(cellclasses) & df['valid_status'] & df['valid_cellclass']
    classifier_not_strongly_against = combined_prob >= filt['not_strongly_against_thresh']
    is_candidate = is_pred_high_conf | (is_label & classifier_not_strongly_against)

    for col in filt.get('fillna_zero', []):
        df[col] = df[col].fillna(0)

    if 'ribbon_ipl_count_min' in filt:
        is_candidate = is_candidate & (df['ribbon_ipl_count'] > filt['ribbon_ipl_count_min'])

    df = df[is_candidate & df[f"polar_dens_z_{polar_dens_id}"].notnull()].copy()
    logger.info(f"{'/'.join(cellclasses)} candidate rows: {df.shape}")
    return df


def compute_depth_weights(df, cfg):
    weight_cfg = cfg.get('weights')
    if weight_cfg is None:
        return df

    polar_dens_id = cfg['features']['polar_dens_id']
    strat_depths = df[f"perc_z_050_{polar_dens_id}"]

    kde = gaussian_kde(strat_depths, bw_method=weight_cfg.get('bw_method', 0.1))
    densities = kde(strat_depths)

    fda_weight = 1.0 / (densities + (densities.max() * 0.01))
    vmin = np.percentile(fda_weight, q=weight_cfg.get('vmin_percentile', 0))
    vmax = np.percentile(fda_weight, q=weight_cfg.get('vmax_percentile', 98))
    fda_weight = np.clip((fda_weight - vmin) / (vmax - vmin), 0, 1)
    fda_weight = fda_weight * weight_cfg.get('scale', 3) + weight_cfg.get('offset', 1)

    df['fda_weight'] = np.round(fda_weight).astype(int)
    logger.debug(f"fda_weight range: {df['fda_weight'].min()}-{df['fda_weight'].max()}")
    return df


def engineer_features(df, cfg):
    feat_cfg = cfg['features']
    polar_dens_id = feat_cfg['polar_dens_id']

    df, feat_cols_raw, feat_cols_norm = compute_combined_features(
        df,
        polar_dens_id=polar_dens_id,
        rad_basis=make_basis(feat_cfg.get('rad_basis')),
        theta_basis=make_basis(feat_cfg.get('theta_basis')),
        z_basis=make_basis(feat_cfg.get('z_basis')),
        z_2d_basis=make_basis(feat_cfg.get('z_2d_basis')),
        n_r=feat_cfg.get('n_r', 0), n_t=feat_cfg.get('n_t', 0), n_z=feat_cfg['n_z'],
        n_rt_res=feat_cfg.get('n_rt_res', 0),
        n_rz_res=feat_cfg.get('n_rz_res', 0),
        n_tz_res=feat_cfg.get('n_tz_res', 0),
        weight_col='fda_weight',
        log_scale_vars=feat_cfg['log_scale_vars'],
        add_features=feat_cfg['add_features'],
        clip_range_pc=tuple(feat_cfg.get('clip_range_pc', (-10, 10))),
        clip_range_scalar=tuple(feat_cfg.get('clip_range_scalar', (-10, 10))),
        prefix=feat_cfg.get('prefix', ''),
        plot=False,
    )
    logger.info(f"Engineered {len(feat_cols_norm)} normalized feature columns")
    return df, feat_cols_norm


def train_and_predict(df, feat_cols_norm, cfg):
    clf_cfg = cfg['classifier']
    target_col = clf_cfg['target_col']

    if 'valid_mesh' not in df.columns:
        raise ValueError("Input pickle has no 'valid_mesh' column -- re-run cellclass_classifier.py first.")
    # Cells with a bad human Mesh Status (Fragment/Broken/Incomplete, see
    # cellclass_classifier.py) are never used as training examples -- but are still
    # predicted below.
    valid_train = df['valid_celltype'] & df['valid_mesh']
    logger.info(f"Excluding {int((df['valid_celltype'] & ~df['valid_mesh']).sum())} labeled cells "
                f"from training due to mesh_status")

    min_count = clf_cfg.get('ultra_rare_min_count', 3)
    extra_ignore = set(clf_cfg.get('ignore_types_extra', []))
    counts = df.loc[valid_train, target_col].value_counts()
    rare = set(counts[counts < min_count].index)
    ignore_types = rare | extra_ignore

    incl_features = df[feat_cols_norm].notna().all(axis=1)
    incl_clf = incl_features & valid_train & ~df[target_col].isin(ignore_types)
    logger.info(f"Training on {int(incl_clf.sum())}/{len(df)} rows (target={target_col!r}); "
                f"{int(valid_train.sum())} valid labeled, {int((valid_train & ~incl_features).sum())} of them lack features")

    if ignore_types:
        ignored = pd.DataFrame({
            'n_valid_labeled': [int(counts.get(t, 0)) for t in sorted(ignore_types)],
            'reason': [
                ' + '.join(r for r, hit in (
                    ('in ignore_types_extra', t in extra_ignore),
                    (f'< {min_count} examples (ultra_rare_min_count)', t in rare)) if hit)
                for t in sorted(ignore_types)],
        }, index=pd.Index(sorted(ignore_types), name='ignored celltype'))
        logger.info(f"Ignoring {len(ignored)} celltypes (not trained on, still predicted as other types):\n{ignored}")

    label_counts = pd.DataFrame({
        'valid_labeled': counts,
        'in_train_set': df.loc[incl_clf, target_col].value_counts(),
    }).fillna(0).astype(int).sort_values('in_train_set', ascending=False)
    logger.info(f"Celltypes in training ({int((label_counts['in_train_set'] > 0).sum())}); "
                f"valid labeled vs. in train set:\n{label_counts[label_counts['in_train_set'] > 0]}")

    def train_fn(X, y):
        return train_random_forest(
            X=X, y=y,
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

    top_k = clf_cfg.get('top_k', 3)
    other_threshold = clf_cfg.get('other_threshold', 0.0)
    cv_cfg = clf_cfg.get('cv', {})
    if cv_cfg.get('enabled', False):
        y_all = df[target_col].values
        proba, classes, fold_id, proba_std = cross_fit_predict_proba(
            df[feat_cols_norm].values, y_all, incl_clf.values, train_fn,
            n_splits=cv_cfg.get('n_splits', 3), random_state=cv_cfg.get('random_state', 100))
        oof = fold_id >= 0
        pred_oof = classes[proba[oof].argmax(axis=1)]
        logger.info(f"Cross-fit ({cv_cfg.get('n_splits', 3)} folds): out-of-fold accuracy on {int(oof.sum())} "
                    f"labeled cells = {np.mean(pred_oof == y_all[oof].astype(str)):.3f}")
        per_type = (pd.Series(pred_oof == y_all[oof].astype(str), index=y_all[oof].astype(str))
                    .groupby(level=0).agg(['count', 'mean']).rename(columns={'mean': 'oof_recall'}))
        logger.info(f"Out-of-fold recall per celltype:\n{per_type}")
        eval_set = (y_all[oof].astype(str), pred_oof, 'out-of-fold', proba[oof].max(axis=1))
        df_pred = top_classes_from_proba(proba, classes, df, top_k=top_k, other_threshold=other_threshold)
        df['celltype_oof'] = oof
        df['celltype_fold'] = fold_id
        df['celltype_prob_std'] = proba_std
    else:
        clf = train_fn(df.loc[incl_clf, feat_cols_norm].values, df.loc[incl_clf, target_col])
        eval_set = (clf['y_test'], clf['y_test_pred'], 'held-out test split',
                    clf['rf'].predict_proba(clf['X_test']).max(axis=1))
        df_pred = predict_top_classes(
            clf['rf'], df[feat_cols_norm].values, df=df, top_k=top_k, other_threshold=other_threshold)

    df = pd.concat([df, df_pred[[
        'pred_1', 'pred_1_prob', 'pred_2', 'pred_2_prob', 'pred_3', 'pred_3_prob',
    ]].rename(columns={
        'pred_1': 'celltype_pred', 'pred_1_prob': 'celltype_pred_prob',
        'pred_2': 'celltype_pred2', 'pred_2_prob': 'celltype_pred2_prob',
        'pred_3': 'celltype_pred3', 'pred_3_prob': 'celltype_pred3_prob',
    })], axis=1)

    return df, eval_set


def save_report(eval_set, df, cfg):
    y_true, y_pred, source, conf = eval_set
    out_cfg = cfg['output']
    out_dir = resolve_io_dir(out_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Daystamp (not the hourly pickle timestamp) so reports from different days sit side by side.
    filename_template = out_cfg.get('report_filename_template', 'classifier_report_{daystamp}.pdf')
    save_path = out_dir / filename_template.format(daystamp=date.today().isoformat())
    save_classifier_report_pdf(
        y_true, y_pred, conf, save_path, title=f"{cfg['classifier']['target_col']}, {source}",
        all_pred=df['celltype_pred'])
    logger.info(f"Saved classifier report to {save_path}")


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
    logger.debug(f"{len(df_labels)} label rows before Cell-existence filter")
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
    df = filter_candidates(df, cfg)
    df = compute_depth_weights(df, cfg)
    df, feat_cols_norm = engineer_features(df, cfg)
    df, eval_set = train_and_predict(df, feat_cols_norm, cfg)

    if no_save:
        logger.info("--no-save set, skipping pickle write")
    else:
        save_outputs(df, feat_cols_norm, cfg)
        save_report(eval_set, df, cfg)

    if no_db_write:
        logger.info("--no-db-write set, skipping database write")
    else:
        write_to_db(df, cfg)

    logger.info("done")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a celltype classifier and write predictions to CellType.')
    parser.add_argument(
        '--config',
        required=True,
        help='Path to classifier config YAML file (e.g. bc_classifier_config.yaml or rgc_ac_classifier_config.yaml).',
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
