"""
Train a cellclass (BC/AC/RGC/HC/...) classifier from exported cell-feature
pickles, predict cellclass for every cell, save the labeled dataframe, and write
predictions into CellClassClassifier/CellClass.

Also trains a separate binary Fragment-vs-OK classifier on the spreadsheet's human
"Mesh Status" labels (a cell can be both a Fragment and e.g. an RGC), writing its
predictions into MeshStatusClassifier/MeshStatus. Cells whose human Mesh Status is in
`filters.train_exclude_mesh_status` (Fragment/Broken/Incomplete) are excluded from
training the cellclass classifier -- and, via the `valid_mesh` column in the output
pickle, from training the celltype classifiers -- but still get predictions.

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
from eyewire2_datajoint.utils.classifier import (
    cross_fit_predict_proba, make_basis, predict_top_classes, save_classifier_report_pdf, top_classes_from_proba, train_random_forest,
)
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

    if 'mesh_status' not in df_cells.columns:
        raise ValueError(
            f"{cells_path} has no 'mesh_status' column -- re-sync SpreadsheetCell and re-run "
            "the feature export (scripts/1_export_features) first.")

    df = pd.concat([df_cells, df_bcs, df_glia])
    n_dupes = df.index.duplicated(keep='first').sum()
    df = df[~df.index.duplicated(keep='first')]
    # Only the main spreadsheet's cells carry human Mesh Status labels (bc/glia sheets
    # have none) -- see train_and_predict_fragment.
    df['from_all_cells'] = df.index.isin(df_cells.index)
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


def apply_mesh_status_overrides(df, cfg):
    for mesh_status, cell_ids in cfg.get('mesh_status_overrides', {}).items():
        if not cell_ids:
            continue
        cell_ids_arr = np.array(cell_ids, dtype=df.index.dtype)
        missing = [c for c in cell_ids_arr if c not in df.index]
        if missing:
            logger.warning(f"[{mesh_status}] {len(missing)}/{len(cell_ids_arr)} mesh_status_override cell_ids not found in df.index: {missing}")
        present = [c for c in cell_ids_arr if c in df.index]
        df.loc[present, 'mesh_status'] = mesh_status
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

    # Mesh-quality mask, kept separate from valid_cellclass/valid_celltype (which only
    # describe label quality): excluded cells still count as candidates downstream and
    # get predictions, they're just never used as training examples.
    df['valid_mesh'] = ~df['mesh_status'].isin(filt.get('train_exclude_mesh_status', []))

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
        f"(invalid_bcs={int(invalid_bcs.sum())}, excluded by mesh_status={int((~df['valid_mesh']).sum())})")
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


def _train_rf(X, y, clf_cfg):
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


def train_and_predict(df, feat_cols_norm, cfg):
    clf_cfg = cfg['classifier']
    target_col = clf_cfg['target_col']

    incl_features = (df['fda_weight'] > 0) & df[feat_cols_norm].notna().all(axis=1)
    incl_clf = incl_features & df['valid_cellclass'] & df['valid_mesh']

    # A class needs >= 3 training examples to survive the outer test split and the inner
    # calibration split; rarer classes end up only in the forest's train fold and make
    # calibration fail (forest has more classes than the validation set).
    min_count = clf_cfg.get('ultra_rare_min_count', 3)
    counts = df.loc[incl_clf, target_col].value_counts()
    rare = counts[counts < min_count].index
    if len(rare):
        logger.warning(f"Dropping ultra-rare classes (< {min_count} training examples) from training: "
                       f"{counts[rare].to_dict()}")
        incl_clf = incl_clf & ~df[target_col].isin(rare)

    logger.info(f"Training on {int(incl_clf.sum())}/{len(df)} rows (target={target_col!r})")

    label_counts = pd.DataFrame({
        'total': df[target_col].value_counts(dropna=False),
        'in_train_set': df.loc[incl_clf, target_col].value_counts(),
    }).fillna(0).astype(int).sort_values('total', ascending=False)
    logger.info(f"Label counts (total vs. in train set):\n{label_counts}")

    X_all = df[feat_cols_norm].values
    cv_cfg = clf_cfg.get('cv', {})
    if cv_cfg.get('enabled', False):
        y_all = df[target_col].values
        proba, y_classes, fold_id, proba_std = cross_fit_predict_proba(
            X_all, y_all, incl_clf.values,
            train_fn=lambda X, y: _train_rf(X, y, clf_cfg),
            n_splits=cv_cfg.get('n_splits', 3), random_state=cv_cfg.get('random_state', 100))
        oof = fold_id >= 0
        oof_acc = np.mean(y_classes[proba[oof].argmax(axis=1)] == y_all[oof].astype(str))
        logger.info(f"Cross-fit ({cv_cfg.get('n_splits', 3)} folds): out-of-fold accuracy on {int(oof.sum())} "
                    f"labeled cells = {oof_acc:.3f}")
        eval_set = (y_all[oof].astype(str), y_classes[proba[oof].argmax(axis=1)], 'out-of-fold',
                    proba[oof].max(axis=1))
        logger.info("Out-of-fold confusion (rows=true, cols=predicted):\n"
                    f"{pd.crosstab(pd.Series(y_all[oof].astype(str), name='true'), pd.Series(y_classes[proba[oof].argmax(axis=1)], name='pred'))}")
        logger.info(f"Predicting over {y_classes.size} classes: {list(y_classes)}")
        df_pred = top_classes_from_proba(
            proba, y_classes, df, top_k=int(y_classes.size),
            other_threshold=clf_cfg.get('other_threshold', 0.0))
        df['cellclass_oof'] = oof
        df['cellclass_fold'] = fold_id
        df['cellclass_prob_std'] = proba_std
    else:
        clf = _train_rf(df.loc[incl_clf, feat_cols_norm].values, df.loc[incl_clf, target_col], clf_cfg)
        eval_set = (clf['y_test'], clf['y_test_pred'], 'held-out test split',
                    clf['rf'].predict_proba(clf['X_test']).max(axis=1))
        y_classes = np.unique(df.loc[incl_clf, target_col])
        logger.info(f"Predicting over {y_classes.size} classes: {list(y_classes)}")
        df_pred = predict_top_classes(
            clf['rf'], X_all, df=df,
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

    return df, df_pred, eval_set


def train_and_predict_fragment(df, feat_cols_norm, cfg):
    """Binary Fragment-vs-OK classifier on the same features as the cellclass
    classifier, trained on the human Mesh Status labels in `train_labels`. Adds
    `fragment_prob`, `mesh_status_pred` and `mesh_status_pred_prob` to df, and returns
    a df_pred-like frame (pred_1/pred_2 + probs) for write_to_db."""
    frag_cfg = cfg['fragment_classifier']
    target_col = frag_cfg.get('target_col', 'mesh_status')
    train_labels = frag_cfg.get('train_labels', ['OK', 'Fragment'])
    thresh = frag_cfg.get('fragment_threshold', 0.5)

    incl_features = (df['fda_weight'] > 0) & df[feat_cols_norm].notna().all(axis=1)
    incl_clf = incl_features & df[target_col].isin(train_labels)
    logger.info(
        f"Fragment classifier: training on {int(incl_clf.sum())}/{len(df)} rows; label counts:\n"
        f"{df.loc[incl_clf, target_col].value_counts()}")

    X_all = df[feat_cols_norm].values
    cv_cfg = frag_cfg.get('cv', {})
    if cv_cfg.get('enabled', False):
        y_all = df[target_col].values
        proba_all, classes, fold_id, _ = cross_fit_predict_proba(
            X_all, y_all, incl_clf.values,
            train_fn=lambda X, y: _train_rf(X, y, frag_cfg),
            n_splits=cv_cfg.get('n_splits', 3), random_state=cv_cfg.get('random_state', 100))
        classes = list(classes)
        oof = fold_id >= 0
        oof_acc = np.mean(np.array(classes)[proba_all[oof].argmax(axis=1)] == y_all[oof].astype(str))
        logger.info(f"Fragment classifier cross-fit: out-of-fold accuracy on {int(oof.sum())} labeled cells = {oof_acc:.3f}")
        df['mesh_status_oof'] = oof
        eval_set = (y_all[oof].astype(str), np.array(classes)[proba_all[oof].argmax(axis=1)], 'out-of-fold',
                    proba_all[oof].max(axis=1))
        predict_proba = lambda mask: proba_all[mask]
    else:
        clf = _train_rf(df.loc[incl_clf, feat_cols_norm].values, df.loc[incl_clf, target_col], frag_cfg)
        classes = list(clf['rf'].classes_)
        eval_set = (clf['y_test'], clf['y_test_pred'], 'held-out test split',
                    clf['rf'].predict_proba(clf['X_test']).max(axis=1))
        predict_proba = lambda mask: clf['rf'].predict_proba(X_all[mask])

    # The model only ever sees main-spreadsheet cells (mostly AC/RGC), so its output on
    # other populations (e.g. the ~46k bipolar cells, which are small like fragments) is
    # out of distribution. By default only predict for the cells it was trained on.
    if frag_cfg.get('predict_all_cells_only', True):
        pred_mask = df['from_all_cells'].values
    else:
        pred_mask = np.ones(len(df), dtype=bool)

    fragment_prob = np.full(len(df), np.nan)
    fragment_prob[pred_mask] = predict_proba(pred_mask)[:, classes.index('Fragment')]
    is_fragment = fragment_prob >= thresh  # NaN compares False

    df['fragment_prob'] = fragment_prob
    df['mesh_status_pred'] = np.where(pred_mask, np.where(is_fragment, 'Fragment', 'OK'), None)
    df['mesh_status_pred_prob'] = np.where(is_fragment, fragment_prob, 1 - fragment_prob)  # NaN where not predicted

    # Predicted-Fragment rate per population, to spot out-of-distribution saturation.
    rates = pd.DataFrame({
        'group': np.where(df['from_all_cells'], 'all_cells', 'other (bc/glia)'),
        'human': df[target_col].fillna('unlabeled').values,
        'is_fragment': np.where(pred_mask, is_fragment, np.nan),
    }).groupby(['group', 'human'])['is_fragment'].agg(['count', 'mean'])
    logger.info(f"Fragment classifier: predicted-Fragment rate (threshold={thresh}) by population "
                f"(count = rows predicted):\n{rates}")

    df_pred_mesh = pd.DataFrame({
        'pred_1': df['mesh_status_pred'],
        'pred_1_prob': df['mesh_status_pred_prob'],
        'pred_2': np.where(is_fragment, 'OK', 'Fragment'),
        'pred_2_prob': 1 - df['mesh_status_pred_prob'],
    }, index=df.index)[pred_mask]  # `ds`/`cell` stay in the index; _write_labels reset_index()es them
    return df, df_pred_mesh, eval_set


def save_report(eval_set, all_pred, cfg, name):
    y_true, y_pred, source, conf = eval_set
    out_cfg = cfg['output']
    out_dir = resolve_io_dir(out_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Daystamp (not the hourly pickle timestamp) so reports from different days sit side by side.
    filename_template = out_cfg.get('report_filename_template', 'classifier_report_{name}_{daystamp}.pdf')
    save_path = out_dir / filename_template.format(name=name, daystamp=date.today().isoformat())
    save_classifier_report_pdf(y_true, y_pred, conf, save_path, title=f"{name}, {source}", all_pred=all_pred)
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


def _write_labels(tabs, classifier_table_name, label_table_name, df_pred, db_cfg):
    # Only map the pred_k columns df_pred actually has -- e.g. the binary Fragment
    # classifier has no pred_3 (label2/label3 are nullable).
    pred_label_mapping = {'ds': 'ds'}
    for k in (1, 2, 3):
        if f'pred_{k}' in df_pred.columns:
            pred_label_mapping[f'pred_{k}'] = f'label{k}'
            pred_label_mapping[f'pred_{k}_prob'] = f'label{k}_prob'

    schema = db_cfg['connection']['schema']
    ds = db_cfg.get('ds', 2)
    classifier_table = getattr(tabs, classifier_table_name)
    label_table = getattr(tabs, label_table_name)
    classifier_name = f"{db_cfg['classifier_name_prefix']}-{date.today()}"

    df_labels = (
        df_pred.reset_index()[['cell'] + list(pred_label_mapping.keys())]
        .rename(columns=pred_label_mapping)
        .set_index('cell')
    )
    df_labels = df_labels[df_labels['ds'] == ds]
    logger.debug(f"[{schema}.{label_table_name}] {len(df_labels)} label rows before Cell-existence filter")
    df_labels = filter_valid_cells(df_labels, tabs.Cell, ds)
    if df_labels.empty:
        logger.warning(f"[{schema}.{label_table_name}] no predictions to write -- skipping")
        return

    write_predictions(
        classifier_table, label_table, classifier_name,
        valid_cellclass=db_cfg.get('valid_cellclass', False),
        df_labels=df_labels,
    )


def write_to_db(df_pred, df_pred_mesh, cfg):
    from eyewire2_datajoint.utils.dj_connect import connect

    for db_cfg in cfg['db_write']:
        schema = db_cfg['connection']['schema']
        logger.info(f"Writing predictions to {schema!r} schema (ds={db_cfg.get('ds', 2)})")
        tabs = connect({'connection': db_cfg['connection']})

        _write_labels(tabs, db_cfg['classifier_table'], db_cfg['label_table'], df_pred, db_cfg)

        if df_pred_mesh is not None and db_cfg.get('mesh_status_label_table'):
            _write_labels(tabs, db_cfg['mesh_status_classifier_table'], db_cfg['mesh_status_label_table'],
                          df_pred_mesh, db_cfg)


def main(config_path, data_dir=None, no_save=False, no_db_write=False, verbose=False, log_file=None):
    setup_logging(verbose=verbose, log_file=log_file)
    if data_dir:
        set_data_dir(data_dir)
    cfg = load_config(config_path)
    logger.debug(f"Config: {cfg}")
    df = load_data(cfg)
    df = apply_mislabel_overrides(df, cfg)
    df = apply_mesh_status_overrides(df, cfg)
    df = compute_validity_masks(df, cfg)
    df, feat_cols_norm = engineer_features(df, cfg)
    df, df_pred, eval_set = train_and_predict(df, feat_cols_norm, cfg)
    df_pred_mesh = None
    mesh_eval_set = None
    if 'fragment_classifier' in cfg:
        df, df_pred_mesh, mesh_eval_set = train_and_predict_fragment(df, feat_cols_norm, cfg)

    if no_save:
        logger.info("--no-save set, skipping pickle write")
    else:
        save_outputs(df, feat_cols_norm, cfg)
        save_report(eval_set, df['cellclass_pred'], cfg, 'cellclass')
        if mesh_eval_set is not None:
            save_report(mesh_eval_set, df['mesh_status_pred'].dropna(), cfg, 'mesh_status')

    if no_db_write:
        logger.info("--no-db-write set, skipping database write")
    else:
        write_to_db(df_pred, df_pred_mesh, cfg)

    logger.info("done")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train cellclass and Fragment classifiers and write predictions to CellClass/MeshStatus.')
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
