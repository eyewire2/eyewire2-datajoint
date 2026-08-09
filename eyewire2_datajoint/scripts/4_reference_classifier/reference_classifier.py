"""
Train a celltype classifier on a reference dataset (ew1: ds=1, e2006: ds=3) that
carries its own exhaustive celltype ground truth, and use it to predict celltype
for ds=2 (ew2) cells that don't have that information yet.

Unlike celltype_classifier.py (which self-trains on ds=2's own partial manual
labels), this script trains purely on the reference dataset and scores every ds=2
cell present in the target export (see filters.restrict_target_to_cellclass to
gate that down to a cellclass predicted elsewhere, e.g. ew1 only makes sense for
RGCs). Reference and target features are engineered jointly (one call to
compute_combined_features over the concatenated dataframe) so normalization
statistics reflect both populations consistently.

Driven entirely by the config file:
- `reference_ds` / `target_ds` select which dataset is training data and which is
  scored.
- `filters.valid_statuses` gates which reference rows count as labeled ground
  truth (e.g. ["Complete"] for ew1, ["ok"] for e2006).
- `classifier.target_col` is the reference dataset's own celltype column
  (e.g. "ew1type" or "celltype").
- `filters.restrict_reference_to_cellclass` (optional list) restricts which
  reference rows count as training data, based on the reference export's own
  `cellclass` column (e.g. ["RGC", "AC", "BC"] for e2006).
- `filters.restrict_target_to_cellclass` (optional list) + `restrict_target_to_cellclass_source`
  restrict which target-ds cells get written, based on an existing cellclass
  classifier's predictions (e.g. only cells already predicted "RGC" for the ew1
  classifier).

Usage:
    uv run eyewire2_datajoint/scripts/4_reference_classifier/reference_classifier.py --config eyewire2_datajoint/scripts/4_reference_classifier/ew1_classifier_config.yaml --verbose
    uv run eyewire2_datajoint/scripts/4_reference_classifier/reference_classifier.py --config eyewire2_datajoint/scripts/4_reference_classifier/e2006_classifier_config.yaml --verbose
"""

import argparse
import logging
from datetime import date, datetime

import numpy as np
import pandas as pd

from eyewire2_datajoint.paths import resolve_io_dir, set_data_dir
from eyewire2_datajoint.utils.classifier import (
    make_basis, plot_train_test_confusion_matrices, predict_top_classes, train_random_forest,
)
from eyewire2_datajoint.utils.classifier_db import filter_valid_cells, write_predictions
from eyewire2_datajoint.utils.combine_features import compute_combined_features
from eyewire2_datajoint.utils.dj_connect import connect
from eyewire2_datajoint.utils.io import latest_pickle, load_config
from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)


def load_data(cfg):
    ref_path = latest_pickle(resolve_io_dir(cfg['input']['reference']))
    logger.info(f"Loading reference dataset (ds={cfg['reference_ds']}) from {ref_path}")
    df_ref = pd.read_pickle(ref_path)
    logger.debug(f"Reference dataframe shape: {df_ref.shape}")

    target_path = latest_pickle(resolve_io_dir(cfg['input']['target']))
    logger.info(f"Loading target dataset (ds={cfg['target_ds']}) from {target_path}")
    df_target = pd.read_pickle(target_path)
    logger.debug(f"Target dataframe shape: {df_target.shape}")

    df = pd.concat([df_ref, df_target])
    n_dupes = int(df.index.duplicated(keep='first').sum())
    df = df[~df.index.duplicated(keep='first')]
    logger.info(f"Combined dataframe shape: {df.shape} ({n_dupes} duplicate index entries dropped)")
    return df.reset_index()


def merge_labels(df, cfg):
    """Optionally collapse reference-dataset labels that have too few examples to
    learn reliably into a shared parent label, via an explicit remap given by
    `classifier.merge_labels` (merged label -> list of labels it replaces). This is
    a plain dict-based relabel with no assumption about label naming, so it's safe
    to reuse across reference datasets whose label schemes are unrelated (e.g.
    ew1's ew1type subtypes like '37c'/'37d' vs. e2006's celltype Hxx cluster ids)
    -- each config just defines its own groups, or none."""
    merge_cfg = cfg['classifier'].get('merge_labels') or {}
    if not merge_cfg:
        return df

    target_col = cfg['classifier']['target_col']
    remap = {source: merged for merged, sources in merge_cfg.items() for source in sources}
    before = df[target_col].dropna().nunique()
    df[target_col] = df[target_col].replace(remap)
    after = df[target_col].dropna().nunique()
    logger.info(f"Merged {target_col!r} labels via groups {sorted(merge_cfg)}: {before} -> {after} distinct values")
    return df


def compute_validity_mask(df, cfg):
    filt = cfg['filters']
    target_col = cfg['classifier']['target_col']

    is_reference = df['ds'] == cfg['reference_ds']
    # Null status is treated as acceptable (matches cellclass_classifier.py's
    # compute_validity_masks) -- some reference exports don't populate status at all.
    valid_status = df['status'].isin(filt['valid_statuses']) | df['status'].isnull()
    has_label = df[target_col].notnull()
    ref_cellclasses = filt.get('restrict_reference_to_cellclass')
    valid_cellclass = df['cellclass'].isin(ref_cellclasses) if ref_cellclasses else True
    df['valid_train'] = is_reference & valid_status & has_label & valid_cellclass
    logger.info(
        f"{int(df['valid_train'].sum())}/{int(is_reference.sum())} reference rows "
        f"usable for training (target_col={target_col!r}, "
        f"restrict_reference_to_cellclass={ref_cellclasses})"
    )
    if is_reference.any() and not df.loc[is_reference, 'valid_train'].any():
        status_counts = df.loc[is_reference, 'status'].value_counts(dropna=False).to_dict()
        logger.warning(
            f"0 usable training rows out of {int(is_reference.sum())} reference rows. "
            f"status={filt['valid_statuses']} matched {int((is_reference & valid_status).sum())} rows "
            f"(reference status value_counts: {status_counts}); "
            f"{target_col!r} notnull matched {int((is_reference & has_label).sum())} rows."
        )
    return df


def engineer_features(df, cfg):
    feat_cfg = cfg['features']
    df, feat_cols_raw, feat_cols_norm = compute_combined_features(
        df,
        polar_dens_id=feat_cfg['polar_dens_id'],
        rad_basis=make_basis(feat_cfg.get('rad_basis')),
        theta_basis=make_basis(feat_cfg.get('theta_basis')),
        z_basis=make_basis(feat_cfg.get('z_basis')),
        z_2d_basis=make_basis(feat_cfg.get('z_2d_basis')),
        n_r=feat_cfg.get('n_r', 0), n_t=feat_cfg.get('n_t', 0), n_z=feat_cfg['n_z'],
        n_rt_res=feat_cfg.get('n_rt_res', 0),
        n_rz_res=feat_cfg.get('n_rz_res', 0),
        n_tz_res=feat_cfg.get('n_tz_res', 0),
        weight_col=None,
        log_scale_vars=feat_cfg['log_scale_vars'],
        add_features=feat_cfg['add_features'],
        clip_range_pc=tuple(feat_cfg.get('clip_range_pc', (-20, 20))),
        clip_range_scalar=tuple(feat_cfg.get('clip_range_scalar', (-20, 20))),
        prefix=feat_cfg.get('prefix', ''),
        plot=False,
    )
    logger.info(f"Engineered {len(feat_cols_norm)} normalized feature columns; {df.shape[0]} rows remain after NaN drop")
    return df, feat_cols_norm


def save_confusion_matrix_plot(clf, cfg):
    """Save a train-vs-test confusion matrix heatmap (see `classifier.plot_confusion_matrix`
    in the config) using the held-out split diagnostics from train_random_forest -- these are
    populated the same way regardless of `refit_on_all_data`, so this reflects the split-based
    evaluation even when the model actually used for prediction was refit on all reference data."""
    out_cfg = cfg['output']
    out_dir = resolve_io_dir(out_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')

    filename_template = out_cfg.get('confusion_matrix_filename_template', 'confusion_matrix_{timestamp}.png')
    save_path = out_dir / filename_template.format(timestamp=timestamp)
    plot_train_test_confusion_matrices(
        clf['y_train_aug'], clf['y_train_pred'], clf['y_test'], clf['y_test_pred'], save_path)
    logger.info(f"Saved confusion matrix plot to {save_path}")
    return save_path


def train_and_predict(df, feat_cols_norm, cfg):
    clf_cfg = cfg['classifier']
    target_col = clf_cfg['target_col']

    types_all, type_counts = np.unique(df.loc[df['valid_train'], target_col], return_counts=True)
    ignore_types = set(types_all[type_counts < clf_cfg.get('ultra_rare_min_count', 3)])
    ignore_types = ignore_types.union(clf_cfg.get('ignore_types_extra', []))
    logger.debug(f"Ignoring {len(ignore_types)} rare/excluded types: {sorted(ignore_types)}")

    incl_train = df['valid_train'] & ~df[target_col].isin(ignore_types)
    logger.info(f"Training on {int(incl_train.sum())}/{len(df)} rows (target={target_col!r})")
    if incl_train.sum() == 0:
        raise RuntimeError(
            f"0 training rows after applying filters.valid_statuses and ultra_rare_min_count "
            f"(see the warning above from compute_validity_mask for a breakdown). Check that "
            f"the reference export's {target_col!r}/status columns are populated as expected."
        )

    clf = train_random_forest(
        X=df.loc[incl_train, feat_cols_norm].values,
        y=df.loc[incl_train, target_col],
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
        refit_on_all_data=clf_cfg.get('refit_on_all_data', False),
    )

    if clf_cfg.get('plot_confusion_matrix', False):
        save_confusion_matrix_plot(clf, cfg)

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
    out_dir = resolve_io_dir(out_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().replace(minute=0, second=0, microsecond=0).strftime('%Y-%m-%d-%Hh')

    df_path = out_dir / out_cfg['filename_template'].format(timestamp=timestamp)
    df.to_pickle(df_path)
    feat_path = out_dir / out_cfg['feat_names_filename_template'].format(timestamp=timestamp)
    pd.DataFrame(columns=feat_cols_norm).to_csv(feat_path)

    logger.info(f"Saved {df.shape} dataframe to {df_path}")
    return df_path


def restrict_to_cellclass(df_labels, cfg):
    """Optionally drop target-ds predictions for cells not already predicted as one
    of `filters.restrict_target_to_cellclass` by another classifier (e.g. the ew1
    classifier only makes sense for cells already believed to be RGCs)."""
    filt = cfg['filters']
    target_cellclasses = filt.get('restrict_target_to_cellclass')
    if not target_cellclasses:
        return df_labels
    if isinstance(target_cellclasses, str):
        target_cellclasses = [target_cellclasses]

    src_cfg = filt['restrict_target_to_cellclass_source']
    tabs = connect({'connection': src_cfg['connection']})
    classifier_table = getattr(tabs, src_cfg['classifier_table'])
    label_table = getattr(tabs, src_cfg['label_table'])

    classifier_ids = classifier_table().to_arrays('classifier_id')
    if len(classifier_ids) == 0:
        raise RuntimeError(
            f"{src_cfg['classifier_table']} has no entries — run its classifier "
            f"script before restricting by cellclass in {target_cellclasses!r}."
        )
    classifier_id = int(classifier_ids.max())

    target_ds = cfg['target_ds']
    cells, label1s = (label_table() & {'classifier_id': classifier_id, 'ds': target_ds}).fetch('cell', 'label1')
    matching_cells = set(cells[np.isin(label1s, target_cellclasses)])

    before = len(df_labels)
    df_labels = df_labels[df_labels.index.isin(matching_cells)]
    logger.info(
        f"Restricted to cellclass in {target_cellclasses!r} (classifier_id={classifier_id}): "
        f"{len(df_labels)}/{before} rows kept"
    )
    return df_labels


def write_to_db(df, cfg):
    db_cfg = cfg['db_write']
    ds = cfg['target_ds']
    tabs = connect({'connection': db_cfg['connection']})
    classifier_table = getattr(tabs, db_cfg['classifier_table'])
    label_table = getattr(tabs, db_cfg['label_table'])

    classifier_name = f"{db_cfg['classifier_name_prefix']}-{date.today()}"

    pred_label_mapping = {
        'ds': 'ds',
        'celltype_pred': 'label1', 'celltype_pred2': 'label2', 'celltype_pred3': 'label3',
        'celltype_pred_prob': 'label1_prob', 'celltype_pred2_prob': 'label2_prob', 'celltype_pred3_prob': 'label3_prob',
    }
    df_labels = (
        df[['cell'] + list(pred_label_mapping.keys())]
        .rename(columns=pred_label_mapping)
        .set_index('cell')
    )
    df_labels = df_labels[df_labels['ds'] == ds]
    logger.debug(f"{len(df_labels)} label rows before Cell-existence filter")
    df_labels = filter_valid_cells(df_labels, tabs.Cell, ds)
    df_labels = restrict_to_cellclass(df_labels, cfg)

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
    df = merge_labels(df, cfg)
    df = compute_validity_mask(df, cfg)
    df, feat_cols_norm = engineer_features(df, cfg)
    df = train_and_predict(df, feat_cols_norm, cfg)

    if no_save:
        logger.info("--no-save set, skipping pickle write")
    else:
        save_outputs(df, feat_cols_norm, cfg)

    if no_db_write:
        logger.info("--no-db-write set, skipping database write")
    else:
        write_to_db(df, cfg)

    logger.info("done")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train a celltype classifier on a reference dataset (ew1/e2006) and '
                     'write ds=2 predictions to the matching Ref*CellType table.')
    parser.add_argument(
        '--config',
        required=True,
        help='Path to classifier config YAML file (e.g. ew1_classifier_config.yaml or e2006_classifier_config.yaml).',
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
