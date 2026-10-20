import contextlib
import io
import re
import time

import numpy as np
import pandas as pd
import seaborn as sns
import skfda.representation.basis
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import linear_sum_assignment
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

BASIS_TYPES = {
    'bspline': skfda.representation.basis.BSplineBasis,
    'fourier': skfda.representation.basis.FourierBasis,
}


def make_basis(spec):
    """Build an skfda basis from a ``{type, n_basis}`` config spec (or None)."""
    if spec is None:
        return None
    return BASIS_TYPES[spec['type']](n_basis=spec['n_basis'])


def custom_train_test_split(y, indexes=None, test_size=0.2, random_state=42):
    """
    Stratified train-test split with safeguards:
    - Uses StratifiedShuffleSplit on classes with count >= 2
    - Singletons (count == 1) are kept in train to avoid stratification failure
    - Ensures at least 1 test sample for any class with count >= 2
    Returns lists of indices for train and test.
    """
    y = np.asarray(y)
    if indexes is None:
        indexes = np.arange(len(y))
    else:
        indexes = np.asarray(indexes)

    # Local RNG
    rng = np.random.default_rng(random_state)

    # Count per class
    labels, counts = np.unique(y, return_counts=True)
    count_map = dict(zip(labels, counts))

    # Partition indices into stratifiable (count >= 2) and singletons
    strat_indices = np.array([idx for idx in indexes if count_map[y[idx]] >= 2])
    singleton_indices = np.array([idx for idx in indexes if count_map[y[idx]] == 1])

    train_indices = []
    test_indices = []

    if len(strat_indices) > 0:
        y_strat = y[strat_indices]
        # Use StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tr_s, te_s = next(sss.split(np.zeros(len(y_strat)), y_strat))
        train_s = strat_indices[tr_s]
        test_s = strat_indices[te_s]
        train_indices.extend(train_s.tolist())
        test_indices.extend(test_s.tolist())

        # Guarantee at least one test sample for classes with count >= 2
        te_labels = set(y[test_s])
        for lab in labels:
            if count_map[lab] >= 2 and lab not in te_labels:
                # move one from train to test for this class
                lab_train_idxs = [idx for idx in train_s if y[idx] == lab]
                if lab_train_idxs:
                    idx_move = rng.choice(lab_train_idxs)
                    train_indices.remove(int(idx_move))
                    test_indices.append(int(idx_move))
    else:
        # No stratifiable classes; all are singletons
        pass

    # Add singletons to train
    train_indices.extend(singleton_indices.tolist())

    return train_indices, test_indices


def augment_data(X, y, augment_ratio=0.2, noise_level=0.05, balance_rare_classes=False,
                 random_state=42):
    """
    Light robustness-oriented augmentation.
    - Keeps natural class priors (no heavy rebalancing when balance_rare_classes=False)
    - Skips classes with n < 3 to avoid fabricating singletons/pairs
    - Uses intra-class convex combinations + small per-class-std Gaussian jitter
    - Clips to per-feature min/max observed in X
    - Soft guardrail: don't let augmented minority counts exceed 0.5× of current majority

    Returns (X_augmented, y_augmented)
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples, n_features = X.shape

    # Local RNG
    rng = np.random.default_rng(random_state)

    # Per-feature global bounds for clipping
    feat_min = np.min(X, axis=0)
    feat_max = np.max(X, axis=0)

    unique_labels, label_counts = np.unique(y, return_counts=True)

    # Determine soft cap if requested
    max_count = int(label_counts.max()) if len(label_counts) > 0 else 0
    soft_cap = int(0.5 * max_count) if max_count > 0 else 0

    print(f"\nData Augmentation (light robustness):")
    print(f"Original samples: {n_samples}")

    X_aug_list = []
    y_aug_list = []

    if balance_rare_classes:
        # Very mild class-aware augmentation respecting soft cap
        for lab in unique_labels:
            idxs = np.where(y == lab)[0]
            n_lab = len(idxs)
            if n_lab < 3:
                # skip tiny classes
                continue
            target_extra = int(np.ceil(augment_ratio * n_lab))
            if soft_cap:
                target_extra = min(target_extra, max(0, soft_cap - n_lab))
            if target_extra <= 0:
                continue
            # Per-class std for noise
            feat_std_cls = np.std(X[idxs], axis=0, ddof=1) if len(idxs) > 1 else np.std(X, axis=0, ddof=1)
            for _ in range(target_extra):
                i1, i2 = rng.choice(idxs, size=2, replace=False)
                alpha = rng.random()
                x_aug = alpha * X[i1] + (1.0 - alpha) * X[i2]
                noise = rng.normal(0.0, noise_level * feat_std_cls, size=n_features)
                x_aug = np.clip(x_aug + noise, feat_min, feat_max)
                X_aug_list.append(x_aug)
                y_aug_list.append(lab)
    else:
        # Proportional, robustness-focused augmentation without rebalancing
        n_augmented = int(np.floor(n_samples * augment_ratio))
        if n_augmented > 0:
            # Sampling labels proportionally to their frequency but skip tiny classes (<3)
            probs = label_counts / label_counts.sum()
            for _ in range(n_augmented):
                lab = rng.choice(unique_labels, p=probs)
                idxs = np.where(y == lab)[0]
                if len(idxs) < 3:
                    # resample a different label to avoid singleton/pair fabrication
                    continue
                feat_std_cls = np.std(X[idxs], axis=0, ddof=1)
                i1, i2 = rng.choice(idxs, size=2, replace=False)
                alpha = rng.random()
                x_aug = alpha * X[i1] + (1.0 - alpha) * X[i2]
                noise = rng.normal(0.0, noise_level * feat_std_cls, size=n_features)
                x_aug = np.clip(x_aug + noise, feat_min, feat_max)
                X_aug_list.append(x_aug)
                y_aug_list.append(lab)

    if X_aug_list:
        X_augmented = np.vstack([X, np.array(X_aug_list)])
        y_augmented = np.concatenate([y, np.array(y_aug_list)])
        print(f"Augmented samples generated: {len(X_aug_list)}")
        print(f"Final dataset size: {len(X_augmented)} samples")
    else:
        X_augmented, y_augmented = X, y
        print("No augmentation performed")

    return X_augmented, y_augmented


def train_random_forest(
        X, y, apply_augmentation=True, max_depth=None, augment_ratio=0.2,
        noise_level=0.05, balance_rare_classes=False, n_estimators=500,
        class_weight='balanced_subsample', random_state=42, calibrate=True,
        calibration_method="sigmoid", test_size=0.2, val_size=0.2,
        refit_on_all_data=False):
    """
    Train a random forest classifier with optional calibration for better probability estimates.
    Implementation details:
    - Outer stratified train/test split with singleton-safe logic
    - Inner hold-out (20%) from original train for calibration (no augmentation on val)
    - Augment only the inner-train portion (light robustness)
    - Calibrate with cv='prefit' to avoid augmented siblings across folds

    If `refit_on_all_data` is set, the split/train/(optional calibrate) above still runs and
    its train/test accuracy is still reported, but purely as a diagnostic -- the model actually
    returned as `rf`/`base_rf` is refit from scratch on 100% of X, y afterwards. Useful when the
    caller will never score the labeled data itself (e.g. a reference-dataset classifier used only
    to predict a disjoint target dataset), so holding out part of it buys no real validation of
    the deployed model and only costs training examples ultra-rare classes can't spare. Not
    compatible with calibrate=True (calibration needs its own held-out set, which refitting on
    everything doesn't leave).
    """
    if refit_on_all_data and calibrate:
        raise ValueError(
            "refit_on_all_data=True is not supported together with calibrate=True: "
            "calibrating the final model would need its own held-out set, which refitting "
            "on 100% of the data doesn't leave. Set calibrate=False or refit_on_all_data=False."
        )

    print("=" * 60)
    print("RANDOM FOREST CLASSIFIER TRAINING (with calibration)" if calibrate else
          "RANDOM FOREST CLASSIFIER TRAINING")
    print("=" * 60)

    # Convert to numpy arrays
    X = np.asarray(X)
    y = np.asarray(y)

    # Outer stratified train-test split
    train_idx, test_idx = custom_train_test_split(y=y, test_size=test_size, random_state=random_state)
    X_train_full = X[train_idx]
    y_train_full = y[train_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    # Inner split for calibration (use original, non-augmented training data), singleton-safe
    tr_idx_inner, val_idx_inner = custom_train_test_split(
        y=y_train_full, indexes=np.arange(len(y_train_full)), test_size=val_size, random_state=random_state
    )
    X_tr = X_train_full[tr_idx_inner]
    y_tr = y_train_full[tr_idx_inner]
    X_val = X_train_full[val_idx_inner]
    y_val = y_train_full[val_idx_inner]

    # Apply data augmentation only on inner-train if requested
    if apply_augmentation:
        X_train_aug, y_train_aug = augment_data(
            X_tr, y_tr,
            augment_ratio=augment_ratio,
            noise_level=noise_level,
            balance_rare_classes=balance_rare_classes,
            random_state=random_state
        )
    else:
        X_train_aug, y_train_aug = X_tr, y_tr
        print("No data augmentation applied")

    # Train Random Forest
    print(f"\nTraining Random Forest...")

    max_depth_was_auto = max_depth is None
    if max_depth_was_auto:
        max_depth = min(15, int(np.sqrt(len(X_train_aug))))
    min_samples_leaf = max(1, len(X_train_aug) // 200)
    min_samples_split = max(5, len(X_train_aug) // 100)

    base_rf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features='sqrt',
        bootstrap=True,
        oob_score=True,
        class_weight=class_weight,
        n_jobs=-1
    )

    # Time the training
    start_time = time.time()
    base_rf.fit(X_train_aug, y_train_aug)

    # Optional calibration step using held-out validation set
    if calibrate:
        print("\nCalibrating probabilities on held-out validation set...")
        rf = CalibratedClassifierCV(FrozenEstimator(base_rf), method=calibration_method)
        rf.fit(X_val, y_val)
    else:
        rf = base_rf

    end_time = time.time()
    training_time = end_time - start_time
    print(f"Training completed in {training_time:.2f} seconds")

    # Predictions
    print("\nMaking predictions...")
    y_pred = rf.predict(X)
    y_train_pred = rf.predict(X_train_aug)
    y_test_pred = rf.predict(X_test)

    # Evaluate
    train_accuracy = accuracy_score(y_train_aug, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    print(f"\nPerformance Results:")
    print(f"Training Accuracy (on inner augmented train): {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    if refit_on_all_data:
        print(f"\nRefitting final model on 100% of the {len(X)} labeled rows "
              f"(train/test accuracy above are diagnostics from the held-out split, "
              f"not a measure of this model's own fit)...")
        if apply_augmentation:
            X_all_aug, y_all_aug = augment_data(
                X, y,
                augment_ratio=augment_ratio,
                noise_level=noise_level,
                balance_rare_classes=balance_rare_classes,
                random_state=random_state
            )
        else:
            X_all_aug, y_all_aug = X, y

        final_max_depth = min(15, int(np.sqrt(len(X_all_aug)))) if max_depth_was_auto else max_depth
        base_rf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            max_depth=final_max_depth,
            min_samples_split=max(5, len(X_all_aug) // 100),
            min_samples_leaf=max(1, len(X_all_aug) // 200),
            max_features='sqrt',
            bootstrap=True,
            oob_score=True,
            class_weight=class_weight,
            n_jobs=-1
        )
        base_rf.fit(X_all_aug, y_all_aug)
        rf = base_rf
        y_pred = rf.predict(X)

    results = {
        'rf': rf,
        'base_rf': base_rf,
        'y_pred': y_pred,
        'X_train_aug': X_train_aug,
        'X_test': X_test,
        'y_train_aug': y_train_aug,
        'y_train_pred': y_train_pred,
        'y_test': y_test,
        'y_test_pred': y_test_pred,
        'train_idx': train_idx,
        'train_train_idx': tr_idx_inner,
        'train_val_idx': val_idx_inner,
        'test_idx': test_idx,
        'training_time': training_time

    }
    return results


def plot_label_distribution(df, label_col='ew1_label', figsize=(8, 6)):
    """Plot distribution of labels in the full dataset"""
    fig, ax = plt.subplots(figsize=figsize)
    label_counts = df[label_col].value_counts()
    ax.bar(range(len(label_counts)), label_counts.values)
    ax.set_xticks(range(len(label_counts)))
    ax.set_xticklabels(label_counts.index, rotation=90, ha='center')
    ax.set_title('Label Distribution in Full Dataset')
    ax.set_ylabel('Count')
    plt.tight_layout()
    plt.show()


def plot_train_test_split(y_train, y_test, figsize=(8, 6)):
    """Plot train vs test split by label"""
    fig, ax = plt.subplots(figsize=figsize)

    train_counts = pd.Series(y_train).value_counts() if y_train is not None else pd.Series(dtype=int)
    test_counts = pd.Series(y_test).value_counts() if y_test is not None else pd.Series(dtype=int)

    all_labels = sorted(set(list(train_counts.index) + list(test_counts.index)))
    train_vals = [train_counts.get(label, 0) for label in all_labels]
    test_vals = [test_counts.get(label, 0) for label in all_labels]

    x = np.arange(len(all_labels))
    width = 0.35

    ax.bar(x - width / 2, train_vals, width, label='Train', alpha=0.8)
    ax.bar(x + width / 2, test_vals, width, label='Test', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, rotation=90, ha='center')
    ax.set_title('Train vs Test Split by Label')
    ax.set_ylabel('Count')
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_test, y_pred, test_label='True Label', pred_label='Predicted Label', figsize=(12, 10)):
    """Plot confusion matrix without showing zeros."""
    fig, ax = plt.subplots(figsize=figsize)
    cm = confusion_matrix(y_test, y_pred)
    labels = sorted(set(list(y_test) + list(y_pred)))

    annot = np.where(cm != 0, cm.astype(str), '')

    sns.heatmap(cm, annot=annot, fmt='', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax,
                cbar=False, linewidths=0.5, linecolor='gray')
    ax.set_title('Confusion Matrix')
    ax.set_xlabel(pred_label)
    ax.set_ylabel(test_label)
    ax.set_aspect(1)
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig, ax


def _diagonalize_confusion(cm):
    """Reorder rows/cols of a (square, same-vocabulary) confusion matrix DataFrame
    to push mass onto the diagonal, via a maximum-weight bipartite matching
    (Hungarian algorithm). Purely cosmetic -- doesn't change any values, just makes
    correct predictions visually easier to spot in the heatmap."""
    row_ind, col_ind = linear_sum_assignment(cm.values, maximize=True)

    matched_rows = set(row_ind.tolist())
    matched_cols = set(col_ind.tolist())

    new_row_order = list(row_ind) + [r for r in range(cm.shape[0]) if r not in matched_rows]
    new_col_order = list(col_ind) + [c for c in range(cm.shape[1]) if c not in matched_cols]

    return cm.iloc[new_row_order, new_col_order]


def _natural_sort_key(label):
    """Sort key that orders embedded digit runs numerically (so 'H2' < 'H10'
    instead of the lexicographic 'H10' < 'H2')."""
    return [int(token) if token.isdigit() else token.lower()
            for token in re.split(r'(\d+)', str(label))]


def plot_train_test_confusion_matrices(y_train, y_train_pred, y_test, y_test_pred, save_path, figsize=None):
    """Save a side-by-side, row-normalized (proportion of each true label) and
    diagonalized confusion-matrix heatmap for the train and test splits, to a PNG
    file at `save_path` (no interactive display -- meant for unattended runs)."""
    labels = sorted(set(y_train) | set(y_train_pred) | set(y_test) | set(y_test_pred), key=_natural_sort_key)

    if figsize is None:
        side = min(20, 4 + len(labels) * 0.4)
        figsize = (side * 2, side)
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    for ax, name, y_true, y_pred in (
        (axes[0], 'Train', y_train, y_train_pred),
        (axes[1], 'Test', y_test, y_test_pred),
    ):
        cm = pd.crosstab(pd.Series(y_true, name='true'), pd.Series(y_pred, name='pred'))
        cm = cm.reindex(index=labels, columns=labels, fill_value=0)
        cm_norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
        cm_norm = _diagonalize_confusion(cm_norm)

        sns.heatmap(
            cm_norm, annot=False, cmap='Blues', cbar_kws={'label': 'Proportion'},
            xticklabels=True, yticklabels=True, linewidths=0.5, linecolor='lightgray', ax=ax,
        )
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True label')
        ax.set_title(f'{name} confusion matrix (n={len(y_true)})')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _confusion_matrix_figure(y_true, y_pred, title):
    """Row-normalized (proportion of each true label), diagonalized confusion-matrix
    heatmap annotated with the raw counts of non-empty cells."""
    labels = sorted(set(y_true) | set(y_pred), key=_natural_sort_key)

    cm = pd.crosstab(y_true, y_pred).reindex(index=labels, columns=labels, fill_value=0)
    cm_norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    cm_norm = _diagonalize_confusion(cm_norm)
    cm = cm.loc[cm_norm.index, cm_norm.columns]
    annot = pd.DataFrame(np.where(cm.values != 0, cm.values.astype(str), ''), index=cm.index, columns=cm.columns)

    side = min(24, 4 + len(labels) * 0.4)
    fig, ax = plt.subplots(figsize=(side + 1, side))
    sns.heatmap(
        cm_norm, annot=annot, fmt='', annot_kws={'fontsize': 6}, cmap='Blues', vmin=0, vmax=1,
        cbar_kws={'label': 'Proportion of true label'},
        xticklabels=True, yticklabels=True, linewidths=0.5, linecolor='lightgray', ax=ax,
    )
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True label')
    ax.set_title(f'{title}\nconfusion matrix (n={len(y_true)}, accuracy={np.mean(y_true.values == y_pred.values):.3f})')
    fig.tight_layout()
    return fig


def _per_class_figure(y_true, y_pred, title):
    """Horizontal precision/recall/F1 bars per true class, with its support (n labeled)."""
    labels = sorted(set(y_true), key=_natural_sort_key)
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    n = len(labels)
    y = np.arange(n)
    fig, (ax, ax_n) = plt.subplots(
        1, 2, figsize=(11, max(5, 1.5 + 0.28 * n)), sharey=True, gridspec_kw={'width_ratios': [4, 1]})
    h = 0.27
    ax.barh(y - h, prec, h, label='precision', color='tab:blue')
    ax.barh(y, rec, h, label='recall', color='tab:orange')
    ax.barh(y + h, f1, h, label='F1', color='tab:green')
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('score')
    ax.legend(loc='lower left', fontsize=7)
    ax.set_title(f'{title}\nper-class precision / recall / F1')
    ax_n.barh(y, support, color='gray')
    ax_n.set_xlabel('support (n labeled)')
    fig.tight_layout()
    return fig


def _confidence_figure(correct, conf, title):
    """Reliability curve, top-1 confidence histogram (correct vs wrong), and
    accuracy / coverage as a function of a minimum-confidence threshold."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    bins = np.linspace(conf.min(), 1, 11) if conf.min() < 1 else np.array([0.0, 1.0])
    which = np.clip(np.digitize(conf, bins[1:-1]), 0, len(bins) - 2)
    xs, ys, ns = [], [], []
    for b in range(len(bins) - 1):
        m = which == b
        if m.any():
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ns.append(m.sum())
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='perfect')
    ax.plot(xs, ys, 'o-', color='tab:blue')
    for x, y, n in zip(xs, ys, ns):
        ax.annotate(str(n), (x, y), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=6)
    ax.set_xlabel('mean top-1 probability (bin)')
    ax.set_ylabel('observed accuracy (bin)')
    ax.set_title('Reliability (labels = bin n)')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax = axes[1]
    hist_bins = np.linspace(0, 1, 26)
    ax.hist([conf[correct], conf[~correct]], bins=hist_bins, stacked=True,
            color=['tab:green', 'tab:red'], label=['correct', 'wrong'])
    ax.set_xlabel('top-1 probability')
    ax.set_ylabel('cells')
    ax.set_title('Confidence distribution')
    ax.legend(fontsize=7)

    ax = axes[2]
    thresholds = np.linspace(0, 0.95, 40)
    kept = np.array([(conf >= t).mean() for t in thresholds])
    acc = np.array([correct[conf >= t].mean() if (conf >= t).any() else np.nan for t in thresholds])
    ax.plot(thresholds, acc, color='tab:blue', label='accuracy of kept')
    ax.plot(thresholds, kept, color='tab:orange', label='fraction kept')
    ax.set_xlabel('minimum top-1 probability')
    ax.set_ylim(0, 1.05)
    ax.set_title('Accuracy vs. coverage')
    ax.legend(fontsize=7)

    fig.suptitle(title)
    fig.tight_layout()
    return fig


def _top_confusions_figure(y_true, y_pred, title, n_top=25):
    """Bar chart of the most frequent off-diagonal (true -> predicted) pairs."""
    wrong = y_true.values != y_pred.values
    pairs = (pd.DataFrame({'true': y_true.values[wrong], 'pred': y_pred.values[wrong]})
             .value_counts().head(n_top).reset_index(name='n'))
    # Share of the true class's labeled cells, to separate "common" from "serious" confusions.
    totals = y_true.value_counts()
    pairs['frac'] = pairs['n'] / pairs['true'].map(totals)
    fig, ax = plt.subplots(figsize=(10, max(4, 1.5 + 0.28 * len(pairs))))
    y = np.arange(len(pairs))
    ax.barh(y, pairs['n'], color='tab:red')
    for yi, (n, f) in enumerate(zip(pairs['n'], pairs['frac'])):
        ax.text(n, yi, f' {f:.0%} of true class', va='center', fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t} \u2192 {p}" for t, p in zip(pairs['true'], pairs['pred'])])
    ax.invert_yaxis()
    ax.set_xlabel('cells')
    ax.set_title(f'{title}\nmost frequent confusions (true \u2192 predicted)')
    fig.tight_layout()
    return fig


def _prediction_counts_figure(y_true, all_pred, title):
    """Predicted-class counts over all predicted cells next to the labeled evaluation counts."""
    all_pred = pd.Series(np.asarray(all_pred).astype(str))
    labels = sorted(set(all_pred) | set(y_true), key=_natural_sort_key)
    pred_counts = all_pred.value_counts().reindex(labels, fill_value=0)
    true_counts = y_true.value_counts().reindex(labels, fill_value=0)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, max(5, 1.5 + 0.28 * len(labels))))
    h = 0.4
    ax.barh(y - h / 2, pred_counts.values, h, label=f'predicted, all cells (n={len(all_pred)})', color='tab:blue')
    ax.barh(y + h / 2, true_counts.values, h, label=f'labeled, evaluation set (n={len(y_true)})', color='gray')
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xscale('symlog')
    ax.set_xlabel('cells (symlog)')
    ax.legend(fontsize=7)
    ax.set_title(f'{title}\npredicted vs. labeled class counts')
    fig.tight_layout()
    return fig


def save_classifier_report_pdf(y_true, y_pred, conf, save_path, title, all_pred=None):
    """Save a multi-page PDF report for an evaluation set (out-of-fold or held-out): confusion
    matrix, per-class precision/recall/F1, confidence calibration and coverage, most frequent
    confusions, and (if `all_pred` is given) predicted-class counts over all cells.

    `conf` is the top-1 predicted probability of each evaluation cell. No interactive display --
    meant for unattended runs."""
    y_true = pd.Series(np.asarray(y_true).astype(str), name='true')
    y_pred = pd.Series(np.asarray(y_pred).astype(str), name='pred')
    conf = np.asarray(conf, dtype=float)
    correct = (y_true.values == y_pred.values)

    with PdfPages(save_path) as pdf:
        figs = [
            _confusion_matrix_figure(y_true, y_pred, title),
            _per_class_figure(y_true, y_pred, title),
            _confidence_figure(correct, conf, title),
            _top_confusions_figure(y_true, y_pred, title),
        ]
        if all_pred is not None:
            figs.append(_prediction_counts_figure(y_true, all_pred, title))
        for fig in figs:
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)


def plot_feature_importance(rf, feature_names, nmax=10):
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]

    # Create subplot layout
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # Plot 1: Horizontal bar chart (most common and readable)
    sorted_features = [feature_names[i] for i in indices][:nmax]
    sorted_importances = [importances[i] for i in indices][:nmax]

    # Plot 2: Vertical bar chart with error bars (showing std across trees)
    # Calculate standard deviation of importances across trees
    std_importances = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)
    sorted_std = [std_importances[i] for i in indices][:nmax]

    ax.bar(range(len(sorted_importances)), sorted_importances,
           yerr=sorted_std, capsize=5, color='forestgreen', alpha=0.7)
    ax.set_xlabel('Features (ranked by importance)')
    ax.set_ylabel('Feature Importance')
    ax.set_title('Feature Importance with Standard Deviation\n(across all trees)')
    ax.set_xticks(range(len(sorted_features)))
    ax.set_xticklabels(sorted_features, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.show()


def predict_top_classes(model, X_new, df, top_k=3, other_threshold=0.4, verbose=False):
    if X_new.shape[0] != df.shape[0]:
        raise ValueError('Size mismatch between df and X_new')
    return top_classes_from_proba(
        model.predict_proba(X_new), model.classes_, df,
        top_k=top_k, other_threshold=other_threshold, verbose=verbose)


def cross_fit_predict_proba(X, y, train_mask, train_fn, n_splits=3, random_state=100):
    """Out-of-fold class probabilities for labeled rows, ensemble probabilities for the rest.

    Rows where `train_mask` is True are split into `n_splits` stratified folds; a model is
    trained (via `train_fn(X_train, y_train)`, which must return a dict with an ``'rf'``
    model, like `train_random_forest`) on all other folds and used to predict the held-out
    fold, so no labeled row is ever scored by a model that saw its label. Rows outside
    `train_mask` were in no training set and get the mean over the fold models.

    Returns (proba, classes, fold_id, proba_std):
      proba     (n_rows, n_classes) on the common sorted class list `classes` (a fold model
                missing a rare class contributes 0 for it)
      fold_id   (n_rows,) fold the row was held out in, -1 for rows outside `train_mask`
      proba_std (n_rows,) std across fold models of the probability of the row's top class
                (NaN for labeled rows, which only have one model's prediction)
    """
    X = np.asarray(X)
    y = np.asarray(y, dtype=object)
    train_mask = np.asarray(train_mask, dtype=bool)
    train_idx = np.where(train_mask)[0]
    classes = np.unique(y[train_idx].astype(str))
    class_pos = {c: i for i, c in enumerate(classes)}

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_id = np.full(len(X), -1)
    fold_probas = []
    for k, (tr, te) in enumerate(skf.split(train_idx, y[train_idx].astype(str))):
        with contextlib.redirect_stdout(io.StringIO()):  # train_fn's banner/progress prints are noise x n_splits
            res = train_fn(X[train_idx[tr]], y[train_idx[tr]])
        model = res['rf']
        print(f"Cross-fit fold {k + 1}/{n_splits}: trained on {len(tr)} cells "
              f"({len(model.classes_)} classes, {res['training_time']:.1f}s, inner test acc "
              f"{np.mean(res['y_test_pred'] == res['y_test']):.3f}), held out {len(te)}")
        p = np.zeros((len(X), len(classes)))
        cols = [class_pos[str(c)] for c in model.classes_]
        p[:, cols] = model.predict_proba(X)
        fold_probas.append(p)
        fold_id[train_idx[te]] = k

    stack = np.stack(fold_probas)  # (n_splits, n_rows, n_classes)
    proba = stack.mean(axis=0)
    labeled = fold_id >= 0
    proba[labeled] = stack[fold_id[labeled], np.where(labeled)[0]]

    top = proba.argmax(axis=1)
    proba_std = stack[:, np.arange(len(X)), top].std(axis=0)
    proba_std[labeled] = np.nan
    return proba, classes, fold_id, proba_std


def top_classes_from_proba(probabilities, class_names, df, top_k=3, other_threshold=0.4, verbose=False):
    if probabilities.shape[0] != df.shape[0]:
        raise ValueError('Size mismatch between df and probabilities')

    df_result = df.copy()
    top_k = min(top_k, len(class_names))

    # Initialize columns
    for rank in range(top_k):
        df_result[f'pred_{rank + 1}'] = "N/A"
        df_result[f'pred_{rank + 1}_prob'] = np.nan

    # Compute top-k predictions and optionally gate with other_threshold
    for i in range(len(probabilities)):
        probs_i = probabilities[i]
        top_indices = np.argsort(probs_i)[::-1]
        top1_prob = probs_i[top_indices[0]]

        if other_threshold is not None and top1_prob < other_threshold:
            # Top prediction becomes "Other"
            df_result.at[df.iloc[i].name, 'pred_1'] = 'Other'
            df_result.at[df.iloc[i].name, 'pred_1_prob'] = other_threshold

            for rank in range(top_k - 1):
                rank_index = top_indices[rank]
                df_result.at[df.iloc[i].name, f'pred_{rank + 2}'] = class_names[rank_index]
                df_result.at[df.iloc[i].name, f'pred_{rank + 2}_prob'] = float(
                    probs_i[rank_index] * (1 - other_threshold))
        else:
            # Normal case: assign top-k predictions
            for rank in range(top_k):
                rank_index = top_indices[rank]
                df_result.at[df.iloc[i].name, f'pred_{rank + 1}'] = class_names[rank_index]
                df_result.at[df.iloc[i].name, f'pred_{rank + 1}_prob'] = float(probs_i[rank_index])

    if verbose:
        from collections import Counter
        print(f"Top prediction distribution: {Counter(df_result['pred_1'])}")
        print(f"Average confidence for top prediction: {df_result['pred_1_prob'].mean():.4f}")

    return df_result
