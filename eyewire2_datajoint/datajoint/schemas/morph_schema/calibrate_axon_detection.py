# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: ew2-dj2
#     language: python
#     name: ew2-dj2
# ---

# %% [markdown]
# # Calibrate axon-detection parameters from manual corrections
#
# Every manual review recorded in `AxonManual` is a human-confirmed label for that
# cell. Joined against `axon_diagnostics.csv` -- the *original* auto-detector's
# `axon_reject_reason` and gate metrics, cached before any correction touched the
# skeleton file (see `correct_axons_interactive.py`) -- each review becomes one of:
#
# - **false negative**: detector rejected it, human says it has an axon -> a gate
#   was too *strict*.
# - **false positive**: detector accepted it, human removed the axon -> a gate was
#   too *lenient*.
# - **confirmed accept/reject**: human agreed with the detector -> this is exactly
#   the population any threshold change must *not* disrupt.
#
# `detect_axon()` (see `utils/postprocess.py`) evaluates gates in sequence and only
# records a metric for a candidate once it reaches that gate -- a candidate rejected
# at `'AIS gate'` never has a `axon_cone_crowding` value, for instance. So the two
# calibration directions use different, but equally clean, comparisons:
#
# - **Loosen** a gate (rescue false negatives): compare false-negative metric values
#   against confirmed/background cells that were correctly rejected *at that same
#   gate* (they reached it and failed it, so the metric is populated for both sides).
# - **Tighten** a gate (exclude false positives): compare false-positive metric
#   values against confirmed/background accepted axons (both passed *every* gate, so
#   every metric is populated for both sides).
#
# Both comparisons reduce to the same question: what threshold on this one metric
# best separates a "good" population (keep passing/keep failing) from a "bad" one
# (should flip)? `best_threshold()` below answers that directly from the data
# instead of guessing.

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import *
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import CONFIG, setup

# %%
morph_schema = setup(create_tables=False)
PK = SkelFinal.heading.primary_key

# %% [markdown]
# ## 1) Build the labeled dataset
#
# `manual` = one row per reviewed cell (`manual_has_axon` aggregated across
# `axon_idx`: a cell counts as "has axon" if *any* axon row is set). `diag` is read
# straight from the CSV cache -- NOT re-computed live -- because re-running
# `axon_diagnostics()` after a correction (or after any later `rerun_axon_detection`
# call) can overwrite the very metrics we need; the cache is the frozen "what did
# the detector originally think" snapshot.

# %%
manual = pd.DataFrame(SkelFinal().AxonManual().fetch(as_dict=True))
manual = manual.groupby(PK, as_index=False)['manual_has_axon'].max()

# detect_axon() can evaluate multiple candidate subtrees per cell; when it does, a few
# metrics (e.g. ais_dist_um) are stored as a *list* rather than a scalar, which lands in
# the CSV cache as a stringified list like "[12.3, 45.6]" and forces that whole column
# to dtype=object. Coerce back to numeric so those (rare) rows become NaN -- dropped
# like any other missing value -- instead of a str/float mix that blows up later
# comparisons (used below on both the frozen `diag` snapshot and any live
# axon_diagnostics() call, since both round-trip through the same CSV cache).
_NUMERIC_DIAG_COLS = [
    'field_diameter_um', 'field_n_points', 'ais_dist_um', 'ais_dz_um',
    'axon_cone_crowding', 'n_dend_in_cone', 'n_dend_total',
    'axon_n_deep_nodes', 'axon_main_path_frac',
    'n_candidates_pre_ais_gate', 'n_candidates_post_ais_gate',
]


def coerce_numeric_diag_cols(df):
    for col in _NUMERIC_DIAG_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


diag_cache_path = SkelFinal._axon_diagnostics_csv
diag = coerce_numeric_diag_cols(pd.read_csv(diag_cache_path))

merged = manual.merge(diag, on=PK, how='inner')
print(f"{len(manual)} reviewed cell(s), {len(merged)} with a cached diagnostics row "
      f"({len(manual) - len(merged)} reviewed cell(s) have no cached diagnostics -- "
      f"run axon_diagnostics() on them if you want them included)")

merged['detector_had_axon'] = merged['detected_axon_status'] == 'Axon found'

false_negatives = merged[(merged['manual_has_axon'] == 1) & (~merged['detector_had_axon'])]
false_positives = merged[(merged['manual_has_axon'] == 0) & (merged['detector_had_axon'])]
confirmed_accept = merged[(merged['manual_has_axon'] == 1) & (merged['detector_had_axon'])]
confirmed_reject = merged[(merged['manual_has_axon'] == 0) & (~merged['detector_had_axon'])]

print(f"{len(false_negatives)} false negative(s), {len(false_positives)} false positive(s), "
      f"{len(confirmed_accept)} confirmed accept(s), {len(confirmed_reject)} confirmed reject(s)")
false_negatives['axon_reject_reason'].value_counts()

# %% [markdown]
# ## 2) Background population
#
# The confirmed-accept/reject counts above are only what's been reviewed so far,
# which may be small. Pad them out with a random sample of *unreviewed* cells whose
# `post_has_axon` already matches expectation (RGC-with-axon, any-cellclass-without-
# axon) -- these are the detector's presumed-correct calls that any threshold change
# must keep correct. Cached the same way as in `correct_axons_interactive.py`, so
# re-running this notebook doesn't reload skeletons that are already in the cache.

# %%
BACKGROUND_SAMPLE_N = 300

REVIEWED = dj.U(*PK) & SkelFinal.AxonManual()
RGC_CELLS = pd.DataFrame(dict(cell=(SpreadsheetCell & "cellclass='RGC'").to_arrays('cell')))


def _sample_diagnostics(pool, n, seed=0):
    keys = pool.fetch('KEY')
    if len(keys) > n:
        keys = list(np.random.default_rng(seed).choice(keys, size=n, replace=False))
    return coerce_numeric_diag_cols(SkelFinal().axon_diagnostics(restriction=keys))


bg_accept_pool = (SkelFinal & "post_has_axon=1" & RGC_CELLS) - REVIEWED
bg_reject_pool = (SkelFinal & "post_has_axon=0") - REVIEWED

bg_accept = _sample_diagnostics(bg_accept_pool, BACKGROUND_SAMPLE_N)
bg_reject = _sample_diagnostics(bg_reject_pool, BACKGROUND_SAMPLE_N)
print(f"background: {len(bg_accept)} accepted, {len(bg_reject)} rejected (unreviewed)")

good_accept = pd.concat([confirmed_accept, bg_accept], ignore_index=True)
bad_reject = pd.concat([confirmed_reject, bg_reject], ignore_index=True)

# %% [markdown]
# ## 3) `best_threshold`: the one comparison both directions reduce to
#
# Given a "good" population (should end up passing this gate) and a "bad" one
# (should end up failing it), try both directions -- reject above `t` or reject
# below `t` -- at every candidate cut point, and return whichever minimizes
# misclassifications. No assumption about which direction the gate "should" go in
# (useful for e.g. `field_diameter_um`, which is a band, not a one-sided cutoff).

# %%
def best_threshold(good, bad):
    good = pd.Series(good).dropna().to_numpy(dtype=float)
    bad = pd.Series(bad).dropna().to_numpy(dtype=float)
    if good.size == 0 or bad.size == 0:
        return None
    candidates = np.unique(np.concatenate([good, bad]))
    best = None
    for direction in ('reject_above', 'reject_below'):
        for t in candidates:
            if direction == 'reject_above':
                bad_included, good_excluded = int((bad <= t).sum()), int((good > t).sum())
            else:
                bad_included, good_excluded = int((bad >= t).sum()), int((good < t).sum())
            score = bad_included + good_excluded
            if best is None or score < best['score']:
                best = dict(direction=direction, threshold=float(t),
                           n_good_excluded=good_excluded, n_bad_included=bad_included,
                           n_good=len(good), n_bad=len(bad), score=score)
    return best


def current_value(param_name):
    """Look up a SkelFinal class attribute by name; 'a/b' looks up both (for the
    field_diameter band, which has separate min/max parameters)."""
    if '/' in param_name:
        return tuple(getattr(SkelFinal, p, None) for p in param_name.split('/'))
    return getattr(SkelFinal, param_name, None)


def plot_metric(ax, good, bad, metric, current=None, good_label='good', bad_label='bad'):
    good, bad = pd.Series(good).dropna(), pd.Series(bad).dropna()
    bins = np.histogram_bin_edges(pd.concat([good, bad]), bins=20) if len(good) or len(bad) else 20
    ax.hist(good, bins=bins, alpha=0.6, label=f'{good_label} (n={len(good)})', color='tab:green')
    ax.hist(bad, bins=bins, alpha=0.6, label=f'{bad_label} (n={len(bad)})', color='tab:red')
    for v in np.atleast_1d(current) if current is not None else []:
        if v is not None:
            ax.axvline(v, color='k', ls='--', lw=1)
    ax.set_title(metric)
    ax.legend(fontsize=8)

# %% [markdown]
# ## 4) Loosen: which gates are rejecting real axons?
#
# For each reject reason with a numeric gate, compare false-negative values against
# confirmed/background cells rejected *at that same gate* (`bad_reject`, filtered to
# the matching `axon_reject_reason` so the metric is actually populated on both
# sides). `n_bad_included` at the suggested threshold is the real risk: it's how
# many cells we *know* were correctly rejected there that would now also pass.

# %%
LOOSEN_METRICS = {
    'not isolated': [('axon_cone_crowding', 'max_axon_cone_crowding')],
    'too shallow': [('axon_n_deep_nodes', 'min_axon_deep_nodes')],
    'too branchy': [('axon_main_path_frac', 'min_axon_main_path_frac')],
    'AIS gate': [('ais_dist_um', 'max_ais_dist_um'), ('ais_dz_um', 'max_ais_dz_um')],
    'field size': [('field_diameter_um', 'min_field_diameter_um/max_field_diameter_um')],
}

fig, axs = plt.subplots(2, 4, figsize=(18, 7))
axs = axs.ravel()
i = 0
for reason, metrics in LOOSEN_METRICS.items():
    fn_reason = false_negatives[false_negatives['axon_reject_reason'] == reason]
    bad_reason = bad_reject[bad_reject['axon_reject_reason'] == reason]
    for metric, param_name in metrics:
        current = current_value(param_name)
        result = best_threshold(fn_reason[metric], bad_reason[metric])
        print(f"[{reason:12s}] {metric:20s} current={param_name}={current}  "
              f"n_fn={len(fn_reason)}  " +
              (f"suggest {result['direction']}={result['threshold']:.3g} "
               f"(rescues {result['n_good'] - result['n_good_excluded']}/{result['n_good']} FN, "
               f"risks {result['n_bad_included']}/{result['n_bad']} known-good rejects)"
               if result else "not enough data"))
        if i < len(axs):
            plot_metric(axs[i], fn_reason[metric], bad_reason[metric], f"{reason}: {metric}",
                       current=current, good_label='false negative (should pass)',
                       bad_label='correctly rejected here')
            i += 1
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5) Tighten: which gates are letting bad axons through?
#
# Same comparison, opposite roles: false positives (should have failed) vs.
# confirmed/background accepted axons (should keep passing) -- both passed every
# gate, so all six metrics are populated on both sides regardless of which gate
# (if any) originally admitted the false positive.

# %%
TIGHTEN_METRICS = [
    ('axon_cone_crowding', 'max_axon_cone_crowding'),
    ('axon_main_path_frac', 'min_axon_main_path_frac'),
    ('axon_n_deep_nodes', 'min_axon_deep_nodes'),
    ('ais_dist_um', 'max_ais_dist_um'),
    ('ais_dz_um', 'max_ais_dz_um'),
    ('field_diameter_um', 'min_field_diameter_um/max_field_diameter_um'),
]

fig, axs = plt.subplots(2, 3, figsize=(15, 7))
axs = axs.ravel()
for ax, (metric, param_name) in zip(axs, TIGHTEN_METRICS):
    result = best_threshold(good_accept[metric], false_positives[metric])
    current = current_value(param_name)
    print(f"{metric:20s} current {param_name}={current}  n_fp={len(false_positives)}  " +
          (f"suggest {result['direction']}={result['threshold']:.3g} "
           f"(excludes {result['n_bad'] - result['n_bad_included']}/{result['n_bad']} FP, "
           f"costs {result['n_good_excluded']}/{result['n_good']} known-good accepts)"
           if result else "not enough data"))
    plot_metric(ax, good_accept[metric], false_positives[metric], metric, current=current,
               good_label='confirmed/background accept', bad_label='false positive (should fail)')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6) Validate before committing
#
# The suggestions above are univariate -- they don't account for gates interacting
# (a candidate must pass *all* of them). Before changing defaults in
# `morph_schema.py`, edit the class attributes here and dry-run detection over the
# full labeled set plus a broader sample, then check it now agrees with `manual`
# and hasn't flipped any previously-correct background cell.

# %%
# example -- edit and re-run:
# SkelFinal.max_axon_cone_crowding = 0.14

validation_keys = (pd.concat([merged, good_accept, bad_reject], ignore_index=True)[PK]
                   .drop_duplicates().to_dict('records'))

changed = SkelFinal().rerun_axon_detection(restriction=validation_keys, dry_run=True, use_manual=False)
changed_df = pd.DataFrame(changed) if changed else pd.DataFrame(columns=PK + ['old_has_axon', 'new_has_axon'])

check = merged[PK + ['manual_has_axon', 'detector_had_axon']].merge(
    changed_df[PK + ['new_has_axon']], on=PK, how='left')
check['new_has_axon'] = check['new_has_axon'].fillna(check['detector_had_axon'])
check['now_agrees_with_manual'] = check['new_has_axon'] == check['manual_has_axon'].astype(bool)

print(f"with the new parameters: {check['now_agrees_with_manual'].sum()}/{len(check)} "
      f"reviewed cells now agree with the manual label "
      f"(was {check['detector_had_axon'].eq(check['manual_has_axon'].astype(bool)).sum()}/{len(check)} before)")

flipped_background = changed_df[changed_df[PK].apply(tuple, axis=1).isin(
    set(map(tuple, pd.concat([good_accept, bad_reject])[PK].values)))]
print(f"{len(flipped_background)} previously-correct background cell(s) flipped -- inspect before committing")
flipped_background.head(20)
