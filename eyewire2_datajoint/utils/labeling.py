"""
Cellclass/celltype consensus labeling: combine a human spreadsheet label with a
classifier's prediction(s) into a single `*_final` label per cell, using the same
four-way decision scheme for both:

| Decision      | Cell class rule                                              | Cell type rule                                                          |
|----------------|--------------------------------------------------------------|--------------------------------------------------------------------------|
| both_strong    | Human label matches class c AND p_c > 0.75                   | Human label matches classifier top-1 AND p_1 > 0.75                    |
| both_weak      | Human label matches class c AND 0.25 <= p_c <= 0.75           | Human label appears in top-3 with prob >= 0.1, but not both_strong      |
| classifier     | No human class label AND p_c > 0.75 for some class c          | No human type label AND p_1 > 0.75                                      |
| conflict       | Human label for class c but p_c < 0.25                        | Human label not in top-3 at prob >= 0.1                                 |
| no_ribbons     | Consensus class was BC but ribbon_ipl_count <= 35             | --                                                                        |

Ported from eyewire2_morphological_clustering/utils/labeling.py (the original
notebook-only implementation) so this pipeline's scripts stay self-contained.
"""

import pandas as pd


def add_class_consensus_label(df, check_ribbons=True, ribbon_IPL_count_min=35):
    """Add `cellclass_final`, `cellclass_final_decision`, `valid_cellclass_final` to
    `df` in place, from `cellclass_{AC,RGC,BC}_prob`, `cellclass`, `valid_status`,
    `valid_cellclass`, and (for the BC ribbon check) `ribbon_ipl_count`."""
    is_AC_pred_high_conf  = (df['cellclass_AC_prob']  > 0.75) & df.valid_status
    is_RGC_pred_high_conf = (df['cellclass_RGC_prob'] > 0.75) & df.valid_status
    is_BC_pred_high_conf  = (df['cellclass_BC_prob']  > 0.75) & df.valid_status

    is_AC_label  = (df['cellclass'] == 'AC')  & df.valid_status & df.valid_cellclass
    is_RGC_label = (df['cellclass'] == 'RGC') & df.valid_status & df.valid_cellclass
    is_BC_label  = (df['cellclass'] == 'BC')  & df.valid_status & df.valid_cellclass

    has_any_cellclass_label = df.valid_status & df.valid_cellclass

    CLASS_PROB_MIN = 0.25
    AC_classifier_supports  = df['cellclass_AC_prob']  >= CLASS_PROB_MIN
    RGC_classifier_supports = df['cellclass_RGC_prob'] >= CLASS_PROB_MIN
    BC_classifier_supports  = df['cellclass_BC_prob']  >= CLASS_PROB_MIN

    df['cellclass_final']          = pd.NA
    df['cellclass_final_decision'] = pd.NA   # 'both_strong' | 'both_weak' | 'classifier' | 'conflict' | 'no_ribbons'
    df['valid_cellclass_final']    = False

    for cls, pred_high_conf, label, classifier_supports in [
        ('AC',  is_AC_pred_high_conf,  is_AC_label,  AC_classifier_supports),
        ('RGC', is_RGC_pred_high_conf, is_RGC_label, RGC_classifier_supports),
        ('BC',  is_BC_pred_high_conf,  is_BC_label,  BC_classifier_supports),
    ]:
        both_strong = label & pred_high_conf
        df.loc[both_strong, 'cellclass_final']          = cls
        df.loc[both_strong, 'cellclass_final_decision'] = 'both_strong'
        df.loc[both_strong, 'valid_cellclass_final']    = True

        both_weak = label & classifier_supports & ~pred_high_conf
        df.loc[both_weak, 'cellclass_final']          = cls
        df.loc[both_weak, 'cellclass_final_decision'] = 'both_weak'
        df.loc[both_weak, 'valid_cellclass_final']    = True

        classifier_only = pred_high_conf & ~has_any_cellclass_label
        df.loc[classifier_only, 'cellclass_final']          = cls
        df.loc[classifier_only, 'cellclass_final_decision'] = 'classifier'
        df.loc[classifier_only, 'valid_cellclass_final']    = True

        conflict = label & ~classifier_supports
        df.loc[conflict, 'cellclass_final_decision'] = 'conflict'
        # cellclass_final stays NA, valid stays False

    if check_ribbons:
        # Post-hoc ribbon check: any cell whose consensus call ended up as BC must have
        # ribbon_IPL_count > ribbon_IPL_count_min, otherwise invalidate the consensus.
        bc_no_ribbons = (df['cellclass_final'] == 'BC') & ~(df['ribbon_IPL_count'] > ribbon_IPL_count_min)
        df.loc[bc_no_ribbons, 'cellclass_final']          = pd.NA
        df.loc[bc_no_ribbons, 'cellclass_final_decision'] = 'no_ribbons'
        df.loc[bc_no_ribbons, 'valid_cellclass_final']    = False


def add_type_consensus_label(df):
    """Add `celltype_final`, `celltype_final_decision`, `valid_celltype_final` to
    `df` in place, from `celltype_pred{,2,3}[_prob]`, `celltype`, and `valid_status`/
    `valid_celltype`."""
    has_type_pred_high_conf = (df['celltype_pred_prob'] > 0.75) & df.valid_status
    has_type_label = df.valid_status & df.valid_celltype

    TOP1_PROB_MIN = 0.75
    classifier_strongly_supports_label = (
        (df['celltype_pred'] == df['celltype']) & (df['celltype_pred_prob'] > TOP1_PROB_MIN)
    )

    TOP_K_PROB_MIN = 0.1
    classifier_supports_label = (
        ((df['celltype_pred']  == df['celltype']) & (df['celltype_pred_prob']  >= TOP_K_PROB_MIN)) |
        ((df['celltype_pred2'] == df['celltype']) & (df['celltype_pred2_prob'] >= TOP_K_PROB_MIN)) |
        ((df['celltype_pred3'] == df['celltype']) & (df['celltype_pred3_prob'] >= TOP_K_PROB_MIN))
    )

    df['celltype_final']          = pd.NA
    df['celltype_final_decision'] = pd.NA   # 'both_strong' | 'both_weak' | 'classifier' | 'conflict'
    df['valid_celltype_final']    = False

    both_strong = has_type_label & classifier_strongly_supports_label
    df.loc[both_strong, 'celltype_final']          = df.loc[both_strong, 'celltype']
    df.loc[both_strong, 'celltype_final_decision'] = 'both_strong'
    df.loc[both_strong, 'valid_celltype_final']    = True

    both_weak = has_type_label & classifier_supports_label & ~classifier_strongly_supports_label
    df.loc[both_weak, 'celltype_final']          = df.loc[both_weak, 'celltype']
    df.loc[both_weak, 'celltype_final_decision'] = 'both_weak'
    df.loc[both_weak, 'valid_celltype_final']    = True

    classifier_only = has_type_pred_high_conf & ~has_type_label
    df.loc[classifier_only, 'celltype_final']          = df.loc[classifier_only, 'celltype_pred']
    df.loc[classifier_only, 'celltype_final_decision'] = 'classifier'
    df.loc[classifier_only, 'valid_celltype_final']    = True

    conflict = has_type_label & ~classifier_supports_label
    df.loc[conflict, 'celltype_final_decision'] = 'conflict'
    # celltype_final stays NA, valid_celltype_final stays False
