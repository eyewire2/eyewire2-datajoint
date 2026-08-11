import logging

import numpy as np

logger = logging.getLogger(__name__)


def get_or_create_classifier_id(classifier_table, classifier_name):
    ids, names = classifier_table().fetch('classifier_id', 'classifier_name')
    if classifier_name in names:
        classifier_id = int(ids[np.argmax(names == classifier_name)])
        logger.debug(f"Reusing existing classifier_id={classifier_id} for {classifier_name!r}")
        return classifier_id
    classifier_id = int(ids.max()) + 1 if len(ids) else 1
    logger.debug(f"Assigning new classifier_id={classifier_id} for {classifier_name!r}")
    return classifier_id


def filter_valid_cells(df_labels, cell_table, ds):
    valid_cells = set((cell_table() & f"ds={ds}").fetch('cell'))
    filtered = df_labels[df_labels.index.isin(valid_cells)]
    dropped = len(df_labels) - len(filtered)
    if dropped:
        logger.info(f"Dropped {dropped} predictions for cells not present in Cell (ds={ds})")
    return filtered


def write_predictions(classifier_table, label_table, classifier_name, valid_cellclass, df_labels):
    classifier_id = get_or_create_classifier_id(classifier_table, classifier_name)
    logger.info(f"Writing {len(df_labels)} predictions under classifier_id={classifier_id} ({classifier_name})")
    (classifier_table() & {'classifier_id': classifier_id}).delete(prompt=False)
    classifier_table().add1(
        classifier_name=classifier_name, classifier_id=classifier_id, valid_cellclass=valid_cellclass)
    df_labels = df_labels.assign(classifier_id=classifier_id)
    label_table().insert(df_labels, allow_direct_insert=True, skip_duplicates=True)
    return classifier_id
