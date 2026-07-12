import numpy as np


def get_or_create_classifier_id(classifier_table, classifier_name):
    ids, names = classifier_table().fetch('classifier_id', 'classifier_name')
    if classifier_name in names:
        return int(ids[np.argmax(names == classifier_name)])
    return int(ids.max()) + 1 if len(ids) else 1


def filter_valid_cells(df_labels, cell_table, ds):
    valid_cells = set((cell_table() & f"ds={ds}").fetch('cell'))
    return df_labels[df_labels.index.isin(valid_cells)]


def write_predictions(classifier_table, label_table, classifier_name, valid_cellclass, df_labels):
    classifier_id = get_or_create_classifier_id(classifier_table, classifier_name)
    (classifier_table() & {'classifier_id': classifier_id}).delete()
    classifier_table().add1(
        classifier_name=classifier_name, classifier_id=classifier_id, valid_cellclass=valid_cellclass)
    df_labels = df_labels.assign(classifier_id=classifier_id)
    label_table().insert(df_labels, allow_direct_insert=True, skip_duplicates=True)
    return classifier_id
