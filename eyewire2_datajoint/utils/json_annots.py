import json

import numpy as np


def extract_layer(json, layer_type=None, layer_name=None, verbose=True):
    layers = json['layers']

    # first, find layers that match type if given
    matching_layers_type = []
    if layer_type:
        for layer in layers:
            if layer['type'] == layer_type:
                matching_layers_type.append(layer)
    else:
        matching_layers_type = layers

    # second, check name
    matching_layers = []
    if layer_name:
        for layer in matching_layers_type:
            if layer['name'] == layer_name:
                matching_layers.append(layer)
    else:
        matching_layers = matching_layers_type

    if len(matching_layers) == 1:
        return matching_layers[0]
    elif len(matching_layers) == 0:
        if verbose:
            print(f'Warning: No layers matching type {layer_type} and name {layer_name}')
        return None
    else:
        if verbose:
            print(f'Warning: returning multiple layers -- '
                  f'n={len(matching_layers)} matched type {layer_type} and name {layer_name}')
        return matching_layers


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def save_json(path, json_state):
    with open(path, 'w') as f:
        json.dump(json_state, f)


def count_layer_annotations(json_state, keyword):
    """Count annotations in layers whose name contains keyword (case-insensitive, apostrophe-agnostic).
    Returns -1 if no matching layer exists, 0 if the layer exists but is empty."""
    kw = keyword.lower().replace("'", "")
    matching = [l for l in json_state.get('layers', [])
                if l.get('type') == 'annotation'
                and kw in l.get('name', '').lower().replace("'", "")]
    if not matching:
        return -1
    return sum(len(l.get('annotations', [])) for l in matching)


def cell_in_json(json_state, cell_id):
    """Return True if cell_id (as string) appears in a segmentation layer's segments list."""
    cell_id_str = str(cell_id)
    for layer in json_state.get('layers', []):
        if layer.get('type') == 'segmentation':
            if cell_id_str in layer.get('segments', []):
                return True
    return False


def transform_annotation_coords_to_microns(ann_layer_json):
    if 'source' not in ann_layer_json or 'transform' not in ann_layer_json['source']:
        raise ValueError(f'Annotation layer json missing source transform field: {ann_layer_json}')

    out_transform_dict = ann_layer_json['source']['transform']['outputDimensions']

    x, y, z = out_transform_dict['x'][0], out_transform_dict['y'][0], out_transform_dict['z'][0]
    dim = np.unique(np.array([out_transform_dict['x'][1], out_transform_dict['y'][1], out_transform_dict['z'][1]]))

    assert len(dim) == 1 and dim[
        0] == 'm', f'Unexpected output dimensions {dim} in source transform dict {out_transform_dict} from layer json'
    assert len(ann_layer_json['source'][
                   'transform'].keys()) == 1, f'Annotation layer has unexpected source transform field --- probably needs additional conversion step (not yet implemented)? {ann_layer_json['source']['transform']}'

    anns_transformed = []
    for ann in ann_layer_json['annotations']:
        if ann['type'] == 'point':
            anns_transformed.append(np.array(ann['point']) * np.array([x, y, z]))
        else:
            print(f'WARNING: Unsupported annotation type {ann}')

    return np.array(anns_transformed) * 1_000_000  # convert m to um


