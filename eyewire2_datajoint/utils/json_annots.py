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


def cell_in_json(json_state, cell_id, chunkedgraph=None):
    """Return True if cell_id (as string) appears in a segmentation layer's segments list.

    If `chunkedgraph` (a caveclient chunkedgraph client) is given and there is no exact match,
    segments in the state that are outdated root ids are resolved to their latest roots, and
    True is returned if cell_id is among them (state saved before the cell was edited).
    """
    try:
        cell_id_int = int(cell_id)
    except (TypeError, ValueError):  # missing / NaN / non-numeric cell id can't be in any state
        return False
    cell_id_str = str(cell_id_int)
    segments = [s for layer in json_state.get('layers', []) if layer.get('type') == 'segmentation'
                for s in layer.get('segments', [])]
    if cell_id_str in segments:
        return True

    if chunkedgraph is None:
        return False

    # hidden segments are stored as '!<id>'; ignore them
    seg_ids = np.array([int(s) for s in segments if str(s).isdigit()], dtype=np.uint64)
    if len(seg_ids) == 0:
        return False
    outdated = seg_ids[~np.asarray(chunkedgraph.is_latest_roots(seg_ids))]
    for s in outdated:
        try:
            latest = chunkedgraph.get_latest_roots(int(s))
        except ValueError:
            # ids that are not valid root ids have no timestamps (caveclient fails on an empty min); skip them
            continue
        if cell_id_int in {int(r) for r in latest}:
            return True
    return False


# Defaults taken from the stroeh_mouse_retina neuroglancer states (voxel size in m).
# Annotation points are stored in the layer's inputDimensions (4 nm xy) when it has them,
# otherwise in the global/output dimensions (16 nm xy).
DEFAULT_OUTPUT_DIMENSIONS = {'x': [1.6e-8, 'm'], 'y': [1.6e-8, 'm'], 'z': [4e-8, 'm']}
DEFAULT_INPUT_DIMENSIONS = {'0': [4e-9, 'm'], '1': [4e-9, 'm'], '2': [4e-8, 'm']}


def transform_annotation_coords_to_microns(ann_layer_json, default_dimensions=None):
    """Convert point annotations of a layer to microns.

    Points are scaled by the layer's source transform inputDimensions if present, else by its
    outputDimensions. If the layer has no usable transform at all, `default_dimensions`
    (default: DEFAULT_OUTPUT_DIMENSIONS) is used.
    """
    transform = ann_layer_json.get('source', {})
    transform = transform.get('transform', {}) if isinstance(transform, dict) else {}

    unexpected = set(transform) - {'outputDimensions', 'inputDimensions'}
    assert not unexpected, (f'Annotation layer has unexpected source transform fields {unexpected} --- '
                            f'probably needs additional conversion step (not yet implemented)? {transform}')

    if 'inputDimensions' in transform:
        dims = transform['inputDimensions']
        keys = ['0', '1', '2']
    else:
        dims = transform.get('outputDimensions', default_dimensions or DEFAULT_OUTPUT_DIMENSIONS)
        keys = ['x', 'y', 'z']

    x, y, z = (dims[k][0] for k in keys)
    dim = {dims[k][1] for k in keys}
    assert dim == {'m'}, f'Unexpected dimensions {dim} in source transform dict {dims} from layer json'

    anns_transformed = []
    for ann in ann_layer_json['annotations']:
        if ann['type'] == 'point':
            anns_transformed.append(np.array(ann['point']) * np.array([x, y, z]))
        else:
            print(f'WARNING: Unsupported annotation type {ann}')

    return np.array(anns_transformed) * 1_000_000  # convert m to um


