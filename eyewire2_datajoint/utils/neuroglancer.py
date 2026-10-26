import copy

import matplotlib.colors as mcolors
from matplotlib import pyplot as plt


def add_layer(ids, layer_name, colormap, data_template, visible=True, hidden_ids=None):
    layer = copy.deepcopy(data_template['layers'][1])

    # Segment IDs are ~18-digit uint64s; JSON numbers get parsed as JS floats
    # (max safe integer 2**53), silently rounding them. Neuroglancer expects
    # segment IDs as strings, so stringify before they ever hit the JSON state.
    ids = [str(i) for i in ids]
    hidden_ids = [str(i) for i in hidden_ids] if hidden_ids else None

    # The viewer uses `segments` for visible and `hiddenSegments` for hidden
    layer['segments'] = ids
    if hidden_ids:
        layer['hiddenSegments'] = hidden_ids

    # Colors for all ids (visible + hidden)
    all_ids = ids + (hidden_ids or [])
    cmap = plt.get_cmap(colormap)
    colors = [
        mcolors.to_hex(cmap((i + len(all_ids) // 2) / max(1, len(all_ids) * 2)))
        for i in range(len(all_ids))
    ]
    layer['segmentColors'] = dict(zip(all_ids, colors))

    layer['name'] = layer_name
    layer['visible'] = visible
    data_template['layers'].append(layer)


def spawn_link(client, ids, names, colors, visibles, hidden_ids=None,
               state_id=6316591763947520):
    # https://spelunker.cave-explorer.org/#!middleauth+https://global.daf-apis.com/nglstate/api/v1/4586014606098432

    data_template = client.state.get_state_json(state_id)

    for i, (color, id_list, name, visible) in enumerate(zip(colors, ids, names, visibles)):
        h_ids = hidden_ids[i] if hidden_ids is not None else None
        add_layer(id_list, name, color, data_template, visible=visible, hidden_ids=h_ids)

    link_template = "https://spelunker.cave-explorer.org/#!middleauth+https://global.daf-apis.com/nglstate/api/v1/"
    new_id = client.state.upload_state_json(data_template)
    new_link = f'{link_template}{new_id}'

    return new_link


    
def show_layers(data):

    """
    Print the available layers in a state dictionary.

    Parameters
    ----------
    data : dict
        Dictionary containing a 'layers' key with layer information.

    Returns
    -------
    nb_layers : int
        Number of layers found in the state.
    """

    
    nb_layers = len(data['layers'])
    for layer in range(nb_layers):
        name =  data['layers'][layer]['name']
        print(f'layer {layer} :{name}')

    return nb_layers
