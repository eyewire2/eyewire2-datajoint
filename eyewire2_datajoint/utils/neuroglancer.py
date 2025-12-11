import copy

import matplotlib.colors as mcolors
from matplotlib import pyplot as plt


def add_layer(ids, layer_name, colormap, data_template, visible=True):
    layer = copy.deepcopy(data_template['layers'][1])

    # The viewer uses `segments` for visible and `hiddenSegments` for hidden
    layer['segments'] = ids

    # Colors for **all** ids, even hidden ones
    cmap = plt.get_cmap(colormap)
    colors = [
        mcolors.to_hex(cmap((i + len(ids)) / max(1, len(ids) * 2)))
        for i in range(len(ids))
    ]
    layer['segmentColors'] = dict(zip(ids, colors))

    layer['name'] = layer_name
    layer['visible'] = visible
    data_template['layers'].append(layer)


def spawn_link(client, ids, names, colors, visibles, state_id=6631492699553792):
    # https://spelunker.cave-explorer.org/#!middleauth+https://global.daf-apis.com/nglstate/api/v1/6631492699553792

    data_template = client.state.get_state_json(state_id)

    for color, id_list, name, visible in zip(colors, ids, names, visibles):
        add_layer(id_list, name, color, data_template, visible=visible)

    link_template = "https://spelunker.cave-explorer.org/#!middleauth+https://global.daf-apis.com/nglstate/api/v1/"
    new_id = client.state.upload_state_json(data_template)
    new_link = f'{link_template}{new_id}'

    return new_link
