import numpy as np


def project_to_2d(tree, kind=(3, 4), projection="xy"):
    """
    Return points projected onto a chosen 2D plane.

    :param tree: MorphologyTree object.
    :param kind: tuple of int, node types to include (1: soma, 2: axon, 3: basal dendrite, 4: apical dendrite).
    :param projection: str, one of ["xy", "xz", "yz", "yx", "zx", "zy"].
    :return: np.ndarray of shape (N, 2), projected dendritic points.
    """
    if projection == "xy":
        indices = [0, 1]
    elif projection == "xz":
        indices = [0, 2]
    elif projection == "yz":
        indices = [1, 2]
    elif projection == "yx":
        indices = [1, 0]
    elif projection == "zx":
        indices = [2, 0]
    elif projection == "zy":
        indices = [2, 1]
    else:
        raise ValueError(f"Projection '{projection}' is not defined.")

    G = tree.get_graph()
    dendritic_points = []

    for e in G.edges():
        if tree._nxversion >= 2:
            n1 = G.nodes[e[0]]
            n2 = G.nodes[e[1]]
        else:
            n1 = G.node[e[0]]
            n2 = G.node[e[1]]

        if n2["type"] in kind:
            dendritic_points.append([n1["pos"][indices[0]], n1["pos"][indices[1]]])
            dendritic_points.append([n2["pos"][indices[0]], n2["pos"][indices[1]]])

    return np.array(dendritic_points)
