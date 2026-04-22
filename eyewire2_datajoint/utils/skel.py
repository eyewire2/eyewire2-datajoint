import numpy as np
from pywarper.warpers import segment_lengths
from skeliner import Skeleton


def get_skel_center(
        center : str | tuple[float, float] | None,
        skel: Skeleton,
        density: np.ndarray | None = None,
        nodes: np.ndarray | None = None,
) -> tuple[float, float]:

    if density is None or nodes is None:
        density, nodes = segment_lengths(skel)

    if isinstance(center, str):
        if center == "soma":
            center = [skel.soma.center[0], skel.soma.center[1]]
        elif center == "tree":
            # get weighted center of mass of xy positions
            mask = skel.ntype==3
            total_mass = density[mask].sum()
            if total_mass == 0:
                center = (0.0, 0.0)
            else:
                x_cm = (nodes[mask, 0] * density[mask]).sum() / total_mass
                y_cm = (nodes[mask, 1] * density[mask]).sum() / total_mass
                center = (x_cm, y_cm)
        else:
            raise ValueError("center string must be one of {'soma','tree'}")
    elif center is None:
        center = (0.0, 0.0)
    else:
        center = (float(center[0]), float(center[1]))

    return center