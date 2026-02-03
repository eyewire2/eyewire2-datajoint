import numpy as np


def get_bounds(ew):
    ew = int(ew)
    if ew == 2:
        bounds = (0, 1200, 0, 1200, 0, 2064.*40./1000.)  # 81919 * 16 / 1000 for x and y but effectively ~1200
    elif ew == 1:
        bounds = (0, 300, 0, 350, 0, np.inf)
    else:
        raise ValueError("ew must be either 1 or 2")
    return bounds