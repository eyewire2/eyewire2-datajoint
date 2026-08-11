import numpy as np


def polygon_centroid(hull_points):
    """
    Compute the centroid of a convex hull polygon.
    hull_points: numpy array of shape (N, 2), vertices in order (CW or CCW)
    """
    x = hull_points[:, 0]
    y = hull_points[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * np.abs(np.sum(cross))
    cx = np.sum((x + np.roll(x, -1)) * cross) / (6 * area)
    cy = np.sum((y + np.roll(y, -1)) * cross) / (6 * area)
    return np.array([cx, cy])
