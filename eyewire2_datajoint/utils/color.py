import numpy as np
from matplotlib import colors as mcolors
from matplotlib.pyplot import colormaps


def build_pair_colors(entries, target_soma_xy=None,
                      partner_soma_xys=None, groups=None):
    """
    Assign a colour to each entry, either by group or by angular direction.

    **Grouped mode** (``groups is not None``):  Partners sharing a group
    name receive a common colour from the ``tab10`` qualitative palette.

    **Angle mode** (default):  Each partner is coloured by the XY angle
    from ``target_soma_xy`` to its soma, using a cyclic HSV colormap.

    Parameters
    ----------
    entries : list[dict]
        As returned by :meth:`_collect_entries`.
    target_soma_xy : array-like, shape (2,) | None
        Required for angle mode.
    partner_soma_xys : array-like, shape (N, 2) | None
        Required for angle mode.
    groups : dict[int, str] | None
        Optional mapping of partner cell IDs to group names.

    Returns
    -------
    entry_rgba : list[tuple]
        One RGBA colour per entry (same order as *entries*).
    entry_hex : list[str]
        One hex colour string per entry.
    grouped : dict[str, list[dict]] | None
        Group-name → entries mapping (only when *groups* is given).
    group_hex : dict[str, str] | None
        Group-name → hex colour mapping (only when *groups* is given).
    """
    if groups is not None:
        # -- Grouped mode: one colour per group --------------------
        grouped: dict[str, list[dict]] = {}
        for entry in entries:
            gname = groups.get(entry["partner"], "other")
            grouped.setdefault(gname, []).append(entry)

        group_names = list(grouped.keys())
        cmap = colormaps.get_cmap("tab10")
        group_rgba = {
            name: cmap(i % cmap.N)
            for i, name in enumerate(group_names)
        }
        group_hex = {
            name: mcolors.to_hex(c)
            for name, c in group_rgba.items()
        }

        # Per-entry colours (preserving original order)
        partner_to_group = {
            e["partner"]: gname
            for gname, g_entries in grouped.items()
            for e in g_entries
        }
        entry_rgba = [group_rgba[partner_to_group[e["partner"]]] for e in entries]
        entry_hex = [group_hex[partner_to_group[e["partner"]]] for e in entries]

        return entry_rgba, entry_hex, grouped, group_hex

    # -- Angle-based colouring (default) ---------------------------
    if target_soma_xy is None or partner_soma_xys is None:
        raise ValueError(
            "target_soma_xy and partner_soma_xys are required "
            "when groups is None (angle-based colouring)."
        )
    entry_rgba, entry_hex, _ = angle_colors(target_soma_xy, partner_soma_xys)
    return entry_rgba, entry_hex, None, None


def angle_colors(target_soma_xy, partner_soma_xys, cmap_name="hsv"):
    """
    Map each partner to a colour based on its XY angle w.r.t. the target soma.

    Parameters
    ----------
    target_soma_xy : array-like, shape (2,)
        XY position of the target cell's soma (any unit, must match partners).
    partner_soma_xys : array-like, shape (N, 2)
        XY positions of partner somas.
    cmap_name : str
        Name of a cyclic matplotlib colormap (default ``"hsv"``).

    Returns
    -------
    rgba_colors : list[tuple]
        RGBA tuples (one per partner).
    hex_colors : list[str]
        Hex colour strings (one per partner).
    angles_deg : np.ndarray
        Angles in degrees [0, 360) (one per partner).
    """
    target = np.asarray(target_soma_xy, dtype=float)
    partners = np.atleast_2d(partner_soma_xys).astype(float)
    dx = partners[:, 0] - target[0]
    dy = partners[:, 1] - target[1]
    angles = np.arctan2(dy, dx)          # radians, range [-π, π]
    angles_01 = (angles + np.pi) / (2 * np.pi)  # → [0, 1)

    cmap = colormaps.get_cmap(cmap_name)
    rgba_colors = [cmap(a) for a in angles_01]
    hex_colors = [mcolors.to_hex(c) for c in rgba_colors]
    angles_deg = np.degrees(angles) % 360
    return rgba_colors, hex_colors, angles_deg
