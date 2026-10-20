# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # IPL layer grids in neuroglancer
#
# Builds a neuroglancer link with one line-annotation layer per IPL layer
# (`0, 1, ..., 9, X, Y, Z`, see `eyewire2_datajoint/datajoint/tables/layer_name.py`),
# each drawn as an xy grid sheet at the layer's center depth, coloured with
# viridis (one colour per layer).
#
# The grids are generated in *flattened* space (where a layer is a plane of
# constant z) and unwarped to raw coordinates with `pywarper.unwarper.unwarp_nodes`
# using the global map written by `fit_SAC_surface.py`. Grid lines are clipped to
# the data volume in raw space, so they end exactly at the volume edge instead of
# running off it.
#
# Usage:
#     uv run eyewire2_datajoint/scripts/0_fit_sac_surface/make_layer_grid_link.py --config eyewire2_datajoint/scripts/0_fit_sac_surface/fit_SAC_surface_ew2.yaml
#     ... --grid-spacing 100 --global-map path/to/global_map_j1_a16.npz
#     ... --out-json state.json     # write the neuroglancer state instead of uploading it

# %%
import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex
from pywarper.unwarper import unwarp_nodes
from scipy.spatial import Delaunay

from eyewire2_datajoint.datajoint.tables.layer_name import LAYER_CENTERS, LAYER_NAMES
from eyewire2_datajoint.utils.io import load_config

# Same neuroglancer link convention as skel_final_cal.py / contact_area.py.
NG_LINK_PREFIX = (
    "https://spelunker.cave-explorer.org/#!"
    "middleauth+https://global.daf-apis.com/nglstate/api/v1/"
)
DEFAULT_NG_STATE_ID = 5958481914888192
DEFAULT_DATASTACK = "stroeh_mouse_retina"
DEFAULT_VOXEL_SIZE_NM = (16, 16, 40)


# %%
def local_annotation_source(voxel_size_m):
    """`local://annotations` source whose points are in raw voxel coordinates."""
    return {
        "url": "local://annotations",
        "transform": {"outputDimensions": {
            "x": [float(voxel_size_m[0]), "m"],
            "y": [float(voxel_size_m[1]), "m"],
            "z": [float(voxel_size_m[2]), "m"],
        }},
    }


def flattened_extent(global_map, pad_frac=0.05):
    """(xmin, xmax, ymin, ymax) of the flattened-space region the map covers, padded a bit
    so the grid still reaches the (unwarped) data-volume edges; surplus is clipped later."""
    xy = np.vstack([np.asarray(global_map["mapped_on"])[:, :2],
                    np.asarray(global_map["mapped_off"])[:, :2]])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    pad = pad_frac * (hi - lo)
    return lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1]


def grid_polylines(extent, spacing, sample_step):
    """Polylines (each (n, 2) in flattened xy) for a grid with lines every `spacing`
    along x and y, sampled every `sample_step` along the line. Lines sit on multiples of
    `spacing`, so grids of different datasets/layers line up."""
    xmin, xmax, ymin, ymax = extent
    xs = np.arange(np.ceil(xmin / spacing) * spacing, xmax, spacing)
    ys = np.arange(np.ceil(ymin / spacing) * spacing, ymax, spacing)
    t_y = np.linspace(ymin, ymax, max(2, int(np.ceil((ymax - ymin) / sample_step)) + 1))
    t_x = np.linspace(xmin, xmax, max(2, int(np.ceil((xmax - xmin) / sample_step)) + 1))
    lines = [np.column_stack([np.full_like(t_y, x), t_y]) for x in xs]
    lines += [np.column_stack([t_x, np.full_like(t_x, y)]) for y in ys]
    return lines


def clip_polyline_to_box(pts, lo, hi):
    """Clip a 3D polyline to the axis-aligned box [lo, hi]. Segments crossing the box
    boundary are cut exactly at the boundary (Liang-Barsky), so lines end flush with the
    volume edge. Returns a list of sub-polylines, each (m, 3) with m >= 2."""
    pieces, cur = [], []
    for a, b in zip(pts[:-1], pts[1:]):
        if not (np.isfinite(a).all() and np.isfinite(b).all()):  # unwarp found no neighbours
            if len(cur) >= 2:
                pieces.append(np.array(cur))
            cur = []
            continue
        d = b - a
        t0, t1 = 0.0, 1.0
        for k in range(3):
            if abs(d[k]) < 1e-12:
                if a[k] < lo[k] or a[k] > hi[k]:
                    t0, t1 = 1.0, 0.0  # parallel to the slab and outside it
                    break
            else:
                ta, tb = (lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]
                t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 > t1:  # segment fully outside the box
            if len(cur) >= 2:
                pieces.append(np.array(cur))
            cur = []
            continue
        p0, p1 = a + t0 * d, a + t1 * d
        if cur and np.allclose(cur[-1], p0):
            cur.append(p1)
        else:
            if len(cur) >= 2:
                pieces.append(np.array(cur))
            cur = [p0, p1]
        if t1 < 1.0:  # left the box inside this segment: close the piece
            pieces.append(np.array(cur))
            cur = []
    if len(cur) >= 2:
        pieces.append(np.array(cur))
    return pieces


def split_at_jumps(pts, factor=3.0):
    """Split a polyline wherever a segment is much longer than the line's typical one
    (an unwarp outlier or a fold in the map). A lone outlier point leaves two long
    segments around it and so ends up as an isolated point that is dropped."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    finite = seg[np.isfinite(seg)]
    if not len(finite):
        return []
    cut = np.where(~np.isfinite(seg) | (seg > factor * max(np.median(finite), 1e-9)))[0]
    return [piece for piece in np.split(pts, cut + 1) if len(piece) >= 2]


def simplify_polyline(pts, tol):
    """Ramer-Douglas-Peucker: drop points closer than `tol` to the chord (endpoints kept)."""
    if tol <= 0 or len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        chord = pts[j] - pts[i]
        rel = pts[i + 1:j] - pts[i]
        n2 = max(chord @ chord, 1e-12)
        t = np.clip(rel @ chord / n2, 0, 1)
        dist = np.linalg.norm(rel - t[:, None] * chord, axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return pts[keep]


def polyline_to_line_annotations(pts_um, voxel_size_nm):
    """Consecutive-point `line` annotations (raw voxel coords) for a polyline in µm."""
    vox = pts_um / (np.asarray(voxel_size_nm, dtype=float) * 1e-3)
    return [{"pointA": vox[i].tolist(), "pointB": vox[i + 1].tolist(), "type": "line", "id": ""}
            for i in range(len(vox) - 1)]


def build_layer_annotations(global_map, layer_z, spacing, sample_step, clip_lo, clip_hi,
                            voxel_size_nm, extent=None, simplify_tol=1.0, info=None):
    """Line annotations for the grid sheet of every layer in `layer_z` (flattened z, µm).
    If `info` is a dict it receives `raw_lo`/`raw_hi`: the unclipped extent of the grid in raw µm."""
    extent = extent or flattened_extent(global_map)
    lines = grid_polylines(extent, spacing, sample_step)
    n_pts = np.array([len(l) for l in lines])
    flat_xy = np.vstack(lines)
    # The unwarp extrapolates garbage outside the region the map covers; mask it out.
    hull = Delaunay(np.vstack([np.asarray(global_map["mapped_on"])[:, :2],
                               np.asarray(global_map["mapped_off"])[:, :2]]))
    outside = hull.find_simplex(flat_xy) < 0

    out = []
    for z in layer_z:
        flat = np.column_stack([flat_xy, np.full(len(flat_xy), z)])
        with contextlib.redirect_stdout(io.StringIO()):  # silence pywarper's per-node warnings
            raw = unwarp_nodes(flat, global_map)
        raw[outside] = np.nan
        if info is not None and np.isfinite(raw).any():
            lo, hi = np.nanmin(raw, axis=0), np.nanmax(raw, axis=0)
            info["raw_lo"] = np.minimum(info.get("raw_lo", lo), lo)
            info["raw_hi"] = np.maximum(info.get("raw_hi", hi), hi)
        anns = []
        for pts in np.split(raw, np.cumsum(n_pts)[:-1]):
            for smooth in split_at_jumps(pts):
                for piece in clip_polyline_to_box(smooth, clip_lo, clip_hi):
                    anns += polyline_to_line_annotations(simplify_polyline(piece, simplify_tol),
                                                         voxel_size_nm)
        out.append(anns)
    return out


def annotation_layer(name, annotations, color, source):
    return {
        "type": "annotation",
        "source": source,
        "tool": "annotateLine",
        "tab": "annotations",
        "annotationColor": color,
        "annotations": annotations,
        "name": name,
    }


# %%
def cave_volume_bounds_um(client):
    """Raw-µm bounds [xmin, xmax, ymin, ymax, zmin, zmax] of the dataset's image volume,
    read from its CloudVolume (mip 0). None if that can't be read."""
    try:
        from cloudvolume import CloudVolume
        cv = CloudVolume(client.info.image_source(), use_https=True, progress=False, mip=0)
        lo = np.asarray(cv.bounds.minpt, dtype=float) * np.asarray(cv.resolution, dtype=float) * 1e-3
        hi = np.asarray(cv.bounds.maxpt, dtype=float) * np.asarray(cv.resolution, dtype=float) * 1e-3
        return [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]
    except Exception as e:  # noqa: BLE001 - fall back to config bounds
        print(f"Could not read the volume bounds from CAVE ({e!r}); clipping to config bounds only.")
        return None


def latest_global_map(data_root):
    """Newest `global_map_*.npz` written by fit_SAC_surface.py (under data_root/sac-surface/<date>/)."""
    candidates = sorted(Path(data_root, "sac-surface").glob("*/global_map_*.npz"))
    if not candidates:
        raise FileNotFoundError(f"no global_map_*.npz under {Path(data_root, 'sac-surface')}")
    return str(candidates[-1])


def main():
    script_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Neuroglancer link with viridis IPL-layer grids.")
    p.add_argument("--config", default=str(script_dir / "fit_SAC_surface_ew2.yaml"),
                   help="fit_SAC_surface config (uses data_root, bounds and optional keys below).")
    p.add_argument("--global-map", default=None,
                   help="global_map_*.npz to use (default: newest under data_root/sac-surface).")
    p.add_argument("--grid-spacing", type=float, default=50.0, help="Grid spacing in xy, µm.")
    p.add_argument("--sample-step", type=float, default=10.0,
                   help="Sampling step along each grid line before unwarping, µm.")
    p.add_argument("--simplify-tol", type=float, default=1.0,
                   help="Drop grid-line points closer than this (µm) to the straight line "
                        "between their neighbours; larger = fewer points, 0 = keep all.")
    p.add_argument("--colormap", default="viridis")
    p.add_argument("--out-json", default=None,
                   help="Write the neuroglancer state to this file instead of uploading it.")
    args, _ = p.parse_known_args()

    cfg = load_config(args.config)
    global_map_path = args.global_map or latest_global_map(cfg["data_root"])
    print(f"Global map: {global_map_path}")
    with np.load(global_map_path, allow_pickle=True) as data:
        global_map = dict(data)

    voxel_size_nm = np.asarray(cfg.get("voxel_size_nm", DEFAULT_VOXEL_SIZE_NM), dtype=float)

    client = None
    if not args.out_json:
        from caveclient import CAVEclient
        client = CAVEclient(cfg.get("datastack_name", DEFAULT_DATASTACK))

    # Data volume (raw µm) that annotations are clipped to: `volume_bounds_um` from the
    # config, else read from the dataset's CloudVolume (needs CAVE, i.e. not --out-json),
    # else just the fit xy bounds with z unbounded.
    xmin, xmax, ymin, ymax = cfg["bounds"]
    vb = cfg.get("volume_bounds_um") or (cave_volume_bounds_um(client) if client else None)
    if vb is None:
        vb = [xmin, xmax, ymin, ymax, -np.inf, np.inf]
    clip_lo, clip_hi = np.array(vb[0::2], dtype=float), np.array(vb[1::2], dtype=float)
    print(f"Clipping to volume (µm) lo={clip_lo.round(1)} hi={clip_hi.round(1)}")

    colors = [to_hex(colormaps[args.colormap](v)) for v in np.linspace(0, 1, len(LAYER_NAMES))]
    info = {}
    all_anns = build_layer_annotations(
        global_map, LAYER_CENTERS, args.grid_spacing, args.sample_step,
        clip_lo, clip_hi, voxel_size_nm, simplify_tol=args.simplify_tol, info=info)
    if info:
        print(f"Unclipped grid extent (µm): lo={info['raw_lo'].round(1)} hi={info['raw_hi'].round(1)}")
    if not any(all_anns):
        print("WARNING: every layer lies outside the volume -- the global map's coordinate frame "
              "does not match the volume (compare the two extents above).")

    source = local_annotation_source(voxel_size_nm * 1e-9)
    layers = [annotation_layer(f"IPL layer {name}", anns, color, source)
              for name, anns, color in zip(LAYER_NAMES, all_anns, colors)]
    for layer in layers:
        print(f"{layer['name']}: {len(layer['annotations'])} line segments")

    if args.out_json:
        state = {"layers": layers}
        with open(args.out_json, "w") as f:
            json.dump(state, f)
        print(f"Wrote state to {args.out_json}")
        return state

    state = client.state.get_state_json(cfg.get("ng_state_id", DEFAULT_NG_STATE_ID))
    state["layers"].extend(copy.deepcopy(layers))
    link = f"{NG_LINK_PREFIX}{client.state.upload_state_json(state)}"
    print(link)
    return link


# %%
if __name__ == "__main__":
    main()
