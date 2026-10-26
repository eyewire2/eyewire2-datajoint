import multiprocessing as mp
import os
import signal
import traceback
import warnings
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps

import datajoint as dj
import numpy as np
import pandas as pd
import pywarper
import skeliner as sk
import yaml
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from skeliner.plot.vis2d import _soma_ellipse2d
from tqdm import tqdm

from eyewire2_datajoint.utils import plot_skel, load_mesh, load_skel
from eyewire2_datajoint.paths import get_data_dir
from eyewire2_datajoint.utils.postprocess import (
    apply_manual_axon, connect_skeleton_without_mesh, finalize_skel, postprocess_axon, warp_skeleton,
)


@contextmanager
def _defer_keyboard_interrupt():
    """Within this block, a Ctrl-C (SIGINT) is caught and deferred until the block
    finishes, then re-raised. Used to make a file-rewrite + DB-update pair atomic
    w.r.t. interrupts, so the filesystem and database never diverge. No-op when not
    called from the main thread (where signal handlers cannot be installed)."""
    received = []

    def _handler(sig, frame):
        received.append((sig, frame))

    try:
        old = signal.signal(signal.SIGINT, _handler)
    except ValueError:  # not in the main thread
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old)
        if received:
            raise KeyboardInterrupt


def _rerun_axon_compute(args):
    """Worker: recompute axon detection for one already-final skeleton (no DB access).

    Loads the stored final skeleton (warped µm space) and either applies a manual
    annotation (``manual`` given) or re-runs auto axon detection with ``axon_params``.
    Only if the axon labelling changed does it write the new npz/swc to sibling temp
    files for the main process to commit atomically. Returns a result dict; never
    raises (errors are returned in ``error``)."""
    key, real_npz, real_swc, axon_params, manual, dry_run = args
    try:
        skel = load_skel(real_npz, target_unit='um')
        old_is_axon = np.asarray(skel.ntype == 2)
        if manual is not None:
            apply_manual_axon(skel, has_axon=manual['has_axon'], ais_um_list=manual['ais_um_list'])
            post_info = {'manual': manual}
        else:
            _, post_info = postprocess_axon(skel=skel, ais_xyz_um=None, **axon_params)
        new_is_axon = np.asarray(skel.ntype == 2)
        changed = not np.array_equal(old_is_axon, new_is_axon)
        result = dict(
            key=key, real_npz=real_npz, real_swc=real_swc,
            old_has_axon=bool(old_is_axon.any()), new_has_axon=bool(new_is_axon.any()),
            changed=changed, tmp_npz=None, tmp_swc=None, error=None,
        )
        if changed and not dry_run:
            skel.extra.setdefault('postprocessing', {})['class'] = post_info
            # guard skeliner's to_npz against an empty node2verts list (np.concatenate([]))
            if skel.node2verts is not None and len(skel.node2verts) == 0:
                skel.node2verts = None
            tmp_npz = os.path.splitext(real_npz)[0] + '.rerun_tmp.npz'
            tmp_swc = os.path.splitext(real_swc)[0] + '.rerun_tmp.swc'
            skel.convert_unit(target_unit='um')
            skel.to_npz(path=tmp_npz)
            skel.to_swc(tmp_swc)
            result['tmp_npz'] = tmp_npz
            result['tmp_swc'] = tmp_swc
        return result
    except Exception as e:  # noqa: BLE001 - report, never crash the pool
        return dict(
            key=key, real_npz=real_npz, real_swc=real_swc,
            old_has_axon=None, new_has_axon=None, changed=False,
            tmp_npz=None, tmp_swc=None, error=repr(e),
        )


def _reflatten_compute(args):
    """Worker: recompute ONLY the pywarper flattening for one already-final
    skeleton, from its stored raw (pre-warp) node positions, through a NEW
    SAC surface's global map (no DB access).

    Everything else -- edges/topology, ntype (axon labels), radii (including
    any 'calibrated' key from SkelFinalCal), node2verts/vert2node, and the
    soma's shape (axes/rotation; only its center moves) -- is carried over
    unchanged from the stored final skeleton. Writes the result to
    ``new_npz``/``new_swc`` (unless ``dry_run``). Never raises (errors are
    returned in ``error``)."""
    (old_key, new_key, old_npz, new_npz, new_swc,
     new_global_map_path, soma_ipl_exclusion_zbounds, dry_run) = args
    try:
        skel = load_skel(old_npz, target_unit='um')
        nodes_raw = skel.extra.get('nodes_raw')
        if nodes_raw is None:
            return dict(old_key=old_key, new_key=new_key, ok=False, error=None,
                        skip_reason="no 'nodes_raw' stored on this skeleton (predates this "
                                    "feature) -- needs a full recompute")
        # ntype[0] == -1 is also skeliner's ordinary "root, not a soma" label, so only
        # treat it as the IPL-reroot signature where that reroot can happen (ds==1).
        if (soma_ipl_exclusion_zbounds is not None
                and skel.ntype is not None and np.any(skel.ntype == -1)):
            return dict(old_key=old_key, new_key=new_key, ok=False, error=None,
                        skip_reason="soma was rerooted out of the IPL under the old warp -- "
                                    "nodes_raw no longer aligns with node order; needs a full recompute")

        with np.load(new_global_map_path, allow_pickle=True) as data:
            new_global_map = dict(data)

        skel.nodes = np.asarray(nodes_raw, dtype=float)
        skel_new, _ = warp_skeleton(skel=skel, surface_mapping=new_global_map, verbose=False)

        if soma_ipl_exclusion_zbounds is not None:
            z_min, z_max = soma_ipl_exclusion_zbounds
            if z_min <= float(skel_new.soma.center[2]) <= z_max:
                return dict(old_key=old_key, new_key=new_key, ok=False, error=None,
                            skip_reason="soma lands inside the IPL exclusion zone under the new "
                                        "surface -- needs a full recompute to reroot correctly")

        old_post = skel.extra.get('postprocessing', {})
        skel_new.extra['postprocessing'] = {**old_post, 'reflattened_from': old_key}

        result = dict(
            old_key=old_key, new_key=new_key, ok=True, error=None, skip_reason=None,
            new_npz=new_npz, new_swc=new_swc,
            n_nodes=len(skel_new.nodes), n_edges=len(skel_new.edges),
            post_has_soma=bool(1 in skel_new.ntype), post_has_axon=bool(2 in skel_new.ntype),
            soma_xyz_um=tuple(float(c) for c in skel_new.soma.center),
            has_calibrated=bool('calibrated' in skel_new.radii),
        )
        if not dry_run:
            skel_new.convert_unit(target_unit='um')
            if skel_new.node2verts is not None and len(skel_new.node2verts) == 0:
                skel_new.node2verts = None
                skel_new.vert2node = None
            skel_new.to_npz(path=new_npz)
            skel_new.to_swc(new_swc)
        return result
    except Exception as e:  # noqa: BLE001 - report, never crash the pool
        return dict(old_key=old_key, new_key=new_key, ok=False, error=repr(e), skip_reason=None)


class _AxonCorrector:
    """Manual axon correction for one final skeleton (no GUI of its own).

    Holds the per-cell state (skeleton, AIS list, dirty/disk-comparison) and the
    action methods -- ``remove_axon``, ``remove_axon_at``, ``set_axon_at``, ``reload``,
    ``save`` -- so they can be driven programmatically / from tests without any real
    clicks. The GUI (figure, buttons, click routing, multi-cell navigation) lives in
    ``_AxonReviewSession``, which reuses one figure across many ``_AxonCorrector``
    instances (one per cell) instead of rebuilding widgets per cell.

    A cell may have more than one axon (rare polyaxonal RGCs): every click on a new
    neurite ADDS an axon subtree rather than replacing the existing one(s); the AIS
    list is always *derived* from the current ntype==2 labelling (its connected
    components), never accumulated from click history, so it can't drift out of sync
    with the skeleton. Right-click removes just the axon subtree nearest the click;
    the **Remove axon** action clears all of them at once.
    """

    _COL = {"x": 0, "y": 1, "z": 2}
    # per-panel aspect: xy keeps true proportions; the side view is stretched (auto) so
    # the thin IPL slab is readable -- their scaling is decoupled.
    _ASPECT = {"xy": "equal", "xz": "auto", "yz": "auto"}
    # fixed so a given ntype always maps to the same color across redraws/cells
    # (tab10 has 10 slots; ntype codes are small ints: -1 root-drop, 0 unknown,
    # 1 soma, 2 axon, 3/4 dendrite).
    _NTYPE_CMAP = "tab10"
    _NTYPE_VRANGE = (0, 9)

    def __init__(self, table, key, skel, real_npz, real_swc):
        self.table = table
        self.key = key
        self.skel = skel
        self.real_npz = real_npz
        self.real_swc = real_swc
        self.ais_list = self._current_ais_list()
        # side panel: whichever of x/y has the larger spread, so the axon (which
        # usually runs off to one side) isn't foreshortened into a thin sliver.
        self.planes = ("xy", self._pick_side_plane())
        self.progress_label = ""
        # set by the session before the first _redraw(): fig/axes are shared and
        # reused across cells, _plane_of maps each Axes to this cell's plane string.
        self.fig = None
        self.axes = None
        self._plane_of = None

    def _pick_side_plane(self):
        x_span = float(np.ptp(self.skel.nodes[:, 0]))
        y_span = float(np.ptp(self.skel.nodes[:, 1]))
        return "xz" if x_span >= y_span else "yz"

    def _axon_components(self):
        """Connected components (as node-index arrays) of the current axon (ntype==2)
        labelling. Distinct components are distinct axons (e.g. a two-axon RGC)."""
        axon = np.where(self.skel.ntype == 2)[0]
        if not axon.size:
            return []
        g = self.skel._igraph()
        sub = g.subgraph(axon.tolist())  # local index i <-> axon[i], order preserved
        return [axon[list(comp)] for comp in sub.components()]

    def _current_ais_list(self):
        """AIS (node nearest the soma) of each currently-labelled axon component."""
        soma = np.asarray(self.skel.soma.center)
        ais_list = []
        for comp_nodes in self._axon_components():
            nearest = comp_nodes[np.argmin(np.linalg.norm(self.skel.nodes[comp_nodes] - soma, axis=1))]
            ais_list.append(tuple(float(c) for c in self.skel.nodes[nearest]))
        return ais_list

    # --- actions (usable without a GUI) ---------------------------------------
    def remove_axon(self):
        """Unset all axon(s): every axon node becomes dendrite; the cell has no axon."""
        apply_manual_axon(self.skel, has_axon=False)
        self.ais_list = []
        self._redraw()
        return self

    def set_axon_at(self, x, y, plane):
        """Add an axon: the subtree rooted at the node nearest (x, y) in ``plane``
        becomes (an additional) axon. Existing axon labelling is left untouched, so
        clicking a second, separate neurite gives the cell two axons."""
        ch, cv = self._COL[plane[0]], self._COL[plane[1]]
        pts = self.skel.nodes[:, [ch, cv]]
        node = int(np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))
        sk.post.set_ntype(self.skel, root=node, code=2)
        self.ais_list = self._current_ais_list()
        self._redraw()
        return node

    def remove_axon_at(self, x, y, plane):
        """Remove just the axon subtree nearest (x, y) in ``plane``, leaving any other
        axon(s) on this cell intact. No-op if the cell currently has no axon."""
        components = self._axon_components()
        if not components:
            return
        ch, cv = self._COL[plane[0]], self._COL[plane[1]]
        all_axon = np.concatenate(components)
        pts = self.skel.nodes[all_axon][:, [ch, cv]]
        nearest = all_axon[int(np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))]
        comp = next(c for c in components if nearest in c)
        dendrite_type = 3 if np.any(self.skel.ntype == 3) else 0
        sk.post.set_ntype(self.skel, node_ids=comp, code=dendrite_type)
        self.ais_list = self._current_ais_list()
        self._redraw()

    def reload(self):
        """Reload the skeleton from disk and redraw, discarding any unsaved edits."""
        self.skel = load_skel(self.real_npz, target_unit='um')
        self.ais_list = self._current_ais_list()
        self._redraw()
        return self

    def _axon_changed_on_disk(self):
        """True if the current (edited) axon labelling differs from the stored one."""
        try:
            disk = load_skel(self.real_npz, target_unit='um')
        except Exception:
            return True  # can't compare -> be safe and commit
        return not np.array_equal(np.asarray(disk.ntype == 2),
                                  np.asarray(self.skel.ntype == 2))

    def save(self):
        """Persist the correction.

        Always records the manual decision in ``AxonManual`` (one row per axon, keyed
        by ``axon_idx``; stale extra rows from a previous, larger annotation are
        dropped first). Only when the axon labelling actually differs from the
        skeleton on disk does it rewrite the skeleton files and re-insert the row via
        the master's delete-cascade commit, which drops the stale downstream tables so
        they are recomputed."""
        has_axon = bool(2 in self.skel.ntype)
        now = datetime.now(tz=timezone.utc)
        (self.table.AxonManual() & self.key).delete_quick()
        if has_axon and self.ais_list:
            rows = [
                {**self.key, 'axon_idx': i, 'manual_has_axon': 1,
                 'ais_x_um': ais[0], 'ais_y_um': ais[1], 'ais_z_um': ais[2],
                 'note': None, 'annotated_at': now}
                for i, ais in enumerate(self.ais_list)
            ]
        else:
            rows = [{**self.key, 'axon_idx': 0, 'manual_has_axon': int(has_axon),
                     'ais_x_um': None, 'ais_y_um': None, 'ais_z_um': None,
                     'note': None, 'annotated_at': now}]
        self.table.AxonManual().insert(rows, allow_direct_insert=True)

        if not self._axon_changed_on_disk():
            print(f"[correct_axon] cell {self.key.get('cell')}: axon unchanged; "
                  f"annotation recorded, skeleton left as is")
            return self

        skel = self.skel
        if skel.node2verts is not None and len(skel.node2verts) == 0:
            skel.node2verts = None  # guard skeliner to_npz np.concatenate([])
        tmp_npz = os.path.splitext(self.real_npz)[0] + '.rerun_tmp.npz'
        tmp_swc = os.path.splitext(self.real_swc)[0] + '.rerun_tmp.swc'
        skel.convert_unit(target_unit='um')
        skel.to_npz(path=tmp_npz)
        skel.to_swc(tmp_swc)
        self.table._commit_rerun(dict(
            key=self.key, real_npz=self.real_npz, real_swc=self.real_swc,
            tmp_npz=tmp_npz, tmp_swc=tmp_swc, new_has_axon=has_axon))
        print(f"[correct_axon] saved cell {self.key.get('cell')}: has_axon={has_axon} "
              f"n_axons={len(self.ais_list)} (downstream tables will be recomputed)")
        return self

    # --- drawing (fig/axes/_plane_of are supplied by the session) --------------
    def _on_click(self, event):
        if self._plane_of is None or event.inaxes not in self._plane_of or event.xdata is None:
            return
        plane = self._plane_of[event.inaxes]
        if event.button == 3:  # right-click: remove just the nearest axon subtree
            self.remove_axon_at(event.xdata, event.ydata, plane)
        else:
            self.set_axon_at(event.xdata, event.ydata, plane)

    def _redraw(self):
        if self.fig is None:
            return
        for ax, plane in self._plane_of.items():
            ax.clear()
            ch, cv = self._COL[plane[0]], self._COL[plane[1]]
            pts = self.skel.nodes[:, [ch, cv]]
            # scatter first so it sets the axes' data limits; the edge collection
            # added after doesn't have to (LineCollection alone wouldn't autoscale).
            ax.scatter(pts[:, 0], pts[:, 1], c=self.skel.ntype, cmap=self._NTYPE_CMAP,
                      vmin=self._NTYPE_VRANGE[0], vmax=self._NTYPE_VRANGE[1],
                      s=3, linewidths=0, zorder=2)
            segments = pts[self.skel.edges]  # (n_edges, 2, 2): xy of each edge's endpoints
            ax.add_collection(LineCollection(segments, colors="0.6", linewidths=0.5, zorder=1))
            ax.add_patch(_soma_ellipse2d(self.skel.soma, plane))  # true ellipsoid outline
            ax.set_aspect(self._ASPECT.get(plane, "auto"))
            ax.set_title(plane)
            if plane[-1] == 'z':
                zmin, zmax = np.min(pts[:, 1]), np.max(pts[:, 1])
                ax.set_ylim(np.minimum(zmin, -15), np.maximum(zmax, + 25))
        has = bool(self.ais_list)
        ais_txt = ("  AIS≈" + ", ".join(
            "(" + ", ".join(f"{c:.0f}" for c in ais) + ")" for ais in self.ais_list
        )) if has else ""
        n_axon_txt = f"{len(self.ais_list)}" if len(self.ais_list) != 1 else "YES"
        self.fig.suptitle(f"{self.progress_label}cell {self.key.get('cell')}  |  "
                          f"axon: {n_axon_txt if has else 'NO'}{ais_txt}")
        self.fig.canvas.draw_idle()


def _safe(method):
    """Decorator for widget callbacks.

    Matplotlib button/key callbacks that raise can leave the widget looking dead --
    the exception may end up on stderr (which most Jupyter frontends don't surface
    near the widget) rather than failing loudly, so a bug on one particular cell
    reads as "the widget is stuck" instead of "cell 47 errored". This prints the
    full traceback, puts a short version on the figure itself so it's impossible to
    miss, and importantly does *not* re-raise -- the session stays interactive
    (Skip/Prev/Next) instead of wedging."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as e:
            traceback.print_exc()
            if self.fig is not None:
                self.fig.suptitle(f"ERROR in {method.__name__}: {e}  "
                                  f"(see traceback above -- Skip/Prev/Next to continue)",
                                  color="crimson")
                self.fig.canvas.draw_idle()
            return self
    return wrapper


class _AxonReviewSession:
    """Interactive manual axon correction over a *list* of cells, in one figure.

    Meant for a Jupyter notebook with ``%matplotlib widget``. Reuses a single
    matplotlib/ipympl figure and button strip across every cell -- only the axes
    contents and title change -- so moving between cells is fast: no widget
    teardown/rebuild, which is the dominant per-cell cost of recreating the figure
    from scratch. The next cell's skeleton is prefetched on a background thread while
    the current one is on screen, so Next/Save rarely has to wait on disk I/O.

    Buttons: Prev / Remove axon / Refresh / Save / Skip / Next.
    Keyboard: Left/Right arrows = Prev/Next, Enter = Save, Backspace/Delete = Remove
    axon. Left-click a neurite to add it as an axon (a cell can have more than one);
    right-click removes just the axon nearest the click.

    Save always advances to the next cell; Skip advances without recording anything.
    """

    def __init__(self, table, rows):
        self.table = table
        self.rows = rows
        self.pk = table.heading.primary_key
        self.idx = 0
        self.current = None
        self.fig = None
        self.axes = None
        self._buttons = {}
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._prefetch_future = None
        self._prefetch_gen = 0

    # --- skeleton loading / background prefetch --------------------------------
    def _start_prefetch(self, idx):
        if not (0 <= idx < len(self.rows)):
            self._prefetch_future = None
            return
        self._prefetch_gen += 1
        gen = self._prefetch_gen
        npz = self.rows[idx]['skel_file'].full_path

        def _job(gen=gen, idx=idx, npz=npz):
            try:
                return gen, idx, load_skel(npz, target_unit='um')
            except Exception:
                return gen, idx, None

        self._prefetch_future = self._pool.submit(_job)

    def _load(self, idx):
        row = self.rows[idx]
        skel = None
        fut = self._prefetch_future
        if fut is not None and fut.done():
            gen, pidx, pskel = fut.result()
            if gen == self._prefetch_gen and pidx == idx and pskel is not None:
                skel = pskel
        if skel is None:
            skel = load_skel(row['skel_file'].full_path, target_unit='um')
        self._start_prefetch(idx + 1)
        return skel

    # --- navigation --------------------------------------------------------------
    @_safe
    def goto(self, idx):
        idx = max(0, min(idx, len(self.rows) - 1))
        self.idx = idx
        row = self.rows[idx]
        key = {k: row[k] for k in self.pk}
        skel = self._load(idx)
        corr = _AxonCorrector(self.table, key, skel,
                              row['skel_file'].full_path, row['swc_file'].full_path)
        corr.fig = self.fig
        corr.axes = self.axes
        corr._plane_of = dict(zip(self.axes, corr.planes))
        corr.progress_label = f"[{idx + 1}/{len(self.rows)}]  "
        self.current = corr
        self._reset_button_colors()
        corr._redraw()
        return self

    def next(self, _evt=None):
        if self.idx < len(self.rows) - 1:
            self.goto(self.idx + 1)
        else:
            print("[correct_axon] already at the last cell")
        return self

    def prev(self, _evt=None):
        self.goto(self.idx - 1)
        return self

    def skip(self, _evt=None):
        return self.next()

    @_safe
    def remove_axon(self, _evt=None):
        self.current.remove_axon()
        return self

    @_safe
    def reload(self, _evt=None):
        self.current.reload()
        return self

    @_safe
    def save(self, _evt=None):
        self.current.save()
        self._mark_saved()
        self.next()
        return self

    def close(self):
        """Close the interactive figure and stop the prefetch thread."""
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self.fig is None:
            return
        try:
            self.fig.canvas.close()  # ipympl: drop the widget in the frontend
        except Exception:
            pass
        plt.close(self.fig)
        self.fig = None

    # --- GUI ------------------------------------------------------------------
    def show(self):
        from matplotlib.widgets import Button

        # Build the figure with interactive mode OFF so pyplot does NOT implicitly
        # "show" it at the end of the cell -- that auto-display only fires reliably
        # the first time when the figure is created inside a function, which is why
        # a second correct_axon() call would render nothing. We display the ipympl
        # canvas explicitly below instead, so it works on every call.
        was_interactive = plt.isinteractive()
        plt.ioff()
        try:
            self.fig, self.axes = plt.subplots(1, 2, figsize=(13, 6))
        finally:
            if was_interactive:
                plt.ion()
        self.fig.subplots_adjust(bottom=0.2)

        specs = [
            ("Prev", 0.02, self.prev), ("Remove axon", 0.175, self.remove_axon),
            ("Refresh", 0.33, self.reload), ("Save", 0.485, self.save),
            ("Skip", 0.64, self.skip), ("Next", 0.795, self.next),
        ]
        for label, x, cb in specs:
            btn = Button(self.fig.add_axes([x, 0.03, 0.14, 0.06]), label)
            btn.on_clicked(cb)
            self._buttons[label] = btn

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        try:
            self.fig.canvas.header_visible = False
        except AttributeError:
            pass

        self.goto(0)
        try:
            from IPython.display import display
            display(self.fig.canvas)
        except ImportError:
            pass
        return self

    @_safe
    def _on_click(self, event):
        if self.current is not None:
            self.current._on_click(event)

    @_safe
    def _on_key(self, event):
        if event.key == "right":
            self.next()
        elif event.key == "left":
            self.prev()
        elif event.key == "enter":
            self.save()
        elif event.key in ("backspace", "delete"):
            self.remove_axon()

    def _reset_button_colors(self):
        for btn in self._buttons.values():
            btn.color = "0.85"
            btn.hovercolor = "0.95"
            btn.ax.set_facecolor("0.85")
        if self.fig is not None:
            self.fig.canvas.draw_idle()

    def _mark_saved(self):
        """Flash the button strip green to confirm the save just before advancing."""
        for name in ("Remove axon", "Save"):
            btn = self._buttons.get(name)
            if btn is not None:
                btn.color = "limegreen"
                btn.hovercolor = "limegreen"
                btn.ax.set_facecolor("limegreen")
        if self.fig is not None:
            self.fig.canvas.draw_idle()


class SkelFinalTemplate(dj.Computed):
    database = ""
    _voxel_size_nm = (16, 16, 40)  # nm per voxel — set in subclass if different
    _axon_diagnostics_csv = None  # optional path to the axon_diagnostics() CSV cache

    # Axon direction filter — override in subclass to tune or disable.
    # vanishing_point_xy: (x, y) in µm toward which all axons converge (e.g. optic disc).
    # drop_proximal_um: µm of each axon subtree (from the AIS) to ignore before measuring direction.
    # max_angle_deg: subtrees whose distal direction deviates more than this are rejected.
    # max_meanz_axon: subtrees whose mean Z (within max_subtree_eval_um) above this are not axons.
    # axon_deep_z (+ min_axon_deep_nodes): depth gate. max_meanz_axon lets an axon start shallow, but
    #   a real axon must eventually reach genuine depth: require >= min_axon_deep_nodes nodes below
    #   axon_deep_z. None disables.
    # max_ais_dist_um: AIS nodes further than this from the soma are rejected. None disables.
    # max_ais_dz_um: AIS nodes whose Z differs from the soma Z by more than this are rejected. None disables.
    # min/max_field_diameter_um: only detect axons when the XY dendritic-field diameter (convex-hull
    #   equivalent circle, excluding the axon + soma) is within this RGC band. Below = AC/BC/glia,
    #   above = wide-field AC. None disables the respective bound.
    # max_axon_cone_crowding (+ cone_halfangle_deg): isolation gate. Reject a candidate when more than
    #   this fraction of the dendritic arbor shares its direction from the soma. None disables.
    # min_axon_main_path_frac: branchiness gate. A real axon is dominated by one neurite; reject
    #   candidates whose longest-path / total-length is below this (heavily-branching trees). None disables.
    # rescue_isolated_axon: also propose short/shallow primary neurites off the soma as candidates
    #   (subject to all gates), to catch clearly-isolated axons the deep-z walk misses.
    # min_axon_z_drop_um: rescue candidates must descend at least this far below the soma in Z.
    # max_subtree_eval_um: only the first N µm of each subtree are used for Z and angle checks.
    vanishing_point_xy: np.ndarray | None = np.array([624.49147529, -150.40251013])
    drop_proximal_um: float = 180.0
    max_angle_deg: float = 45.0
    max_meanz_axon: float = -10.0
    axon_deep_z: float | None = -13.5
    max_ais_dist_um: float | None = 30.0  # in xy (most axons start at a primary dendrite)
    max_ais_dz_um: float | None = 15.0  # in z
    min_field_diameter_um: float | None = 70.0
    max_field_diameter_um: float | None = 600.0
    cone_halfangle_deg: float = 40.0
    max_axon_cone_crowding: float | None = 0.10
    min_axon_deep_nodes: int = 5
    min_axon_main_path_frac: float | None = 0.8
    rescue_isolated_axon: bool = True
    min_axon_z_drop_um: float = 5.0
    min_rescue_distal_nodes: int = 5
    max_subtree_eval_um: float = 250.0

    # Mesh-free soma reconnection (ds==3 only, see connect_skeleton_without_mesh)
    # — override in subclass to tune. connect_soma_radius_nm: fixed soma radius
    #   in nm; None (default) estimates it per-cell from the data instead (the
    #   largest soma-to-nearest-node gap across all disconnected components).
    #   connect_soma_radius_margin: safety margin multiplied onto that estimate.
    #   connect_near_factor/connect_fat_factor: forwarded to
    #   merge_near_soma_nodes' near/fat test. connect_bridge_max_factor/
    #   connect_bridge_recalc_after: forwarded to bridge_gaps; None uses its
    #   adaptive heuristic.
    connect_soma_radius_nm: float | None = None
    connect_soma_radius_margin: float = 1.05
    connect_near_factor: float = 1.2
    connect_fat_factor: float = 0.20
    connect_bridge_max_factor: float | None = None
    connect_bridge_recalc_after: int | None = None

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel
        -> self.tab_warper
        ---
        skel_file = NULL: <filepath@data>
        swc_file = NULL: <filepath@data>
        n_nodes : int  # Number of nodes in the final skeleton
        n_edges : int  # Number of edges in the final skeleton
        post_has_soma : bool  # Has Soma? 1 = True, 0 = False
        post_has_axon : bool  # Has Axon? 1 = True, 0 = False
        """
        return definition

    class Soma(dj.Part):
        @property
        def definition(self):
            definition = f"""
            -> master
            ---
            soma_x_um : float32 # XYZ world-space coordinates of the ellipsoid center.
            soma_y_um : float32
            soma_z_um : float32
            soma_rad_um : float32 # Sphere-equivalent radius of the soma ellipsoid.
            soma_rad_a_um : float32 # Semi-axis lengths **sorted** as  a ≥ b ≥ c.
            soma_rad_b_um : float32
            soma_rad_c_um : float32
            soma_rot : <blob>  # Right-handed rotation matrix whose *columns* are the principal axes expressed in world space.
            """
            return definition

    class AxonManual(dj.Part):
        """Manual axon correction for cells the auto-detector gets wrong.

        One row per axon overrides axon detection for its cell: ``manual_has_axon=0``
        forces no axon (AC false positive, one row with ``axon_idx=0`` and no AIS);
        ``manual_has_axon=1`` forces an axon to be the subtree rooted at the node
        nearest ``(ais_x/y/z)_um`` (RGC false negative) -- most cells have a single
        such row (``axon_idx=0``), but a polyaxonal/two-axon RGC has one row per axon
        (``axon_idx=0, 1, ...``). ``rerun_axon_detection`` applies these instead of
        auto-detection. Supports CSV save/restore (keyed on cell, ds, axon_idx) to
        survive table rebuilds and, via the spreadsheet row, SegID changes."""

        _axon_cache_csv = None  # optional path to a CSV cache
        # Optional SpreadsheetCell table (set in the schema). Its ``row`` (spreadsheet "Index")
        # is stable across proofreading, so annotations can follow a cell to its new SegID.
        tab_spreadsheet_cell = None
        # A carried-over annotation must still fit the new skeleton: an axon needs a node
        # within this distance of each stored AIS; "no axon" needs a node count that changed
        # by at most this fraction (a grown segment may have gained its axon).
        carry_max_ais_dist_um: float = 5.0
        carry_max_size_change: float = 0.1
        _CSV_KEY = ['cell', 'ds', 'axon_idx']
        _CSV_COLS = ['cell', 'ds', 'axon_idx', 'manual_has_axon',
                     'ais_x_um', 'ais_y_um', 'ais_z_um', 'note', 'annotated_at',
                     'spsh_id', 'row', 'n_nodes']

        @property
        def definition(self):
            return """
            -> master
            axon_idx = 0 : tinyint unsigned  # which axon on this cell (0-based; >0 only for multi-axon cells)
            ---
            manual_has_axon : tinyint  # 1 = has axon (AIS below), 0 = no axon
            ais_x_um = NULL : float32  # AIS location in the final (warped) µm space
            ais_y_um = NULL : float32
            ais_z_um = NULL : float32
            note = NULL : varchar(255)
            annotated_at : datetime    # UTC time this annotation was made
            """

        def _master(self):
            master = self.master
            return master() if isinstance(master, type) else master

        def _spreadsheet_cell(self):
            tab = self.tab_spreadsheet_cell
            return tab() if isinstance(tab, type) else tab

        def _spreadsheet_rows(self):
            """Map (cell, ds) -> (spsh_id, row) for SegIDs on exactly one spreadsheet row."""
            if self.tab_spreadsheet_cell is None:
                return {}
            df = (self._spreadsheet_cell() & 'cell IS NOT NULL').to_pandas().reset_index()
            df = df[~df.duplicated(['cell', 'ds'], keep=False)]
            return {(int(c), int(d)): (int(s), str(r))
                    for c, d, s, r in zip(df['cell'], df['ds'], df['spsh_id'], df['row'])}

        def export_csv(self, path=None, restriction=None):
            """Write the manual annotations (keyed on cell/ds/axon_idx) to CSV.

            Exported cells replace their rows in an existing file; all other rows are
            kept, so annotations of cells that left the table (e.g. their SegID changed
            during proofreading) are not lost. Each row also records the cell's
            spreadsheet ``spsh_id``/``row`` (if ``tab_spreadsheet_cell`` is set) and the
            skeleton's ``n_nodes``, which ``populate_from_csv`` uses to carry the
            annotation over to the cell's new SegID."""
            if path is None:
                path = self._axon_cache_csv
            if path is None:
                raise ValueError('path must be set')

            rel = self if restriction is None else (self & restriction)
            rows = (rel * self._master().proj('n_nodes')).fetch(as_dict=True)
            if not rows:
                print("[AxonManual.export_csv] no annotations to export")
                return
            df = pd.DataFrame(rows)
            spsh_rows = self._spreadsheet_rows()
            spsh = [spsh_rows.get((int(c), int(d)), (None, None)) for c, d in zip(df['cell'], df['ds'])]
            df['spsh_id'] = [s for s, _ in spsh]
            df['row'] = [r for _, r in spsh]
            df = df.reindex(columns=self._CSV_COLS)

            n_kept = 0
            if os.path.isfile(path):
                old = pd.read_csv(path, dtype={'row': str}).reindex(columns=self._CSV_COLS)
                exported = set(zip(df['cell'].astype('int64'), df['ds'].astype(int)))
                old = old[[(c, d) not in exported for c, d in zip(old['cell'], old['ds'])]]
                n_kept = len(old)
                df = pd.concat([old, df], ignore_index=True)
            # a cell under several warpers gives one row per warper -- keep one
            df = df.drop_duplicates(self._CSV_KEY, keep='last')
            df[['spsh_id', 'n_nodes']] = df[['spsh_id', 'n_nodes']].astype('Int64')  # ints despite NaNs
            df.to_csv(path, index=False)
            print(f"[AxonManual.export_csv] wrote {len(df) - n_kept} annotation(s) to {path} "
                  f"(kept {n_kept} other row(s) already in the file)")

        def _insert_from_csv(self, sel, rows, note_prefix=None):
            """Insert the CSV ``rows`` (one cell) for every master row in ``sel``."""
            n = 0
            for mkey in sel.fetch('KEY'):
                for r in rows:
                    note = None if pd.isna(r['note']) else str(r['note'])
                    if note_prefix is not None:
                        note = note_prefix if note is None else f"{note_prefix}; {note}"
                    row = {
                        **mkey,
                        'axon_idx': int(r['axon_idx']),
                        'manual_has_axon': int(r['manual_has_axon']),
                        'ais_x_um': None if pd.isna(r['ais_x_um']) else float(r['ais_x_um']),
                        'ais_y_um': None if pd.isna(r['ais_y_um']) else float(r['ais_y_um']),
                        'ais_z_um': None if pd.isna(r['ais_z_um']) else float(r['ais_z_um']),
                        'note': None if note is None else note[:255],
                        'annotated_at': r['annotated_at'],
                    }
                    self.insert1(row, replace=True, allow_direct_insert=True)
                    n += 1
            return n

        def _carry_check(self, sel, rows):
            """Why the annotation ``rows`` of an old SegID do not fit the new skeleton(s)
            in ``sel`` (None if they do)."""
            if int(rows[0]['manual_has_axon']):
                ais = np.array([[r['ais_x_um'], r['ais_y_um'], r['ais_z_um']] for r in rows], dtype=float)
                if np.isnan(ais).any():
                    return "axon without AIS"
                for skel_file in sel.fetch('skel_file'):
                    nodes = load_skel(skel_file.full_path, target_unit='um').nodes
                    dist = max(float(np.linalg.norm(nodes - a, axis=1).min()) for a in ais)
                    if dist > self.carry_max_ais_dist_um:
                        return f"stored AIS is {dist:.1f} um from the new skeleton"
                return None
            old_n = rows[0].get('n_nodes')
            if old_n is None or pd.isna(old_n):
                return "no axon, but the old skeleton size is unknown"
            for new_n in sel.fetch('n_nodes'):
                change = (new_n - old_n) / old_n
                if abs(change) > self.carry_max_size_change:
                    return f"no axon, but the skeleton size changed by {change:+.0%}"
            return None

        def populate_from_csv(self, path=None, restriction=None, verbose=True,
                              rerun_carried=True, review_yaml=None):
            """Restore manual annotations from CSV, resolving (cell, ds) to the current
            master rows (robust to warper/skel-hash rebuilds). Existing rows are
            replaced. CSVs written before multi-axon support (no ``axon_idx`` column)
            are read as single-axon annotations (``axon_idx=0``).

            A cell without master rows whose spreadsheet row (``spsh_id``/``row``) now
            has a different SegID (re-proofread) gets its annotation carried over to that
            SegID, but only if it still fits the new skeleton (see ``carry_max_*``) and
            the new SegID has no annotation of its own in the CSV. Cells failing that are
            listed for review instead: printed, and written to ``review_yaml`` if given
            (the format of ``load_review_yaml`` in correct_axons_interactive.py). With
            ``rerun_carried``, ``rerun_axon_detection`` then applies the carried
            annotations to the skeletons. Returns the number of annotation rows written."""
            if path is None:
                path = self._axon_cache_csv
            if path is None:
                raise ValueError('path must be set')

            df = pd.read_csv(path, dtype={'row': str}).reindex(columns=self._CSV_COLS)
            df['axon_idx'] = df['axon_idx'].fillna(0)
            master = self._master()
            csv_cells = set(zip(df['cell'].astype('int64'), df['ds'].astype(int)))
            n, n_carried, carried_keys, review = 0, 0, [], []
            for (cell, ds), g in df.groupby(['cell', 'ds'], sort=False):
                base = {'cell': int(cell), 'ds': int(ds)}
                rows = g.sort_values('axon_idx').to_dict('records')
                if master & base:
                    sel = master & base if restriction is None else (master & base) & restriction
                    n += self._insert_from_csv(sel, rows)
                    continue

                # no master row: follow the spreadsheet row to the cell's current SegID
                r0 = rows[0]
                if self.tab_spreadsheet_cell is None or pd.isna(r0['row']) or pd.isna(r0['spsh_id']):
                    continue
                spsh = (self._spreadsheet_cell() & 'cell IS NOT NULL'
                        & {'ds': int(ds), 'spsh_id': int(r0['spsh_id']), 'row': str(r0['row'])})
                if not spsh:
                    continue
                new_cell = int(spsh.fetch1('cell'))
                if new_cell == int(cell) or (new_cell, int(ds)) in csv_cells:
                    continue  # not populated yet / the new SegID has its own annotation
                sel = master & {'cell': new_cell, 'ds': int(ds)}
                if restriction is not None:
                    sel = sel & restriction
                if not sel:
                    continue  # new SegID not populated yet -- retried on the next call
                reason = self._carry_check(sel, rows)
                if reason is not None:
                    review.append(dict(cell=new_cell, index=str(r0['row']), ds=int(ds),
                                       spsh_id=int(r0['spsh_id']), group='carry_failed',
                                       reason=f"was {int(cell)}: {reason}"))
                    continue
                n_carried += self._insert_from_csv(sel, rows, note_prefix=f"carried from {int(cell)}")
                carried_keys += sel.fetch('KEY')

            if verbose:
                print(f"[AxonManual.populate_from_csv] restored {n + n_carried} annotation(s) from {path} "
                      f"({n_carried} carried over to a new SegID, {len(review)} cell(s) need review)")
                for entry in review:
                    print(f"  review cell {entry['cell']} (Index {entry['index']}): {entry['reason']}")
            if review_yaml is not None:  # also when empty, so a stale list is not reviewed again
                with open(review_yaml, 'w') as f:
                    yaml.safe_dump({'cells': review}, f, sort_keys=False)
                print(f"[AxonManual.populate_from_csv] wrote {len(review)} cell(s) to review to {review_yaml}")
            if rerun_carried and carried_keys:
                master.rerun_axon_detection(restriction=carried_keys, verbose=verbose)
            return n + n_carried

    @property
    @abstractmethod
    def tab_warper(self):
        pass

    @property
    @abstractmethod
    def tab_mesh(self):
        pass

    @property
    @abstractmethod
    def tab_skel(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_warper.proj() * self.tab_skel.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def save_skel(skel_file, skel):
        skel.convert_unit(target_unit='um')
        if skel.node2verts is not None and len(skel.node2verts) == 0:
            skel.node2verts = None  # guard skeliner to_npz np.concatenate([])
            skel.vert2node = None
        skel.to_npz(path=skel_file)

    def make_compute(self, key, verbose=False, skel_file=None, mesh_file=None):
        if skel_file is None:
            skel_file = (self.tab_skel & key).fetch1('skel_file').full_path
        if mesh_file is None:
            mesh_file = (self.tab_mesh & key).fetch1('mesh_file').full_path

        soma_annot_x_nm, soma_annot_y_nm, soma_annot_z_nm = (self.tab_skel.SomaCheck & key).fetch1('soma_annot_x_nm', 'soma_annot_y_nm', 'soma_annot_z_nm')

        warper_kws, pywarper_version = (self.tab_warper & key).fetch1('warper_kws', 'pywarper_version')
        if pywarper_version != pywarper.__version__:
            if verbose:
                warnings.warn(
                    f"Pywarper version mismatch: expected {pywarper.__version__}, got {pywarper_version}.")

        global_map_path = (self.tab_warper.tab_surface & key).fetch1('global_map_path')
        with np.load(global_map_path, allow_pickle=True) as data:
            global_map = dict(data)

        skel = load_skel(skel_file, target_unit='nm')
        if skel.node2verts is not None and len(skel.node2verts) == 0:
            # skeliner's to_npz/load_npz round-trip turns an originally-None
            # node2verts (e.g. an SWC-sourced skeleton, which never has mesh-vertex
            # assignments) into an empty list rather than None -- merge_near_soma_nodes
            # (and friends) only check `is not None`, so an empty-but-not-None list
            # slips through and IndexErrors when indexing it per node. Same guard used
            # elsewhere in this file (_rerun_axon_compute, _AxonCorrector.save).
            skel.node2verts = None

        # ds==3 has no real mesh (only a geometric stub -- see mesh.py), so the
        # mesh-based soma-detection stage is skipped and the mesh is never loaded
        # for it. Its SWC-derived soma is often just a point (near-zero radius),
        # which leaves primary neurites that weren't graph-linked to the soma in
        # the source file disconnected -- reconnect those here with skeliner's own
        # mesh-free merge/bridge routines before the mesh-based stage is skipped.
        run_stage_soma = key["ds"] != 3
        mesh = load_mesh(mesh_file) if run_stage_soma else None
        if key["ds"] == 1:
            mesh.vertices = mesh.vertices[:, [2, 1, 0]]
        connect_info = None
        if key["ds"] == 3:
            skel, connect_info = connect_skeleton_without_mesh(
                skel,
                soma_radius_nm=self.connect_soma_radius_nm,
                soma_radius_margin=self.connect_soma_radius_margin,
                near_factor=self.connect_near_factor,
                fat_factor=self.connect_fat_factor,
                bridge_max_factor=self.connect_bridge_max_factor,
                bridge_recalc_after=self.connect_bridge_recalc_after,
                verbose=verbose,
            )

        skel_final, modification_info = finalize_skel(
            skel=skel,
            mesh=mesh,
            global_map=global_map,
            soma_seed_point_nm=np.array([soma_annot_x_nm, soma_annot_y_nm, soma_annot_z_nm]),
            soma_ipl_exclusion_zbounds=(-5.0, 22.0) if key["ds"] == 1 else None,
            vanishing_point_xy=self.vanishing_point_xy,
            drop_proximal_um=self.drop_proximal_um,
            max_angle_deg=self.max_angle_deg,
            max_meanz_axon=self.max_meanz_axon,
            max_ais_dist_um=self.max_ais_dist_um,
            max_ais_dz_um=self.max_ais_dz_um,
            min_field_diameter_um=self.min_field_diameter_um,
            max_field_diameter_um=self.max_field_diameter_um,
            cone_halfangle_deg=self.cone_halfangle_deg,
            max_axon_cone_crowding=self.max_axon_cone_crowding,
            axon_deep_z=self.axon_deep_z,
            min_axon_deep_nodes=self.min_axon_deep_nodes,
            min_axon_main_path_frac=self.min_axon_main_path_frac,
            rescue_isolated_axon=self.rescue_isolated_axon,
            min_axon_z_drop_um=self.min_axon_z_drop_um,
            min_rescue_distal_nodes=self.min_rescue_distal_nodes,
            max_subtree_eval_um=self.max_subtree_eval_um,
            verbose=verbose,
            run_stage_soma=run_stage_soma,
            run_stage_warp=True,
            run_stage_axon=True,
        )
        if connect_info is not None:
            modification_info['connect'] = connect_info

        return skel_final, modification_info

    def make(self, key, exists: str = 'error', verbose: bool = False):
        if not exists in {'accept', 'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'accept', 'error', or 'skip'.")

        if verbose:
            print('Processing:', key)

        skel_hash = (self.tab_skel.tab_skel_params & key).fetch1('skel_hash')
        warper_hash = (self.tab_warper & key).fetch1('warper_hash')

        cell, ds, skel_file = (self.tab_skel & key).fetch1('cell', 'ds', 'skel_file')
        skel_file = skel_file.full_path
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file').full_path

        location = get_data_dir(ds=ds, kind='skel_final')

        skel_flat_dir = os.path.join(location, warper_hash, skel_hash)
        os.makedirs(skel_flat_dir, exist_ok=True)
        skel_final_file = os.path.join(skel_flat_dir, f"{cell}.npz")
        skel_final_swc_file = os.path.join(skel_flat_dir, f"{cell}.swc")

        skel_final = None
        if os.path.exists(skel_final_file) and exists != 'overwrite':
            if exists == 'error':
                raise FileExistsError(f"Skeleton file {skel_final_file} already exists.")
            elif exists == 'skip':
                print(f"Skipping creation of skeleton for {key} as it already exists.")
                return
            elif exists == 'accept':
                pass
        else:
            skel_final, modification_info = self.make_compute(
                key=key, verbose=verbose, skel_file=skel_file, mesh_file=mesh_file)
            if modification_info.get('ERROR', None) is not None:
                self.insert1({**key})
                return

            skel_final.extra['postprocessing'] = modification_info
            skel_final.convert_unit(target_unit='um')

            self.save_skel(skel_final_file, skel_final)

        if skel_final is None:
            skel_final = load_skel(skel_final_file, target_unit='um')

        if not os.path.exists(skel_final_swc_file) or exists == 'overwrite':
            skel_final.to_swc(skel_final_swc_file)

        row = {
            **key,
            'skel_file': skel_final_file,
            'swc_file': skel_final_swc_file,
            'post_has_soma': 1 in skel_final.ntype,
            'post_has_axon': 2 in skel_final.ntype,
            'n_nodes': len(skel_final.nodes),
            'n_edges': len(skel_final.edges),
        }

        soma_x_um, soma_y_um, soma_z_um = skel_final.soma.center
        soma_rad_a_um, soma_rad_b_um, soma_rad_c_um = skel_final.soma.axes
        soma_rad_um = (soma_rad_a_um * soma_rad_b_um * soma_rad_c_um) ** (1 / 3)  # Sphere-equivalent radius
        soma_rot = skel_final.soma.R

        row_soma = dict(
            **key,
            soma_x_um=soma_x_um, soma_y_um=soma_y_um, soma_z_um=soma_z_um, soma_rad_um=soma_rad_um,
            soma_rad_a_um=soma_rad_a_um, soma_rad_b_um=soma_rad_b_um, soma_rad_c_um=soma_rad_c_um,
            soma_rot=soma_rot,
        )

        self.insert1(row=row)
        self.Soma().insert1(row=row_soma)

    def _axon_params(self):
        """The axon-detection parameters (class attributes) passed to postprocess_axon."""
        return dict(
            vanishing_point_xy=self.vanishing_point_xy,
            drop_proximal_um=self.drop_proximal_um,
            max_angle_deg=self.max_angle_deg,
            max_meanz_axon=self.max_meanz_axon,
            max_ais_dist_um=self.max_ais_dist_um,
            max_ais_dz_um=self.max_ais_dz_um,
            min_field_diameter_um=self.min_field_diameter_um,
            max_field_diameter_um=self.max_field_diameter_um,
            cone_halfangle_deg=self.cone_halfangle_deg,
            max_axon_cone_crowding=self.max_axon_cone_crowding,
            axon_deep_z=self.axon_deep_z,
            min_axon_deep_nodes=self.min_axon_deep_nodes,
            min_axon_main_path_frac=self.min_axon_main_path_frac,
            rescue_isolated_axon=self.rescue_isolated_axon,
            min_axon_z_drop_um=self.min_axon_z_drop_um,
            min_rescue_distal_nodes=self.min_rescue_distal_nodes,
            max_subtree_eval_um=self.max_subtree_eval_um,
        )

    def _manual_axon_lookup(self, restriction=None):
        """Map each manually-annotated cell's primary key -> {'has_axon', 'ais_um_list'}.
        ``ais_um_list`` has one entry per axon (more than one for a polyaxonal RGC)."""
        pk = self.heading.primary_key
        rel = self.AxonManual if restriction is None else (self.AxonManual & restriction)
        lookup = {}
        for r in sorted(rel.fetch(as_dict=True), key=lambda r: r.get('axon_idx', 0)):
            key_t = tuple(r[k] for k in pk)
            entry = lookup.setdefault(key_t, {'has_axon': bool(r['manual_has_axon']), 'ais_um_list': []})
            if r['manual_has_axon'] and r['ais_x_um'] is not None:
                entry['ais_um_list'].append((float(r['ais_x_um']), float(r['ais_y_um']), float(r['ais_z_um'])))
        return lookup

    # Metrics recorded by postprocess_axon()/detect_axon() on every cell (see
    # utils/postprocess.py), read back from skel.extra['postprocessing']['class'].
    # These explain *why* a candidate axon was accepted/rejected, which is a much
    # more direct signal for finding detection failures than shape heuristics.
    _AXON_DIAGNOSTIC_KEYS = [
        'detected_axon_status', 'axon_reject_reason',
        'field_diameter_um', 'field_n_points',
        'ais_dist_um', 'ais_dz_um',
        'axon_cone_crowding', 'n_dend_in_cone', 'n_dend_total',
        'axon_n_deep_nodes', 'axon_main_path_frac',
        'axon_rescued', 'n_candidates_pre_ais_gate', 'n_candidates_post_ais_gate',
    ]

    def axon_diagnostics(self, restriction=None, cache_path=None, refresh=False, verbose=True):
        """Per-cell axon-detection diagnostics: why ``postprocess_axon`` accepted or
        rejected a candidate axon, and the metric values behind that decision.

        Returns a DataFrame with one row per matched cell (primary-key columns plus
        ``detected_axon_status``, ``axon_reject_reason`` and the gate metrics --
        ``field_diameter_um``, ``axon_cone_crowding``, ``axon_main_path_frac``,
        ``ais_dist_um``/``ais_dz_um``, ``axon_n_deep_nodes``, see
        ``eyewire2_datajoint.utils.postprocess.detect_axon`` for what each one means).
        Rows with ``axon_reject_reason`` in {'no candidate', 'too few nodes', 'no soma'}
        have no gate metrics (the deep-z walk never found a subtree to evaluate) --
        for those, a shape heuristic (e.g. convex-hull elongation) is the only signal.

        Reading this requires loading every matched cell's stored skeleton (to reach
        ``skel.extra['postprocessing']['class']``), so results are cached to
        ``cache_path`` (or ``self._axon_diagnostics_csv``): only cells not already in
        the cache are (re)loaded. Pass ``refresh=True`` to reload everything.
        """
        if cache_path is None:
            cache_path = self._axon_diagnostics_csv
        if restriction is None:
            restriction = {}
        pk = self.heading.primary_key
        cache_cols = pk + self._AXON_DIAGNOSTIC_KEYS

        rel = self & restriction & "skel_file IS NOT NULL"
        keys, npz_files = rel.fetch('KEY', 'skel_file')
        keys_df = pd.DataFrame([{k: key[k] for k in pk} for key in keys], columns=pk)

        cache = pd.DataFrame(columns=cache_cols)
        if cache_path and os.path.exists(cache_path) and not refresh:
            cache = pd.read_csv(cache_path)

        have = set(map(tuple, cache[pk].values)) if len(cache) else set()
        todo = [(key, npz) for key, npz in zip(keys, npz_files)
                if npz is not None and tuple(key[k] for k in pk) not in have]

        rows = []
        for key, npz in tqdm(todo, disable=not verbose, desc='axon_diagnostics'):
            try:
                skel = load_skel(npz.full_path, target_unit='um')
            except Exception as e:
                warnings.warn(f"axon_diagnostics: failed to load {key}: {e}")
                continue
            info = skel.extra.get('postprocessing', {}).get('class', {})
            rows.append({**{k: key[k] for k in pk},
                         **{k: info.get(k) for k in self._AXON_DIAGNOSTIC_KEYS}})

        if rows:
            cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
            cache = cache.drop_duplicates(subset=pk, keep='last')
            if cache_path:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                cache.to_csv(cache_path, index=False)

        if verbose:
            print(f"[axon_diagnostics] {len(todo)} skeleton(s) loaded"
                  + (f", cached to {cache_path}" if cache_path and rows else ""))

        return keys_df.merge(cache, on=pk, how='left')

    def _commit_rerun(self, res):
        """Apply one recomputed cell by DELETE + re-INSERT, so the changed skeleton
        cascades to every downstream table.

        The stored final skeleton is the input to ConvexHull, MorphoPyStats, Density*
        and Sholl; an in-place update would leave all of those computed from the *old*
        axon labelling. Instead we delete the SkelFinal row -- DataJoint cascades the
        delete to every dependent table, which the next ``populate`` then recomputes --
        and re-insert it with the new files and ``post_has_axon``. Axon detection does
        not touch the soma or the node/edge counts, so the ``Soma`` and ``AxonManual``
        part rows (which the cascade would otherwise drop) are captured beforehand and
        re-inserted verbatim.

        The delete + re-insert run in one DB transaction and the file swap uses
        backup/rollback, all shielded from KeyboardInterrupt, so the filesystem and
        database never diverge."""
        key = res['key']
        real_npz, real_swc = res['real_npz'], res['real_swc']
        tmp_npz, tmp_swc = res['tmp_npz'], res['tmp_swc']
        bak_npz, bak_swc = real_npz + '.bak', real_swc + '.bak'
        with _defer_keyboard_interrupt():
            # Capture the fields the cascade would drop but that are invariant under
            # axon detection, so we can restore them after the delete.
            n_nodes, n_edges, post_has_soma = (self & key).fetch1(
                'n_nodes', 'n_edges', 'post_has_soma')
            soma_rows = (self.Soma & key).fetch(as_dict=True)
            axon_rows = (self.AxonManual & key).fetch(as_dict=True)
            master_row = {
                **key,
                'skel_file': real_npz,
                'swc_file': real_swc,
                'post_has_soma': bool(post_has_soma),
                'post_has_axon': bool(res['new_has_axon']),
                'n_nodes': int(n_nodes),
                'n_edges': int(n_edges),
            }
            restore = []
            try:
                # The new file content must sit at the real paths before insert
                # re-registers it in the external store; back up the originals so an
                # aborted commit can be rolled back to match the un-changed DB row.
                if os.path.exists(real_npz):
                    os.replace(real_npz, bak_npz)
                    restore.append((bak_npz, real_npz))
                os.replace(tmp_npz, real_npz)
                if os.path.exists(real_swc):
                    os.replace(real_swc, bak_swc)
                    restore.append((bak_swc, real_swc))
                os.replace(tmp_swc, real_swc)
                with self.connection.transaction:
                    # Cascading delete removes the stale downstream rows (and the Soma /
                    # AxonManual parts); transaction=False keeps it inside our own.
                    (self & key).delete(transaction=False, prompt=False)
                    self.insert1(master_row, allow_direct_insert=True)
                    if soma_rows:
                        self.Soma().insert(soma_rows, allow_direct_insert=True)
                    if axon_rows:
                        self.AxonManual().insert(axon_rows, allow_direct_insert=True)
                for bak, _real in restore:
                    if os.path.exists(bak):
                        os.remove(bak)
            except BaseException:
                # DB transaction already rolled back; put the old files back so they
                # still match the (unchanged) DB row.
                for bak, _real in restore:
                    if os.path.exists(bak):
                        os.replace(bak, _real)
                for tmp in (tmp_npz, tmp_swc):
                    if tmp and os.path.exists(tmp):
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass
                raise

    def rerun_axon_detection(self, restriction=None, *, processes=1, dry_run=False,
                             use_manual=True, verbose=True):
        """Re-run ONLY axon detection on already-computed final skeletons, in place.

        For each row (optionally restricted, like ``populate``) this loads the stored
        final skeleton (already warped, soma detected), resets the axon labels and
        re-runs axon detection with the *current* class-attribute parameters. Cells
        with a manual annotation in ``AxonManual`` are set from that annotation
        instead of auto-detection (unless ``use_manual=False``). When the axon
        labelling changed, the npz/swc files are rewritten and the SkelFinal row is
        deleted and re-inserted: the delete cascades to every downstream table
        (ConvexHull, MorphoPyStats, Density*, Sholl, ...), which the next ``populate``
        recomputes from the corrected skeleton. Soma, warping and node counts are not
        affected by axon detection, so the ``Soma`` (and ``AxonManual``) part rows are
        preserved verbatim across the delete.

        Parameters
        ----------
        restriction
            A DataJoint restriction selecting which rows to process (default: all).
        processes
            Number of worker processes for the CPU-bound detection (default 1). Only
            the detection is parallelised; all file/DB writes happen in the main
            process.
        dry_run
            If True, compute and report what would change without writing files or the
            database.
        use_manual
            If True (default), apply ``AxonManual`` annotations as overrides instead of
            auto-detecting for those cells.
        verbose
            Print a progress bar and a summary.

        Returns
        -------
        list of dict
            One entry per *changed* cell: ``{**key, 'old_has_axon', 'new_has_axon'}``.

        Interrupt safety
        ----------------
        Each cell's file rewrite + delete/re-insert is performed in the main process as
        one DB transaction, with the file swap backed up for rollback and the whole
        step shielded from ``KeyboardInterrupt``, so Ctrl-C only takes effect at cell
        boundaries and the database never diverges from the filesystem.
        """
        if restriction is None:
            restriction = {}
        rel = self & restriction

        axon_params = self._axon_params()
        manual_lookup = self._manual_axon_lookup(restriction) if use_manual else {}
        pk = self.heading.primary_key
        keys, npz_files, swc_files = rel.fetch('KEY', 'skel_file', 'swc_file')
        tasks = []
        skipped = 0
        n_manual = 0
        for key, npz, swc in zip(keys, npz_files, swc_files):
            if npz is None or swc is None:  # error rows without files -- cannot rerun
                skipped += 1
                continue
            manual = manual_lookup.get(tuple(key[k] for k in pk))
            if manual is not None:
                n_manual += 1
            tasks.append((key, npz.full_path, swc.full_path, axon_params, manual, dry_run))

        if verbose:
            tags = []
            if dry_run:
                tags.append("DRY RUN")
            if processes and processes > 1:
                tags.append(f"{processes} processes")
            suffix = f" [{', '.join(tags)}]" if tags else ""
            extra = f" ({skipped} skipped: no files)" if skipped else ""
            manual_note = f", {n_manual} via manual override" if n_manual else ""
            print(f"rerun_axon_detection: {len(tasks)} cells{suffix}{extra}{manual_note}")

        changed = []
        n_done = 0

        def _handle(res):
            nonlocal n_done
            n_done += 1
            if res['error'] is not None:
                warnings.warn(f"rerun_axon_detection failed for {res['key']}: {res['error']}")
                return
            if not res['changed']:
                return
            if not dry_run:
                self._commit_rerun(res)
            changed.append({**res['key'],
                            'old_has_axon': res['old_has_axon'],
                            'new_has_axon': res['new_has_axon']})

        try:
            if processes and processes > 1:
                with mp.Pool(processes) as pool:
                    for res in tqdm(pool.imap_unordered(_rerun_axon_compute, tasks),
                                    total=len(tasks), disable=not verbose):
                        _handle(res)
            else:
                for task in tqdm(tasks, disable=not verbose):
                    _handle(_rerun_axon_compute(task))
        except KeyboardInterrupt:
            print(f"\nInterrupted after {n_done}/{len(tasks)} cells; "
                  f"{len(changed)} committed. Database and files are consistent.")
            return changed

        if verbose:
            gained = sum(1 for r in changed if r['new_has_axon'] and not r['old_has_axon'])
            lost = sum(1 for r in changed if r['old_has_axon'] and not r['new_has_axon'])
            relabelled = len(changed) - gained - lost
            print(f"rerun_axon_detection: {n_done} processed, {len(changed)} changed "
                  f"(+{gained} gained axon, -{lost} lost axon, {relabelled} relabelled)"
                  + (" [DRY RUN - nothing written]" if dry_run else ""))
        return changed

    def reflatten(self, old_warper_key, new_warper_key, restriction=None, *,
                  exists='error', processes=1, dry_run=False, verbose=True):
        """Recompute ONLY the pywarper flattening for cells already finalized
        under ``old_warper_key``, writing new rows under ``new_warper_key``.

        Meant for updating the SAC surface (e.g. after collecting more SACs)
        without rerunning soma detection, axon detection, or mesh-based radius
        calibration -- add the new surface/warp (``tab_warper.tab_surface`` +
        ``tab_warper.add1``), then call this instead of a full ``populate()``.

        For each matched cell this reuses the stored raw (pre-warp) node
        positions (``skel.extra['nodes_raw']``, saved by ``warp_skeleton``),
        re-warps them through ``new_warper_key``'s SAC surface mapping, and
        keeps everything else -- edges/topology, ntype (axon labels, including
        manual corrections), radii (including a 'calibrated' key if
        SkelFinalCal already ran), node2verts/vert2node, and the soma's shape
        (axes/rotation; only its center moves) -- exactly as stored.

        A cell is skipped (warning logged, nothing written) when the fast path
        can't be trusted:
          - no ``nodes_raw`` was stored for it (skeleton predates this),
          - its soma was rerooted out of the IPL under the OLD warp (ds==1
            only) -- the reroot renumbers nodes without updating
            ``nodes_raw``, so raw/warped alignment no longer holds,
          - its soma newly lands inside the IPL exclusion zone under the NEW
            surface (ds==1 only) -- needs a full recompute to reroot there.
        Skipped cells still need a normal ``populate()``/``make()`` pass for
        the new warper key.

        Any pre-existing ``AxonManual`` rows are copied over to the new key
        verbatim -- the axon labelling itself (``ntype``) is carried forward
        exactly, so this is only bookkeeping, but note the stored AIS
        coordinates are in the OLD warped space and may drift slightly under
        the new one (they are only used as a nearest-node lookup on a future
        ``rerun_axon_detection``).

        If the source skeleton's radii already include a 'calibrated' key,
        that key is carried over to the new file too, so
        ``SkelFinalCal.populate_cheap()`` can write the new SkelFinalCal row
        without touching the mesh again. Downstream feature tables
        (ConvexHull, MorphoPyStat, Density*, Sholl, ...) key off
        SkelFinal/SkelFinalCal as usual -- a normal ``.populate()`` on them
        afterward is all they need.

        Parameters
        ----------
        old_warper_key, new_warper_key
            Restrictions each selecting exactly one row of ``self.tab_warper``
            -- the source surface/warp to reflatten FROM, and the (already
            inserted) target surface/warp to reflatten TO. Must share the
            same ``ds``.
        restriction
            Further restricts which cells (of those already finalized under
            ``old_warper_key``) to process. Default: all of them.
        exists
            'error' (default) raises if a row already exists for a cell under
            ``new_warper_key``; 'skip' leaves it alone; 'overwrite' recomputes
            and replaces it.
        processes
            Number of worker processes for the warp recompute (default 1).
        dry_run
            If True, report what would happen without writing files or the
            database.
        verbose
            Print a progress bar and a summary.

        Returns
        -------
        dict with ``'inserted'`` (list of new keys) and ``'skipped'`` (list of
        ``{**key, 'reason'}``) entries.
        """
        if exists not in {'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'error', 'skip', or 'overwrite'.")
        if restriction is None:
            restriction = {}

        old_warper_rows = (self.tab_warper & old_warper_key).fetch(as_dict=True)
        new_warper_rows = (self.tab_warper & new_warper_key).fetch(as_dict=True)
        if len(old_warper_rows) != 1:
            raise ValueError(f"old_warper_key must select exactly one Warper row, matched {len(old_warper_rows)}.")
        if len(new_warper_rows) != 1:
            raise ValueError(f"new_warper_key must select exactly one Warper row, matched {len(new_warper_rows)}.")
        old_warper_row, new_warper_row = old_warper_rows[0], new_warper_rows[0]
        if old_warper_row['ds'] != new_warper_row['ds']:
            raise ValueError(f"old_warper_key (ds={old_warper_row['ds']}) and new_warper_key "
                             f"(ds={new_warper_row['ds']}) must be the same dataset.")
        ds = int(new_warper_row['ds'])
        new_global_map_path = (self.tab_warper.tab_surface & new_warper_key).fetch1('global_map_path')
        soma_ipl_exclusion_zbounds = (-5.0, 22.0) if ds == 1 else None

        pk = self.heading.primary_key
        warper_pk = self.tab_warper.heading.primary_key
        skel_pk = [k for k in pk if k not in warper_pk]

        old_rows = (self & old_warper_key & restriction).fetch(as_dict=True)

        tasks = []
        skipped = []
        for row in tqdm(old_rows, disable=not verbose, desc='reflatten: preparing'):
            old_key = {k: row[k] for k in pk}
            if row.get('skel_file') is None:  # error row -- nothing to reflatten
                skipped.append({**old_key, 'reason': 'source row has no skel_file (errored)'})
                continue
            new_key = {**{k: row[k] for k in skel_pk}, **{k: new_warper_row[k] for k in warper_pk}}

            if self & new_key:
                if exists == 'error':
                    raise FileExistsError(f"SkelFinal row already exists for {new_key}.")
                elif exists == 'skip':
                    skipped.append({**new_key, 'reason': 'already exists'})
                    continue
                elif exists == 'overwrite' and not dry_run:
                    # cascades to downstream feature tables + this row's Soma/AxonManual
                    # parts, which get reinserted below alongside the recomputed row.
                    (self & new_key).delete(prompt=False)

            cell = row['cell']
            skel_hash = (self.tab_skel.tab_skel_params & new_key).fetch1('skel_hash')
            location = get_data_dir(ds=ds, kind='skel_final')
            skel_flat_dir = os.path.join(location, new_warper_row['warper_hash'], skel_hash)
            os.makedirs(skel_flat_dir, exist_ok=True)
            new_npz = os.path.join(skel_flat_dir, f"{cell}.npz")
            new_swc = os.path.join(skel_flat_dir, f"{cell}.swc")

            tasks.append((old_key, new_key, row['skel_file'].full_path, new_npz, new_swc,
                         new_global_map_path, soma_ipl_exclusion_zbounds, dry_run))

        if verbose:
            tags = []
            if dry_run:
                tags.append("DRY RUN")
            if processes and processes > 1:
                tags.append(f"{processes} processes")
            suffix = f" [{', '.join(tags)}]" if tags else ""
            pre_skip = f" ({len(skipped)} pre-skipped)" if skipped else ""
            print(f"reflatten: {len(tasks)} cell(s) {old_warper_key} -> {new_warper_key}{suffix}{pre_skip}")

        inserted = []

        def _handle(res):
            if res['error'] is not None:
                warnings.warn(f"reflatten failed for {res['old_key']}: {res['error']}")
                skipped.append({**res['new_key'], 'reason': res['error']})
                return
            if not res['ok']:
                warnings.warn(f"reflatten skipped {res['old_key']}: {res['skip_reason']}")
                skipped.append({**res['new_key'], 'reason': res['skip_reason']})
                return
            if dry_run:
                inserted.append(res['new_key'])
                return

            soma_rad_a_um, soma_rad_b_um, soma_rad_c_um, soma_rot = (
                self.Soma & res['old_key']).fetch1(
                    'soma_rad_a_um', 'soma_rad_b_um', 'soma_rad_c_um', 'soma_rot')
            soma_rad_um = (soma_rad_a_um * soma_rad_b_um * soma_rad_c_um) ** (1 / 3)
            soma_x_um, soma_y_um, soma_z_um = res['soma_xyz_um']

            master_row = {
                **res['new_key'],
                'skel_file': res['new_npz'],
                'swc_file': res['new_swc'],
                'post_has_soma': res['post_has_soma'],
                'post_has_axon': res['post_has_axon'],
                'n_nodes': res['n_nodes'],
                'n_edges': res['n_edges'],
            }
            soma_row = dict(
                **res['new_key'],
                soma_x_um=soma_x_um, soma_y_um=soma_y_um, soma_z_um=soma_z_um, soma_rad_um=soma_rad_um,
                soma_rad_a_um=soma_rad_a_um, soma_rad_b_um=soma_rad_b_um, soma_rad_c_um=soma_rad_c_um,
                soma_rot=soma_rot,
            )
            self.insert1(row=master_row, allow_direct_insert=True)
            self.Soma().insert1(row=soma_row, allow_direct_insert=True)

            axon_rows = (self.AxonManual & res['old_key']).fetch(as_dict=True)
            if axon_rows:
                # each row already carries old_key's pk fields (incl. axon_idx) plus its
                # secondary columns; overwrite just the pk fields that differ (the warper
                # ones) with new_key's values, leaving axon_idx and the annotation as-is.
                self.AxonManual().insert(
                    [{**r, **res['new_key']} for r in axon_rows],
                    allow_direct_insert=True,
                )
            inserted.append(res['new_key'])

        try:
            if processes and processes > 1:
                with mp.Pool(processes) as pool:
                    for res in tqdm(pool.imap_unordered(_reflatten_compute, tasks),
                                    total=len(tasks), disable=not verbose):
                        _handle(res)
            else:
                for task in tqdm(tasks, disable=not verbose):
                    _handle(_reflatten_compute(task))
        except KeyboardInterrupt:
            print(f"\nInterrupted after {len(inserted)}/{len(tasks)} cell(s) inserted "
                  f"({len(skipped)} skipped so far).")
            return {'inserted': inserted, 'skipped': skipped}

        if verbose:
            print(f"reflatten: {len(inserted)} inserted, {len(skipped)} skipped"
                  + (" [DRY RUN - nothing written]" if dry_run else ""))
        return {'inserted': inserted, 'skipped': skipped}

    def delete_reflattened_source(self, old_warper_key, new_warper_key, restriction=None, *,
                                  dry_run=True, verbose=True):
        """Delete the OLD-warper skeletons (DB rows + npz/swc files) of cells that
        :meth:`reflatten` has already fully copied to ``new_warper_key``.

        A cell's old version is deleted only if the copy is verified complete:
          - a SkelFinal row exists under ``new_warper_key`` with a Soma row,
          - its npz and swc files exist on disk, are non-empty, and are distinct
            from the old files,
          - ``n_nodes``/``n_edges``/``post_has_soma``/``post_has_axon`` match the
            old row (reflatten preserves all of these),
          - it has as many ``AxonManual`` rows as the old one.
        Anything else is skipped with a reason and left untouched.

        The delete cascades from the old row to its downstream tables
        (SkelFinalCal, ConvexHull, MorphoPyStat, Density*, ...) -- populate those
        for ``new_warper_key`` first if you still need them. Files are only removed
        after the DB delete commits, and empty ``<warper_hash>/<skel_hash>``
        directories are cleaned up.

        Parameters
        ----------
        old_warper_key, new_warper_key
            Restrictions each selecting exactly one row of ``self.tab_warper``.
        restriction
            Further restricts which cells to process. Default: all.
        dry_run
            If True (default), only report what would be deleted.

        Returns
        -------
        dict with ``'deleted'`` (list of old keys) and ``'skipped'`` (list of
        ``{**key, 'reason'}``) entries.
        """
        if restriction is None:
            restriction = {}
        old_warper_rows = (self.tab_warper & old_warper_key).fetch(as_dict=True)
        new_warper_rows = (self.tab_warper & new_warper_key).fetch(as_dict=True)
        if len(old_warper_rows) != 1:
            raise ValueError(f"old_warper_key must select exactly one Warper row, matched {len(old_warper_rows)}.")
        if len(new_warper_rows) != 1:
            raise ValueError(f"new_warper_key must select exactly one Warper row, matched {len(new_warper_rows)}.")
        old_warper_row, new_warper_row = old_warper_rows[0], new_warper_rows[0]
        if old_warper_row == new_warper_row:
            raise ValueError("old_warper_key and new_warper_key select the same Warper row.")

        pk = self.heading.primary_key
        warper_pk = self.tab_warper.heading.primary_key
        skel_pk = [k for k in pk if k not in warper_pk]
        same_cols = ('n_nodes', 'n_edges', 'post_has_soma', 'post_has_axon')

        def _nonempty(f):
            return f is not None and os.path.isfile(f.full_path) and os.path.getsize(f.full_path) > 0

        deleted, skipped = [], []
        old_rows = (self & old_warper_key & restriction).fetch(as_dict=True)
        for row in tqdm(old_rows, disable=not verbose, desc='delete_reflattened_source'):
            old_key = {k: row[k] for k in pk}
            new_key = {**{k: row[k] for k in skel_pk}, **{k: new_warper_row[k] for k in warper_pk}}

            new_rows = (self & new_key).fetch(as_dict=True)
            if not new_rows:
                skipped.append({**old_key, 'reason': 'no copy under new_warper_key'})
                continue
            new_row = new_rows[0]
            if row.get('skel_file') is None:
                skipped.append({**old_key, 'reason': 'old row has no skel_file (errored); not touched'})
                continue
            if not (_nonempty(new_row.get('skel_file')) and _nonempty(new_row.get('swc_file'))):
                skipped.append({**old_key, 'reason': 'new npz/swc missing or empty on disk'})
                continue
            old_paths = [os.path.abspath(row[c].full_path) for c in ('skel_file', 'swc_file')
                         if row.get(c) is not None]
            new_paths = [os.path.abspath(new_row[c].full_path) for c in ('skel_file', 'swc_file')]
            if set(old_paths) & set(new_paths):
                skipped.append({**old_key, 'reason': 'old and new share a file path'})
                continue
            diff = [c for c in same_cols if row[c] != new_row[c]]
            if diff:
                skipped.append({**old_key, 'reason': f"new row differs from old in {diff}"})
                continue
            if not (self.Soma & new_key):
                skipped.append({**old_key, 'reason': 'new copy has no Soma row'})
                continue
            if len(self.AxonManual & old_key) != len(self.AxonManual & new_key):
                skipped.append({**old_key, 'reason': 'AxonManual row count differs between old and new'})
                continue

            if not dry_run:
                # paths were captured above; the row (and its filepath entries) is gone after this
                (self & old_key).delete(prompt=False)
                for p in old_paths:
                    if os.path.exists(p):
                        os.remove(p)
                    try:
                        os.rmdir(os.path.dirname(p))  # only succeeds when empty
                    except OSError:
                        pass
            deleted.append(old_key)

        if verbose:
            print(f"delete_reflattened_source: {len(deleted)} "
                  + ("would be deleted" if dry_run else "deleted") + f", {len(skipped)} skipped"
                  + (" [DRY RUN - nothing deleted]" if dry_run else ""))
        return {'deleted': deleted, 'skipped': skipped}

    def correct_axon(self, keys):
        """Open the interactive manual axon-correction tool for one cell, or a whole
        batch of cells to review one after another.

        Intended for a Jupyter notebook with ``%matplotlib widget``. Shows two
        projections (a top-down xy view and a side view auto-picked as whichever of
        xz/yz has the larger spread, so the axon isn't foreshortened) with the current
        axon(s) highlighted; then:
          * left-click a neurite to add it as an axon (a cell can have more than one --
            click a second, separate neurite for a two-axon RGC),
          * right-click removes just the axon nearest the click,
          * **Remove axon** clears all axons on the cell at once (an AC false positive),
          * **Save** writes the ``AxonManual`` annotation(s) and rewrites the skeleton
            files + ``post_has_axon``, then advances to the next cell,
          * **Skip** advances without saving; **Prev**/**Next** navigate freely.
          * Keyboard: Left/Right = Prev/Next, Enter = Save, Backspace/Delete = Remove axon.

        Parameters
        ----------
        keys
            A single key (dict/KEY) for one cell, or a list of keys to review as a
            batch (e.g. from :meth:`axon_diagnostics` or a restriction's ``.fetch('KEY')``).
            The next cell's skeleton is prefetched in the background while the current
            one is on screen, so navigating rarely waits on disk I/O.

        Returns the ``_AxonReviewSession`` (kept alive so its widgets stay responsive)."""
        key_list = [keys] if isinstance(keys, dict) else list(keys)
        if not key_list:
            raise ValueError("correct_axon: no keys given")
        pk = self.heading.primary_key
        rows_by_pk = {tuple(r[k] for k in pk): r
                      for r in (self & key_list).fetch(as_dict=True)}
        rows = []
        for key in key_list:
            row = rows_by_pk.get(tuple(key[k] for k in pk))
            if row is None:
                warnings.warn(f"correct_axon: key not found, skipping: {key}")
                continue
            rows.append(row)
        if not rows:
            raise ValueError("correct_axon: none of the given keys were found")
        return _AxonReviewSession(self, rows).show()

    def remove_axons(self, restriction=None, *, note='batch remove', processes=1,
                     dry_run=False, verbose=True):
        """Batch-mark cells as having NO axon, exactly as if removed manually.

        For every row in ``restriction`` this writes an ``AxonManual`` row with
        ``manual_has_axon=0`` and then applies it (removing any axon labels, rewriting
        the npz/swc, and setting ``post_has_axon=0``) via ``rerun_axon_detection``.
        Because the annotation is stored, the removal survives future re-runs and is
        included in the AxonManual CSV export. Idempotent.

        Parameters
        ----------
        restriction
            DataJoint restriction selecting the cells whose axon to remove.
        note
            Free-text note stored on each AxonManual row (provenance).
        processes, verbose
            Forwarded to ``rerun_axon_detection`` (parallelism / logging).
        dry_run
            If True, only report how many selected cells currently have an axon; write
            nothing.

        Returns
        -------
        list of dict
            The changed cells (as returned by ``rerun_axon_detection``).
        """
        if restriction is None:
            restriction = {}
        sel = self & restriction
        keys = sel.fetch('KEY')
        n_with_axon = len(sel & 'post_has_axon=1')
        if verbose:
            print(f"[remove_axons] {len(keys)} cell(s) selected; {n_with_axon} currently "
                  f"have an axon" + (" [DRY RUN - nothing written]" if dry_run else ""))
        if dry_run:
            return []

        now = datetime.now(tz=timezone.utc)
        # delete first: a cell previously annotated with >1 axon (axon_idx>0) would
        # otherwise keep its stale extra AxonManual row(s) alongside this one.
        (self.AxonManual() & keys).delete_quick()
        self.AxonManual().insert(
            [{**key, 'axon_idx': 0, 'manual_has_axon': 0, 'ais_x_um': None,
              'ais_y_um': None, 'ais_z_um': None, 'note': note, 'annotated_at': now}
             for key in keys],
            allow_direct_insert=True,
        )
        return self.rerun_axon_detection(restriction, processes=processes,
                                         use_manual=True, verbose=verbose)

    def confirm_no_axon(self, restriction=None, *, note='confirmed no axon',
                        include_with_axon=False, processes=1, dry_run=False,
                        verbose=True):
        """Batch-record a manual confirmation that selected cells have NO axon.

        For every selected cell the auto-detector already found to have no axon
        (``post_has_axon=0``), this writes an ``AxonManual`` row with
        ``manual_has_axon=0``, pinning that result. The annotation survives future
        ``rerun_axon_detection`` calls and is included in the AxonManual CSV export, so
        the cell never has to be reviewed by hand again. Because these cells already
        have no axon, no skeleton files are rewritten -- only the annotation is stored,
        which makes this much faster than ``remove_axons`` on large selections.
        Idempotent.

        Cells that currently HAVE an axon (``post_has_axon=1``) are, by default,
        skipped and reported, since confirming "no axon" on them is almost always a
        mistake. Set ``include_with_axon=True`` to also strip the axon from those cells
        (this defers to ``rerun_axon_detection`` to rewrite their npz/swc and set
        ``post_has_axon=0``, exactly like ``remove_axons``).

        Parameters
        ----------
        restriction
            DataJoint restriction selecting the cells to confirm as having no axon.
        note
            Free-text note stored on each AxonManual row (provenance).
        include_with_axon
            If True, also confirm (and therefore remove the axon from) cells that
            currently have an axon. If False (default), such cells are skipped and
            reported.
        processes, verbose
            Forwarded to ``rerun_axon_detection`` when ``include_with_axon`` triggers a
            file rewrite (parallelism / logging).
        dry_run
            If True, only report what would be confirmed; write nothing.

        Returns
        -------
        list of dict
            The keys of the cells whose no-axon annotation was written.
        """
        if restriction is None:
            restriction = {}
        sel = self & restriction
        no_axon = sel & 'post_has_axon=0'
        with_axon = sel & 'post_has_axon=1'
        confirm_keys = no_axon.fetch('KEY')
        with_axon_keys = with_axon.fetch('KEY')
        if include_with_axon:
            confirm_keys = confirm_keys + with_axon_keys

        if verbose:
            msg = f"[confirm_no_axon] {len(confirm_keys)} cell(s) to confirm as no-axon"
            if with_axon_keys and not include_with_axon:
                msg += (f"; {len(with_axon_keys)} selected cell(s) currently HAVE an "
                        f"axon and were skipped (pass include_with_axon=True to remove)")
            elif with_axon_keys and include_with_axon:
                msg += (f" (incl. {len(with_axon_keys)} that currently have an axon and "
                        f"will have it removed)")
            print(msg + (" [DRY RUN - nothing written]" if dry_run else ""))
        if dry_run:
            return []

        now = datetime.now(tz=timezone.utc)
        # delete first: a cell previously annotated with >1 axon (axon_idx>0) would
        # otherwise keep its stale extra AxonManual row(s) alongside this one.
        (self.AxonManual() & confirm_keys).delete_quick()
        self.AxonManual().insert(
            [{**key, 'axon_idx': 0, 'manual_has_axon': 0, 'ais_x_um': None,
              'ais_y_um': None, 'ais_z_um': None, 'note': note, 'annotated_at': now}
             for key in confirm_keys],
            allow_direct_insert=True,
        )
        # Only cells that still have an axon need their files rewritten; the already
        # axonless cells are consistent, so skip the expensive skeleton reload for them.
        if include_with_axon and with_axon_keys:
            self.rerun_axon_detection(with_axon, processes=processes,
                                      use_manual=True, verbose=verbose)
        return confirm_keys

    def plot1(self, key=None, save=False):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        key = self.key_source & key
        cell, skel_file = (self & key).fetch1('cell', 'skel_file')
        skel_file = skel_file.full_path
        if not os.path.exists(skel_file):
            raise FileNotFoundError(f"Skeleton file {skel_file} does not exist.")

        skel = load_skel(skel_file, target_unit='nm')
        fig, axs = plot_skel(skel, title=str(cell), hlines=True, unit='um', scale=1e-3)
        if save:
            png_file = str(skel_file).replace('.npz', '.png')
            os.makedirs(os.path.dirname(png_file), exist_ok=True)
            fig.savefig(png_file)

        return fig, axs

    def plot_and_save_all(self, exists='skip'):
        if exists not in {'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'error', 'skip', or 'overwrite'.")
        for key in tqdm(self.fetch('KEY')):
            png_file = (self & key).fetch1('skel_file').full_path.replace('.npz', '.png')
            if os.path.isfile(png_file):
                if exists == 'skip':
                    continue
                elif exists == 'error':
                    raise FileExistsError(f"Skeleton file already exists for {key}.")
                elif exists == 'overwrite':
                    pass
            try:
                fig, axs = self.plot1(key=key, save=True)
                plt.close(fig)
            except Exception as e:
                print(f"Error processing {key}: {e}")
