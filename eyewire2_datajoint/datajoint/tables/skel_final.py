import multiprocessing as mp
import os
import signal
import warnings
from abc import abstractmethod
from contextlib import contextmanager
from datetime import datetime, timezone

import datajoint as dj
import numpy as np
import pandas as pd
import pywarper
import skeliner as sk
from matplotlib import pyplot as plt
from tqdm import tqdm

from eyewire2_datajoint.utils import plot_skel, load_mesh, load_skel
from eyewire2_datajoint.utils.paths import get_data_dir
from eyewire2_datajoint.utils.postprocess import apply_manual_axon, finalize_skel, postprocess_axon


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
            apply_manual_axon(skel, has_axon=manual['has_axon'], ais_um=manual['ais_um'])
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


class _AxonCorrector:
    """Interactive manual axon correction for one final skeleton.

    Meant for a Jupyter notebook with ``%matplotlib widget``. Shows three orthogonal
    projections with the current axon highlighted, and supports three actions:

      * **Remove axon** button -- mark the cell as having no axon (fix an AC FP).
      * **click a neurite**    -- the nearest node becomes the AIS and its subtree the
        axon (fix an RGC FN).
      * **Save** button        -- write the ``AxonManual`` row AND rewrite the skeleton
        files + ``post_has_axon`` via the master's atomic commit.

    The action methods (``remove_axon``, ``set_axon_at``, ``save``) are plain methods
    so they can also be driven programmatically / from tests without real clicks.
    """

    _PLANES = ("xy", "xz")
    _COL = {"x": 0, "y": 1, "z": 2}
    # per-panel aspect: xy keeps true proportions; xz is stretched in z (auto) so the
    # thin IPL slab is readable -- their scaling is decoupled.
    _ASPECT = {"xy": "equal", "xz": "auto"}

    def __init__(self, table, key, skel, real_npz, real_swc):
        self.table = table
        self.key = key
        self.skel = skel
        self.real_npz = real_npz
        self.real_swc = real_swc
        self.ais_um = self._current_ais()
        self.fig = None

    def _current_ais(self):
        """AIS of the currently-labelled axon (its node nearest the soma), or None."""
        axon = np.where(self.skel.ntype == 2)[0]
        if not axon.size:
            return None
        soma = np.asarray(self.skel.soma.center)
        nearest = axon[np.argmin(np.linalg.norm(self.skel.nodes[axon] - soma, axis=1))]
        return tuple(float(c) for c in self.skel.nodes[nearest])

    # --- actions (usable without a GUI) ---------------------------------------
    def remove_axon(self):
        """Unset the axon: all axon nodes become dendrite; the cell has no axon."""
        apply_manual_axon(self.skel, has_axon=False)
        self.ais_um = None
        self._redraw()
        return self

    def set_axon_at(self, x, y, plane):
        """Set the axon to the subtree rooted at the node nearest (x, y) in ``plane``."""
        ch, cv = self._COL[plane[0]], self._COL[plane[1]]
        pts = self.skel.nodes[:, [ch, cv]]
        node = int(np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))
        self.ais_um = tuple(float(c) for c in self.skel.nodes[node])
        apply_manual_axon(self.skel, has_axon=True, ais_um=self.ais_um)
        self._redraw()
        return node

    def save(self):
        """Persist: rewrite the skeleton files + ``post_has_axon`` and record the
        manual annotation in ``AxonManual``."""
        has_axon = bool(2 in self.skel.ntype)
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

        row = {**self.key, 'manual_has_axon': int(has_axon),
               'ais_x_um': None, 'ais_y_um': None, 'ais_z_um': None,
               'note': None, 'annotated_at': datetime.now(tz=timezone.utc)}
        if has_axon and self.ais_um is not None:
            row['ais_x_um'], row['ais_y_um'], row['ais_z_um'] = (float(c) for c in self.ais_um)
        self.table.AxonManual().insert1(row, replace=True, allow_direct_insert=True)
        print(f"[correct_axon] saved cell {self.key.get('cell')}: has_axon={has_axon}")
        self._mark_saved()
        return self

    def _mark_saved(self):
        """Turn the button strip green to confirm the save (window stays open)."""
        if self.fig is None:
            return
        for btn in (getattr(self, '_btn_remove', None), getattr(self, '_btn_save', None)):
            if btn is not None:
                btn.color = 'limegreen'
                btn.hovercolor = 'limegreen'
                btn.ax.set_facecolor('limegreen')
        self.fig.canvas.draw_idle()

    def _close(self):
        """Close the interactive figure (removes the ipympl widget from the cell)."""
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
        self._plane_of = dict(zip(self.axes, self._PLANES))
        self.fig.subplots_adjust(bottom=0.2)
        self._btn_remove = Button(self.fig.add_axes([0.30, 0.03, 0.15, 0.06]), "Remove axon")
        self._btn_save = Button(self.fig.add_axes([0.55, 0.03, 0.15, 0.06]), "Save")
        self._btn_remove.on_clicked(lambda _evt: self.remove_axon())
        self._btn_save.on_clicked(lambda _evt: self.save())
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        # a stable header so successive tools don't collapse into one output cell
        try:
            self.fig.canvas.header_visible = False
        except AttributeError:
            pass
        self._redraw()
        try:
            from IPython.display import display
            display(self.fig.canvas)
        except ImportError:
            pass
        return self

    def _on_click(self, event):
        if getattr(self, '_plane_of', None) is None:
            return
        if event.inaxes not in self._plane_of or event.xdata is None:
            return
        self.set_axon_at(event.xdata, event.ydata, self._plane_of[event.inaxes])

    def _redraw(self):
        if self.fig is None:
            return
        for ax, plane in self._plane_of.items():
            ax.clear()
            sk.plot2d(self.skel, plane=plane, ax=ax, color_by="ntype", skel_cmap="Set2")
            ax.set_aspect(self._ASPECT.get(plane, "auto"))
            ax.set_title(plane)
        has = 2 in self.skel.ntype
        ais_txt = (f"  AIS≈({', '.join(f'{c:.0f}' for c in self.ais_um)})" if self.ais_um else "")
        self.fig.suptitle(f"cell {self.key.get('cell')}  |  axon: {'YES' if has else 'NO'}{ais_txt}")
        self.fig.canvas.draw_idle()


class SkelFinalTemplate(dj.Computed):
    database = ""
    _voxel_size_nm = (16, 16, 40)  # nm per voxel — set in subclass if different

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

        One row overrides axon detection for its cell: ``manual_has_axon=0`` forces
        no axon (AC false positive), ``manual_has_axon=1`` forces the axon to be the
        subtree rooted at the node nearest ``(ais_x/y/z)_um`` (RGC false negative).
        ``rerun_axon_detection`` applies these instead of auto-detection. Supports
        CSV save/restore (keyed on cell, ds) to survive table rebuilds."""

        _axon_cache_csv = None  # optional path to a CSV cache
        _CSV_COLS = ['cell', 'ds', 'manual_has_axon',
                     'ais_x_um', 'ais_y_um', 'ais_z_um', 'note', 'annotated_at']

        @property
        def definition(self):
            return """
            -> master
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

        def export_csv(self, path=None, restriction=None):
            """Write all manual annotations (a full snapshot, keyed on cell/ds) to CSV.
            Overwrites the file so the latest annotations always win."""
            if path is None:
                path = self._axon_cache_csv
            if path is None:
                raise ValueError('path must be set')
            
            rel = self if restriction is None else (self & restriction)
            rows = rel.fetch(as_dict=True)
            if not rows:
                print("[AxonManual.export_csv] no annotations to export")
                return
            df = pd.DataFrame(rows)[self._CSV_COLS]
            df.to_csv(path, index=False)
            print(f"[AxonManual.export_csv] wrote {len(df)} annotation(s) to {path}")

        def populate_from_csv(self, path=None, restriction=None, verbose=True):
            """Restore manual annotations from CSV, resolving (cell, ds) to the current
            master rows (robust to warper/skel-hash rebuilds). Existing rows are
            replaced. Returns the number of annotation rows written."""
            if path is None:
                path = self._axon_cache_csv
            if path is None:
                raise ValueError('path must be set')
                
            df = pd.read_csv(path)
            master = self._master()
            n = 0
            for _, r in df.iterrows():
                base = {'cell': int(r['cell']), 'ds': int(r['ds'])}
                sel = master & base
                if restriction is not None:
                    sel = sel & restriction
                for mkey in sel.fetch('KEY'):
                    row = {
                        **mkey,
                        'manual_has_axon': int(r['manual_has_axon']),
                        'ais_x_um': None if pd.isna(r['ais_x_um']) else float(r['ais_x_um']),
                        'ais_y_um': None if pd.isna(r['ais_y_um']) else float(r['ais_y_um']),
                        'ais_z_um': None if pd.isna(r['ais_z_um']) else float(r['ais_z_um']),
                        'note': None if pd.isna(r['note']) else str(r['note']),
                        'annotated_at': r['annotated_at'],
                    }
                    self.insert1(row, replace=True, allow_direct_insert=True)
                    n += 1
            if verbose:
                print(f"[AxonManual.populate_from_csv] restored {n} annotation(s) from {path}")
            return n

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
        mesh = load_mesh(mesh_file)
        if key["ds"] == 1:
            mesh.vertices = mesh.vertices[:, [2, 1, 0]]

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
            run_stage_soma=True,
            run_stage_warp=True,
            run_stage_axon=True,
        )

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
        """Map each manually-annotated cell's primary key -> {'has_axon', 'ais_um'}."""
        pk = self.heading.primary_key
        rel = self.AxonManual if restriction is None else (self.AxonManual & restriction)
        lookup = {}
        for r in rel.fetch(as_dict=True):
            has_axon = bool(r['manual_has_axon'])
            ais_um = None
            if has_axon and r['ais_x_um'] is not None:
                ais_um = (float(r['ais_x_um']), float(r['ais_y_um']), float(r['ais_z_um']))
            lookup[tuple(r[k] for k in pk)] = {'has_axon': has_axon, 'ais_um': ais_um}
        return lookup

    def _commit_rerun(self, res):
        """Atomically apply one recomputed cell: swap in the new npz/swc files (with
        backup/rollback) and update the row. Runs in the main process, shielded from
        KeyboardInterrupt, so the filesystem and DB are never left inconsistent."""
        real_npz, real_swc = res['real_npz'], res['real_swc']
        tmp_npz, tmp_swc = res['tmp_npz'], res['tmp_swc']
        bak_npz, bak_swc = real_npz + '.bak', real_swc + '.bak'
        with _defer_keyboard_interrupt():
            restore = []
            try:
                if os.path.exists(real_npz):
                    os.replace(real_npz, bak_npz)
                    restore.append((bak_npz, real_npz))
                os.replace(tmp_npz, real_npz)
                if os.path.exists(real_swc):
                    os.replace(real_swc, bak_swc)
                    restore.append((bak_swc, real_swc))
                os.replace(tmp_swc, real_swc)
                # Re-point skel_file/swc_file (same paths) so DataJoint re-registers the
                # new file content in the external store, and flip post_has_axon.
                self.update1({
                    **res['key'],
                    'skel_file': real_npz,
                    'swc_file': real_swc,
                    'post_has_axon': bool(res['new_has_axon']),
                })
                for bak, _real in restore:
                    if os.path.exists(bak):
                        os.remove(bak)
            except BaseException:
                # roll the files back so they still match the (un-updated) DB row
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
        labelling changed, the npz/swc files are rewritten and ``post_has_axon`` is
        updated. Soma, warping and node counts are not affected by axon detection, so
        they are left untouched (the Soma part table is not modified).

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
        Each cell's file rewrite + DB update is performed atomically in the main
        process (temp file -> ``os.replace`` with backup/rollback) and shielded from
        ``KeyboardInterrupt``, so Ctrl-C only takes effect at cell boundaries and the
        database never diverges from the filesystem.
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

    def correct_axon(self, key):
        """Open the interactive manual axon-correction tool for one cell.

        Intended for a Jupyter notebook with ``%matplotlib widget``. Shows three
        orthogonal projections with the current axon highlighted; then:
          * click **Remove axon** for an AC that was wrongly given an axon,
          * click on a neurite to make its subtree the axon (setting the AIS),
          * click **Save** to write the ``AxonManual`` annotation and rewrite the
            skeleton files + ``post_has_axon``.

        Returns the ``_AxonCorrector`` (kept alive so its widgets stay responsive)."""
        key = (self & key).fetch1('KEY')
        npz = (self & key).fetch1('skel_file').full_path
        swc = (self & key).fetch1('swc_file').full_path
        skel = load_skel(npz, target_unit='um')
        return _AxonCorrector(self, key, skel, npz, swc).show()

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
        for key in keys:
            self.AxonManual().insert1(
                {**key, 'manual_has_axon': 0, 'ais_x_um': None, 'ais_y_um': None,
                 'ais_z_um': None, 'note': note, 'annotated_at': now},
                replace=True, allow_direct_insert=True,
            )
        return self.rerun_axon_detection(restriction, processes=processes,
                                         use_manual=True, verbose=verbose)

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
