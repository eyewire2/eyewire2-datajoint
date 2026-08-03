import hashlib
import json
import os
import warnings
from abc import abstractmethod

import datajoint as dj
from eyewire2_datajoint.paths import get_data_dir
from eyewire2_datajoint.utils.postprocess import reanchor_soma
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from tqdm import tqdm

from eyewire2_datajoint.utils import load_skel, plot_skel
from eyewire2_datajoint.utils.e2006 import resolve_swc_path
from eyewire2_datajoint.utils.io import load_mesh


class SkelParamsTemplate(dj.Lookup):
    database = ""

    @property
    def definition(self):
        definition = f"""
        skel_kws_id : int8
        ---
        skeliner_version: varchar(31)  # version of skeliner used for skeletonization
        skel_kws: <blob>  # parameters for skeletonization
        skel_hash: varchar(32)  # hash of the skel_kws for version control
        """
        return definition

    def add1(self, skel_kws, skel_kws_id=1):
        skeliner_version = sk.__version__

        hash_dict = skel_kws.copy()
        hash_dict['skeliner_version'] = skeliner_version
        skel_hash = hashlib.md5(json.dumps(hash_dict, sort_keys=True).encode('utf-8')).hexdigest()

        self.insert1({'skel_kws_id': skel_kws_id, 'skeliner_version': skeliner_version, 'skel_kws': skel_kws,
                      'skel_hash': skel_hash})


class SkelTemplate(dj.Computed):
    database = ""
    _voxel_size_nm = (16, 16, 40)  # nm per voxel — set in subclass if different

    @property
    def definition(self):
        definition = f"""
        -> self.tab_mesh
        -> self.tab_skel_params
        ---
        n_nodes : int  # Number of nodes in the final skeleton
        n_edges : int  # Number of edges in the final skeleton
        skel_file : <filepath@data>
        """
        return definition

    class SomaCheck(dj.Part):
        @property
        def definition(self):
            definition = f"""
            -> master
            ---
            soma_annot_x_nm = NULL : float32  # annotated soma position (voxel annotation * voxel size)
            soma_annot_y_nm = NULL : float32
            soma_annot_z_nm = NULL : float32
            soma_final_x_nm = NULL : float32  # soma position of the computed skeleton
            soma_final_y_nm = NULL : float32
            soma_final_z_nm = NULL : float32
            soma_dist_nm = NULL : float32  # distance between annotated and final soma position
            """
            return definition

    @property
    @abstractmethod
    def tab_mesh(self):
        pass

    @property
    @abstractmethod
    def tab_skel_params(self):
        pass

    @property
    @abstractmethod
    def tab_soma_annotated(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_skel_params.proj() * self.tab_mesh.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def _get_data_dir(ds):
        return get_data_dir(ds=ds, kind='skel')

    @staticmethod
    def save_skel(skel_file, skel):
        skel.convert_unit(target_unit='nm')
        skel.to_npz(path=skel_file)

    def _get_soma_seed_point_nm(self, key, verbose=False):
        """Fetch the annotated soma position (voxel coords * voxel size) in nm, or None if unannotated."""
        soma_xs, soma_ys, soma_zs = (
                self.tab_soma_annotated & key).fetch(
                    'soma_annot_x_vox', 'soma_annot_y_vox', 'soma_annot_z_vox')

        soma_annot_xyz_vox = [
            (int(x), int(y), int(z))
            for x, y, z in zip(soma_xs, soma_ys, soma_zs)
            if x is not None and y is not None and z is not None
        ]

        n_soma_annots = len(soma_annot_xyz_vox)
        if n_soma_annots == 0:
            return None

        if n_soma_annots > 1 and verbose:
            warnings.warn(f"Found multiple soma annotations for {key}. Using first one.")
        return np.array(soma_annot_xyz_vox[0]) * np.array(self._voxel_size_nm)

    def _make_soma_check_row(self, key, skel, soma_seed_point_nm=None):
        """Build a SomaCheck row comparing the annotated vs. the computed skeleton's soma position."""
        if soma_seed_point_nm is None:
            soma_seed_point_nm = self._get_soma_seed_point_nm(key)

        try:
            soma_final_xyz_nm = np.asarray(skel.soma.center, dtype=float)
        except AttributeError:
            soma_final_xyz_nm = None

        row = {**key}
        if soma_seed_point_nm is not None:
            soma_seed_point_nm = np.asarray(soma_seed_point_nm, dtype=float)
            row.update(
                soma_annot_x_nm=float(soma_seed_point_nm[0]),
                soma_annot_y_nm=float(soma_seed_point_nm[1]),
                soma_annot_z_nm=float(soma_seed_point_nm[2]),
            )
        else:
            row.update(soma_annot_x_nm=None, soma_annot_y_nm=None, soma_annot_z_nm=None)

        if soma_final_xyz_nm is not None:
            row.update(
                soma_final_x_nm=float(soma_final_xyz_nm[0]),
                soma_final_y_nm=float(soma_final_xyz_nm[1]),
                soma_final_z_nm=float(soma_final_xyz_nm[2]),
            )
        else:
            row.update(soma_final_x_nm=None, soma_final_y_nm=None, soma_final_z_nm=None)

        if soma_seed_point_nm is not None and soma_final_xyz_nm is not None:
            row['soma_dist_nm'] = float(np.linalg.norm(soma_final_xyz_nm - soma_seed_point_nm))
        else:
            row['soma_dist_nm'] = None

        return row

    def update_soma_check(self, keys=None, overwrite=False, verbose=False):
        """(Re)compute SomaCheck rows comparing annotated vs. computed soma position.

        With overwrite=False (default) only keys missing a SomaCheck row are computed.
        With overwrite=True, existing rows are recomputed too, e.g. after soma
        annotations changed. In that case, the skeleton is also reanchored to the
        (possibly updated) soma seed point and the skeleton file is resaved.
        """
        todo = self if keys is None else (self & keys)
        if not overwrite:
            todo = todo - self.SomaCheck().proj()

        for key in tqdm(todo.fetch('KEY')):
            soma_seed_point_nm = self._get_soma_seed_point_nm(key, verbose=verbose)

            if overwrite:
                existing = self.SomaCheck() & key
                if existing:
                    prev_annot_nm = np.array(existing.fetch1(
                        'soma_annot_x_nm', 'soma_annot_y_nm', 'soma_annot_z_nm'), dtype=float)
                    curr_annot_nm = (
                        np.asarray(soma_seed_point_nm, dtype=float)
                        if soma_seed_point_nm is not None
                        else np.full(3, np.nan)
                    )
                    if np.allclose(prev_annot_nm, curr_annot_nm, equal_nan=True):
                        continue  # annotation unchanged, no need to load/reanchor the skeleton

            skel_file = (self & key).fetch1('skel_file').full_path
            skel = load_skel(skel_file, target_unit='nm')

            if overwrite and soma_seed_point_nm is not None:
                old_center = skel.soma.center
                skel = reanchor_soma(skel, soma_seed_point_nm, verbose=verbose)
                new_center = skel.soma.center
                if verbose:
                    print(f"Reanchored soma from {old_center} to {new_center}. "
                          f"d={1e-3*np.linalg.norm(np.asarray(new_center) - np.asarray(old_center)):.1f} µm")
                self.save_skel(skel_file, skel)

            row = self._make_soma_check_row(key, skel, soma_seed_point_nm)
            self.SomaCheck().insert1(row, replace=overwrite)

    def make(self, key, exists: str = '', verbose: bool = False, expect_soma: bool = True):
        if not exists in {'accept', 'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'accept', 'error', or 'skip'.")

        cell, ds = (self.tab_mesh.tab_cell & key).fetch1('cell', 'ds')
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file').full_path
        skel_hash = (self.tab_skel_params & key).fetch1('skel_hash')

        skel_dir = self._get_data_dir(ds)

        os.makedirs(os.path.join(skel_dir, skel_hash), exist_ok=True)
        skel_file = os.path.join(skel_dir, skel_hash, f"{cell}.npz")

        soma_seed_point_nm = self._get_soma_seed_point_nm(key, verbose=True)

        if os.path.exists(skel_file) and exists != 'overwrite':
            if exists == 'error':
                raise FileExistsError(f"Skeleton file {skel_file} already exists.")
            elif exists == 'skip':
                print(f"Skipping creation of skeleton for {key} as it already exists.")
                return
            elif exists == 'accept':
                skel = load_skel(skel_file, target_unit='nm')
        else:
            if ds == 3:  # mesh-less dataset: load the pre-existing external skeleton directly
                # `cell` is a pseudo id encoding (Helmstaedter cell_id, tracing suffix) --
                # see eyewire2_datajoint.utils.e2006 -- so resolve it to the actual
                # tracing's .swc file rather than assuming f"{cell}.swc" exists.
                swc_path = resolve_swc_path(cell, get_data_dir(ds=ds, kind='skel_source'))
                if verbose:
                    print(f"Loading external skeleton for {cell} (ds{ds}) from {swc_path}")
                skel = load_skel(swc_path, target_unit='nm')
                skel.node2verts = None
                skel.vert2node = None

                if soma_seed_point_nm is not None:
                    old_center = skel.soma.center
                    skel = reanchor_soma(skel, soma_seed_point_nm, verbose=verbose)
                    new_center = skel.soma.center
                    if verbose:
                        print(f"Reanchored soma from {old_center} to {new_center}. "
                              f"d={1e-3*np.linalg.norm(np.asarray(new_center) - np.asarray(old_center)):.1f} µm")
                elif expect_soma:
                    warnings.warn(f"No soma found for {key}. Using None.")
            else:
                skel_kws, skeliner_version = (self.tab_skel_params & key).fetch1('skel_kws', 'skeliner_version')
                if skeliner_version != sk.__version__:
                    if verbose:
                        warnings.warn(f"Skeliner version mismatch: expected {sk.__version__}, got {skeliner_version}.")

                mesh = load_mesh(mesh_file)

                if ds == 1:
                    mesh.vertices = mesh.vertices[:, [2, 1, 0]]
                    skel_kws['soma_init_guess_mode'] = 'min'

                if soma_seed_point_nm is not None:
                    skel_kws['soma_seed_point'] = soma_seed_point_nm
                    if verbose:
                        mesh_vertices = mesh.vertices.view(np.ndarray)
                        distance_to_seed = np.min(np.linalg.norm(mesh_vertices - np.asarray(soma_seed_point_nm), axis=1))
                        print(f"Distance to soma seed point: {distance_to_seed/1e3} µm")
                else:
                    if expect_soma:
                        warnings.warn(f"No soma found for {key}. Using None.")

                if verbose:
                    print(f"Skeletonizing {cell} (ds{ds}) with parameters: {skel_kws}")

                skel = sk.skeletonize(
                    mesh,
                    unit="nm",
                    verbose=verbose,
                    postprocess=False,
                    **skel_kws
                )

                if soma_seed_point_nm is not None:
                    old_center = skel.soma.center
                    skel = reanchor_soma(skel, soma_seed_point_nm, verbose=verbose)
                    new_center = skel.soma.center
                    if verbose:
                        print(f"Reanchored soma from {old_center} to {new_center}. "
                              f"d={1e-3*np.linalg.norm(np.asarray(new_center) - np.asarray(old_center)):.1f} µm")

            if os.path.exists(skel_file):
                if verbose:
                    print(f"Removing existing skeleton file {skel_file}")
                os.remove(skel_file)
            if verbose:
                print(f"Saving skeleton to {skel_file}")
            self.save_skel(skel_file, skel)

        row = {**key, 'skel_file': skel_file, 'n_nodes': len(skel.nodes), 'n_edges': len(skel.edges)}

        if verbose:
            print(f"Inserting skeleton for {row} into the database ...")

        self.insert1(row)
        self.SomaCheck().insert1(self._make_soma_check_row(key, skel, soma_seed_point_nm))

    def plot1(self, key=None, save=False):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        key = self.key_source & key
        cell, skel_file = (self & key).fetch1('cell', 'skel_file')
        skel_file = skel_file.full_path
        if not os.path.exists(skel_file):
            raise FileNotFoundError(f"Skeleton file {skel_file} does not exist.")

        skel = load_skel(skel_file, target_unit='nm')

        fig, axs = plot_skel(skel, title=str(cell), hlines=False, unit='um', scale=1e-3)

        if len(self.SomaCheck() & key) > 0:
            soma_annot_x_nm, soma_annot_y_nm, soma_annot_z_nm, soma_final_x_nm, soma_final_y_nm, soma_final_z_nm, soma_dist_nm = (
                self.SomaCheck() & key).fetch1(
                    'soma_annot_x_nm', 'soma_annot_y_nm', 'soma_annot_z_nm',
                    'soma_final_x_nm', 'soma_final_y_nm', 'soma_final_z_nm',
                    'soma_dist_nm'
                )
            
            soma_skel_x_nm, soma_skel_y_nm, soma_skel_z_nm = skel.soma.center
            if not np.allclose([soma_final_x_nm, soma_final_y_nm, soma_final_z_nm], [soma_skel_x_nm, soma_skel_y_nm, soma_skel_z_nm], atol=1e-3):
                raise ValueError(f"Soma positions do not match for {key}: SomaCheck: {[soma_final_x_nm, soma_final_y_nm, soma_final_z_nm]}, Skel: {[soma_skel_x_nm, soma_skel_y_nm, soma_skel_z_nm]}")

            if soma_annot_x_nm is not None and soma_annot_y_nm is not None and soma_annot_z_nm is not None:
                p0 = np.array([soma_annot_x_nm, soma_annot_y_nm, soma_annot_z_nm]) * 1e-3
                p1 = np.array([soma_final_x_nm, soma_final_y_nm, soma_final_z_nm]) * 1e-3

                for (i, j), ax_name in zip([(0, 1), (0, 2), (2, 1)], ['A', 'B', 'C']):
                    ax = axs[ax_name]
                    ax.plot(p0[i], p0[j], c='r', marker='o', ms=10, ls='none', label='Annoted')
                    ax.plot(p1[i], p1[j], c='c', marker='d', ms=10, ls='none', label='Estimated')
                    ax.plot([p0[i], p1[i]], [p0[j], p1[j]], 'r--', label='_')    

                axs['A'].legend()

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
