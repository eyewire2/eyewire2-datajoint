import hashlib
import json
import os
import warnings
from abc import abstractmethod

import datajoint as dj
from eyewire2_datajoint.utils.paths import get_data_dir
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt
from tqdm import tqdm

from eyewire2_datajoint.utils import load_skel, plot_skel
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

    def make(self, key, exists: str = '', verbose: bool = False, expect_soma: bool = True):
        if not exists in {'accept', 'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'accept', 'error', or 'skip'.")

        cell, ds = (self.tab_mesh.tab_cell & key).fetch1('cell', 'ds')
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file').full_path
        skel_hash = (self.tab_skel_params & key).fetch1('skel_hash')

        skel_dir = self._get_data_dir(ds)

        os.makedirs(os.path.join(skel_dir, skel_hash), exist_ok=True)
        skel_file = os.path.join(skel_dir, skel_hash, f"{cell}.npz")

        if os.path.exists(skel_file) and exists != 'overwrite':
            if exists == 'error':
                raise FileExistsError(f"Skeleton file {skel_file} already exists.")
            elif exists == 'skip':
                print(f"Skipping creation of skeleton for {key} as it already exists.")
                return
            elif exists == 'accept':
                skel = load_skel(skel_file, target_unit='nm')
        else:
            skel_kws, skeliner_version = (self.tab_skel_params & key).fetch1('skel_kws', 'skeliner_version')
            if skeliner_version != sk.__version__:
                if verbose:
                    warnings.warn(f"Skeliner version mismatch: expected {sk.__version__}, got {skeliner_version}.")

            if verbose:
                print(f"Skeletonizing {cell} (ds{ds}) with parameters: {skel_kws}")

            soma_xs, soma_ys, soma_zs = (
                    self.tab_soma_annotated & key).fetch(
                        'soma_annot_x_vox', 'soma_annot_y_vox', 'soma_annot_z_vox')

            soma_annot_xyz_vox = [
                (int(x), int(y), int(z))
                for x, y, z in zip(soma_xs, soma_ys, soma_zs)
                if x is not None and y is not None and z is not None
            ]

            n_soma_annots = len(soma_annot_xyz_vox)

            if n_soma_annots >= 1:
                if n_soma_annots > 1:
                    warnings.warn(f"Found multiple soma annotations for {key}. Using first one.")
                soma_seed_point_nm = np.array(soma_annot_xyz_vox[0]) * np.array(self._voxel_size_nm)
            else:
                if expect_soma:
                    warnings.warn(f"No soma found for {key}. Using None.")
                soma_seed_point_nm = None

            mesh = load_mesh(mesh_file)

            if ds == 1:
                mesh.vertices = mesh.vertices[:, [2, 1, 0]]
                skel_kws['soma_init_guess_mode'] = 'min'

            skel = sk.skeletonize(
                mesh,
                unit="nm",
                verbose=verbose,
                soma_seed_point=soma_seed_point_nm,
                postprocess=False,
                **skel_kws
            )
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
