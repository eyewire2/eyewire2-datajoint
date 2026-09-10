import hashlib
import json
import os
import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from skeliner.dataclass import MeshComponents
from skeliner.plot.vis2d import diagnose_components
from matplotlib import pyplot as plt

from eyewire2_datajoint.paths import get_data_dir
from eyewire2_datajoint.utils.io import load_mesh
from eyewire2_datajoint.utils.mesh_io import save_mesh_npz

from .mesh import MeshTemplate


class MeshPreprocParamsTemplate(dj.Lookup):
    database = ""

    @property
    def definition(self):
        definition = f"""
        mesh_preproc_kws_id : int8
        ---
        skeliner_version: varchar(31)  # version of skeliner used for preprocessing
        mesh_preproc_kws: <blob>  # parameters for sk.preprocess
        mesh_preproc_hash: varchar(32)  # hash of the mesh_preproc_kws for version control
        """
        return definition

    def add1(self, mesh_preproc_kws, mesh_preproc_kws_id=1):
        skeliner_version = sk.__version__

        hash_dict = mesh_preproc_kws.copy()
        hash_dict['skeliner_version'] = skeliner_version
        mesh_preproc_hash = hashlib.md5(json.dumps(hash_dict, sort_keys=True).encode('utf-8')).hexdigest()

        self.insert1({
            'mesh_preproc_kws_id': mesh_preproc_kws_id,
            'skeliner_version': skeliner_version,
            'mesh_preproc_kws': mesh_preproc_kws,
            'mesh_preproc_hash': mesh_preproc_hash,
        })


class MeshPreprocTemplate(dj.Computed):
    """Preprocesses a raw Mesh via skeliner's sk.preprocess (parallel to Skel;
    both are computed directly from the raw Mesh, independently of each other).
    """
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_mesh
        -> self.tab_mesh_preproc_params
        ---
        n_neurites : int  # number of neurite components found by break_up_mesh
        n_organelle_faces : int  # number of faces classified as organelle (pocket | isolated | expanded | manual)
        n_discarded : int  # number of small leftover fragments not claimed by soma/organelles/neurites
        has_soma : bool  # whether a soma was detected
        mesh_file : <filepath@data>  # cleaned/preprocessed mesh (gaps stitched, fusions removed)
        components_file : <filepath@data>  # MeshComponents (soma, organelles, neurites, discarded)
        """
        return definition

    @property
    @abstractmethod
    def tab_mesh(self):
        pass

    @property
    @abstractmethod
    def tab_mesh_preproc_params(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_mesh_preproc_params.proj() * self.tab_mesh.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def _get_data_dir(ds):
        return get_data_dir(ds=ds, kind='mesh_preproc')

    @staticmethod
    def _save_mesh(mesh, mesh_file):
        """Save a preprocessed trimesh.Trimesh to disk as .npz.

        Vertex and face order are preserved exactly, which the sibling components_file
        depends on -- its Organelles masks are per-face arrays indexing this mesh.
        """
        return save_mesh_npz(mesh, mesh_file)

    def make(self, key, exists: str = 'skip', verbose: bool = False):
        if exists not in {'accept', 'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'accept', 'error', 'skip', or 'overwrite'.")

        cell, ds = (self.tab_mesh.tab_cell & key).fetch1('cell', 'ds')
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file').full_path
        mesh_preproc_kws, skeliner_version, mesh_preproc_hash = (
            self.tab_mesh_preproc_params & key).fetch1('mesh_preproc_kws', 'skeliner_version', 'mesh_preproc_hash')

        if skeliner_version != sk.__version__ and verbose:
            warnings.warn(f"Skeliner version mismatch: expected {sk.__version__}, got {skeliner_version}.")

        preproc_dir = os.path.join(self._get_data_dir(ds), mesh_preproc_hash)
        os.makedirs(preproc_dir, exist_ok=True)
        out_mesh_file = os.path.join(preproc_dir, f"{cell}.npz")
        out_components_file = os.path.join(preproc_dir, f"{cell}_components.npz")

        # A mesh preprocessed before the switch to npz still counts as already computed,
        # so changing the storage format does not silently invalidate every existing
        # mesh_preproc_hash directory and trigger a full recompute.
        existing_mesh_file = MeshTemplate._resolve_existing(out_mesh_file)

        if existing_mesh_file is not None and os.path.exists(out_components_file) and exists != 'overwrite':
            if exists == 'error':
                raise FileExistsError(f"Preprocessed mesh {existing_mesh_file} already exists.")
            elif exists == 'skip':
                print(f"Skipping creation of preprocessed mesh for {key} as it already exists.")
                return
            elif exists == 'accept':
                out_mesh_file = existing_mesh_file
                components = MeshComponents.from_npz(out_components_file)
        else:
            mesh = load_mesh(mesh_file)

            if ds == 1:
                mesh.vertices = mesh.vertices[:, [2, 1, 0]]

            if verbose:
                print(f"Preprocessing {cell} (ds{ds}) with parameters: {mesh_preproc_kws}")

            mesh_proc, components = sk.preprocess(mesh, verbose=verbose, **mesh_preproc_kws)

            if verbose:
                print(f"Saving preprocessed mesh to {out_mesh_file}")
            # _save_mesh writes atomically, so it overwrites any stale file in place.
            out_mesh_file = self._save_mesh(mesh_proc, out_mesh_file)
            components.to_npz(out_components_file)

        row = {
            **key,
            'n_neurites': len(components.neurites),
            'n_organelle_faces': int(components.organelles.mask.sum()),
            'n_discarded': len(components.discarded),
            'has_soma': components.soma is not None,
            'mesh_file': out_mesh_file,
            'components_file': out_components_file,
        }

        if verbose:
            print(f"Inserting preprocessed mesh for {row} into the database ...")

        self.insert1(row)

    def plot1(self, key=None, save=False):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        key = self.key_source & key
        cell, mesh_file, components_file = (self & key).fetch1('cell', 'mesh_file', 'components_file')
        mesh_file = mesh_file.full_path
        if not os.path.exists(mesh_file):
            raise FileNotFoundError(f"Preprocessed mesh file {mesh_file} does not exist.")

        mesh = load_mesh(mesh_file)
        components = MeshComponents.from_npz(components_file)

        fig, axs = diagnose_components(mesh=mesh, components=components, figsize=(8, 8))
        fig.suptitle(str(cell))

        if save:
            png_file = str(components_file).replace('.npz', '.png')
            os.makedirs(os.path.dirname(png_file), exist_ok=True)
            fig.savefig(png_file)

        return fig, axs

    def plot_and_save_all(self, exists='skip'):
        if exists not in {'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'error', 'skip', or 'overwrite'.")
        from tqdm import tqdm
        for key in tqdm(self.fetch('KEY')):
            png_file = str((self & key).fetch1('components_file')).replace('.npz', '.png')
            if os.path.isfile(png_file):
                if exists == 'skip':
                    continue
                elif exists == 'error':
                    raise FileExistsError(f"Diagnostic plot already exists for {key}.")
                elif exists == 'overwrite':
                    pass
            try:
                fig, axs = self.plot1(key=key, save=True)
                plt.close(fig)
            except Exception as e:
                print(f"Error processing {key}: {e}")
