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
from eyewire2_datajoint.utils.mesh_io import load_mesh_components_npz, save_mesh_npz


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
        mesh_file : <filepath@data>  # preprocessed mesh (gaps stitched, fusions removed) + MeshComponents (soma, organelles, neurites, discarded) in one npz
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
    def _save_mesh(mesh, components, mesh_file):
        """Save a preprocessed trimesh.Trimesh and its MeshComponents as one .npz.

        They share a file because they are only meaningful together: the Organelles
        masks are per-face arrays indexing exactly this mesh, in exactly this order.
        """
        return save_mesh_npz(mesh, mesh_file, components=components)

    # `make` is split into DataJoint's tripartite fetch/compute/insert form so that
    # sk.preprocess -- minutes to hours on a large cell -- runs *outside* the database
    # transaction. A plain `make` runs entirely inside one: the server drops the idle
    # connection (wait_timeout) while skeliner works, and DataJoint refuses to
    # reconnect mid-transaction, so the populate dies with "Lost connection to MySQL
    # server during query". Split this way only the cheap fetches and the insert touch
    # the database, and a connection lost during the computation is transparently
    # re-established (dj.config['database.reconnect'], on by default).
    def make_fetch(self, key, exists: str = 'skip', verbose: bool = False):
        """Read the (small) inputs of one job.

        DataJoint calls this twice -- once before the computation and once inside the
        final transaction -- and compares the two results to detect upstream changes,
        so it must stay cheap and deterministic. Anything `make_compute` needs has to
        travel in the returned tuple: populate's `make_kwargs` reach this method only.
        """
        if exists not in {'accept', 'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'accept', 'error', 'skip', or 'overwrite'.")

        cell, ds = (self.tab_mesh.tab_cell & key).fetch1('cell', 'ds')
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file').full_path
        mesh_preproc_kws, skeliner_version, mesh_preproc_hash = (
            self.tab_mesh_preproc_params & key).fetch1('mesh_preproc_kws', 'skeliner_version', 'mesh_preproc_hash')

        return cell, ds, str(mesh_file), mesh_preproc_kws, skeliner_version, mesh_preproc_hash, exists, verbose

    def make_compute(self, key, cell, ds, mesh_file, mesh_preproc_kws, skeliner_version,
                     mesh_preproc_hash, exists, verbose):
        """Preprocess the mesh and write it to the store. No database access here."""
        if skeliner_version != sk.__version__ and verbose:
            warnings.warn(f"Skeliner version mismatch: expected {sk.__version__}, got {skeliner_version}.")

        preproc_dir = os.path.join(self._get_data_dir(ds), mesh_preproc_hash)
        os.makedirs(preproc_dir, exist_ok=True)
        out_mesh_file = os.path.join(preproc_dir, f"{cell}.npz")

        if os.path.exists(out_mesh_file) and exists != 'overwrite':
            if exists == 'error':
                raise FileExistsError(f"Preprocessed mesh {out_mesh_file} already exists.")
            elif exists == 'skip':
                print(f"Skipping creation of preprocessed mesh for {key} as it already exists.")
                return None, verbose
            elif exists == 'accept':
                # The components are members of the mesh archive; skeliner's reader
                # ignores the geometry members, so there is no need to load the mesh.
                components = MeshComponents.from_npz(out_mesh_file)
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
            out_mesh_file = self._save_mesh(mesh_proc, components, out_mesh_file)

        row = {
            **key,
            'n_neurites': len(components.neurites),
            'n_organelle_faces': int(components.organelles.mask.sum()),
            'n_discarded': len(components.discarded),
            'has_soma': components.soma is not None,
            'mesh_file': out_mesh_file,
        }

        return row, verbose

    def make_insert(self, key, row, verbose):
        if row is None:
            # exists='skip' and the preprocessed mesh was already there: leave the key
            # unpopulated, exactly as the single-step make used to.
            return

        if verbose:
            print(f"Inserting preprocessed mesh for {row} into the database ...")

        self.insert1(row)

    def plot1(self, key=None, save=False):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        key = self.key_source & key
        cell, mesh_file = (self & key).fetch1('cell', 'mesh_file')
        mesh_file = mesh_file.full_path
        if not os.path.exists(mesh_file):
            raise FileNotFoundError(f"Preprocessed mesh file {mesh_file} does not exist.")

        mesh, components = load_mesh_components_npz(mesh_file)

        fig, axs = diagnose_components(mesh=mesh, components=components, figsize=(8, 8))
        fig.suptitle(str(cell))

        if save:
            png_file = mesh_file.replace('.npz', '.png')
            os.makedirs(os.path.dirname(png_file), exist_ok=True)
            fig.savefig(png_file)

        return fig, axs

    def plot_and_save_all(self, exists='skip'):
        if exists not in {'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'error', 'skip', or 'overwrite'.")
        from tqdm import tqdm
        for key in tqdm(self.fetch('KEY')):
            png_file = (self & key).fetch1('mesh_file').full_path.replace('.npz', '.png')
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
