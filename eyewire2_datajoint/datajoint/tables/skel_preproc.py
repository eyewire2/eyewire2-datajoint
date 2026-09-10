import os
import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from skeliner.dataclass import MeshComponents
from matplotlib import pyplot as plt
from tqdm import tqdm

from eyewire2_datajoint.paths import get_data_dir

from eyewire2_datajoint.utils import load_skel, plot_skel
from eyewire2_datajoint.utils.io import load_mesh


class SkelPreprocTemplate(dj.Computed):
    """Skeletonizes from a preprocessed mesh + its MeshComponents (soma, organelles,
    neurites, discarded), instead of from the raw Mesh -- see MeshPreprocTemplate.
    Parallel to SkelTemplate, which skeletonizes the raw mesh directly.

    Unlike SkelTemplate, this does not reanchor/check the soma against a manual
    annotation: soma detection is expected to be corrected at the mesh-preprocessing
    stage (MeshPreprocTemplate), not patched here.
    """
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_mesh_preproc
        -> self.tab_skel_params
        ---
        n_nodes : int  # Number of nodes in the final skeleton
        n_edges : int  # Number of edges in the final skeleton
        skel_file : <filepath@data>
        """
        return definition

    @property
    @abstractmethod
    def tab_mesh_preproc(self):
        pass

    @property
    @abstractmethod
    def tab_skel_params(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_skel_params.proj() * self.tab_mesh_preproc.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def _get_data_dir(ds):
        return get_data_dir(ds=ds, kind='skel_preproc')

    @staticmethod
    def save_skel(skel_file, skel):
        skel.convert_unit(target_unit='nm')
        skel.to_npz(path=skel_file)

    def make(self, key, exists: str = '', verbose: bool = False):
        if exists not in {'accept', 'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'accept', 'error', or 'skip'.")

        cell, ds, mesh_file, components_file = (self.tab_mesh_preproc & key).fetch1(
            'cell', 'ds', 'mesh_file', 'components_file')
        mesh_file = mesh_file.full_path
        skel_kws, skeliner_version = (self.tab_skel_params & key).fetch1('skel_kws', 'skeliner_version')
        mesh_preproc_hash = (self.tab_mesh_preproc.tab_mesh_preproc_params & key).fetch1('mesh_preproc_hash')
        skel_hash = (self.tab_skel_params & key).fetch1('skel_hash')

        skel_dir = os.path.join(self._get_data_dir(ds), mesh_preproc_hash, skel_hash)
        os.makedirs(skel_dir, exist_ok=True)
        skel_file = os.path.join(skel_dir, f"{cell}.npz")

        if os.path.exists(skel_file) and exists != 'overwrite':
            if exists == 'error':
                raise FileExistsError(f"Skeleton file {skel_file} already exists.")
            elif exists == 'skip':
                print(f"Skipping creation of skeleton for {key} as it already exists.")
                return
            elif exists == 'accept':
                skel = load_skel(skel_file, target_unit='nm')
        else:
            if skeliner_version != sk.__version__ and verbose:
                warnings.warn(f"Skeliner version mismatch: expected {sk.__version__}, got {skeliner_version}.")

            mesh = load_mesh(mesh_file)
            components = MeshComponents.from_npz(components_file)

            if verbose:
                print(f"Skeletonizing {cell} (ds{ds}) from preprocessed mesh components with parameters: {skel_kws}")

            # `components` selects skeletonize()'s preprocessing track: soma
            # detection, gap bridging and neurite pruning are skipped, since
            # they were already done upstream in MeshPreprocTemplate.make().
            skel = sk.skeletonize(
                mesh,
                components=components,
                unit="nm",
                verbose=verbose,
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
