import os
import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import pywarper
from matplotlib import pyplot as plt
from tqdm import tqdm

from eyewire2_datajoint.utils import plot_skel, load_mesh, load_skel
from eyewire2_datajoint.utils.paths import get_data_dir
from eyewire2_datajoint.utils.postprocess import finalize_skel


class SkelFinalTemplate(dj.Computed):
    database = ""
    _voxel_size_nm = (16, 16, 40)  # nm per voxel — set in subclass if different

    # Axon direction filter — override in subclass to tune or disable.
    # vanishing_point_xy: (x, y) in µm toward which all axons converge (e.g. optic disc).
    # drop_proximal_um: µm of each axon subtree (from the AIS) to ignore before measuring direction.
    # max_angle_deg: subtrees whose distal direction deviates more than this are rejected.
    # max_meanz_axon: subtrees whose mean Z (within max_subtree_eval_um) above this are not axons.
    # max_ais_dist_um: AIS nodes further than this from the soma are rejected. None disables.
    # max_ais_dz_um: AIS nodes whose Z differs from the soma Z by more than this are rejected. None disables.
    # min/max_field_diameter_um: only detect axons when the XY dendritic-field diameter (convex-hull
    #   equivalent circle, excluding the axon + soma) is within this RGC band. Below = AC/BC/glia,
    #   above = wide-field AC. None disables the respective bound.
    # max_axon_cone_crowding (+ cone_halfangle_deg): isolation gate. Reject a candidate when more than
    #   this fraction of the dendritic arbor shares its direction from the soma. None disables.
    # axon_deep_z (+ min_axon_deep_nodes): depth gate. max_meanz_axon lets an axon start shallow, but
    #   a real axon must eventually reach genuine depth: require >= min_axon_deep_nodes nodes below
    #   axon_deep_z. None disables.
    # min_axon_main_path_frac: branchiness gate. A real axon is dominated by one neurite; reject
    #   candidates whose longest-path / total-length is below this (heavily-branching trees). None disables.
    # rescue_isolated_axon: also propose short/shallow primary neurites off the soma as candidates
    #   (subject to all gates), to catch clearly-isolated axons the deep-z walk misses.
    # min_axon_z_drop_um: rescue candidates must descend at least this far below the soma in Z.
    # max_subtree_eval_um: only the first N µm of each subtree are used for Z and angle checks.
    vanishing_point_xy: np.ndarray | None = np.array([624.49147529, -150.40251013])
    drop_proximal_um: float = 180.0
    max_angle_deg: float = 45.0
    max_meanz_axon: float = -8.0
    max_ais_dist_um: float | None = 50.0  # in xy (some axons start at a primary dendrite)
    max_ais_dz_um: float | None = 10.0  # in z
    min_field_diameter_um: float | None = 70.0
    max_field_diameter_um: float | None = 600.0
    cone_halfangle_deg: float = 40.0
    max_axon_cone_crowding: float | None = 0.10
    axon_deep_z: float | None = -13.0
    min_axon_deep_nodes: int = 5
    min_axon_main_path_frac: float | None = 0.5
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
