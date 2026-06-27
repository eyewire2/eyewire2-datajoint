import os
import warnings
from abc import abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed

import datajoint as dj
import numpy as np
import pywarper
from IPython.core.display_functions import display
from matplotlib import pyplot as plt
from tqdm import tqdm

from eyewire2_datajoint.utils import get_data_path, plot_skel, load_mesh, save_skel_to_npz, load_skel
from eyewire2_datajoint.utils.finalize_skeleton import finalize_skel
from eyewire2_datajoint.utils.postprocess import calibrate_radii,postprocess_axon, reroot_cellclass_based


class SkelFinalTemplate(dj.Computed):
    database = ""

    # Axon direction filter — set in subclass to enable.
    # vanishing_point_xy: (x, y) in µm toward which all axons converge (e.g. optic disc).
    # drop_proximal_um: µm of each axon subtree (from the AIS) to ignore before measuring direction.
    # max_angle_deg: subtrees whose distal direction deviates more than this are rejected as false positives.
    # max_meanz_axon: subtrees whose mean Z (within max_subtree_eval_um) above this threshold are not axons.
    # max_ais_dist_um: AIS nodes further than this from the soma are rejected. None disables the check.
    # max_subtree_eval_um: only the first N µm of each subtree (from the AIS) are used for Z and angle checks.
    vanishing_point_xy: np.ndarray | None = np.array([ 624.49147529, -150.40251013])
    drop_proximal_um: float = 180.0
    max_angle_deg: float = 45.0
    max_meanz_axon: float = -13.0
    max_ais_dist_um: float | None = 75.0
    max_subtree_eval_um: float = 250.0

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel
        -> self.tab_warper
        ---
        skel_file = NULL: <filepath@skelfin>
        swc_file = NULL: <filepath@skelfin>
        post_cellclass = NULL : varchar(8)  # Cellclass assumed during post-processing
        post_has_axon = NULL : tinyint  # Has Axon? 1 = True, 0 = False
        post_has_soma = NULL : tinyint  # Has Soma? 1 = True, 0 = False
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
            soma_rad_a_um : float32 # Semi-axis lengths **sorted** as  a ≥ b ≥ c.
            soma_rad_b_um : float32
            soma_rad_c_um : float32
            soma_rot : <blob>  # Right-handed rotation matrix whose *columns* are the principal axes expressed in world space.
            """
            return definition

    class CalibratedRadii(dj.Part):
        @property
        def definition(self):
            definition = f"""
            -> master
            ---
            post_has_cal : tinyint  # Has radius calibration? 1 = True, 0 = False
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
    @abstractmethod
    def tab_spsh_cell(self):
        pass

    @property
    @abstractmethod
    def tab_cellclass(self):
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
        save_skel_to_npz(skel, skel_file)

    def find_changed_rows(self, restr_cellclass=None, verbose=False):
        if restr_cellclass is None:
            restr_cellclass = dict()

        df = (self.tab_spsh_cell * (self & "skel_file IS NOT NULL").proj("post_cellclass")).to_pandas()

        # Fetch all spreadsheet info once
        all_spreadsheet_infos = self.tab_spsh_cell.fetch(as_dict=True)

        # Create a lookup dictionary keyed by the primary keys
        spreadsheet_lookup = {}
        pk_names = None
        if len(all_spreadsheet_infos) > 0:
            # Get the primary key names from the first entry
            pk_names = [k for k in all_spreadsheet_infos[0].keys()
                        if k in df.index.names]

            for info in all_spreadsheet_infos:
                key_tuple = tuple(info[k] for k in pk_names)
                if key_tuple in spreadsheet_lookup:
                    spreadsheet_lookup[key_tuple].append(info)
                else:
                    spreadsheet_lookup[key_tuple] = [info]

        # Fetch all cellclasses once
        all_cellclasses = (self.tab_cellclass & restr_cellclass).fetch('KEY', 'label1', as_dict=True)
        cellclass_lookup = {}
        pk_names_cc = None
        if len(all_cellclasses) > 0:
            pk_names_cc = [k for k in all_cellclasses[0].keys()
                           if k in df.index.names and k != 'label1']
            for entry in all_cellclasses:
                key_tuple = tuple(entry[k] for k in pk_names_cc)
                if key_tuple not in cellclass_lookup:
                    cellclass_lookup[key_tuple] = []
                cellclass_lookup[key_tuple].append(entry['label1'])

        df['new_cellclass'] = df.apply(
            lambda row: self.get_key_cellclass(
                dict(zip(df.index.names, row.name)),
                spreadsheet_lookup=spreadsheet_lookup,
                cellclass_lookup=cellclass_lookup,
                pk_names=pk_names,
                pk_names_cc=pk_names_cc
            ),
            axis=1
        )

        if verbose:
            display(df.head())

        has_changed = (df['new_cellclass'] != df['post_cellclass']) & (
                df['new_cellclass'].notna() | df['post_cellclass'].notna())

        return df.loc[has_changed, ['new_cellclass', 'post_cellclass']]

    def get_key_cellclass(self, key, spreadsheet_lookup=None, cellclass_lookup=None,
                          pk_names=None, pk_names_cc=None):
        # Use cached lookups if provided, otherwise fetch from database
        if spreadsheet_lookup is not None and pk_names is not None:
            # Convert key dict to tuple using the same order as when building the lookup
            key_tuple = tuple(key[k] for k in pk_names)
            spreadsheet_infos = spreadsheet_lookup.get(key_tuple, [])
        else:
            spreadsheet_infos = (self.tab_spsh_cell & key).fetch(as_dict=True)

        if len(spreadsheet_infos) == 0:
            spreadsheet_info = None
        elif len(spreadsheet_infos) == 1:
            spreadsheet_info = spreadsheet_infos[0]
        else:
            raise ValueError(f"Multiple spreadsheet entries found for {key}.")

        cellclass = infer_cellclass(spreadsheet_info=spreadsheet_info)

        if cellclass is None:
            if cellclass_lookup is not None and pk_names_cc is not None:
                key_tuple = tuple(key[k] for k in pk_names_cc)
                cellclasses = cellclass_lookup.get(key_tuple, [])
            else:
                cellclasses = (self.tab_cellclass & key).fetch('label1')

            if len(cellclasses) == 0:
                cellclass = None
            elif len(cellclasses) == 1:
                cellclass = cellclasses[0]

        return cellclass

    def get_ais_xyz_um(self, key):
        # ais_x_ums, ais_y_ums, ais_z_ums = (self.tab_ais & key).fetch('ais_x_um', 'ais_y_um', 'ais_z_um')
        # if len(ais_x_ums) == 0:
        #     ais_xyz_um = None
        # elif len(ais_x_ums) == 1:
        #     ais_xyz_um = (ais_x_ums[0], ais_y_ums[0], ais_z_ums[0])
        # else:
        #     raise ValueError(f"Multiple AIS entries found for {key}.")
        return None

    def make_compute(self, key, cellclass=None,
                     run_stage_radii=True, verbose=False, skel_file=None, mesh_file=None):
        if skel_file is None:
            skel_file = (self.tab_skel & key).fetch1('skel_file')
        if mesh_file is None:
            mesh_file = (self.tab_mesh & key).fetch1('mesh_file')

        warper_kws, pywarper_version = (self.tab_warper & key).fetch1('warper_kws', 'pywarper_version')
        if pywarper_version != pywarper.__version__:
            if verbose:
                warnings.warn(
                    f"Pywarper version mismatch: expected {pywarper.__version__}, got {pywarper_version}.")

        global_map_path = (self.tab_warper.tab_surface & key).fetch1('global_map_path')
        with np.load(global_map_path, allow_pickle=True) as data:
            global_map = dict(data)

        if cellclass is None:
            cellclass = self.get_key_cellclass(key)
        ais_xyz_um = self.get_ais_xyz_um(key)

        skel = load_skel(skel_file, target_unit='nm')
        mesh = load_mesh(mesh_file)
        if key["ds"] == 1:
            mesh.vertices = mesh.vertices[:, [2, 1, 0]]

        #if len(skel.nodes) < 30:
        #    return skel, {"ERROR": 'Too few nodes.'}

        skel_final, modification_info = finalize_skel(
            skel=skel,
            mesh=mesh,
            ais_xyz_um=ais_xyz_um,
            global_map=global_map,
            cellclass=cellclass,
            verbose=verbose,
            run_stage_soma=True,
            run_stage_warp=True,
            run_stage_class=True,
            run_stage_radii=run_stage_radii and (cellclass in ['RGC', 'AC']),
        )
        return skel_final, modification_info

    def make(self, key, cellclass=None, run_stage_radii: bool = False, exists: str = 'error', verbose: bool = False):
        if not exists in {'accept', 'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'accept', 'error', or 'skip'.")

        if verbose:
            print('Processing:', key)
        
        skel_hash = (self.tab_skel.tab_skel_params & key).fetch1('skel_hash')
        warper_hash = (self.tab_warper & key).fetch1('warper_hash')

        cell, ds, skel_file = (self.tab_skel & key).fetch1('cell', 'ds', 'skel_file')
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file')

        location = os.path.join(get_data_path(ds=ds), 'swc-final')
        if not os.path.isdir(location):
            raise FileNotFoundError(f"Data path {location} does not exist.")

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
                key=key, cellclass=cellclass,
                run_stage_radii=run_stage_radii, verbose=verbose, skel_file=skel_file, mesh_file=mesh_file)
            if modification_info.get('ERROR', None) is not None:
                self.insert1({**key})  # Set everything to NULL
                return

            skel_final.extra['postprocessing'] = modification_info
            skel_final.convert_unit(target_unit='um')

            self.save_skel(skel_final_file, skel_final)

        if skel_final is None:
            skel_final = load_skel(skel_final_file, target_unit='um')

        if not os.path.exists(skel_final_swc_file) or exists == 'overwrite':
            skel_final.to_swc(skel_final_swc_file, include_meta=True)

        post_info = skel_final.extra['postprocessing']
        post_cellclass = post_info["cellclass"]
        try:
            post_has_axon = post_info["class"]["detected_axon"]
        except KeyError:
            post_has_axon = None
        post_has_soma = 1 in skel_final.ntype  # Check if any node is labeled as soma

        row = {
            **key,
            'skel_file': skel_final_file,
            'swc_file': skel_final_swc_file,
            'post_cellclass': post_cellclass,
            'post_has_axon': int(post_has_axon) if post_has_axon is not None else None,
            'post_has_soma': int(post_has_soma) if post_has_soma is not None else None,
        }

        soma_x_um, soma_y_um, soma_z_um = skel_final.soma.center
        soma_rad_a_um, soma_rad_b_um, soma_rad_c_um = skel_final.soma.axes
        soma_rot = skel_final.soma.R

        row_soma = dict(
            **key,
            soma_x_um=soma_x_um, soma_y_um=soma_y_um, soma_z_um=soma_z_um,
            soma_rad_a_um=soma_rad_a_um, soma_rad_b_um=soma_rad_b_um, soma_rad_c_um=soma_rad_c_um,
            soma_rot=soma_rot,
        )

        post_has_cal = post_info.get('radii', None) == 'calibrated'
        row_calibration = dict(**key, post_has_cal=post_has_cal)

        self.insert1(row=row)
        self.Soma().insert1(row=row_soma)
        self.CalibratedRadii().insert1(row=row_calibration)


    def plot1(self, key=None, save=False):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        key = self.key_source & key
        cell, skel_file = (self & key).fetch1('cell', 'skel_file')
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
            png_file = str((self & key).fetch1('skel_file')).replace('.npz', '.png')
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

    def run_calibrate_radii(
            self, key, overwrite=False, verbose=False, save=False, plot=False):
        if verbose:
            print(f"Calibrating radii for {key} ...")

        skel_post_file = (self & key).fetch1('skel_file')
        skel_post = load_skel(skel_post_file, target_unit='nm')

        if skel_post.extra['postprocessing'] is None:
            skel_post.extra['postprocessing'] = dict()

        if not overwrite and skel_post.extra['postprocessing'].get('radii', '') == 'calibrated':
            if verbose:
                print(f"Radii already calibrated for {key}, skipping.")
            if save:  # Update or insert database entry
                if len(self.CalibratedRadii() & key) == 0:
                    self.CalibratedRadii().insert1({**key, 'post_has_cal': 1})
                elif len(self.CalibratedRadii() & key & "post_has_cal=1") == 0:
                    self.CalibratedRadii().update1({**key, 'post_has_cal': 1})

            return skel_post_file, skel_post

        if verbose:
            print(f"\t loading mesh ...")
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file')
        mesh = load_mesh(mesh_file)

        nodes_raw = skel_post.extra.get('nodes_raw', None)
        if nodes_raw is None:
            raise ValueError(f"Raw nodes not found in skeleton extra data for {key}, cannot calibrate radii.")
        nodes_raw = np.asarray(nodes_raw) * 1e3  # Convert to nm
        nodes_flat = skel_post.nodes.copy()

        if nodes_flat.shape != nodes_raw.shape:
            raise ValueError(f"NUmber of nodes were altered during post-processing for {key}, cannot calibrate radii.")

        if ((np.corrcoef(nodes_flat[:, 0], nodes_raw[:, 0])[0, 1] < 0.95) or
                (np.corrcoef(nodes_flat[:, 1], nodes_raw[:, 1])[0, 1] < 0.95)):
            raise ValueError(f"Order of nodes was altered during post-processing for {key}, cannot calibrate radii.")

        if np.any(np.abs(np.log10(np.ptp(nodes_flat[:, :2]) / np.ptp(nodes_raw[:, :2]))) > 0.1):
            raise ValueError(f"Radii in skeleton for {key} seem to be in incorrect units, cannot calibrate radii.")

        if verbose:
            print(f"\t calibrating radii ...")
        skel_post.nodes = nodes_raw
        calibrate_radii(skel_post, mesh, verbose=verbose)

        if verbose:
            print(f"\t finalizing ...")
        skel_post.extra['postprocessing']['radii'] = 'calibrated'
        skel_post.nodes = nodes_flat
        skel_post.convert_unit(target_unit='um')

        if plot:
            plot_skel(skel_post, title=str(os.path.basename(skel_post_file)), hlines=True, unit='um', scale=1e-3)

        if save:
            self.save_skel(skel_post_file, skel_post)
            if len(self.CalibratedRadii() & key) == 0:
                self.CalibratedRadii().insert1({**key, 'post_has_cal': 1})
            elif len(self.CalibratedRadii() & key & "post_has_cal=1") == 0:
                self.CalibratedRadii().update1({**key, 'post_has_cal': 1})

        return skel_post_file, skel_post

    def run_postprocess_axon(
            self, key, post_cellclass=None, overwrite=False, verbose=False, save=False, plot=False):
        if verbose:
            print(f"Axon post-processing for {key} ...")

        skel_post_file = (self & key).fetch1('skel_file')
        skel_post = load_skel(skel_post_file, target_unit='um')

        if skel_post.extra['postprocessing'] is None:
            skel_post.extra['postprocessing'] = dict()

        if not overwrite and skel_post.extra['postprocessing'].get('class', None) is not None:
            if verbose:
                print(f"Axon post-processing already done for {key}, skipping.")
            return skel_post_file, skel_post

        if post_cellclass is None:
            post_cellclass = self.get_key_cellclass(key)
        ais_xyz_um = self.get_ais_xyz_um(key)

        if verbose:
            print(f"\t axon post-processing for {post_cellclass=}...")

        # Reset axon:
        skel_post.ntype[skel_post.ntype == 2] = 3

        skel_post, post_info_class = postprocess_axon(
            skel=skel_post,
            cellclass=post_cellclass,
            reset_axon_ntypes=True,
            ais_xyz_um=ais_xyz_um,
            vanishing_point_xy=self.vanishing_point_xy,
            drop_proximal_um=self.drop_proximal_um,
            max_angle_deg=self.max_angle_deg,
            max_meanz_axon=self.max_meanz_axon,
            max_ais_dist_um=self.max_ais_dist_um,
            max_subtree_eval_um=self.max_subtree_eval_um,
            plot=plot,
            verbose=verbose,
        )

        if verbose:
            print(f"\t finalizing ...")
        skel_post.extra['postprocessing']['class'] = post_info_class
        skel_post.convert_unit(target_unit='um')

        if plot:
            plot_skel(skel_post, title=str(os.path.basename(skel_post_file)), hlines=True, unit='um', scale=1e-3)

        if save:
            self.save_skel(skel_post_file, skel_post)
            self.update1({**key, 'post_cellclass': post_cellclass})

        return skel_post_file, skel_post

    def run_reroot_cellclass_based(
            self, key, post_cellclass=None, overwrite=False, verbose=False, save=False, plot=False):
        if verbose:
            print(f"Rerooting cellclass-based for {key} ...")

        skel_post_file = (self & key).fetch1('skel_file')
        skel_post = load_skel(skel_post_file, target_unit='um')

        if skel_post.extra['postprocessing'] is None:
            skel_post.extra['postprocessing'] = dict()

        if not overwrite and (-1 in skel_post.ntype):
            if verbose:
                print(f"Rerooting already done for {key}, skipping.")
            return skel_post_file, skel_post

        if post_cellclass is None:
            post_cellclass = self.get_key_cellclass(key)
        if verbose:
            print(f"\t class post-processing for {post_cellclass=}...")
        skel_post = reroot_cellclass_based(
            skel=skel_post,
            cellclass=post_cellclass,
        )

        if verbose:
            print(f"\t finalizing ...")
        skel_post.convert_unit(target_unit='um')

        if plot:
            plot_skel(skel_post, title=str(os.path.basename(skel_post_file)), hlines=True, unit='um', scale=1e-3)

        if save:
            self.save_skel(skel_post_file, skel_post)
            self.update1({**key, 'post_has_soma': (1 in skel_post.ntype), 'post_cellclass': post_cellclass})

        return skel_post_file, skel_post

    def _post_make(self, key, kind, suppress_errors=True):
        """Worker function to process a single key"""
        try:
            if kind == 'radii':
                self.run_calibrate_radii(key=key, save=True, overwrite=True, plot=False, verbose=False)
            elif kind == 'axon':
                self.run_postprocess_axon(key=key, save=True, overwrite=True, plot=False, verbose=False)
            elif kind == 'reroot':
                self.run_reroot_cellclass_based(key=key, save=True, overwrite=True, plot=False, verbose=False)
            else:
                raise ValueError(f"Unknown kind: {kind}")
            return key, True, None
        except KeyboardInterrupt as e:
            raise e
        except Exception as e:
            if not suppress_errors:
                raise e
            return key, False, str(e)


    def post_populate(self, keys, kind='radii', processes=10, suppress_errors=True):
        if kind not in {'radii', 'axon', 'reroot'}:
            raise ValueError(f"Unknown kind: {kind}")

        failed_keys = []
        with ProcessPoolExecutor(max_workers=processes) as executor:
            future_to_key = {executor.submit(self._post_make, key, kind, suppress_errors): key for key in keys}

            with tqdm(total=len(keys)) as pbar:
                for future in as_completed(future_to_key):
                    key, success, error = future.result()

                    if not success:
                        print(f"Failed: {key} - Error: {error}")
                        failed_keys.append(key)

                    pbar.update(1)
        return failed_keys

def infer_cellclass(spreadsheet_info: dict | None) -> str | None:
    if spreadsheet_info is None:
        return None
    if spreadsheet_info.get('cellclass', False):
        return str(spreadsheet_info['cellclass'])[:8]
    if spreadsheet_info.get('cellclass_alt', False):
        return str(spreadsheet_info['cellclass_alt'])[:8]
    return None
