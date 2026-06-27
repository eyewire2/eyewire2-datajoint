import hashlib
import json
import os
import warnings
from abc import abstractmethod

import datajoint as dj
import numpy as np
import skeliner as sk
from matplotlib import pyplot as plt

from eyewire2_datajoint.utils import get_data_path, save_skel_to_npz
from eyewire2_datajoint.utils.augmentation import sample_from_2d_histogram, augment_skel


class AugmentParamsTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        aug_id : tinyint unsigned
        ds : tinyint unsigned  # Dataset ID, 1 for Eyewire 1, 2 for Eyewire 2, 3 and higher for other datasets
        ---
        rotation_max : float32  # maximum +/- rotation angle in degrees. +/- 180 means full rotation
        prob_hflip : float32  # probability of flipping the skeleton horizontally
        prob_vflip : float32  # probability of flipping the skeleton vertically
        xmin : float32  # minimum x position in um
        xmax : float32  # maximum x position in um
        ymin : float32  # minimum y position in um
        ymax : float32  # maximum y position in um
        xy_grid_size : float32 # Grid size, must match bounds and xy_prob.shape
        xy_prob : <blob>  # [ny, nx] probability distribution for position sampling in um spanning bounds. Within bin assume uniform distribution.
        xy_zmax : <blob>  # [ny, nx] maximum z-value to clip data
        max_frac_removed: float32  # maximum fraction of skeleton nodes that can be removed during augmentation
        branch_drop_kws = NULL : <blob>  # kws for dropping each branch
        n_retries : int64  # number of times to retry augmentation if max_frac_removed is exceeded
        aug_hash: varchar(32)
        """
        return definition

    def add1(
            self,
            bounds,
            xy_prob: np.ndarray,
            xy_zmax: np.ndarray,
            xy_grid_size: float,
            ds,
            aug_id=1,
            rotation_max=180,
            prob_hflip=0.5,
            prob_vflip=0,  # Already covered by full rotation.
            max_frac_removed=0.3,
            n_retries=3,
            branch_drop_kws=None,
            **kwargs,
    ):
        xmin, xmax, ymin, ymax = bounds

        xy_prob = np.asarray(xy_prob)
        xy_prob = xy_prob / np.nansum(xy_prob)  # normalize

        xy_zmax = np.asarray(xy_zmax)

        if xy_prob.ndim != 2:
            raise ValueError("xy_prob must be a 2D array")
        if xy_zmax.ndim != 2:
            raise ValueError("xy_zmax must be a 2D array")

        expected_nx = int(np.round((xmax - xmin) / xy_grid_size))
        expected_ny = int(np.round((ymax - ymin) / xy_grid_size))

        if xy_prob.shape != (expected_ny, expected_nx):
            raise ValueError(
                f"xy_prob shape {xy_prob.shape} does not match expected grid "
                f"shape (ny, nx)=({expected_ny}, {expected_nx}) based on bounds {bounds} "
                f"and grid size {xy_grid_size}."
            )

        if xy_zmax.shape != (expected_ny, expected_nx):
            raise ValueError(
                f"xy_zmax shape {xy_zmax.shape} does not match expected grid "
                f"shape (ny, nx)=({expected_ny}, {expected_nx}) based on bounds {bounds} "
                f"and grid size {xy_grid_size}."
            )

        row = {
            'ds': ds,
            'aug_id': aug_id,
            'rotation_max': rotation_max,
            'xmin': xmin,
            'xmax': xmax,
            'ymin': ymin,
            'ymax': ymax,
            'xy_grid_size': xy_grid_size,
            'xy_prob': xy_prob,
            'xy_zmax': xy_zmax,
            'prob_hflip': prob_hflip,
            'prob_vflip': prob_vflip,
            'max_frac_removed': max_frac_removed,
            'n_retries': n_retries,
            'branch_drop_kws': branch_drop_kws,
        }

        hash_dict = row.copy()
        hash_dict['xy_prob'] = hash_dict['xy_prob'].tolist()  # convert
        hash_dict['xy_zmax'] = hash_dict['xy_zmax'].tolist()  # convert
        if branch_drop_kws is not None:
            hash_dict['branch_drop_kws'] = str(hash_dict['branch_drop_kws'])  # convert to string for hashing
        hash_dict.pop('aug_id')
        aug_hash = hashlib.md5(json.dumps(hash_dict, sort_keys=True).encode('utf-8')).hexdigest()

        row['aug_hash'] = aug_hash

        self.insert1(row, **kwargs)

    def plot1(self):
        xy_prob, xy_zmax = self.fetch1('xy_prob', 'xy_zmax')
        xmin, xmax, ymin, ymax, xy_grid_size = self.fetch1(
            'xmin', 'xmax', 'ymin', 'ymax', 'xy_grid_size')

        fig, axs = plt.subplots(1, 2, figsize=(12, 4))

        ax = axs[0]
        im = ax.imshow(xy_prob, vmin=0, cmap='viridis', origin='lower', extent=(xmin, xmax, ymin, ymax))
        ax.set(xlabel='X [µm]', ylabel='Y [µm]')
        plt.colorbar(im, ax=ax, label='counts')

        ax = axs[1]
        ax.imshow(xy_zmax, cmap='viridis', origin='lower', extent=(xmin, xmax, ymin, ymax))
        plt.colorbar(im, ax=ax, label='zmax [in norm. space]')
        ax.set(xlabel='X [µm]', ylabel='Y [µm]')

        plt.tight_layout()
        plt.show()


class AugmentSeedTemplate(dj.Manual):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_aug_params
        -> self.tab_skel_final
        sample_id : int64  # sample id
        ---
        sample_seed : int64  # random seed for the sample
        """
        return definition

    @property
    @abstractmethod
    def tab_aug_params(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_aug_params.proj() * self.tab_skel_final.proj()
        except (AttributeError, TypeError):
            pass

    def add_seeds(self, restriction, n_samples=3):
        keys = (self.key_source & restriction).fetch('KEY')

        seeds = np.random.randint(0, 2 ** 31 - 1, size=(len(keys), n_samples))
        rows = []
        n_samples_in_database = []
        for i, key in enumerate(keys):
            sample_ids = (self & key).fetch('sample_id')
            n_samples_in_database.append(len(sample_ids))

            if len(sample_ids) == n_samples:
                continue
            elif len(sample_ids) > n_samples:
                warnings.warn(
                    f"More samples in database ({len(sample_ids)}) than requested ({n_samples}) for key {key}.")

            for sample_id, sample_seed in enumerate(seeds[i, :], start=1):
                if sample_id in sample_ids:
                    continue
                row = dict(**key, sample_id=sample_id, sample_seed=sample_seed)
                rows.append(row)

        self.insert(rows, allow_direct_insert=True, skip_duplicates=True)


class AugmentSkelTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_aug_params
        -> self.tab_aug_seed
        -> self.tab_skel_final
        ---
        skel_file : <filepath@swcaug>  # augmented skeleton file
        aug_frac_removed : float32  # fraction of skeleton nodes removed during augmentation
        aug_n_dropped : int64  # number of branches dropped
        aug_rotation : float32  # rotation angle in degrees
        aug_hflip : tinyint unsigned  # whether the skeleton was flipped horizontally
        aug_vflip : tinyint unsigned  # whether the skeleton was flipped vertically
        aug_x_pos : float32  # x position in um
        aug_y_pos : float32  # y position in um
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

    @property
    @abstractmethod
    def tab_aug_params(self):
        pass

    @property
    @abstractmethod
    def tab_aug_seed(self):
        pass

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_aug_params.proj() * self.tab_aug_seed.proj() * self.tab_skel_final.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def load_skel(path, target_unit='um'):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        return skel

    @staticmethod
    def save_skel(skel_file, skel):
        skel.convert_unit(target_unit='um')
        save_skel_to_npz(skel, skel_file)

    def make(self, key, exists: str = 'overwrite', verbose: bool = False):
        if not exists in {'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}.")

        aug_hash = (self.tab_aug_params & key).fetch1('aug_hash')
        cell, ds, skel_file = (self.tab_skel_final & key).fetch1('cell', 'ds', 'skel_file')

        aug_params = (self.tab_aug_params & key).fetch1()
        xmin, xmax, ymin, ymax = aug_params['xmin'], aug_params['xmax'], aug_params['ymin'], aug_params['ymax']
        rotation_max = aug_params['rotation_max']
        xy_grid_size = aug_params['xy_grid_size']
        xy_prob = aug_params['xy_prob']
        xy_zmax = aug_params['xy_zmax']
        max_frac_removed = aug_params['max_frac_removed']
        n_retries = aug_params['n_retries']
        prob_hflip = aug_params['prob_hflip']
        prob_vflip = aug_params['prob_vflip']

        sample_id, sample_seed = (self.tab_aug_seed & key).fetch1('sample_id', 'sample_seed')

        sx, sy = (self.tab_skel_final.Soma & key).fetch1('soma_x_um', 'soma_y_um')

        location = os.path.join(get_data_path(ds=ds), 'swc-aug')
        if not os.path.isdir(location):
            raise FileNotFoundError(f"Data path {location} does not exist.")

        os.makedirs(os.path.join(location, aug_hash), exist_ok=True)
        skel_aug_file = os.path.join(location, aug_hash, f"{cell}_aug{sample_id}.npz")

        if os.path.exists(skel_aug_file) and exists != 'overwrite':
            if exists == 'error':
                raise FileExistsError(f"Skeleton file {skel_aug_file} already exists.")
            elif exists == 'skip':
                print(f"Skipping creation of skeleton for {key} as it already exists.")
                return
            else:
                raise NotImplementedError(f"Option exists='{exists}' not implemented.")

        skel = self.load_skel(skel_file)
        np.random.seed(sample_seed)
        aug_rotation = np.random.uniform(-rotation_max, rotation_max)
        aug_hflip = int(np.random.rand() < prob_hflip)
        aug_vflip = int(np.random.rand() < prob_vflip)

        seed2 = np.random.randint(0, 2 ** 31 - 1)
        xy_pos = sample_from_2d_histogram(xy_prob, xmin, xmax, ymin, ymax, n_samples=1, seed=seed2).squeeze()
        aug_x_pos, aug_y_pos = xy_pos

        frac_removed = np.nan

        for i in range(np.maximum(1, n_retries)):
            skel_aug, frac_removed = augment_skel(
                skel=skel,
                rotation_deg=aug_rotation,
                xy_shift=(aug_x_pos - sx, aug_y_pos - sy),
                bounds=(xmin, xmax, ymin, ymax),
                xy_grid_size=xy_grid_size,
                xy_zmax=xy_zmax,
                hflip=aug_hflip,
                vflip=aug_vflip,
            )
            if frac_removed <= max_frac_removed:
                self.save_skel(skel_aug_file, skel_aug)

                soma_x_um, soma_y_um, soma_z_um = skel_aug.soma.center
                soma_rad_a_um, soma_rad_b_um, soma_rad_c_um = skel_aug.soma.axes
                soma_rot = skel_aug.soma.R

                row = dict(
                    **key,
                    aug_n_dropped=0,
                    aug_frac_removed=frac_removed,
                    skel_file=skel_aug_file,
                    aug_rotation=aug_rotation,
                    aug_x_pos=aug_x_pos,
                    aug_y_pos=aug_y_pos,
                    aug_hflip=aug_hflip,
                    aug_vflip=aug_vflip,
                )

                row_soma = dict(
                    **key,
                    soma_x_um=soma_x_um, soma_y_um=soma_y_um, soma_z_um=soma_z_um,
                    soma_rad_a_um=soma_rad_a_um, soma_rad_b_um=soma_rad_b_um, soma_rad_c_um=soma_rad_c_um,
                    soma_rot=soma_rot,
                )

                self.insert1(row=row)
                self.Soma().insert1(row=row_soma)
                return

        raise RuntimeError(
            f"Failed to augment skeleton for {key} within {n_retries} retries. "
            f"Last fraction of nodes removed: {frac_removed:.3f} (max allowed: {max_frac_removed:.3f})."
        )

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch('KEY'))

        key = (self.key_source & key).fetch1('KEY')
        bounds = (self.tab_aug_params & key).fetch1('xmin', 'xmax', 'ymin', 'ymax')

        key.pop('sample_id')

        skel_file = (self.tab_skel_final & key).fetch1('skel_file')
        skel_aug_files = (self & key).fetch('skel_file')

        skel = self.load_skel(skel_file)
        skels_aug = [self.load_skel(f) for f in skel_aug_files]

        cmaps = ['Blues', 'Greens', 'Oranges', 'Purples', 'Greys']

        fig, axs = plt.subplots(2, 2, figsize=(12, 8), height_ratios=(3, 1))

        # XY projection
        ax = axs[0, 0]
        sk.plot2d(skel, draw_cylinders=False, ax=ax, skel_cmap='Reds', color_by='ntype')
        ax.set(title=f'Original {key["cell"]}')

        ax = axs[0, 1]
        for i, skel_aug in enumerate(skels_aug):
            cmap = cmaps[i % len(cmaps)]
            sk.plot2d(skel_aug, draw_cylinders=False, draw_edges=True, draw_skel=True,
                      ax=ax, skel_cmap=cmap, color_by='ntype')
        ax.set(title='Augmented versions')
        ax.set_xlim(bounds[0] - 50, bounds[1] + 50)
        ax.axvline(bounds[0], c='k', ls='--')
        ax.axvline(bounds[1], c='k', ls='--')
        ax.set_ylim(bounds[2] - 50, bounds[3] + 50)
        ax.axhline(bounds[2], c='k', ls='--')
        ax.axhline(bounds[3], c='k', ls='--')

        for ax in axs[0, :]:
            ax.set(xlabel='X [µm]', ylabel='Y [µm]')
            ax.set_aspect('equal', 'box')

        # XZ projection
        ax = axs[1, 0]
        sk.plot2d(skel, plane='xz', draw_cylinders=False, ax=ax, skel_cmap='Reds', color_by='ntype')

        ax = axs[1, 1]
        for i, skel_aug in enumerate(skels_aug):
            cmap = cmaps[i % len(cmaps)]
            sk.plot2d(skel_aug, plane='xz', draw_cylinders=False, draw_edges=True, draw_skel=True,
                      ax=ax, skel_cmap=cmap, color_by='ntype')

        zmin, zmax = skel.nodes[:, 2].min(), skel.nodes[:, 2].max()
        for skel_aug in skels_aug:
            zmin = min(zmin, skel_aug.nodes[:, 2].min())
            zmax = max(zmax, skel_aug.nodes[:, 2].max())

        for ax in axs[1, :]:
            ax.set(xlabel='X [µm]', ylabel='Z [µm]')
            ax.set_aspect('auto', 'box')
            ax.axhline(0, c='red', ls='--')
            ax.axhline(12, c='blue', ls='--')
            ax.set_ylim(zmin - 5, zmax + 5)

        plt.tight_layout()

        return fig, axs
