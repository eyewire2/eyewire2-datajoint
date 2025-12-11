import os
import warnings
from abc import abstractmethod

import datajoint as dj

from eyewire2_datajoint.utils import get_data_path, json_annots


class JsonStateTemplate(dj.Computed):
    database = ""
    _cave_client = None

    @property
    def definition(self):
        definition = f"""
        -> self.tab_spreadsheet_cell
        ---
        json_file : varchar(255)
        """
        return definition

    @property
    @abstractmethod
    def tab_spreadsheet_cell(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_spreadsheet_cell & "link IS NOT NULL and link != 'nan'").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, exists: str = 'error', verbose: bool = False):
        if not exists in {'accept', 'error', 'skip', 'overwrite'}:
            raise ValueError(f"Invalid value for exists: {exists}. Must be one of 'accept', 'error', or 'skip'.")

        cell, ew, row, link = (self.tab_spreadsheet_cell & key).fetch1('cell', 'ew', 'row', 'link')

        location = os.path.join(get_data_path(ew=ew), 'json')
        if not os.path.isdir(location):
            raise FileNotFoundError(f"Data path {location} does not exist.")

        link_parts = link.split('/')
        if len(link_parts) < 2:
            warnings.warn(f'Ignoring key {key} with invalid link `{link}`')
            return

        v = link_parts[-2]
        if v != 'v1':
            warnings.warn(f'Ignoring key {key} with invalid link `{link}`')
            return

        state_id = link_parts[-1]
        json_file = f'{cell}_{row}_{state_id}.json'
        json_path = os.path.join(location, json_file)

        if os.path.exists(json_path) and exists != 'overwrite':
            if exists == 'error':
                raise FileExistsError(f"Skeleton file {json_path} already exists.")
            elif exists == 'skip':
                print(f"Skipping creation of skeleton for {key} as it already exists.")
                return
            elif exists == 'accept':
                pass
        else:
            json_state = self._cave_client.state.get_state_json(state_id)
            json_annots.save_json(json_path, json_state)

        row = {**key, 'json_file': json_path}

        self.insert1(row)


class AisTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_json_state
        ---
        ais_x_um : float
        ais_y_um : float
        ais_z_um : float
        """
        return definition

    @property
    @abstractmethod
    def tab_json_state(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_json_state.proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose: bool = False):
        json_file = (self.tab_json_state & key).fetch1('json_file')
        json_state = json_annots.load_json(json_file)
        ais_annots = json_annots.extract_layer(json_state, layer_name='AIS 🐬', verbose=False)

        if ais_annots is None or len(ais_annots['annotations']) == 0:
            if verbose:
                print(f'No AIS annotation found for key {key}')
            return
        elif len(ais_annots['annotations']) > 1:
            if verbose:
                print(f'Multiple AIS annotations found for key {key}')
            return

        ais_arr = json_annots.transform_annotation_coords_to_microns(ais_annots)
        if ais_arr.shape != (1, 3):
            if verbose:
                print(f'Unexpected AIS annotation shape: {ais_arr.shape} for key {key}')
            return

        row = {**key,
               'ais_x_um': float(ais_arr[0, 0]),
               'ais_y_um': float(ais_arr[0, 1]),
               'ais_z_um': float(ais_arr[0, 2])}
        self.insert1(row)
