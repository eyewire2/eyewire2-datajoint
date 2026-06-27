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
        json_file : <filepath@json>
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

        cell, ds, row, link = (self.tab_spreadsheet_cell & key).fetch1('cell', 'ds', 'row', 'link')

        location = os.path.join(get_data_path(ds=ds), 'json')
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


class JsonAnnotsTemplate(dj.Computed):
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_json_state
        ---
        n_nucleus : int
        n_soma : int
        n_true_end : int
        n_cant_fix : int
        n_hits_edge : int
        n_ais : int
        ais_x_um = null : float32
        ais_y_um = null : float32
        ais_z_um = null : float32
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

        if not json_annots.cell_in_json(json_state, key['cell']):
            if verbose:
                print(f'Cell {key["cell"]} not found in JSON segments for key {key}; skipping (likely mismatched link)')
            return

        row = {**key,
               'n_nucleus':   json_annots.count_layer_annotations(json_state, 'nucleus'),
               'n_soma':      json_annots.count_layer_annotations(json_state, 'soma'),
               'n_true_end':  json_annots.count_layer_annotations(json_state, 'true end'),
               'n_cant_fix':  json_annots.count_layer_annotations(json_state, "can't fix"),
               'n_hits_edge': json_annots.count_layer_annotations(json_state, 'hits edge'),
               'n_ais':       json_annots.count_layer_annotations(json_state, 'ais')}

        if row['n_ais'] == 1:
            ais_layers = [l for l in json_state.get('layers', [])
                          if l.get('type') == 'annotation'
                          and 'ais' in l.get('name', '').lower()
                          and len(l.get('annotations', [])) == 1]
            if len(ais_layers) == 1:
                try:
                    ais_arr = json_annots.transform_annotation_coords_to_microns(ais_layers[0])
                    if ais_arr.shape == (1, 3):
                        row['ais_x_um'] = float(ais_arr[0, 0])
                        row['ais_y_um'] = float(ais_arr[0, 1])
                        row['ais_z_um'] = float(ais_arr[0, 2])
                    elif verbose:
                        print(f'Unexpected AIS annotation shape {ais_arr.shape} for key {key}')
                except (ValueError, AssertionError, KeyError) as e:
                    if verbose:
                        print(f'Could not extract AIS coords for key {key}: {e}')

        self.insert1(row)