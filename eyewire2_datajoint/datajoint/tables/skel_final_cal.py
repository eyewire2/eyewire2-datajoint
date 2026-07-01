import os
from abc import abstractmethod

import datajoint as dj
import numpy as np

from eyewire2_datajoint.utils import load_mesh, load_skel
from eyewire2_datajoint.utils.io import skel_to_df
from eyewire2_datajoint.utils.postprocess import calibrate_radii


class SkelFinalCalTemplate(dj.Computed):
    """Calibrates skeleton radii against the mesh and writes a dedicated SWC.

    The npz file referenced by SkelFinal is updated in-place: a 'calibrated'
    key is added to skel.radii.  A new *_cal.swc file is written alongside it
    so downstream tools can use the calibrated radii without parsing the npz.

    Calibration is performed in raw (unwarped) node space because ray-casting
    must agree with the mesh geometry.  The warped node positions are restored
    afterward; only the radii dict is changed.
    """
    database = ""

    @property
    def definition(self):
        definition = f"""
        -> self.tab_skel_final
        ---
        swc_cal_file = NULL : <filepath@data>
        """
        return definition

    @property
    @abstractmethod
    def tab_skel_final(self):
        pass

    @property
    @abstractmethod
    def tab_mesh(self):
        pass

    @property
    def key_source(self):
        try:
            return (self.tab_skel_final & "skel_file IS NOT NULL").proj()
        except (AttributeError, TypeError):
            pass

    def make(self, key, verbose=False):
        skel_file = (self.tab_skel_final & key).fetch1('skel_file').full_path
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file').full_path

        skel = load_skel(skel_file, target_unit='nm')
        mesh = load_mesh(mesh_file)

        nodes_raw = skel.extra.get('nodes_raw', None)
        if nodes_raw is None:
            raise ValueError(
                f"'nodes_raw' not found in skeleton extra data for {key}. "
                "Cannot calibrate radii without pre-warp node positions."
            )
        nodes_raw_nm = np.asarray(nodes_raw) * 1e3  # µm → nm (nodes_raw stored in µm)
        nodes_warped = skel.nodes.copy()

        if nodes_warped.shape != nodes_raw_nm.shape:
            raise ValueError(
                f"Node count changed during post-processing for {key}; cannot calibrate radii."
            )

        # Calibrate using unwarped positions (mesh is in raw space)
        skel.nodes = nodes_raw_nm
        calibrate_radii(skel, mesh, verbose=verbose)
        skel.nodes = nodes_warped  # restore warped positions

        skel.extra.setdefault('postprocessing', {})['radii'] = 'calibrated'
        skel.convert_unit(target_unit='um')

        # Overwrite npz in-place (adds 'calibrated' key to skel.radii)
        skel.to_npz(skel_file)

        # Write calibrated SWC alongside the npz
        swc_cal_file = str(skel_file).replace('.npz', '_cal.swc')
        df = skel_to_df(skel, radius_metric='calibrated')
        df.to_csv(swc_cal_file, sep=' ', index=False, header=False)

        self.insert1({**key, 'swc_cal_file': swc_cal_file})
