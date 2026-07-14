"""Axon-detection tests on real ``final skeleton`` SWC files in ``test_data/swc``.

The files are loaded with ``skeliner.io.load_swc`` (already in warped µm space,
z = IPL depth) and run through ``detect_axon`` using the exact parameters declared
on ``SkelFinalTemplate`` -- i.e. this exercises the production configuration.

Folder convention:
- ``RGCs_with_axon/`` -> an axon must be detected.
- ``ACs/``           -> no axon must be detected (amacrine cells have none).

Cells in ``KNOWN_FALSE_POSITIVES`` are amacrine cells that the current parameters
wrongly flag as having an axon. They are marked ``xfail`` so the suite stays green
while the bug is tracked; once the detection is fixed they will ``xpass`` and the
markers should be removed.
"""
import glob
import os

import pytest
import skeliner as sk

from eyewire2_datajoint.datajoint.tables.skel_final import SkelFinalTemplate as T
from eyewire2_datajoint.utils.postprocess import detect_axon

DATA_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "test_data", "swc")

# Production axon-detection configuration, taken straight from SkelFinalTemplate.
AXON_PARAMS = dict(
    vanishing_point_xy=T.vanishing_point_xy,
    drop_proximal_um=T.drop_proximal_um,
    max_angle_deg=T.max_angle_deg,
    max_meanz_axon=T.max_meanz_axon,
    max_ais_dist_um=T.max_ais_dist_um,
    max_ais_dz_um=T.max_ais_dz_um,
    min_field_diameter_um=T.min_field_diameter_um,
    max_field_diameter_um=T.max_field_diameter_um,
    cone_halfangle_deg=T.cone_halfangle_deg,
    max_axon_cone_crowding=T.max_axon_cone_crowding,
    axon_deep_z=T.axon_deep_z,
    min_axon_deep_nodes=T.min_axon_deep_nodes,
    min_axon_main_path_frac=T.min_axon_main_path_frac,
    rescue_isolated_axon=T.rescue_isolated_axon,
    min_axon_z_drop_um=T.min_axon_z_drop_um,
    min_rescue_distal_nodes=T.min_rescue_distal_nodes,
    max_subtree_eval_um=T.max_subtree_eval_um,
)

# Amacrine cells previously mis-detected as having an axon. Now rejected by the
# depth ("eventually below axon_deep_z") + branchiness (main-path fraction) gates.
KNOWN_FALSE_POSITIVES: set[str] = set()


def _swc_files(subdir):
    return sorted(glob.glob(os.path.join(DATA_DIR, subdir, "*.swc")))


def _cell_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def _detect(path):
    skel = sk.io.load_swc(path)
    return detect_axon(skel=skel, **AXON_PARAMS)


def _ac_cases():
    cases = []
    for path in _swc_files("ACs"):
        cid = _cell_id(path)
        marks = []
        if cid in KNOWN_FALSE_POSITIVES:
            marks.append(pytest.mark.xfail(
                reason="known false positive: amacrine cell detected as having an axon",
                strict=False,
            ))
        cases.append(pytest.param(path, marks=marks, id=cid))
    return cases


@pytest.mark.parametrize("path", _swc_files("RGCs_with_axon"), ids=_cell_id)
def test_rgc_has_axon(path):
    detected, _ais, status, _metrics = _detect(path)
    assert detected is True, f"expected an axon for RGC {_cell_id(path)}, got {status!r}"


@pytest.mark.parametrize("path", _ac_cases())
def test_ac_has_no_axon(path):
    detected, _ais, status, metrics = _detect(path)
    assert detected is False, (
        f"expected NO axon for AC {_cell_id(path)}, got {status!r} "
        f"(crowding={metrics.get('axon_cone_crowding')}, rescued={metrics.get('axon_rescued')})"
    )


def test_swc_files_present():
    """Guard against an empty/missing test_data tree silently skipping everything."""
    assert _swc_files("RGCs_with_axon"), "no RGC SWC test files found"
    assert _swc_files("ACs"), "no AC SWC test files found"
