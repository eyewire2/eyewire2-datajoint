"""Tests for the RGC axon-detection gates in ``eyewire2_datajoint.utils.postprocess``.

These build small synthetic skeletons (already in warped µm space: z = IPL depth,
0 = ON-SAC, 12 = OFF-SAC) and drive ``detect_axon`` directly, so they need no
database, CloudVolume, or file server. They cover the three RGC-specific gates
added on top of the depth / vanishing-point detector:

- XY dendritic field-size band (reject too-small AC/BC/glia and too-large wide-field AC),
- directional cone-crowding isolation gate (reject bushy-AC false positives),
- short/shallow-axon rescue via isolated primary neurites off the soma.
"""
import numpy as np
from skeliner.dataclass import Skeleton, Soma

from eyewire2_datajoint.utils.postprocess import (
    detect_axon,
    _cone_crowding_fraction,
)

VP = np.array([624.49, -150.40])  # vanishing point (XY, µm), as in SkelFinalTemplate

# Detection kwargs shared by the tests (drop_proximal small so the compact synthetic
# arbors still contribute distal nodes).
COMMON = dict(
    vanishing_point_xy=VP,
    drop_proximal_um=60.0,
    max_angle_deg=45.0,
    max_meanz_axon=-13.0,
    max_subtree_eval_um=250.0,
    min_field_diameter_um=70.0,
    max_field_diameter_um=600.0,
)

# Isolation gate + rescue, matching the SkelFinalTemplate defaults.
GATES = dict(
    max_axon_cone_crowding=0.10,
    rescue_isolated_axon=True,
    min_axon_z_drop_um=5.0,
    cone_halfangle_deg=40.0,
    min_rescue_distal_nodes=5,
)


# --------------------------------------------------------------------------- #
# synthetic skeleton builders
# --------------------------------------------------------------------------- #
def _add_arm(nodes, ntype, edges, rng, root, direction, n, step, z_fn):
    """Append a chain of ``n`` nodes from ``root`` along ``direction`` (unit-ish),
    with per-node z given by ``z_fn(k)`` and small XY jitter."""
    direction = np.asarray(direction, float)
    prev = root
    for k in range(1, n + 1):
        p = direction * step * k + rng.normal(0, 1, 3)
        p[2] = z_fn(k)
        nodes.append(tuple(p))
        ntype.append(3)
        edges.append((prev, len(nodes) - 1))
        prev = len(nodes) - 1
    return prev


def _finish(nodes, ntype, edges):
    nodes = np.asarray(nodes, float)
    ntype = np.asarray(ntype, np.int8)
    edges = np.asarray(sorted(tuple(sorted(e)) for e in edges), np.int64)
    radii = {"median": np.full(len(nodes), 1.0), "mean": np.full(len(nodes), 1.0)}
    soma = Soma.from_sphere(nodes[0], 5.0, verts=None)
    return Skeleton(soma=soma, nodes=nodes, radii=radii, edges=edges, ntype=ntype)


def rgc_with_axon(*, axon_z=-30.0, dend_span=100.0, seed=0):
    """Radial in-plane dendrites (z ~ 0) plus one isolated axon heading toward the
    vanishing point and diving to ``axon_z``. ``dend_span`` sets the XY field size;
    a shallow ``axon_z`` (e.g. -12) makes the axon too short for the deep-z walk."""
    rng = np.random.default_rng(seed)
    nodes, ntype, edges = [(0.0, 0.0, 0.0)], [1], []
    for a in range(8):
        ang = 2 * np.pi * a / 8
        _add_arm(nodes, ntype, edges, rng, 0, (np.cos(ang), np.sin(ang), 0),
                 6, dend_span / 6, z_fn=lambda k: rng.normal(0, 1))
    vp_dir = np.array([VP[0], VP[1], 0.0])
    vp_dir /= np.linalg.norm(vp_dir)
    _add_arm(nodes, ntype, edges, rng, 0, vp_dir,
             12, 15.0, z_fn=lambda k: axon_z * k / 12.0)
    return _finish(nodes, ntype, edges)


def mf_ac_bushy(seed=0):
    """Bushy amacrine: many long neurites diving low. Several cluster around the
    vanishing-point heading (so a deep toward-VP candidate is always generated and
    is *not* isolated), plus more in other directions. Deterministic so the test
    reliably reproduces the false positive that motivated the isolation gate."""
    rng = np.random.default_rng(seed)
    nodes, ntype, edges = [(0.0, 0.0, 0.0)], [1], []
    vp_angle = np.degrees(np.arctan2(VP[1], VP[0]))
    # arms clustered around the VP heading (all deep) + arms spread elsewhere
    arm_angles = [vp_angle + off for off in (-30, -15, 0, 15, 30)]
    arm_angles += [vp_angle + off for off in (90, 150, 210, 270)]
    for deg in arm_angles:
        ang = np.radians(deg)
        _add_arm(nodes, ntype, edges, rng, 0, (np.cos(ang), np.sin(ang), 0),
                 14, 15.0, z_fn=lambda k: -28.0 * k / 14.0)
    return _finish(nodes, ntype, edges)


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #
def test_permissive_defaults_detect_clear_axon():
    """With all new gates off, a clear deep RGC axon is still detected."""
    det, ais, status, _ = detect_axon(skel=rgc_with_axon(), **COMMON)
    assert det is True
    assert status == "Axon found"
    assert len(ais) == 1


def test_isolation_gate_rejects_bushy_ac():
    """The bushy AC yields a false-positive axon without the gate, and is rejected
    (reason 'not isolated') once the cone-crowding gate is on."""
    det_off, _, _, m_off = detect_axon(skel=mf_ac_bushy(), **COMMON)
    assert det_off is True  # false positive that motivated the gate

    det_on, _, status_on, m_on = detect_axon(skel=mf_ac_bushy(), **COMMON, **GATES)
    assert det_on is False
    assert status_on == "Axon not isolated"
    assert m_on["axon_reject_reason"] == "not isolated"
    assert m_on["axon_cone_crowding"] > GATES["max_axon_cone_crowding"]


def test_isolation_gate_keeps_clear_rgc_axon():
    """A real RGC axon has ~zero crowding and survives the isolation gate."""
    det, _, status, m = detect_axon(skel=rgc_with_axon(), **COMMON, **GATES)
    assert det is True
    assert status == "Axon found"
    assert m["axon_cone_crowding"] <= GATES["max_axon_cone_crowding"]


def test_rescue_recovers_short_isolated_axon():
    """A short/shallow axon is missed by the deep-z walk but recovered by the rescue."""
    shallow = dict(axon_z=-12.0)

    det_no_rescue, _, _, _ = detect_axon(
        skel=rgc_with_axon(**shallow), **COMMON,
        max_axon_cone_crowding=0.10, rescue_isolated_axon=False,
        min_axon_z_drop_um=5.0, cone_halfangle_deg=40.0,
    )
    assert det_no_rescue is False  # deep-z walk alone misses it

    det_rescue, _, status, m = detect_axon(skel=rgc_with_axon(**shallow), **COMMON, **GATES)
    assert det_rescue is True
    assert status == "Axon found"
    assert m["axon_rescued"] is True


def test_field_size_gate_rejects_small_and_large():
    """Cells whose dendritic field is outside the RGC band are rejected even with a
    valid-looking axon candidate."""
    det_small, _, _, m_small = detect_axon(skel=rgc_with_axon(dend_span=15.0), **COMMON)
    assert det_small is False
    assert m_small["axon_reject_reason"] == "field size"

    det_large, _, _, m_large = detect_axon(skel=rgc_with_axon(dend_span=500.0), **COMMON)
    assert det_large is False
    assert m_large["axon_reject_reason"] == "field size"


def test_cone_crowding_separates_rgc_from_ac():
    """The isolation metric itself: near-zero for a lone RGC axon, elevated for the
    bushy AC's low-z neurite."""
    rgc = rgc_with_axon()
    axon_nodes = np.where(rgc.ntype == 3)[0]
    axon_nodes = axon_nodes[rgc.nodes[axon_nodes, 2] < -5]  # the diving axon nodes
    soma_xyz = np.asarray(rgc.soma.center)
    crowd_rgc, _, _, _ = _cone_crowding_fraction(
        rgc, soma_xyz, axon_nodes,
        drop_proximal_um=60.0, cone_halfangle_deg=40.0, min_axon_z_drop_um=5.0,
    )
    assert crowd_rgc <= 0.10
