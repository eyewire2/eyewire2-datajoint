from abc import abstractmethod

import datajoint as dj
import numpy as np
from matplotlib import pyplot as plt


# ----------------------------------------------------------------------------
# IPL geometry in this dataset's z-coordinates (microns).
#
# Anchors (Bae et al. 2018, normalized IPL depth: 0 = INL border, 1 = GCL):
#     ON  SAC band : depth 0.62  ->  z = 0
#     OFF SAC band : depth 0.28  ->  z = 12
#
# The z <-> depth map is linear through these two points. From it, the IPL
# borders fall at  z(INL) ~ +21.9  and  z(GCL) ~ -13.4.
# ----------------------------------------------------------------------------
Z_ON,  D_ON  = 0.0,  0.62      # ON SAC band  (inner / GCL side)
Z_OFF, D_OFF = 12.0, 0.28      # OFF SAC band (outer / INL side)

_DEPTH_PER_UM = (D_ON - D_OFF) / (Z_ON - Z_OFF)   # ~ -0.028333 depth / um


def z_to_depth(z):
    """Normalized IPL depth (0 = INL, 1 = GCL) for a z-coordinate in um."""
    return D_ON + (np.asarray(z, dtype=float) - Z_ON) * _DEPTH_PER_UM


def depth_to_z(d):
    """z-coordinate (um) for a normalized IPL depth."""
    return Z_ON + (np.asarray(d, dtype=float) - D_ON) / _DEPTH_PER_UM


Z_INL = float(depth_to_z(0.0))   # ~ +21.9  outer IPL border
Z_GCL = float(depth_to_z(1.0))   # ~ -13.4  inner IPL border


# ----------------------------------------------------------------------------
# Layer definition. Both conventions use a single uniform layer width, with the
# grid continued above the INL (L0) and below the GCL (LY, LZ).
#
#   "paper"    : equal IPL-depth tenths (Bae et al. 2018). L1..L9 tile depth
#                0.0-0.9, LX is the innermost tenth (0.9-1.0, down to the GCL).
#                L0 (above the INL) and LY/LZ (below the GCL) continue the SAME
#                uniform grid -- every layer is one IPL-tenth wide (~3.53 um).
#                SACs land *inside* L3 and L7 (not at their centers), matching
#                the paper. Use this for precision.
#
#   "sac_slab" : your original fixed 3 um slabs anchored at the SACs
#                (L3 center = 12, L7 center = 0). L1..L9 cover only z in
#                [19.5, -7.5]; the extended bins are required to reach the IPL
#                borders and your full range.
# ----------------------------------------------------------------------------
CONVENTION = "paper"

LAYER_NAMES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'X', 'Y', 'Z']

if CONVENTION == "paper":
    # One IPL-tenth per layer. L1..LX tile the IPL (depth 0..1); L0 is one
    # tenth above the INL (depth -0.1..0), LY/LZ are two tenths below the GCL
    # (depth 1..1.2). Uniform width ~3.53 um. Coverage: z ~ +25.4 .. -20.5.
    _depth_edges = np.linspace(-0.1, 1.2, len(LAYER_NAMES) + 1)   # step = 0.1
    LAYER_EDGES = depth_to_z(_depth_edges)
elif CONVENTION == "sac_slab":
    # Uniform 3 um slabs anchored at the SACs (L7 center = 0, L3 center = 12).
    # Coverage: z ~ +22.5 .. -16.5.
    _centers = 21.0 - 3.0 * np.arange(len(LAYER_NAMES))           # L0..LZ centers
    LAYER_EDGES = np.concatenate([[_centers[0] + 1.5], _centers - 1.5])
else:
    raise ValueError(f"unknown CONVENTION: {CONVENTION!r}")

assert len(LAYER_EDGES) == len(LAYER_NAMES) + 1
LAYER_CENTERS = (LAYER_EDGES[:-1] + LAYER_EDGES[1:]) / 2


class LayerNameTemplate(dj.Computed):
    database = ""
    _z_dens_key = 'z_dens'
    _z_min_key = 'zmin'
    _z_max_key = 'zmax'
    _z_edges_key = None # 'z_edges'

    @property
    def definition(self):
        definition = f"""
        -> self.tab_z_dens
        ---
        layer_name : varchar(31)  # name of the layer based on the weights
        w_l0 : float32  # weight for layer 0 (non-IPL)
        w_l1 : float32  # weight for layer 1
        w_l2 : float32  # weight for layer 2
        w_l3 : float32  # weight for layer 3
        w_l4 : float32  # weight for layer 4
        w_l5 : float32  # weight for layer 5
        w_l6 : float32  # weight for layer 6
        w_l7 : float32  # weight for layer 7
        w_l8 : float32  # weight for layer 8
        w_l9 : float32  # weight for layer 9
        w_lx : float32  # weight for layer X (inner IPL / below L9)
        w_ly : float32  # weight for layer Y (below GCL)
        w_lz : float32  # weight for layer Z (below GCL)
        """
        return definition

    @property
    @abstractmethod
    def tab_z_dens(self):
        pass

    @property
    def tab_z_limits(self):
        return None

    @property
    def key_source(self):
        try:
            return self.tab_z_dens.proj()
        except (AttributeError, TypeError):
            pass

    def _fetch_for_make(self, key):
        if self._z_edges_key is None:
            z_dens, zmin, zmax = (self.tab_z_dens & key).fetch1(self._z_dens_key, self._z_min_key, self._z_max_key)    
        else:
            z_dens = (self.tab_z_dens & key).fetch1(self._z_dens_key)
            if self._z_edges_key is not None:
                z_edges = (self.tab_z_limits & key).fetch1(self._z_edges_key)
                zmin, zmax = z_edges[0], z_edges[-1]
            else:
                zmin, zmax = (self.tab_z_limits & key).fetch1(self._z_min_key, self._z_max_key)

        return z_dens, zmin, zmax
    
    def make(self, key, verbose: bool = False):
        z_dens, zmin, zmax = self._fetch_for_make(key)    

        if np.sum(z_dens) == 0:
            layer_weights = np.zeros(len(LAYER_NAMES))
            layer_name = 'non-IPL'
        else:
            layer_weights = compute_layer_weights_from_histogram(
                z_dens=z_dens,
                zmin=zmin,
                zmax=zmax
            )
            layer_name = get_layer_name(layer_weights)

        row = dict(
            **key,
            layer_name=layer_name,
            w_l0=layer_weights[0],
            w_l1=layer_weights[1],
            w_l2=layer_weights[2],
            w_l3=layer_weights[3],
            w_l4=layer_weights[4],
            w_l5=layer_weights[5],
            w_l6=layer_weights[6],
            w_l7=layer_weights[7],
            w_l8=layer_weights[8],
            w_l9=layer_weights[9],
            w_lx=layer_weights[10],
            w_ly=layer_weights[11],
            w_lz=layer_weights[12]
        )

        self.insert1(row)

    def plot1(self, key=None):
        if key is None:
            key = np.random.choice(self.fetch("KEY"))

        z_dens, zmin, zmax = self._fetch_for_make(key)
        z_grid = np.linspace(zmin, zmax, z_dens.shape[0])

        layer_name = (self & key).fetch1("layer_name")
        layer_weights = np.array((self & key).fetch1(
            "w_l0", "w_l1", "w_l2", "w_l3", "w_l4", "w_l5", "w_l6", "w_l7", "w_l8", "w_l9", "w_lx", "w_ly", "w_lz"
        ))

        # Plot
        fig, ax = plt.subplots(1, 1, figsize=(4, 6))
        ax.plot(z_dens, z_grid, label="data", color="C0")

        ax.set_xlabel("Density (a.u.)")
        ax.set_ylabel("Z (um)")
        ax.set_title(f"{layer_name}")

        ax2 = ax.twiny()
        ax2.barh(y=LAYER_CENTERS, width=layer_weights, height=np.abs(np.diff(LAYER_EDGES)),
                 alpha=0.5, label="layer weights", color="gray")
        ax2.set_xlabel("Layer Weights")
        ax2.set_xlim(0, 1)

        ax3 = ax.twinx()
        ax3.set_ylim(ax.get_ylim())
        ax3.set_yticks(LAYER_CENTERS)
        ax3.set_yticklabels([f"L{n}" for n in LAYER_NAMES])
        ax3.set_ylabel("Layer")

        ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize=12)
        plt.show()


def layer_from_z(z: float, to_int: bool = False) -> float | int:
    """
    Continuous IPL layer index for a z-coordinate.

    Within the IPL this is exact and agrees with the histogram binning
    (round() gives the LAYER_NAMES index). Beyond the GCL it keeps extrapolating
    the depth coordinate, so for labeling sub-GCL density use the histogram
    binning (compute_layer_weights_from_histogram), not this function.

    Conventions (set by module-level CONVENTION):
      "paper"    : layer = 10 * depth + 0.5
                   ON  SAC (z=0)  -> 6.7  (rounds to L7)
                   OFF SAC (z=12) -> 3.3  (rounds to L3)
      "sac_slab" : layer = 7 - z/3
                   ON  SAC (z=0)  -> 7.0
                   OFF SAC (z=12) -> 3.0
    """
    if CONVENTION == "paper":
        layer = 10.0 * float(z_to_depth(z)) + 0.5
    else:  # "sac_slab"
        layer = 7.0 - z / 3.0

    if to_int:
        layer = int(np.round(layer))
    return layer


def compute_layer_weights_from_histogram(z_dens, zmin, zmax):
    """
    Compute layer weights from histogram data by integrating the density
    over each layer's z-range. Bins are defined by the module-level
    LAYER_EDGES / LAYER_NAMES (see CONVENTION above), so this function does not
    hard-code edge values and stays correct if you switch conventions.
    """
    z_grid = np.linspace(zmin, zmax, z_dens.shape[0])

    # LAYER_EDGES are descending. Bin using -z and -edges, which are ascending.
    idx = np.searchsorted(
        -LAYER_EDGES,
        -z_grid,
        side="right"
    ) - 1

    valid = (idx >= 0) & (idx < len(LAYER_NAMES))

    layer_weights = np.bincount(
        idx[valid],
        weights=z_dens[valid],
        minlength=len(LAYER_NAMES),
    ).astype(float)

    total = layer_weights.sum()
    if total > 0:
        layer_weights /= total

    return layer_weights


def get_layer_name(layer_weights, alpha: float = 0.2) -> str:
    """
    Convert layer weights into a compact layer label.

    Examples
    --------
    [L3]           -> "3"
    [L3,L4]        -> "34"
    [L3,L4,L5]     -> "3:5"
    [L3,L5]        -> "3|5"
    [LX,LY,LZ]     -> "X:Z"
    [L8,L9,LX]     -> "8:X"
    """
    assert len(layer_weights) == len(LAYER_NAMES)

    w = np.asarray(layer_weights, dtype=float)

    if np.all(w <= 0):
        return ""

    cutoff = alpha * w.max()

    layers = [
        i
        for i, wi in enumerate(w)
        if wi >= cutoff and wi > 0
    ]

    if not layers:
        return ""

    # Group consecutive indices
    groups = []
    start = end = layers[0]

    for layer in layers[1:]:
        if layer == end + 1:
            end = layer
        else:
            groups.append((start, end))
            start = end = layer

    groups.append((start, end))

    def fmt(start_idx, end_idx):
        start_name = LAYER_NAMES[start_idx]
        end_name = LAYER_NAMES[end_idx]

        if start_idx == end_idx:
            return start_name

        if end_idx == start_idx + 1:
            return f"{start_name}{end_name}"

        return f"{start_name}:{end_name}"

    return "|".join(
        fmt(start, end)
        for start, end in groups
    )