# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: ew2-dj2
#     language: python
#     name: ew2-dj2
# ---

# %% [markdown]
# # Populate Morph Schema
# As in `populate_morph_schema.py`, but with more manual control.

# %%
# %load_ext autoreload
# %autoreload 2

# %%
import os
import datajoint as dj
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
import pandas as pd
import warnings

from tqdm.notebook import tqdm
from IPython.display import clear_output

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import *

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import CONFIG, setup

# %%
morph_schema = setup(create_tables=True)

# %%
diagram = dj.Diagram(morph_schema)
diagram

# %%
# morph_schema.drop()

# %% [markdown]
# # Datasets

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_dataset

populate_dataset()
Dataset()

# %% [markdown]
# # Spreadsheets and Cell Lists

# %%
Spreadsheet()

# %% [markdown]
# ## EW2 (ds=2): main CSV spreadsheet

# %%
MAIN_COL_DICT

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import MAIN_COL_DICT

Spreadsheet().add1(ds=2,
                   spsh_file='https://docs.google.com/spreadsheets/d/1o4i53h92oyzsBc8jEWKmF8ZnfyXKXtFCTaYSecs8tBk/edit?gid=1213375936#gid=1213375936',
                   is_file=False, col_dict=MAIN_COL_DICT)

# %%
# Spreadsheet().sync_gsheet(
#     ds=2, spsh_id=1, save_dir=EW2_MAIN_DIR, sheet_name="All Cells", confirm_deletions=False, local_browser=False)

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import EW2_MAIN_DIR

files = [f for f in sorted(os.listdir(EW2_MAIN_DIR)) if f.startswith("Eyewire II Proofread Cells Main List - All Cells")]
latest_spsh = files[-1]
print(latest_spsh)

Spreadsheet().sync_csv(ds=2, spsh_id=1, csv_path=os.path.join(EW2_MAIN_DIR, latest_spsh),
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell(), confirm_deletions=True, run_if_name_not_new=False)

# %%
cell_ids = set(Cell.to_arrays('cell')) 
spsh_ids = set(SpreadsheetCell.to_arrays('cell'))
print(f"{len(cell_ids)=} vs. {len(spsh_ids)=}")
print(f"diff={cell_ids - spsh_ids}")

# %%
fig, ax = plt.subplots(1, 1, figsize=(22, 3))
sns.countplot(ax=ax, data=(SpreadsheetCell() & "ds=2").to_pandas(), x='celltype')
ax.tick_params(axis='x', labelrotation=90, labelsize=8)
plt.show()

# %% [markdown]
# ## EW1 (ds=1): RGCs only

# %%
from eyewire2_datajoint.utils import ew1

ew1_rgc_list = [
    int(cell_id)
    for key in ew1.ew1_urls
    for cell_id in ew1.extract_neuron_ids(ew1.ew1_urls[key])
    if key not in ['OFF-SAC', 'ON-SAC']]

df1_rgc = ew1.get_df_ew1(add_categories=False).reset_index().rename({"ew1_label": "ew1type", "cell_id": "cell"}, axis=1)
df1_rgc['row'] = df1_rgc['cell']
df1_rgc['nuc'] = "nan"
df1_rgc['status'] = 'Complete'
df1_rgc['cellclass'] = 'RGC'

df1_rgc

# %%
Spreadsheet().add1(df=df1_rgc, spsh_id=1, ds=1, save_dir="/gpfs01/berens/data/data/Eyewire2/morphologies-ew1/csv/",
                   col_dict={f"{c}_col": c for c in df1_rgc.columns})

# %%
Spreadsheet().sync_csv(ds=1, spsh_id=1, csv_path="/gpfs01/berens/data/data/Eyewire2/morphologies-ew1/csv/spreadsheet_1_1_20260701_170258.csv",
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell())

# %%
fig, ax = plt.subplots(1, 1, figsize=(22, 3))
sns.countplot(ax=ax, data=(SpreadsheetCell() & "ds=1").to_pandas(), x='ew1type')
ax.tick_params(axis='x', labelrotation=90, labelsize=8)
plt.show()

# %% [markdown]
# ## e2006 (ds=3)
#
# e2006_mapping.csv (from retinal_neuron_data_collection's
# export_e2006_skeletons.py) now has one row per skeleton *tracing*: a cell
# with several redundant tracings repeats its cell_id across several rows,
# distinguished by skeleton_id ("203" for a singleton, "203_a"/"203_b"/...
# for several). Cell/SpreadsheetCell need one entry per tracing (so
# Mesh/Skel can be built per tracing, matching the one-.swc-per-tracing
# files on disk).
#
# `row` (SpreadsheetRow's own varchar PK) just needs to be a stable unique
# string, and skeleton_id already is one -- so it's used directly, no
# encoding needed. `cell` is int64 though (everything downstream -- Mesh,
# Skel -- keys off it), so it can't hold "203_a" directly: each tracing
# gets a numeric pseudo id instead (eyewire2_datajoint.utils.e2006:
# cell_id*1000 + suffix_index), which Mesh/Skel decode back to the actual
# .swc file on disk.
#
# IMPORTANT: col_dict is always passed explicitly below, on *every* call,
# including sync_csv() -- if omitted there, DataJoint falls back to
# whatever col_dict was stored on the very first add1() call for this
# (ds, spsh_id), which add1()'s skip_duplicates=True silently never
# updates on a later call. (This bit us once already: an old stored
# col_dict pointed row_col/cell_col at the raw 'cell_id' column, which
# still exists in the new CSV, so it silently ingested un-encoded cell_ids
# as `cell` instead of erroring -- decode_pseudo_cell_id() then choked on
# them since they were never actually pseudo-encoded.)

# %%
from eyewire2_datajoint.utils.e2006 import add_pseudo_cell_id

E2006_RAW_CSV = "/gpfs01/berens/data/data/Eyewire2/morphologies-e2006/e2006_mapping.csv"
E2006_DJ_CSV_DIR = "/gpfs01/berens/data/data/Eyewire2/morphologies-e2006/csv/"

def load_e2006_df():
    df_e2006 = add_pseudo_cell_id(pd.read_csv(E2006_RAW_CSV))
    df_e2006["cell_class"] = df_e2006["cell_class"].replace({
        "glia": "Glia",
        "GC": "RGC",
        "PR": "Other",
        "unclassified": "Other",
    })
    df_e2006 = df_e2006.loc[df_e2006["cell_class"].isin(['AC', 'RGC', 'BC'])].copy()
    return df_e2006


# %%
COL_DICT = {
    'row_col': 'skeleton_id',
    'cell_col': 'pseudo_cell_id',
    'celltype_col': 'cell_type',
    'cellclass_col': 'cell_class',
}

df_e2006 = load_e2006_df()

Spreadsheet().add1(ds=3, df=df_e2006, save_dir=E2006_DJ_CSV_DIR, col_dict=COL_DICT)

# %%
spsh_file, latest_csv = (Spreadsheet() & "ds=3").fetch1('spsh_file', 'latest_csv')

csv_file = latest_csv if latest_csv is not None else spsh_file
Spreadsheet().sync_csv(ds=3, spsh_id=1, csv_path=spsh_file, col_dict=COL_DICT,
                       spsh_cell_tab=SpreadsheetCell(), tab_cell=Cell(),  confirm_deletions=True, run_if_name_not_new=True)

# %% [markdown]
# ## JSON states

# %%
restriction = "ds=2"
JsonState().populate(restriction, processes=5, make_kwargs=dict(exists='accept'),
                     display_progress=True, suppress_errors=True)
JsonAnnots().populate(restriction, processes=1, display_progress=True, suppress_errors=False)

# %% [markdown]
# # Lineages
# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_supervoxel_lineages

populate_supervoxel_lineages(ds=2, spsh_id=1, date="2026-08-07")

# %%
#SupervoxelLineage().export_csv()

# %% [markdown]
# # Mesh download

# %%
Mesh().convert_existing(ds=1, verbose=True, n_workers=20)

# %%
Mesh().convert_existing(ds=2, verbose=True, n_workers=20)

# %%
check_corrupted = True
if check_corrupted:
    Mesh().remove_corrupted_meshes(ds=2, restriction=Mesh.proj() - Skel.proj(), verbose=True)

# %%
# Dummy meshes
Mesh().populate(dict(ds=3), make_kwargs=dict(verbose=False, download_missing=True), processes=10, display_progress=True, suppress_errors=True)

# %%
# Add already downloaded meshes
Mesh().populate(make_kwargs=dict(verbose=False, download_missing=False), processes=30, display_progress=True)

# %%
len(Cell() - Mesh())

# %%
# Download new meshes
Mesh().download_batches(verbose=True, batch_size=10)

# %%
# Download new meshes
Mesh().populate(make_kwargs=dict(verbose=False, download_missing=True), processes=1, display_progress=True, suppress_errors=False)

# %% [markdown]
# ## Mesh preprocessing

# %%
if len(MeshPreprocParams()) == 0:
    MeshPreprocParams().add1(mesh_preproc_kws=dict())

# %%
(Skel & "n_nodes > 1000 AND ds=2")

# %%
MeshPreproc().populate("ds=2 AND cell=720575940537158579", make_kwargs=dict(verbose=True, exists='accept'))

# %%
(MeshPreproc() & "cell=720575940537158579").plot1();

# %%
(Skel & "cell=720575940383217908").plot1()

# %%
SkelPreproc().populate("ds=2", max_calls=2)

# %%
SkelPreproc()

# %% [markdown]
# # Raw skeletons

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_skel_params

populate_skel_params()

# %%
SkelParams()

# %%
# Skel().update_soma_check()

# %%
(Skel() & "n_nodes>5000 AND ds=2").plot1();

# %%
for ds in [3, 2, 1]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    Skel().populate(
        f"ds={ds}",
        display_progress=True, suppress_errors=True,
        make_kwargs=dict(exists='accept', verbose=False, expect_soma=(ds==2)),
        processes=5)

# %%
for ds in [3]:
    (Skel() & f"{ds=} AND n_nodes>100").plot1()

# %% [markdown]
# # Warpers

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import CONFIG

CONFIG['sac_surfaces']

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_sac_surface_warper

populate_sac_surface_warper()

# %%
SACSurface()

# %%
Warper()

# %% [markdown]
# # Final skeletons

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_skel_final

populate_skel_final()

# %%
DEBUG = True

for ds in [3]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    SkelFinal().populate(
        f"ds={ds}",
        Skel & "n_nodes>10 AND cell=246000",
        
        display_progress=True, suppress_errors=False,
        make_kwargs=dict(exists='overwrite', verbose=False),
        processes=1 if DEBUG else 5,
        max_calls=50 if DEBUG else None,
    )

# %%
SkelFinal()

# %%
# (SkelFinal * SkelFinal.Soma() & "cell='720575940537038003'").fetch1()

# %%
# (Skel & "cell='720575940537038003'").plot1();
# (SkelFinal & "cell='720575940537038003'").plot1();

# %%
# (Skel & "cell='720575940538363059'").plot1();
# (SkelFinal & "cell='720575940538363059'").plot1();

# %%
(SkelFinal & "ds=3").plot1();

# %%
(SkelFinal & "cell=246000").plot1();

# %%
(Skel & "cell=246000").plot1()

# %%
for cell in (SpreadsheetCell() & "ds=3 AND celltype='H33'").to_arrays('cell'):
    tab = (SkelFinal() & f"ds=3 AND cell={cell} AND n_nodes>10")
    if len(tab) > 0:
        tab.plot1()

# %%
for post_has_axon in [0, 1]:
    for post_has_soma in [0, 1]:
        for ds in [3]:
            tab = SkelFinal() & f"{ds=} AND n_nodes>50 AND {post_has_soma=} AND {post_has_axon=}"
            if len(tab) > 0:
                (tab).plot1()

# %% [markdown]
# # Radius calibration

# %%
len(SkelFinalCal())

# %%
cells = ((SkelFinal - SkelFinalCal.proj()) & "ds=2").to_arrays('cell')

# %%
len(cells)

# %%
np.sort(cells)[len(cells)//2]

# %%
SkelFinal & "cell>720575940560946097"

# %%
SkelFinalCal().populate_cheap("ds=2", verbose=True, processes=20)

# %%
for ds in [2]:
    print('#'*60, f'\n{ds=}', '\n' + '#'*60)
    SkelFinalCal().populate(
        f"ds={ds}",
        SkelFinal & "n_nodes > 10",
        display_progress=True, suppress_errors=False,
        make_kwargs=dict(verbose=False),
        processes=10,
    )

# %%
(SkelFinalCal() & (SkelFinal & "n_nodes>50")).plot1();

# %%
link = SkelFinalCal().spawn_neuroglancer_link()

# %% [markdown]
# # Bulbs

# %%
BulbDetection().populate(
    SkelFinal & "n_nodes > 10",
    display_progress=True, suppress_errors=False,
    make_kwargs=dict(verbose=False),
    processes=20,
)

# %%
BulbDetection()

# %%
(BulbDetection & "cell='720575940548230344'").plot1();

# %%
SpreadsheetCell & "celltype='H18'"

# %%
cells_to_compute = [720575940563660917, 720575940563663430, 720575940580710552]
link = BulbDetection().spawn_neuroglancer_link("cell=720575940563660917")

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_bulb_profiles

populate_bulb_profiles()

# %%
BulbProfile()

# %%
(BulbProfile() & "n_bulbs>200").plot1()

# %% [markdown]
# # Features

# %% [markdown]
# ## Hulls

# %% [markdown]
# ### Convex hull

# %%
SkelFinal()

# %%
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    ConvexHullIPL().populate(processes=20, display_progress=True, suppress_errors=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    ConvexHull().populate(processes=20, display_progress=True, suppress_errors=True)

# %%
(ConvexHull() & "ds=3").plot1()

# %% [markdown]
# ### Tight Hull

# %%
TightHull()

# %%
#TightHull().drop()

# %%
TightHull().populate("ds=2", (SkelFinal() & "n_nodes>50" & "n_nodes<200").proj(), max_calls=50, display_progress=True)

# %%

# %%
for i in range(5):
    (TightHull() & "hull_area > 0").plot1()

# %% [markdown]
# ## Stats

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_morphopy_stats

populate_morphopy_stats()

# %%
(MorphoPyStat() & "ds=3").plot1()

# %%
MorphoPyStatXYZ().populate("ds=2", processes=20, display_progress=True)

# %%
((SkelFinal & "n_nodes>1000").proj('skel_file') & (MorphoPyStatXYZ() & "z_excess_path_median>0.5").proj()).plot1()

# %%
MorphoPyStatXYZ().plot()

# %%
MorphoPyStat().plot()

# %%
MorphoPyStatXYZ().plot()

# %%
(MorphoPyStatXYZ() & "ds=2").plot1()

# %%
MorphoPyStatCalibratedRadii().populate(processes=20, display_progress=True)

# %%
sns.scatterplot(data=(MorphoPyStatCalibratedRadii().proj('cal_radius_q5') * MorphoPyStat().proj('radius_q5')).to_pandas(), x='radius_q5', y='cal_radius_q5');

# %%
(MorphoPyStatXYZ() & "ds=2").plot1()

# %%
MorphoPyStatPruned().populate(processes=20, display_progress=True)

# %%
(MorphoPyStatPruned()).plot1()

# %%
(MorphoPyStatPruned() & "ds=2 AND cell=720575940537004211").plot1()

# %%
(MorphoPyStatPruned() & "ds=2 AND cell=720575940537162675").plot1()

# %% [markdown]
# ## Density

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_polar_density

populate_polar_density()

# %%
DensityPolarParams().fetch()

# %%
DensityPolarMarginals().plot1()

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_z_properties

populate_z_properties()

# %%
PercentilesZmarg().plot1()

# %% [markdown]
# ## Sholl

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_sholl

populate_sholl()

# %%
(MorphoPySholl() & (SkelFinal & "post_has_axon=True").proj()).plot1()

# %% [markdown]
# # Hits edge

# %%
from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import populate_hits_edge

populate_hits_edge()

# %%
HitsEdge()

# %% [markdown]
# # Test

# %%
"""Pretty concave hulls by optimising perimeter efficiency.

Implementation of the heuristic described in Levi John Wolf,
"A simple heuristic for pretty concave hulls" (2026-04-10).
https://www.ljwolf.org/posts/pretty_concave_hull/

The idea: `shapely.concave_hull` / `GeoSeries.concave_hull` are controlled by an
unintuitive `ratio` parameter.  Instead of guessing it, score each candidate
hull on two competing metrics and pick the ratio that maximises their weighted
harmonic mean.

    enclosure ratio    = 1 - candidate.area / convex.area      (want high)
    boundary amplitude = convex.length / candidate.length      (want high)

    PE = 1 / (w / enclosure_ratio + (1 - w) / boundary_amplitude)

Because it is a harmonic mean, PE collapses to ~0 if either term collapses: a
hull identical to the convex hull scores 0 (no area squeezed out) and a spiky,
fragmented mess scores 0 (perimeter blows up).  The optimum sits in between.

Note on the weight: the blog post writes the weights the other way round,
`(1 - w_area) / enclosure + w_area / amplitude`, which contradicts its own prose
("enclosure ratio is an areal measure", "area weight of .8 ... we care about
coverage 4 times more").  Here `area_weight` weights the *areal* term, i.e. the
enclosure ratio, so `area_weight=0.8` pulls towards tighter hulls.  If you want
the formula exactly as printed in the post, pass `area_weight=0.2`.

Dependencies: numpy, shapely>=2.0.  geopandas is optional (only needed if you
hand in a GeoSeries/GeoDataFrame).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

__all__ = [
    "HullScore",
    "ConcaveHullResult",
    "enclosure_ratio",
    "boundary_amplitude",
    "perimeter_efficiency",
    "score_ratio",
    "pretty_concave_hull",
]

DEFAULT_AREA_WEIGHT = 0.8


# --------------------------------------------------------------------------- #
# containers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HullScore:
    """The three scores for a single candidate hull."""

    ratio: float
    enclosure_ratio: float
    boundary_amplitude: float
    perimeter_efficiency: float

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"HullScore(ratio={self.ratio:.4f}, "
            f"enclosure={self.enclosure_ratio:.4f}, "
            f"amplitude={self.boundary_amplitude:.4f}, "
            f"PE={self.perimeter_efficiency:.4f})"
        )


@dataclass(frozen=True)
class ConcaveHullResult:
    """The chosen hull, the ratio that produced it, and the search trace."""

    geometry: BaseGeometry
    convex_hull: BaseGeometry
    score: HullScore
    trace: np.ndarray = field(repr=False)  # (n, 2) array of [ratio, PE]

    @property
    def ratio(self) -> float:
        return self.score.ratio

    @property
    def perimeter_efficiency(self) -> float:
        return self.score.perimeter_efficiency


# --------------------------------------------------------------------------- #
# input handling
# --------------------------------------------------------------------------- #
def _as_geometry(points) -> BaseGeometry:
    """Coerce points to a single shapely geometry.

    Accepts a shapely geometry, a geopandas GeoSeries/GeoDataFrame, or anything
    array-like with shape (n, 2).
    """
    if isinstance(points, BaseGeometry):
        return points

    geometry = getattr(points, "geometry", None)
    if geometry is not None:  # GeoSeries / GeoDataFrame
        if hasattr(geometry, "union_all"):
            return geometry.union_all()
        return geometry.unary_union  # geopandas < 1.0

    coords = np.asarray(points, dtype=float)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(
            "points must be a shapely geometry, a GeoSeries/GeoDataFrame, or an "
            f"(n, 2) array of coordinates; got array with shape {coords.shape}."
        )
    coords = coords[:, :2]
    coords = coords[np.isfinite(coords).all(axis=1)]
    if len(coords) == 0:
        raise ValueError("no finite coordinates supplied.")
    return shapely.MultiPoint(coords)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def enclosure_ratio(candidate: BaseGeometry, convex: BaseGeometry) -> float:
    """Share of the convex hull's area squeezed out by the candidate.

    0 means the candidate covers as much area as the convex hull (no hugging);
    values near 1 mean large swathes of empty space have been carved away.
    """
    convex_area = convex.area
    if convex_area <= 0:
        return 0.0
    return 1.0 - candidate.area / convex_area


def boundary_amplitude(candidate: BaseGeometry, convex: BaseGeometry) -> float:
    """How smooth the candidate's boundary is, relative to the convex hull.

    1 for the convex hull itself (minimal perimeter); falls towards 0 as the
    boundary becomes more indented and folded.
    """
    candidate_length = candidate.length
    if candidate_length <= 0:
        return 0.0
    return convex.length / candidate_length


def perimeter_efficiency(
    candidate: BaseGeometry,
    convex: BaseGeometry,
    area_weight: float = DEFAULT_AREA_WEIGHT,
) -> float:
    """Weighted harmonic mean of the enclosure ratio and boundary amplitude.

    Bounded in [0, 1]; higher is "prettier".  Returns 0 when either component is
    non-positive (degenerate, collapsed, or fully convex hulls).
    """
    if not 0.0 <= area_weight <= 1.0:
        raise ValueError(f"area_weight must be in [0, 1]; got {area_weight}.")

    enclosure = enclosure_ratio(candidate, convex)
    amplitude = boundary_amplitude(candidate, convex)
    if enclosure <= 0 or amplitude <= 0:
        return 0.0

    denominator = area_weight / enclosure + (1.0 - area_weight) / amplitude
    if denominator <= 0:
        return 0.0
    return 1.0 / denominator


def score_ratio(
    geometry: BaseGeometry,
    ratio: float,
    convex: BaseGeometry | None = None,
    area_weight: float = DEFAULT_AREA_WEIGHT,
    allow_holes: bool = False,
) -> tuple[BaseGeometry, HullScore]:
    """Build the concave hull at `ratio` and score it."""
    if convex is None:
        convex = shapely.convex_hull(geometry)

    candidate = shapely.concave_hull(geometry, ratio=ratio, allow_holes=allow_holes)

    score = HullScore(
        ratio=float(ratio),
        enclosure_ratio=enclosure_ratio(candidate, convex),
        boundary_amplitude=boundary_amplitude(candidate, convex),
        perimeter_efficiency=perimeter_efficiency(candidate, convex, area_weight),
    )
    return candidate, score


# --------------------------------------------------------------------------- #
# the search
# --------------------------------------------------------------------------- #
def pretty_concave_hull(
    points,
    area_weight: float = DEFAULT_AREA_WEIGHT,
    allow_holes: bool = False,
    grid: int = 41,
    refinements: int = 3,
    ratio_bounds: tuple[float, float] = (0.0, 1.0),
) -> ConcaveHullResult:
    """Find the concave hull that maximises perimeter efficiency.

    Parameters
    ----------
    points
        A shapely geometry, a geopandas GeoSeries/GeoDataFrame, or an (n, 2)
        array of coordinates.
    area_weight
        Weight on the enclosure ratio in the harmonic mean, in [0, 1].  Higher
        means "carve out more empty area, tolerate a wigglier boundary".  0.8 is
        the value suggested in the post.
    allow_holes
        Passed to `shapely.concave_hull`.  Holes usually hurt the boundary
        amplitude, so leaving this False keeps the search well behaved.
    grid
        Number of ratios evaluated in the first sweep.
    refinements
        Number of zoom-in passes around the current best ratio.  `concave_hull`
        is a step function of `ratio`, so a sweep-and-zoom is more reliable here
        than a gradient-free scalar optimiser like golden section.
    ratio_bounds
        Search interval for `ratio`.  ratio=1 is the convex hull; ratio=0 is the
        most detailed (spikiest) hull.

    Returns
    -------
    ConcaveHullResult
        The winning geometry, its scores, the convex hull, and the full
        (ratio, PE) trace for inspection or plotting.
    """
    if grid < 3:
        raise ValueError("grid must be at least 3.")
    low, high = (float(ratio_bounds[0]), float(ratio_bounds[1]))
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"ratio_bounds must satisfy 0 <= low < high <= 1; got {ratio_bounds}.")

    geometry = _as_geometry(points)
    convex = shapely.convex_hull(geometry)

    # Degenerate input: collinear, duplicated, or too few points. Nothing to
    # carve out, so hand back the convex hull.
    if convex.area <= 0:
        score = HullScore(1.0, 0.0, 1.0 if convex.length > 0 else 0.0, 0.0)
        return ConcaveHullResult(convex, convex, score, np.empty((0, 2)))

    cache: dict[float, tuple[BaseGeometry, HullScore]] = {}

    def evaluate(ratio: float) -> tuple[BaseGeometry, HullScore]:
        key = round(float(ratio), 9)
        if key not in cache:
            cache[key] = score_ratio(geometry, key, convex, area_weight, allow_holes)
        return cache[key]

    best_geometry, best_score = evaluate(high)

    for _ in range(refinements + 1):
        ratios = np.linspace(low, high, grid)
        for ratio in ratios:
            candidate, score = evaluate(ratio)
            if score.perimeter_efficiency > best_score.perimeter_efficiency:
                best_geometry, best_score = candidate, score

        # Zoom into the bracket around the current best grid point.
        step = (high - low) / (grid - 1)
        low = max(ratio_bounds[0], best_score.ratio - step)
        high = min(ratio_bounds[1], best_score.ratio + step)
        if high - low <= 1e-9:
            break

    trace = np.array(
        sorted((score.ratio, score.perimeter_efficiency) for score in
               (entry[1] for entry in cache.values()))
    )
    return ConcaveHullResult(best_geometry, convex, best_score, trace)



# %%
ks = (SkelFinal() & "ds=2").keys()

# %%
k = np.random.choice(ks)

print(k['cell'])
(SkelFinal() & k).plot1();

# %%
#cell = '720575940584685691'
cell = '720575940582724222'
cell = '720575940538539187'

# %%
(SkelFinal() & f"cell={cell}").plot1();

# %%
from eyewire2_datajoint.utils import load_skel

# %%
skel = load_skel((SkelFinal() & f"cell={cell}").fetch1('skel_file').full_path)

# %%
TAU = 2.0 * np.pi

def disk_hull_approx(centers, radii, k=8, outer=False, prefilter=True):
    """Polygonal approximation of the hull of the disks.
 
    Replaces every disk by a regular k-gon and runs a plain point hull.
    outer=False -> inscribed k-gon, hull is slightly too small
                   (radial error r * (1 - cos(pi/k)))
    outer=True  -> circumscribed k-gon, hull provably CONTAINS every disk.
    Returns (P, hull) where P is the ordered CCW polygon.
    """
    centers = np.asarray(centers, float)
    radii = np.asarray(radii, float)
    if prefilter:
        idx = prefilter_disks(centers, ra++dii)
        centers, radii = centers[idx], radii[idx]
    th = np.arange(k) * (TAU / k)
    scale = 1.0 / np.cos(np.pi / k) if outer else 1.0
    ring = scale * np.stack([np.cos(th), np.sin(th)], 1)          # (k, 2)
    pts = (centers[:, None, :] + radii[:, None, None] * ring).reshape(-1, 2)
    return pts


# %%
points = skel.nodes[(skel.ntype != 2), :2]
radii = skel.radii['trim']

result = pretty_concave_hull(disk_hull_approx(points, radii, k=8, outer=False, prefilter=False), area_weight=0.1, ratio_bounds=(0.05, 0.35), grid=5)

# %%
figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5))
 
left.scatter(points[:, 0], points[:, 1], s=4, color="0.55", zorder=1)
for geometry, colour, label in (
    (result.convex_hull, "tab:orange", "convex hull"),
    (result.geometry, "tab:blue", f"pretty concave hull (ratio={result.ratio:.3f})"),
):
    parts = getattr(geometry, "geoms", [geometry])
    for index, part in enumerate(parts):
        x, y = part.exterior.xy
        left.plot(x, y, color=colour, linewidth=2, zorder=2,
                  label=label if index == 0 else None)
left.set_aspect("equal")
left.legend(loc="lower left", frameon=False)
left.set_title("hulls")

right.plot(result.trace[:, 0], result.trace[:, 1], marker=".", linewidth=1)
right.axvline(result.ratio, color="tab:red", linestyle="--")
right.set_xlabel("ratio")
right.set_ylabel("perimeter efficiency")
right.set_title("objective")

figure.tight_layout()

# %%
