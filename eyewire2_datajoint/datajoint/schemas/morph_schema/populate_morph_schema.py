"""
Populate morph schema (DataJoint v2).

Run as a script for a full pipeline run, or import and call individual
functions as needed — each assumes its prerequisites are already populated.
"""

import getpass
import os
import warnings
from pathlib import Path

import datajoint as dj
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from eyewire2_datajoint import utils
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import *

# ============================================================
# Config
# ============================================================

_CONFIG_FILE = Path(__file__).parent / "morph_schema_config.yaml"
with open(_CONFIG_FILE) as _f:
    _CONFIG = yaml.safe_load(_f)


def _parse_edge(spec):
    if isinstance(spec, list):
        return np.array(spec, dtype=float)
    if 'arange' in spec:
        return np.arange(*spec['arange'])
    if 'linspace' in spec:
        args = spec['linspace']
        return np.linspace(args[0], args[1], int(args[2]))
    if 'log_arange' in spec:
        return np.append(0, 10 ** np.arange(*spec['log_arange']))
    raise ValueError(f"Unknown edge specification: {spec}")


# ============================================================
# Static data
# ============================================================

NUCLEI = [
    720575940560795627, 720575940560796651, 720575940560817131, 720575940563109444, 720575940563134020, 720575940564511400, 720575940564726184, 720575940564745384, 720575940565361046, 720575940565363094,
    720575940568311510, 720575940552023318, 720575940581276214, 720575940554964045, 720575940577869177, 720575940556732574, 720575940559221863, 720575940559398767, 720575940553763383, 720575940558296564, 720575940530131771,
    720575940549383401, 720575940565121054, 720575940548324365, 720575940542810594, 720575940568964116, 720575940558692561, 720575940550998188, 720575940544154922, 720575940563416560, 720575940553870321, 720575940556336046,
    720575940566595384, 720575940563392496, 720575940568727809, 720575940585402260, 720575940549706443,
    720575940536724199, 720575940542329952, 720575940542444896, 720575940551784775, 720575940542960680, 720575940555529633, 720575940551898695, 720575940552134471, 720575940570227961, 720575940555123617, 720575940560792336,
    720575940562889661, 720575940551928029, 720575940550977687, 720575940540814214, 720575940569749537, 720575940551964125, 720575940552221917, 720575940558443765, 720575940555109025, 720575940557560236, 720575940548276169,
    720575940566627905, 720575940553393647, 720575940553892342, 720575940555716785,
    720575940496077969, 720575940530337431, 720575940530811478, 720575940530846550, 720575940539432070, 720575940547713967, 720575940547715899, 720575940549068256, 720575940549073376, 720575940549332576, 720575940550043377,
    720575940554425255, 720575940554698663, 720575940554892228, 720575940555441368, 720575940555443672, 720575940556090159, 720575940556171057, 720575940557778755, 720575940557899796, 720575940558188921, 720575940558872073,
    720575940559308651, 720575940560716690, 720575940562465286, 720575940562945892, 720575940563078244, 720575940563516989, 720575940564008373, 720575940564215100, 720575940564332900, 720575940564940158, 720575940564967919,
    720575940565367464, 720575940567324958, 720575940567399033, 720575940567414814, 720575940567927582,
    720575940567955998, 720575940567960606, 720575940567961374, 720575940567969822, 720575940568481406, 720575940568989982, 720575940569130526, 720575940569427135, 720575940576868298, 720575940584161334,
    720575940546586482, 720575940547260232, 720575940551459011, 720575940551678538, 720575940551849566, 720575940552410743, 720575940552679825, 720575940554313290, 720575940558592176, 720575940560633655, 720575940561865226,
    720575940569193310, 720575940571931280, 720575940573018412, 720575940574625234, 720575940575573429, 720575940576723460,
]


EW2_MASTER_DIR = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/main_all_cells/"
MASTER_COL_DICT = dict(
    cell_col="Latest SegID",
    cell_fallback_col="Proofread SegID",
    nuc_col="Latest NucID",
    row_col="Index",
    link_col="Proofread Link",
    status_col="Status",
    status_alt_col="Exclude (empty will be treated as Include)",
    ais_col='AIS annotated?',
    cellclass_col="Cell Class",
    cellclass_alt_col="Cell Class (machine)",
    celltype_col="Cell Type",
    celltype_alt_col="Other Type",
    celltype_conf_col="Reliability Human Label",
    ew1type_col="EyeWire1 type (for RGCs) human label",
    ew1type_conf_col="Reliability EyeWire1 human label",
    ew2type_col="EW2 type",
    soma_col="Soma Coords",
    nuc_coords_col="Nuc Coords",
    soma_layer_col="Machine soma location",
)


# ============================================================
# Helper functions
# ============================================================

def setup():
    username = getpass.getuser()
    config_file = f'{os.path.expanduser("~")}/datajoint/dj_{username}_conf.json'
    assert os.path.isfile(config_file), f'Config file not found: {config_file}'
    dj.config.load(config_file)
    schema_name = "ageuler_eyewire_ii_morph"
    dj.config['schema_name'] = schema_name
    print("schema_name:", schema_name)
    dj.conn()
    morph_schema.activate(schema_name, create_schema=True, create_tables=True)


def populate_spreadsheets():
    # DS1: EW1 museum cells
    Spreadsheet().add1(spsh_id=1, ds=1, spsh_file='ew1-museum', col_dict=dict(), is_file=False)
    ew1_rgc_list = [
        cell_id
        for key in utils.ew1_urls
        for cell_id in utils.extract_neuron_ids(utils.ew1_urls[key])
        if key not in ['OFF-SAC', 'ON-SAC']]
    Cell().add(cells=ew1_rgc_list, ds=1)
    df1_labels = utils.get_df_ew1(add_categories=False)
    df1_rgc = (Cell & "ds=1").to_pandas().reset_index()
    df1_rgc['spsh_id'] = (Spreadsheet() & "spsh_file='ew1-museum'").fetch1('spsh_id')
    df1_rgc['nuc'] = None
    df1_rgc['status'] = 'Complete'
    df1_rgc['cellclass'] = 'RGC'
    df1_rgc['celltype'] = df1_rgc['cell'].apply(lambda x: df1_labels.loc[x, 'ew1_label'])
    df1_rgc['soma_layer'] = 'GCL'
    SpreadsheetCell().insert(df1_rgc, allow_direct_insert=True, skip_duplicates=True)

    # DS2: nucleus detection cells
    Spreadsheet().add1(spsh_id=10, ds=2, spsh_file='nuclei', col_dict=dict(), is_file=False)
    df_nuclei = pd.DataFrame({'cell': NUCLEI})
    df_nuclei['spsh_id'] = (Spreadsheet() & "spsh_file='nuclei'").fetch1('spsh_id')
    df_nuclei['ds'] = 2
    df_nuclei['nuc'] = None
    df_nuclei['status'] = 'Complete'
    df_nuclei['cellclass'] = 'Nucleus'
    df_nuclei['celltype'] = 'Nucleus'
    SpreadsheetCell().insert(df_nuclei, allow_direct_insert=True, skip_duplicates=True)

    # DS2: main CSV spreadsheet
    spsh_file = os.path.join(EW2_MASTER_DIR, 'Eyewire II Proofread Cells Main List - All Cells 2026-06-25b.csv')
    assert os.path.isfile(spsh_file)
    df_master = pd.read_csv(spsh_file, dtype=str)
    for k, v in MASTER_COL_DICT.items():
        assert v in df_master.columns, v
    (Spreadsheet() & "ds=2 and spsh_id=1").delete()
    Spreadsheet().add1(spsh_file=spsh_file, spsh_id=1, ds=2, is_file=True, col_dict=MASTER_COL_DICT)
    SpreadsheetCell().populate("ds=2 and spsh_id=1")
    Cell().insert(
        [dict(cell=cell, ds=2) for cell in np.unique((SpreadsheetCell & "ds=2").fetch('cell'))],
        skip_duplicates=True)
    print(f"ds=2 cells: {len(Cell & 'ds=2')}")


def populate_mesh():
    Mesh().compress_existing(ds=2, verbose=True, n_workers=20)
    Mesh().populate(dict(ds=1), make_kwargs=dict(verbose=False, download_missing=False),
                    processes=1, display_progress=True)
    Mesh().populate(dict(ds=2), make_kwargs=dict(verbose=False, download_missing=True),
                    processes=1, display_progress=True, suppress_errors=True)
    Mesh().download_batches(verbose=True, compress=True, batch_size=10)
    Mesh().populate(dict(ds=2), make_kwargs=dict(verbose=False, download_missing=True),
                    processes=1, display_progress=True, suppress_errors=True)
    print('done mesh')


def populate_json_annotations():
    JsonState().populate(dict(ds=2), processes=20, make_kwargs=dict(exists='accept'),
                         display_progress=True, suppress_errors=True)
    JsonAnnots().populate(processes=30, display_progress=True, suppress_errors=True)


def populate_supervoxel_lineages():
    spsh_file = (Spreadsheet & "ds=2 and spsh_id=1").fetch1('spsh_file')
    df_spsh = pd.read_csv(spsh_file, dtype=str)
    total = len(df_spsh)
    for source_col, out_prefix in [("Nuc Coords", "nuc_vox"), ("Soma Coords", "soma_vox")]:
        n_valid, n_wrong_length, n_non_numeric = utils.parse_coords(df_spsh, source_col, out_prefix)
        print(f"[{source_col}] Parsed {n_valid}/{total} rows successfully.")
        print(f"  Wrong number of parts (not 3): {n_wrong_length}")
        print(f"  Non-numeric values:            {n_non_numeric}")
    df_sid = SupervoxelFromCoord().to_pandas().reset_index().set_index(["seg_vox_x", "seg_vox_y", "seg_vox_z"])
    for prefix in ['soma_vox_', 'nuc_vox_']:
        x_col, y_col, z_col = f'{prefix}x', f'{prefix}y', f'{prefix}z'
        df_coords = df_spsh.loc[df_spsh[x_col] > 0, [x_col, y_col, z_col]].set_index([x_col, y_col, z_col])
        df_coords = df_coords[~df_coords.index.isin(df_sid.index)].reset_index()
        for i, row in tqdm(df_coords.iterrows(), total=len(df_coords), desc=prefix):
            SupervoxelFromCoord().insert_from_coord(row.values, skip_duplicates=True, suppress_errors=True)
    SupervoxelLineage().populate(display_progress=True, processes=5, suppress_errors=True)
    SupervoxelLineage().update_lineage("fetched_at<'2026-05-08'", verbose=1, display_progress=True)


def populate_skel():
    for params in _CONFIG['skel_params']:
        pid = params['skel_kws_id']
        if len(SkelParams() & dict(skel_kws_id=pid)) == 0:
            SkelParams().add1(skel_kws_id=pid, skel_kws=params['skel_kws'])
    Skel().populate(
        dict(skel_kws_id=0), display_progress=True, suppress_errors=True,
        make_kwargs=dict(exists='accept', verbose=False, expect_soma=True),
        processes=10)
    print('done skeletonize')


def populate_cell_coords():
    CellCoord().populate(
        (SpreadsheetCell() & "ds=2 and spsh_id=1 and (soma_annot_x_um IS NULL) and (status_alt='Include' OR status_alt IS NULL)").proj(),
        processes=1, make_kwargs=dict(verbose=False), display_progress=True, suppress_errors=True)
    spsh_file = (Spreadsheet() & "ds=2 AND spsh_id=1").fetch1('spsh_file')
    df_spreadsheet = pd.read_csv(spsh_file, dtype=str)
    cells_wo_coord = df_spreadsheet[
        df_spreadsheet['Soma Coords'].isnull()
        & df_spreadsheet['Latest SegID'].isnull()
        & df_spreadsheet['Proofread SegID'].notnull()
    ]['Proofread SegID'].values
    CellCoord().populate(
        [f"cell={int(cell)}" for cell in cells_wo_coord],
        processes=1, make_kwargs=dict(verbose=False), display_progress=True, suppress_errors=True)


def populate_sac_surface_warper():
    for s in _CONFIG['sac_surfaces']:
        key = dict(surface_id=s['surface_id'], ds=s['ds'])
        if len(SACSurface() & key) == 0:
            SACSurface().add1(
                **key,
                surface_path=s['surface_path'],
                global_map_path=s['global_map_path'],
            )
    for w in _CONFIG['warpers']:
        key = dict(surface_id=w['surface_id'], ds=w['ds'], warper_id=w['warper_id'])
        if len(Warper() & key) == 0:
            Warper().add1(**key, warper_kws=w['warper_kws'])


def populate_skel_final():
    warp_restriction = _CONFIG['skel_final_warp_restriction']
    SkelFinal().populate(
        Cell.proj() - SkelFinal().proj(),
        warp_restriction,
        display_progress=True, processes=10, suppress_errors=True,
        make_kwargs=dict(exists='accept', verbose=False),
    )
    print(f"SkelFinal with skel_file IS NULL: {len(SkelFinal() & 'skel_file IS NULL')}")
    cells = SkelFinal().fetch('cell')
    if len(np.unique(cells)) != len(cells):
        print('WARNING: CELL DUPLICATES!!!')
    for cellclass in ['RGC', 'AC']:
        print(cellclass)
        keys = (SkelFinal & f"post_cellclass='{cellclass}' and ds=2").fetch('KEY')
        failed_keys = SkelFinal().post_populate(keys, kind='axon', processes=5, suppress_errors=True)
        print(f"Completed {cellclass}. Failed keys: {len(failed_keys)}")
    print('done postprocessing')


def populate_hits_edge():
    HitsEdge().populate(processes=20, display_progress=True)


def populate_convex_hull():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ConvexHullIPL().populate(processes=20, display_progress=True, suppress_errors=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ConvexHull().populate(processes=20, display_progress=True, suppress_errors=True)


def populate_morphopy_stats():
    MorphoPyStatAll().populate(
        processes=20, make_kwargs=dict(dry_run=False, timeit=False),
        display_progress=True, suppress_errors=True)
    MorphoPyStatAxon().populate(
        processes=20, make_kwargs=dict(dry_run=False, timeit=False),
        display_progress=True, suppress_errors=True)


def populate_polar_density():
    for cfg in _CONFIG['density_polar_params']:
        pid = cfg['polar_dens_id']
        if len(DensityPolarParams() & dict(polar_dens_id=pid)) == 0:
            polar_dens_kws = dict(cfg['polar_dens_kws'])
            if 'ntypes' in polar_dens_kws:
                polar_dens_kws['ntypes'] = tuple(polar_dens_kws['ntypes'])
            DensityPolarParams().add1(
                polar_dens_id=pid,
                r_edges=_parse_edge(cfg['r_edges']),
                t_edges=_parse_edge(cfg['t_edges']),
                z_edges=_parse_edge(cfg['z_edges']),
                polar_dens_kws=polar_dens_kws,
            )
        pop_cfg = cfg.get('populate', {})
        populate_args = [pop_cfg.get('restriction', f'polar_dens_id={pid}')]
        if 'extra_restriction' in pop_cfg:
            er = pop_cfg['extra_restriction']
            populate_args.append(globals()[er['table']] & er['condition'])
        kws = dict(
            display_progress=True,
            processes=pop_cfg.get('processes', 10),
            suppress_errors=False,
        )
        if 'limit' in pop_cfg:
            kws['limit'] = pop_cfg['limit']
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            DensityPolarMarginals().populate(*populate_args, **kws)


def populate_z_properties():
    z_restriction = "ds=2 and polar_dens_id=1"
    PercentilesZmarg().populate(z_restriction, display_progress=True, processes=20, suppress_errors=False)
    LayerNameZmarg().populate(z_restriction, display_progress=True, processes=20, suppress_errors=False)


def populate_sholl():
    MorphoPySholl().populate(processes=20, suppress_errors=True, display_progress=True)


# ============================================================
# Main
# ============================================================

STEPS = [
    'spreadsheets',
    'mesh',
    'json_annotations',
    'supervoxel_lineages',
    'skel',
    'cell_coords',
    'sac_surface_warper',
    'skel_final',
    'hits_edge',
    'convex_hull',
    'morphopy_stats',
    'polar_density',
    'z_properties',
    'sholl',
]

_STEP_FN = {
    'spreadsheets':       populate_spreadsheets,
    'mesh':               populate_mesh,
    'json_annotations':   populate_json_annotations,
    'supervoxel_lineages':populate_supervoxel_lineages,
    'skel':               populate_skel,
    'cell_coords':        populate_cell_coords,
    'sac_surface_warper': populate_sac_surface_warper,
    'skel_final':         populate_skel_final,
    'hits_edge':          populate_hits_edge,
    'convex_hull':        populate_convex_hull,
    'morphopy_stats':     populate_morphopy_stats,
    'polar_density':      populate_polar_density,
    'z_properties':       populate_z_properties,
    'sholl':              populate_sholl,
}


def main(
    spreadsheets=True,
    mesh=True,
    json_annotations=True,
    supervoxel_lineages=True,
    skel=True,
    cell_coords=True,
    sac_surface_warper=True,
    skel_final=True,
    hits_edge=True,
    convex_hull=True,
    morphopy_stats=True,
    polar_density=True,
    z_properties=True,
    sholl=True,
):
    setup()
    flags = dict(
        spreadsheets=spreadsheets,
        mesh=mesh,
        json_annotations=json_annotations,
        supervoxel_lineages=supervoxel_lineages,
        skel=skel,
        cell_coords=cell_coords,
        sac_surface_warper=sac_surface_warper,
        skel_final=skel_final,
        hits_edge=hits_edge,
        convex_hull=convex_hull,
        morphopy_stats=morphopy_stats,
        polar_density=polar_density,
        z_properties=z_properties,
        sholl=sholl,
    )
    for step in STEPS:
        if flags[step]:
            _STEP_FN[step]()
    print('done')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Populate morph schema.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--skip', nargs='+', metavar='STEP', choices=STEPS, default=[],
                       help='Steps to skip (space-separated).')
    group.add_argument('--only', nargs='+', metavar='STEP', choices=STEPS,
                       help='Only run these steps (space-separated).')
    args = parser.parse_args()
    if args.only:
        step_flags = {s: s in args.only for s in STEPS}
    else:
        step_flags = {s: s not in args.skip for s in STEPS}
    main(**step_flags)
