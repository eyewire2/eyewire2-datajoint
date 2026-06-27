"""
Populate BC schema (DataJoint v2).

Run as a script for a full pipeline run, or import and call individual
functions as needed — each assumes its prerequisites are already populated.
"""

import getpass
import os
import warnings
from datetime import date
from pathlib import Path

import datajoint as dj
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from eyewire2_datajoint import utils
from eyewire2_datajoint.datajoint.schemas.bc_schema.bc_schema import *

# ============================================================
# Config
# ============================================================

_CONFIG_FILE = Path(__file__).parent / "bc_schema_config.yaml"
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

BC_MASTER_DIR = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/BCs/"
BC_MASTER_COL_DICT = dict(
    cell_col="Latest SegID",
    cell_fallback_col="Initial SegID",
    nuc_col="SupervoxID",
    link_col="Final Link",
    status_col="Status (machine)",
    status_alt_col="Include in Resource Paper",
    cellclass_col="Cell Class",
    cellclass_alt_col="Cell Class (machine)",
    celltype_col="Cell Type",
    celltype_alt_col="Final cluster (machine)",
    soma_col="Soma or stem Coords",
)


# ============================================================
# Helper functions
# ============================================================

def setup():
    username = getpass.getuser()
    config_file = f'{os.path.expanduser("~")}/datajoint/dj_{username}_conf.json'
    assert os.path.isfile(config_file), f'Config file not found: {config_file}'
    dj.config.load(config_file)
    schema_name = "ageuler_eyewire_ii_morph_bcs"
    dj.config['schema_name'] = schema_name
    print("schema_name:", schema_name)
    dj.conn()
    bc_schema.activate(schema_name, create_schema=True, create_tables=True)


def populate_spreadsheets():
    spsh_file = os.path.join(BC_MASTER_DIR, 'Eyewire II Proofread Cells Main List - All BCs 2026-05-30a.csv')
    assert os.path.isfile(spsh_file), f'Spreadsheet not found: {spsh_file}'
    df_master = pd.read_csv(spsh_file, dtype=str)
    for k, v in BC_MASTER_COL_DICT.items():
        assert v in df_master.columns, v
    (Spreadsheet() & "ds=2 and spsh_id=1").delete()
    Spreadsheet().add1(spsh_file=spsh_file, spsh_id=1, ds=2, is_file=True, col_dict=BC_MASTER_COL_DICT)
    SpreadsheetCell().populate()
    (Cell - SpreadsheetCell).delete()
    Cell().insert(
        [dict(cell=cell, ds=2) for cell in np.unique((SpreadsheetCell & "ds=2").fetch('cell'))],
        skip_duplicates=True)
    print(f"ds=2 cells: {len(Cell & 'ds=2')}")


def populate_ribbon_counts():
    spsh_file = (Spreadsheet() & "ds=2 and spsh_id=1").fetch1('spsh_file')
    df_spsh = pd.read_csv(spsh_file, dtype=str)
    df_ribbons = pd.DataFrame(index=df_spsh.index)
    df_ribbons["ds"] = 2
    df_ribbons["cell"] = pd.to_numeric(df_spsh["Latest SegID"], errors='coerce').astype('Int64')
    df_ribbons["ribbon_count"] = df_spsh["ribbon_count"].apply(
        lambda x: int(x) if str(x).isdigit() else 0)
    df_ribbons["ribbon_ipl_count"] = df_spsh["ribbon_IPL_count"].apply(
        lambda x: int(x) if str(x).isdigit() else 0)
    df_ribbons = df_ribbons[df_ribbons["cell"].notna()].copy()
    RibbonCounts().insert(df_ribbons, skip_duplicates=True)


def populate_mesh():
    Mesh().compress_existing(ds=2, verbose=True, n_workers=10)
    Mesh().populate(dict(ds=2), make_kwargs=dict(verbose=False, download_missing=True),
                    processes=1, display_progress=True, suppress_errors=True)
    Mesh().download_batches(verbose=True, compress=True, batch_size=10)
    Mesh().populate(dict(ds=2), make_kwargs=dict(verbose=False, download_missing=True),
                    processes=1, display_progress=True, suppress_errors=True)
    print('done mesh')


def populate_skel():
    for params in _CONFIG['skel_params']:
        pid = params['skel_kws_id']
        if len(SkelParams() & dict(skel_kws_id=pid)) == 0:
            SkelParams().add1(skel_kws_id=pid, skel_kws=params['skel_kws'])
    Skel().populate(
        dict(skel_kws_id=0, ds=2), display_progress=True, suppress_errors=True,
        make_kwargs=dict(exists='accept', verbose=False, expect_soma=False),
        processes=5)
    print('done skeletonize')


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
    SkelFinal().populate(
        display_progress=True, processes=10, suppress_errors=True,
        make_kwargs=dict(cellclass='BC', exists='accept', verbose=False))
    print(f"SkelFinal with skel_file IS NULL: {len(SkelFinal() & 'skel_file IS NULL')}")


def populate_hits_edge():
    HitsEdge().populate(processes=20, display_progress=True)


def populate_convex_hull():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ConvexHullIPL().populate(processes=20, display_progress=True, suppress_errors=True)


def populate_morphopy_stats():
    MorphoPyStatAll().populate(
        processes=20, make_kwargs=dict(dry_run=False, timeit=False),
        display_progress=True, suppress_errors=True)


def populate_polar_density():
    for cfg in _CONFIG['density_polar_params']:
        pid = cfg['polar_dens_id']
        if len(DensityPolarParams() & dict(polar_dens_id=pid)) == 0:
            DensityPolarParams().add1(
                polar_dens_id=pid,
                r_edges=_parse_edge(cfg['r_edges']),
                t_edges=_parse_edge(cfg['t_edges']),
                z_edges=_parse_edge(cfg['z_edges']),
                polar_dens_kws=cfg['polar_dens_kws'],
            )
        pop_cfg = cfg.get('populate', {})
        populate_args = [pop_cfg.get('restriction', f'polar_dens_id={pid}')]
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
    z_restriction = "ds=2 and (polar_dens_id=1 OR polar_dens_id=4)"
    PercentilesZmarg().populate(z_restriction, display_progress=True, processes=20, suppress_errors=False)
    LayerNameZmarg().populate(z_restriction, display_progress=True, processes=20, suppress_errors=False)


def populate_supervoxel_lineages():
    files = sorted(
        f for f in os.listdir(BC_MASTER_DIR)
        if f.startswith('Eyewire II Proofread Cells') and f.endswith('.csv'))
    latest_file = files[-1]
    df_bcs = pd.read_csv(os.path.join(BC_MASTER_DIR, latest_file), dtype=str)
    SupervoxelList().insert(
        [dict(super_vox_id=int(sid)) for sid in df_bcs['SupervoxID'].values
         if str(sid).isdigit() and int(sid) > 0],
        skip_duplicates=True)
    SupervoxelLineage().populate(display_progress=True, processes=5)
    SupervoxelLineage().update_lineage(f"fetched_at<'{date.today()}'", verbose=1, display_progress=True)


# ============================================================
# Main
# ============================================================

STEPS = [
    'spreadsheets',
    'ribbon_counts',
    'mesh',
    'skel',
    'sac_surface_warper',
    'skel_final',
    'hits_edge',
    'convex_hull',
    'morphopy_stats',
    'polar_density',
    'z_properties',
    'supervoxel_lineages',
]

_STEP_FN = {
    'spreadsheets':        populate_spreadsheets,
    'ribbon_counts':       populate_ribbon_counts,
    'mesh':                populate_mesh,
    'skel':                populate_skel,
    'sac_surface_warper':  populate_sac_surface_warper,
    'skel_final':          populate_skel_final,
    'hits_edge':           populate_hits_edge,
    'convex_hull':         populate_convex_hull,
    'morphopy_stats':      populate_morphopy_stats,
    'polar_density':       populate_polar_density,
    'z_properties':        populate_z_properties,
    'supervoxel_lineages': populate_supervoxel_lineages,
}


def main(
    spreadsheets=True,
    ribbon_counts=True,
    mesh=True,
    skel=True,
    sac_surface_warper=True,
    skel_final=True,
    hits_edge=True,
    convex_hull=True,
    morphopy_stats=True,
    polar_density=True,
    z_properties=True,
    supervoxel_lineages=True,
):
    setup()
    flags = dict(
        spreadsheets=spreadsheets,
        ribbon_counts=ribbon_counts,
        mesh=mesh,
        skel=skel,
        sac_surface_warper=sac_surface_warper,
        skel_final=skel_final,
        hits_edge=hits_edge,
        convex_hull=convex_hull,
        morphopy_stats=morphopy_stats,
        polar_density=polar_density,
        z_properties=z_properties,
        supervoxel_lineages=supervoxel_lineages,
    )
    for step in STEPS:
        if flags[step]:
            _STEP_FN[step]()
    print('done')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Populate BC schema.')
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
