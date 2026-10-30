"""
Populate morph schema (DataJoint v2).

Run as a script for a full pipeline run, or import and call individual
functions as needed — each assumes its prerequisites are already populated.

Pipeline steps run in order (see STEPS): dataset, spreadsheets, mesh,
json_annotations, supervoxel_lineages, skel, cell_coords, sac_surface_warper,
skel_final, hits_edge, convex_hull, morphopy_stats, polar_density,
z_properties, sholl.

CLI usage — run only a subset of steps, or run everything except a subset:

    uv run ./eyewire2_datajoint/datajoint/schemas/morph_schema/populate_morph_schema.py --skip json_annotations supervoxel_lineages cell_coords sac_surface_warper
    uv run ./eyewire2_datajoint/datajoint/schemas/morph_schema/populate_morph_schema.py --skip morphopy_stats polar_density sholl
    uv run ./eyewire2_datajoint/datajoint/schemas/morph_schema/populate_morph_schema.py --only mesh skel skel_final morphopy_stats polar_density sholl --verbose
    uv run ./eyewire2_datajoint/datajoint/schemas/morph_schema/populate_morph_schema.py --only skel_cal bulbs bulb_profiles --verbose
    uv run ./eyewire2_datajoint/datajoint/schemas/morph_schema/populate_morph_schema.py --only  hits_edge convex_hull morphopy_stats polar_density z_properties sholl skel_cal bulbs bulb_profiles

`--only` and `--skip` are mutually exclusive. With neither flag, all steps run.

Interactive/script usage — call `main()` with the steps you want set to
True and the rest to False (each defaults to True), or call the
`populate_*` function for a single step directly. Either way you must call
`setup()` first to load the DataJoint config and activate the schema:

    from eyewire2_datajoint.datajoint.schemas.morph_schema.populate_morph_schema import (
        setup, main, populate_mesh,
    )

    setup()  # required before any populate_* call — loads dj.config, activates schema
    populate_mesh()  # populate only meshes

    # or, equivalently, restrict main() to a single step:
    main(dataset=False, spreadsheets=False, mesh=True, json_annotations=False,
         supervoxel_lineages=False, skel=False, cell_coords=False,
         sac_surface_warper=False, skel_final=False, hits_edge=False,
         convex_hull=False, morphopy_stats=False, polar_density=False,
         z_properties=False, sholl=False)

Note `main()` also calls `setup()` internally, so don't call `setup()` again
if you're going through `main()`.
"""

import getpass
import os
import time
import warnings
from pathlib import Path

import datajoint as dj
import numpy as np
import pandas as pd
import yaml

from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import *

# ============================================================
# Config
# ============================================================

_CONFIG_FILE = Path(__file__).parent / "morph_schema_config.yaml"
with open(_CONFIG_FILE) as _f:
    CONFIG = yaml.safe_load(_f)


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


EW2_MAIN_DIR = "/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/csv/main_all_cells/"

_COL_FILE = Path(__file__).parent / "main_all_cells_columns.yaml"
with open(_COL_FILE) as _f:
    MAIN_COL_DICT = yaml.safe_load(_f)


# ============================================================
# Helper functions
# ============================================================

def setup(schema_name = "ageuler_eyewire_ii_morph_v2", create_schema=True, create_tables=True):
    username = getpass.getuser()
    config_file = f'{os.path.expanduser("~")}/datajoint/dj2_{username}_conf.json'
    assert os.path.isfile(config_file), f'Config file not found: {config_file}'
    dj.config.load(config_file)
    dj.config['stores'] = {
        'data':  {'protocol': 'file', 'location': '/gpfs01/berens/data/data/Eyewire2/'},
    }
    print("a schema_name:", schema_name)
    dj.conn()
    morph_schema.activate(schema_name, create_schema=create_schema, create_tables=create_tables)
    return morph_schema


def populate_dataset():
    for d in CONFIG['datasets']:
        Dataset().add1(ds=d['ds'], ds_name=d['ds_name'], ds_description=d.get('ds_description', ''))


def populate_spreadsheets():
    pass
    

def populate_mesh():
    # Convert any legacy .obj/.obj.gz meshes to .npz
    #Mesh().convert_existing(ds=1, verbose=True, n_workers=20)
    #Mesh().convert_existing(ds=2, verbose=True, n_workers=20)

    # Add already downloaded meshes
    Mesh().populate(make_kwargs=dict(verbose=False, download_missing=False), processes=30, display_progress=True)
    
    # Download missing meshes and populate
    print(f'Downloading {len(Cell() - Mesh())} meshes and populating...')

    Mesh().download_batches(verbose=True, batch_size=10)
    Mesh().populate(dict(ds=2), make_kwargs=dict(verbose=False, download_missing=True),
                    processes=1, display_progress=True, suppress_errors=True)


def populate_json_annotations(restriction="ds=2"):
    JsonState().populate(restriction, processes=20, make_kwargs=dict(exists='accept'),
                     display_progress=True, suppress_errors=True)
    JsonAnnots().populate(restriction, processes=10, display_progress=True, suppress_errors=False)


def populate_supervoxel_lineages(ds=2, spsh_id=1, date=None, max_age_days=None):
    """Populate the supervoxel lineage table.

    Only lineage nodes at least `max_age_days` old (default: SupervoxelLineage's
    `_lineage_max_age_days`, ~4 months) are stored in the DB part table, keeping
    it slim. The full lineage is always archived to the CSV cache, so nothing is
    lost. Pass `max_age_days=None` here to inherit the table default, or an
    explicit number of days to override it for this run.
    """
    if date is None:
        import datetime
        date = datetime.datetime.now().strftime("%Y-%m-%d")

    # A single cutoff for the whole run (None -> each call uses the table default).
    cutoff = None
    if max_age_days is not None:
        import datetime
        cutoff = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=max_age_days)

    SupervoxelFromCoord().sync_from_spreadsheet(ds=ds, spsh_id=spsh_id, spreadsheet_cell_tab=SpreadsheetCell)

    SupervoxelLineage().export_csv()
    SupervoxelLineage().prune_lineage(cutoff=cutoff, prompt=False, dry_run=False)
    SupervoxelLineage().populate_from_csv(source=SupervoxelFromCoord(), cutoff=cutoff)
    SupervoxelLineage().sync_from_coords(cutoff=cutoff, suppress_errors=True, display_progress=True, refresh_stale=True)

    # Only refresh lineages needed for soma coords — nuc lineages rarely change and
    # are not worth the CAVE round-trips.
    soma_ids = (SupervoxelFromCoord() & 'kind="soma" AND super_vox_id iS NOT NULL').to_arrays('super_vox_id')
    sv_ids = (SupervoxelLineage() & f"fetched_at<'{date}'").to_arrays('super_vox_id')
    keys = [{'super_vox_id': sv} for sv in np.intersect1d(soma_ids, sv_ids)]
    SupervoxelLineage().update_lineage(
        keys=keys, restriction=None,
        cutoff=cutoff, verbose=1, display_progress=True)


def populate_cell_coords():
    CellCoord().populate(
        (SpreadsheetCell() & "ds=2 and spsh_id=1 and (soma_annot_x_vox IS NULL) and (status_alt='Include' OR status_alt IS NULL)").proj(),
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


def populate_skel_params():
    for skel_params_i in CONFIG['skel_params']:
        if len(SkelParams() & f"skel_kws_id={skel_params_i['skel_kws_id']}") == 0:
            SkelParams().add1(skel_kws_id=skel_params_i['skel_kws_id'], skel_kws=skel_params_i['skel_kws'])


def populate_skel(exists='accept'):
    ds_list = Spreadsheet().fetch('ds')
    for ds in ds_list:
        print('#'*60, f'\nSkeletonize {ds=}', '\n' + '#'*60)
        Skel().populate(
            f"ds={ds}",
            display_progress=True, suppress_errors=True,
            make_kwargs=dict(exists=exists, verbose=False, expect_soma=(ds==2)),
            processes=5)


def populate_sac_surface_warper():
    for s in CONFIG['sac_surfaces']:
        key = dict(surface_id=s['surface_id'], ds=s['ds'])
        if len(SACSurface() & key) == 0:
            SACSurface().add1(
                **key,
                surface_path=s['surface_path'],
                global_map_path=s['global_map_path'],
            )
    for w in CONFIG['warpers']:
        key = dict(surface_id=w['surface_id'], ds=w['ds'], warper_id=w['warper_id'])
        if len(Warper() & key) == 0:
            Warper().add1(**key, warper_kws=w['warper_kws'])


def populate_skel_final(exists='accept'):
    ds_list = Spreadsheet().to_arrays('ds')
    for ds in ds_list:
        print('#'*60, f'\n{ds=}', '\n' + '#'*60)
        SkelFinal().populate(
            f"ds={ds}",
            display_progress=True, suppress_errors=True,
            make_kwargs=dict(exists=exists, verbose=False),
            processes=5)
    

def populate_hits_edge():
    HitsEdge().populate("ds=2", processes=20, display_progress=True)


def populate_convex_hull():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ConvexHullIPL().populate(processes=20, display_progress=True, suppress_errors=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ConvexHull().populate(processes=20, display_progress=True, suppress_errors=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ConvexHullONOFF().populate(processes=20, display_progress=True, suppress_errors=True)


def populate_morphopy_stats():
    print("Populating MorphoPyStat...")
    MorphoPyStat().populate(processes=10, display_progress=True, suppress_errors=True)
    print("Populating MorphoPyStatCalibratedRadii...")
    MorphoPyStatCalibratedRadii().populate(processes=10, display_progress=True)
    print("Populating MorphoPyStatXYZ...")
    MorphoPyStatXYZ().populate(processes=10, display_progress=True, suppress_errors=True)
    print("Populating MorphoPyStatPruned...")
    MorphoPyStatPruned().populate(processes=10, display_progress=True, suppress_errors=True)
    print("Populating MorphoPyStatAxon...")
    MorphoPyStatAxon().populate(processes=10, display_progress=True, suppress_errors=True)
    print("Populating DendriteWaviness...")
    DendriteWaviness().populate(processes=10, display_progress=True, suppress_errors=True)
    print("Populating DendriteAsymmetry...")
    DendriteAsymmetry().populate(processes=10, display_progress=True, suppress_errors=True)



_VOLUME_MAX_HULL_DIAMETER_UM = 100


def populate_polar_density():
    for cfg in CONFIG['density_polar_params']:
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
            suppress_errors=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # measure="volume" params go to the calibrated volume table only;
            # everything else (length, tips, ...) to the original table.
            is_volume = cfg['polar_dens_kws'].get('measure') == 'volume'
            if is_volume:
                # For now only small cells (cells without a ConvexHull row are skipped).
                populate_args.append(ConvexHull() & f'hull_diameter < {_VOLUME_MAX_HULL_DIAMETER_UM}')
            tab = DensityPolarVolumeMarginals() if is_volume else DensityPolarMarginals()
            tab.populate(*populate_args, **kws)


def populate_z_properties(z_restriction = "polar_dens_id=1"):
    PercentilesZmarg().populate(z_restriction, display_progress=True, processes=20, suppress_errors=True)
    LayerNameZmarg().populate(z_restriction, display_progress=True, processes=20, suppress_errors=True)


def populate_sholl():
    MorphoPySholl().populate(processes=2, suppress_errors=True, display_progress=True)


def populate_skel_cal(exists='accept', ds_list=(2, )):
    for ds in ds_list:
        print('#'*60, f'\n{ds=}', '\n' + '#'*60)
        if exists == 'accept':
            SkelFinalCal().populate_cheap(f"ds={ds}", verbose=True, processes=20)
        SkelFinalCal().populate(
            f"ds={ds}",
            SkelFinal & "n_nodes > 10",
            display_progress=True, suppress_errors=True,
            make_kwargs=dict(verbose=False),
            processes=10,
        )


def populate_bulbs():
    BulbDetection().populate(
        display_progress=True, suppress_errors=True,
        make_kwargs=dict(verbose=False),
        processes=20,
    )
        
        
def populate_bulb_profiles():
    for cfg in CONFIG['bulb_profile_params']:
        pid = cfg['polar_dens_id']
        if len(BulbProfileParams() & dict(polar_dens_id=pid)) == 0:
            polar_dens_kws = dict(cfg['polar_dens_kws'])
            if 'ntypes' in polar_dens_kws:
                polar_dens_kws['ntypes'] = tuple(polar_dens_kws['ntypes'])
            BulbProfileParams().add1(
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
            suppress_errors=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            BulbProfile().populate(*populate_args, **kws)

# ============================================================
# One-off maintenance helpers -- NOT part of the default pipeline (STEPS/main).
# Call these by hand after setup().
# ============================================================

def reflatten_for_new_sac_surface(old_warper_key, new_warper_key, restriction=None,
                                  processes=5, populate_downstream=True, verbose=True,
                                  exists='skip'):
    """Update SkelFinal (and everything below it) for a NEW SAC surface,
    without rerunning soma/axon detection or mesh-based radius calibration.

    For when more SACs have been traced and a new surface/global map is
    available -- reflattening is much cheaper than a full `populate_skel_final()`
    + `populate_skel_cal()` rerun. Typical usage::

        setup()
        SACSurface().add1(surface_id=NEW_ID, ds=ds, surface_path=..., global_map_path=...)
        Warper().add1(surface_id=NEW_ID, ds=ds, warper_id=WARPER_ID, warper_kws={...})
        reflatten_for_new_sac_surface(
            old_warper_key=dict(surface_id=OLD_ID, ds=ds, warper_id=WARPER_ID),
            new_warper_key=dict(surface_id=NEW_ID, ds=ds, warper_id=WARPER_ID),
        )

    This calls `SkelFinal.reflatten()` -- which re-warps each cell's stored
    raw (pre-warp) node positions and carries everything else (axon labels,
    radii, soma shape, ...) over unchanged; see its docstring for exactly
    what is/isn't recomputed and which cells it skips (they need a normal
    `populate_skel_final()` pass instead). Calibrated radii ('calibrated' in
    a cell's radii dict) are carried forward too, so `SkelFinalCal` can be
    (re)populated via the cheap path (`populate_cheap()`, no mesh access) for
    every cell where that applies; a normal `populate()` picks up the rest.
    Finally, if `populate_downstream`, the usual downstream feature-table
    populates run -- cheap, since they only compute the newly-inserted keys.
    """
    result = SkelFinal().reflatten(old_warper_key, new_warper_key, restriction=restriction,
                                   exists=exists, processes=processes, verbose=verbose)
    if verbose:
        print(f"reflatten_for_new_sac_surface: {len(result['inserted'])} inserted, "
              f"{len(result['skipped'])} skipped -- skipped cells need a normal "
              f"populate_skel_final() pass for {new_warper_key}")

    needs_full_cal = SkelFinalCal().populate_cheap(new_warper_key, verbose=verbose)
    if needs_full_cal:
        SkelFinalCal().populate(
            new_warper_key, SkelFinal & "n_nodes > 10",
            display_progress=True, suppress_errors=True,
            make_kwargs=dict(verbose=False), processes=processes)

    if populate_downstream:
        populate_hits_edge()
        populate_convex_hull()
        populate_morphopy_stats()
        populate_polar_density()
        populate_z_properties()
        populate_sholl()
        populate_bulbs()
        populate_bulb_profiles()

    return result


# ============================================================
# Main
# ============================================================

STEPS = [
    'dataset',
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
    'skel_cal',
    'bulbs',
    'bulb_profiles',
]

_STEP_FN = {
    'dataset':            populate_dataset,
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
    'skel_cal':           populate_skel_cal,
    'bulbs':              populate_bulbs,
    'bulb_profiles':      populate_bulb_profiles,
}


def main(
    dataset=False,
    spreadsheets=False,
    mesh=True,
    json_annotations=True,
    supervoxel_lineages=False,
    skel=True,
    cell_coords=False,
    sac_surface_warper=False,
    skel_final=True,
    hits_edge=True,
    convex_hull=True,
    morphopy_stats=True,
    polar_density=True,
    z_properties=True,
    sholl=False,
    skel_cal=False,
    bulbs=False,
    bulb_profiles=False,
    verbose=False,
):
    setup()
    flags = dict(
        dataset=dataset,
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
        skel_cal=skel_cal,
        bulbs=bulbs,
        bulb_profiles=bulb_profiles,
    )
    steps_to_run = [s for s in STEPS if flags[s]]
    if verbose:
        print(f'Steps to run ({len(steps_to_run)}/{len(STEPS)}): {steps_to_run}')
    for step in STEPS:
        if flags[step]:
            if verbose:
                start = time.time()
                print(f'--- Starting step: {step} ---')
            _STEP_FN[step]()
            if verbose:
                print(f'--- Finished step: {step} ({time.time() - start:.1f}s) ---')
    print('done')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Populate morph schema.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--skip', nargs='+', metavar='STEP', choices=STEPS, default=[],
                       help='Steps to skip (space-separated).')
    group.add_argument('--only', nargs='+', metavar='STEP', choices=STEPS,
                       help='Only run these steps (space-separated).')
    parser.add_argument('--verbose', action='store_true',
                        help='Print basic progress info (steps to run, start/finish per step).')
    args = parser.parse_args()
    if args.only:
        step_flags = {s: s in args.only for s in STEPS}
    else:
        step_flags = {s: s not in args.skip for s in STEPS}
    main(verbose=args.verbose, **step_flags)
