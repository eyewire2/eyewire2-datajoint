"""
Populate cross schema (DataJoint v2).

Unlike the other schemas, cross_schema is not swept "everything at once" —
contact computation is driven by an explicit list of local-schema
(postsynaptic) cells. For each one, candidate partners from the other
schema (presynaptic, e.g. bipolar cells) are first narrowed down by
celltype and a soma-distance bounding box, then funneled through
increasingly expensive checks: skeleton-vs-hull overlap, approximate
(skeleton-only) contact sites, and finally full mesh-based contact sites.
Ribbon association runs last, over whatever mesh contacts have accumulated
so far.

Pipeline steps (see STEPS): contacts, ribbons.

Assumes morph_schema and bc_schema are already populated — `setup()`
activates both (read-only) in addition to cross_schema.

CLI usage:

    uv run ./eyewire2_datajoint/datajoint/schemas/cross_schema/populate_cross_schema.py --cells 720575940572159335 720575940550422693
    uv run ./eyewire2_datajoint/datajoint/schemas/cross_schema/populate_cross_schema.py --cells 720575940572159335 --skip ribbons
    uv run ./eyewire2_datajoint/datajoint/schemas/cross_schema/populate_cross_schema.py --only ribbons

`--only` and `--skip` are mutually exclusive. With neither flag, all steps
run (in which case `--cells` is required).

Interactive/script usage — call `main()`, or call the `populate_*`
functions directly. Either way you must call `setup()` first:

    from eyewire2_datajoint.datajoint.schemas.cross_schema.populate_cross_schema import (
        setup, populate_cross_contacts, populate_ribbons,
    )

    setup()
    populate_cross_contacts([720575940572159335])
    populate_ribbons()

Note `main()` also calls `setup()` internally, so don't call `setup()`
again if you're going through `main()`.
"""

import getpass
import os
import time

import datajoint as dj

from eyewire2_datajoint.datajoint.schemas.bc_schema.bc_schema import (
    bc_schema,
    Skel as BcSkel,
    SkelFinal as BcSkelFinal,
    SpreadsheetCell as BcSpreadsheetCell,
)
from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import (
    morph_schema,
    ConvexHull,
    SkelFinal,
)
from eyewire2_datajoint.datajoint.schemas.cross_schema.cross_schema import (
    cross_schema,
    CrossSkelHullOverlap,
    CrossContactSitesApprox,
    CrossContactSitesMesh,
    ContactRibbonMesh,
)

# ============================================================
# Config
# ============================================================

# Default BC spreadsheet + celltypes used to narrow down candidate
# presynaptic partners before the (expensive) mesh contact computation.
BC_SPSH_ID = 2
BC_TYPE_LIST = [
    't1', 'GluMI', 't2', 't3a', 't3b', 't4', 't5o', 't5t', 't5i', 'XBC', 't7', 't6', 't8', 't9', 'RBC',
]

# Soma-distance bounding box (µm) used to pre-filter candidate partners:
# half-width = SEARCH_RADIUS_PAD_UM + (cell1's dendritic hull diameter) / 2,
# falling back to DEFAULT_SEARCH_RADIUS_UM when cell1 has no hull entry yet.
SEARCH_RADIUS_PAD_UM = 50.0
DEFAULT_SEARCH_RADIUS_UM = 150.0


# ============================================================
# Helper functions
# ============================================================

def setup(schema_name="ageuler_eyewire_ii_cross_v2",
          morph_schema_name="ageuler_eyewire_ii_morph_v2",
          bc_schema_name="ageuler_eyewire_ii_bc_v2",
          create_schema=True, create_tables=True):
    username = getpass.getuser()
    config_file = f'{os.path.expanduser("~")}/datajoint/dj2_{username}_conf.json'
    assert os.path.isfile(config_file), f'Config file not found: {config_file}'
    dj.config.load(config_file)
    dj.config['stores'] = {
        'data': {'protocol': 'file', 'location': '/gpfs01/berens/data/data/Eyewire2/'},
    }
    dj.conn()
    # cross_schema only reads from these -- never creates/writes their tables.
    morph_schema.activate(morph_schema_name, create_schema=False, create_tables=False)
    bc_schema.activate(bc_schema_name, create_schema=False, create_tables=False)
    cross_schema.activate(schema_name, create_schema=create_schema, create_tables=create_tables)
    return cross_schema


def _bc_partner_candidates(cell1, bc_spsh_id=BC_SPSH_ID, type_list=BC_TYPE_LIST,
                            radius_pad_um=SEARCH_RADIUS_PAD_UM,
                            default_radius_um=DEFAULT_SEARCH_RADIUS_UM):
    """BC cells of the given types with a soma near cell1 and a computed skeleton.

    Returns a relation projected to a single `cell2` attribute, ready to be
    used as `key2s` for CrossSkelHullOverlap/CrossContactSitesApprox/Mesh.

    Returns a plain `list[int]` of BC cell IDs -- deliberately *not* a
    DataJoint relation. `BcSpreadsheetCell.cell` is a bare secondary
    attribute with no FK back to `bc_schema.Cell`, whereas
    `BcSkelFinal`/`BcSkel`'s `cell` traces back to it through the Cell ->
    Mesh -> Skel(Final) FK chain. Restricting one against the other with
    `&` makes DataJoint's lineage check reject the join ("different
    lineages (None vs ...cell.cell)"), so each side is fetched separately
    and intersected in Python instead.
    """
    cx, cy = (SkelFinal.Soma() & f"cell='{cell1}'").fetch1('soma_x_um', 'soma_y_um')

    try:
        hull_diameter = (ConvexHull() & f"cell='{cell1}'").fetch1('hull_diameter')
        radius_um = radius_pad_um + hull_diameter / 2
    except Exception:
        radius_um = default_radius_um

    cells_of_type = set(int(c) for c in (
        BcSpreadsheetCell() & [f"celltype='{t}'" for t in type_list]
        & f"spsh_id={bc_spsh_id}" & "cell IS NOT NULL"
    ).fetch('cell'))
    cells_in_bbox = set(int(c) for c in (
        BcSkelFinal.Soma() & f"soma_x_um BETWEEN {cx - radius_um} AND {cx + radius_um}"
                             f" AND soma_y_um BETWEEN {cy - radius_um} AND {cy + radius_um}"
    ).fetch('cell'))
    cells_with_skel = set(int(c) for c in BcSkel().fetch('cell'))

    return sorted(cells_of_type & cells_in_bbox & cells_with_skel)


def populate_cross_contacts_for_cell(cell1, bc_spsh_id=BC_SPSH_ID, type_list=BC_TYPE_LIST, verbose=True):
    """Compute skeleton-hull overlap, then approximate and mesh contact sites,
    for one local-schema (postsynaptic) cell against candidate BC partners.

    Funnels through increasingly expensive checks, each restricted to
    candidates that passed the previous one: skeleton-hull overlap (cheap,
    keeps only partners whose hull the target's dendrites actually pass
    through), approximate skeleton-based contact sites (restricted to
    positive overlaps), then full mesh-based contact sites (restricted to
    >=1 approximate site). `.add()` already skips pairs it has computed
    before, so no separate "already done" filtering is needed here.

    `key2s` is always passed as a plain `list[dict]` of concrete cell IDs
    (never a DataJoint relation derived from `BcSpreadsheetCell`) -- see
    `_bc_partner_candidates()` for why.
    """
    key1 = f"cell1='{cell1}'"
    candidate_cells = _bc_partner_candidates(cell1, bc_spsh_id=bc_spsh_id, type_list=type_list)
    key2s = [{'cell2': c} for c in candidate_cells]

    if verbose:
        print('=' * 60, f'\ncell1={cell1}: CrossSkelHullOverlap ({len(key2s)} candidate(s))', '\n' + '=' * 60)
    CrossSkelHullOverlap().add(key1=key1, key2s=key2s, add_if_empty=False)

    approx_key2s = [
        {'cell2': int(c)} for c in
        (CrossSkelHullOverlap() & key1 & "skel_length_inside>0").fetch('cell2')
    ]
    if verbose:
        print('=' * 60, f'\ncell1={cell1}: CrossContactSitesApprox ({len(approx_key2s)} candidate(s))', '\n' + '=' * 60)
    CrossContactSitesApprox().add(key1=key1, key2s=approx_key2s, add_if_empty=True)

    mesh_key2s = [
        {'cell2': int(c)} for c in
        (CrossContactSitesApprox() & key1 & "n_sites>0").fetch('cell2')
    ]
    if verbose:
        print('=' * 60, f'\ncell1={cell1}: CrossContactSitesMesh ({len(mesh_key2s)} candidate(s))', '\n' + '=' * 60)
    CrossContactSitesMesh().add(key1=key1, key2s=mesh_key2s, add_if_empty=True)


def populate_cross_contacts(cells, bc_spsh_id=BC_SPSH_ID, type_list=BC_TYPE_LIST, verbose=True):
    for cell1 in cells:
        populate_cross_contacts_for_cell(cell1, bc_spsh_id=bc_spsh_id, type_list=type_list, verbose=verbose)


def populate_ribbons(processes=5, display_progress=True):
    ContactRibbonMesh().populate(display_progress=display_progress, processes=processes)


# ============================================================
# Main
# ============================================================

STEPS = [
    'contacts',
    'ribbons',
]


def main(
    cells=None,
    contacts=True,
    ribbons=True,
    bc_spsh_id=BC_SPSH_ID,
    type_list=BC_TYPE_LIST,
    ribbon_processes=5,
    verbose=False,
):
    setup()
    steps_to_run = [s for s in STEPS if {'contacts': contacts, 'ribbons': ribbons}[s]]
    if verbose:
        print(f'Steps to run ({len(steps_to_run)}/{len(STEPS)}): {steps_to_run}')

    if contacts:
        if not cells:
            raise ValueError("`cells` must be provided to run the 'contacts' step.")
        if verbose:
            start = time.time()
            print(f"--- Starting step: contacts ({len(cells)} cell(s)) ---")
        populate_cross_contacts(cells, bc_spsh_id=bc_spsh_id, type_list=type_list, verbose=verbose)
        if verbose:
            print(f'--- Finished step: contacts ({time.time() - start:.1f}s) ---')

    if ribbons:
        if verbose:
            start = time.time()
            print('--- Starting step: ribbons ---')
        populate_ribbons(processes=ribbon_processes)
        if verbose:
            print(f'--- Finished step: ribbons ({time.time() - start:.1f}s) ---')

    print('done')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Populate cross schema.')
    parser.add_argument('--cells', nargs='+', type=int, default=None,
                        help='Local-schema (postsynaptic) cell IDs to compute cross-schema contacts for. '
                             "Required unless 'contacts' is skipped.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--skip', nargs='+', metavar='STEP', choices=STEPS, default=[],
                       help='Steps to skip (space-separated).')
    group.add_argument('--only', nargs='+', metavar='STEP', choices=STEPS,
                       help='Only run these steps (space-separated).')
    parser.add_argument('--bc-spsh-id', type=int, default=BC_SPSH_ID)
    parser.add_argument('--ribbon-processes', type=int, default=5)
    parser.add_argument('--verbose', action='store_true',
                        help='Print basic progress info (steps to run, start/finish per step).')
    args = parser.parse_args()
    if args.only:
        step_flags = {s: s in args.only for s in STEPS}
    else:
        step_flags = {s: s not in args.skip for s in STEPS}
    main(cells=args.cells, contacts=step_flags['contacts'], ribbons=step_flags['ribbons'],
         bc_spsh_id=args.bc_spsh_id, ribbon_processes=args.ribbon_processes, verbose=args.verbose)
