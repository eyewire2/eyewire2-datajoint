"""
Run the full eyewire2-datajoint pipeline end-to-end: feature export, cell-class
classification, cell-type classification, and spreadsheet update -- for both
the `morph` and `bc` configs wherever a step has both.

Steps (see scripts/README.md for the full per-script flag reference):
    1. export_cell_features.py  -- morph config, then bc config
    2. cellclass_classifier.py  -- single config (class labels aren't split by dataset)
    3. celltype_classifier.py   -- rgc_ac config, then bc config
    4. update_spreadsheet.py    -- cells, bc and glia configs

Does NOT run the 0_* scripts (0_fit_sac_surface, 0_sync_data_from_server,
0_update_spreadsheet) -- those are independent actions, not part of the regular
pipeline. In particular, run 0_update_spreadsheet/update_seg_ids_from_coords.py by hand
before this if SegIDs need refreshing.

Each step is invoked as its own subprocess (same as running it by hand), in
order, and the run stops at the first failure since every step after 1 reads
the previous step's output.

Usage:
    uv run eyewire2_datajoint/scripts/run_all.py --verbose
    uv run eyewire2_datajoint/scripts/run_all.py --dry-run --verbose
    uv run eyewire2_datajoint/scripts/run_all.py --data-dir /path/to/data --log-dir data/logs
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from eyewire2_datajoint.utils.script_logging import setup_logging

logger = logging.getLogger(__name__)

SCRIPTS_DIR = Path(__file__).parent

STEPS = [
    {
        'label': '1_export_features',
        'script': SCRIPTS_DIR / '1_export_features' / 'export_cell_features.py',
        'configs': [
            SCRIPTS_DIR / '1_export_features' / 'export_cell_features_morph.yaml',
            SCRIPTS_DIR / '1_export_features' / 'export_cell_features_bc.yaml',
            #SCRIPTS_DIR / '1_export_features' / 'export_cell_features_glia.yaml',
        ],
        'supports_data_dir': False,
        'supports_no_db_write': False,
        'supports_clear_missing_predictions': False,
    },
    {
        'label': '2_cellclass_classifier',
        'script': SCRIPTS_DIR / '2_cellclass_classifier' / 'cellclass_classifier.py',
        'configs': [
            SCRIPTS_DIR / '2_cellclass_classifier' / 'cellclass_classifier_config.yaml',
        ],
        'supports_data_dir': True,
        'supports_no_db_write': True,
        'supports_clear_missing_predictions': False,
    },
    {
        'label': '3_celltype_classifier',
        'script': SCRIPTS_DIR / '3_celltype_classifier' / 'celltype_classifier.py',
        'configs': [
            SCRIPTS_DIR / '3_celltype_classifier' / 'rgc_ac_classifier_config.yaml',
            SCRIPTS_DIR / '3_celltype_classifier' / 'bc_classifier_config.yaml',
        ],
        'supports_data_dir': True,
        'supports_no_db_write': True,
        'supports_clear_missing_predictions': False,
    },
    {
        'label': '4_update_spreadsheet',
        'script': SCRIPTS_DIR / '4_update_spreadsheet' / 'update_spreadsheet.py',
        'configs': [
            SCRIPTS_DIR / '4_update_spreadsheet' / 'update_all_cells.yaml',
            SCRIPTS_DIR / '4_update_spreadsheet' / 'update_all_bcs.yaml',
            SCRIPTS_DIR / '4_update_spreadsheet' / 'update_all_glia.yaml',
        ],
        'supports_data_dir': False,
        'supports_no_db_write': False,
        'supports_clear_missing_predictions': True,
    },
]


def build_argv(step, config_path, args):
    argv = [sys.executable, str(step['script']), '--config', str(config_path)]

    if args.data_dir and step['supports_data_dir']:
        argv += ['--data-dir', args.data_dir]

    if args.dry_run:
        argv += ['--no-save']
        if step['supports_no_db_write']:
            argv += ['--no-db-write']

    if args.clear_missing_predictions and step['supports_clear_missing_predictions']:
        argv += ['--clear-missing-predictions']

    if args.verbose:
        argv += ['--verbose']

    if args.log_dir:
        log_file = Path(args.log_dir) / f"{step['label']}__{config_path.stem}.log"
        argv += ['--log-file', str(log_file)]

    return argv


def main(args):
    if args.log_dir:
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)

    for step in STEPS:
        for config_path in step['configs']:
            argv = build_argv(step, config_path, args)
            logger.info(f"=== {step['label']} :: {config_path.name} ===")
            logger.debug(f"Command: {' '.join(argv)}")
            subprocess.run(argv, check=True)

    logger.info("done")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run the full pipeline (steps 1-4, both configs where applicable).',
    )
    parser.add_argument(
        '--data-dir',
        default=None,
        help='Override the base data directory, passed to steps that support it '
             '(2_cellclass_classifier, 3_celltype_classifier). Default: repo-root data/ folder.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Pass --no-save (and --no-db-write where supported) to every step: runs '
             'feature engineering/training but skips writing pickles and DB predictions.',
    )
    parser.add_argument(
        '--clear-missing-predictions',
        action='store_true',
        help='Passed to update_spreadsheet.py: blank out NEW Cell Type/Class (machine) '
             'columns for cells with no current prediction.',
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable DEBUG-level logging in run_all.py and every step it runs.',
    )
    parser.add_argument(
        '--log-dir',
        default=None,
        help='Write one log file per step/config into this directory (in addition to the '
             'console), named <step_label>__<config_name>.log. Default: console only.',
    )
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    main(args)
