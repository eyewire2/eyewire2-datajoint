# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

This project uses `uv` for dependency management:

```bash
uv sync
```

Python version is pinned to 3.12.3 (see `.python-version`). There is no test suite or linter configured.

## What This Project Does

A DataJoint-based pipeline for managing mouse retina neuromorphology data (Eyewire project). It downloads cell meshes from CloudVolume, skeletonizes them, and computes morphological statistics — all stored in a relational DataJoint database. External data (meshes, skeletons) live on a file server referenced via DataJoint's `<filepath@store>` mechanism.

Two external services are required at runtime:
- **CAVE Client** (`stroeh_mouse_retina` datastack) — proofreading annotations and cell metadata
- **CloudVolume** (Graphene segmentation backend) — mesh and supervoxel downloads

## Architecture

### Template Pattern

The central design: abstract template classes in `eyewire2_datajoint/datajoint/tables/` are subclassed into concrete DataJoint tables inside each schema directory. This allows the same computation logic (e.g. skeletonization) to be reused across `morph_schema`, `bc_schema`, etc. without duplication.

When adding a new table, define its template in `tables/`, then subclass it in the relevant schema's `__init__.py`.

### Schema Organization

`eyewire2_datajoint/datajoint/schemas/` contains multiple schemas:

| Schema | Directory/File | Purpose |
|--------|----------------|---------|
| `morph_schema` | `morph_schema/` | Primary schema — all cells |
| `bc_schema` | `bc_schema/` | Bipolar cell subset with IPL z-limits |
| `augment_schema` | `augment_schema.py` | Augmented skeleton variants |
| `cross_schema` | `cross_schema.py` | Cross-cell pairwise distance analyses |
| `ribbon_schema` | `ribbon_schema.py` | Synaptic ribbon contacts |
| `sac_schema` | `sac_schema.py` | Starburst amacrine cell surface |

### Table Dependency Hierarchy (morph_schema)

```
Cell (Manual)
└── SpreadsheetCell (Computed) — cell metadata (class, nucleus, soma)
    └── Mesh (Computed) — 3D mesh from CloudVolume
        └── Skel (Computed) — skeletonization via skeliner
            └── SkelFinal (Computed) — post-processed skeleton (warping, radii, soma)
                ├── ConvexHull (Computed)
                ├── MorphoPyStats v1/v2/v3 (Computed) — branching, path length, etc.
                ├── DensityPolar / DensityXY / DensityXYZ / DensityZ (Computed)
                └── MorphoPySholl (Computed)
```

Primary keys across all tables: `cell` (bigint unsigned — neuroglancer segment ID) and `ds` (tinyint unsigned — dataset ID).

### Key Source Modules

- `eyewire2_datajoint/paths.py` — resolves server vs. local paths (`data.root`/`data.morphologies_root` in `config.yaml`, optionally overridden by a workspace-level `config.yaml` one directory above all `eyewire2-*` repos); `get_data_dir(ds, kind)` is the main entry point
- `eyewire2_datajoint/utils/io.py` — load/save meshes and skeletons (NPZ format), CloudVolume I/O
- `eyewire2_datajoint/utils/postprocess.py` — skeleton post-processing: axon detection, soma rooting, radii calibration
- `eyewire2_datajoint/utils/finalize_skeleton.py` — full final-skeleton pipeline
- `eyewire2_datajoint/utils/augmentation.py` — skeleton augmentation (position/rotation sampling)

### External File Stores

DataJoint `dj.config` must include store definitions pointing to the GPFS server:

```python
{
    'meshes':  {'protocol': 'file', 'location': '/gpfs01/.../morphologies-ew2/mesh'},
    'skels':   {'protocol': 'file', 'location': '/gpfs01/.../swc'},
    'skelfin': {'protocol': 'file', 'location': '/gpfs01/.../swc-final'},
    'json':    {'protocol': 'file', 'location': '/gpfs01/.../json'},
    'swcaug':  {'protocol': 'file', 'location': '/gpfs01/.../swc-aug'},
}
```

Table attributes use the `<filepath@store>` codec (e.g. `mesh_file: <filepath@meshes>`).

## Running Population Scripts

Each schema has a populate script:

```bash
python eyewire2_datajoint/datajoint/schemas/morph_schema/populate_morph_schema.py
python eyewire2_datajoint/datajoint/schemas/bc_schema/populate_bc_schema.py
```

## DataJoint v2 Migration Notes

The codebase has been migrated to DataJoint 0.14.7 (v2). Key changes already applied:
- `cell` field: `varchar` → `bigint unsigned`
- Dataset field: `ew` → `ds` (renamed everywhere, including `paths.py`)
- Blob attributes: `blob` → `<blob>` codec syntax
- External files: `varchar(255)` paths → `<filepath@store>` attributes

There are still 55+ `.fetch()` calls that emit deprecation warnings (not breaking). The full migration plan is in `PLAN_MIGRATION.md`.
