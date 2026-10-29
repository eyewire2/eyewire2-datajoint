# Coords → latest Seg ID (`SegIdFromCoord`)

Use this to update **Latest SegID / Latest NucID** and **Soma / Nuc SupervoxID** in the main
spreadsheet from the Soma / Nuc coordinates.

## Why it replaces the old chain

The old path was coords → `SupervoxelFromCoord` (stored supervoxel) → `SupervoxelLineage`
(stored root). A redraw can orphan a stored supervoxel, so lookups through it start failing
even though the coordinate is still correct. Fixing that meant refreshing stale rows by hand.

`SegIdFromCoord` never reuses a stored supervoxel. Every lookup:

1. reads the supervoxel at the coord from the current segmentation (parallel, 1000 coords per batch),
2. fetches that supervoxel's current root from the chunkedgraph (batched).

What the table stores (`super_vox_id`, `seg_id`, `resolved_at`, `error_msg`) is only a record
of the last lookup, not an input to the next one. A failing coord gets an `error_msg`; it never
aborts the run.

## One-time setup: create the table

The update script connects with `create_tables=False`, so declare the new table once:

```python
from eyewire2_datajoint.datajoint.schemas.morph_schema import populate_morph_schema as pop
pop.setup(create_schema=False, create_tables=False)

from eyewire2_datajoint.datajoint.schemas.morph_schema.morph_schema import SegIdFromCoord
SegIdFromCoord().declare()
```

`declare()` creates only this table. `setup(create_tables=True)` also works, but it would create
any other undeclared table in the schema too.

## Updating the spreadsheet

Same commands as before:

```bash
uv run eyewire2_datajoint/scripts/4_update_spreadsheet/update_spreadsheet.py --config eyewire2_datajoint/scripts/4_update_spreadsheet/update_all_cells.yaml --verbose
```

- Without `--inplace` you get `NEW Latest SegID`, `NEW Latest NucID`, `NEW Soma SupervoxID` and
  `NEW Nuc SupervoxID` columns to review. With `--inplace` they overwrite the original columns.
- To refresh only the IDs, run `--only 2 3 4`, or `--only 1 2 3 4` to also use CellCoord to fill
  in missing Soma Coords for matched cells.
- Check the log for `could not be resolved to a seg id`. It lists the failing coords with
  the reason, e.g. `Supervoxel ID is 0 — outside segmentation` (the coord is on background) or an
  out-of-bounds error. Those rows keep their old Latest SegID / NucID. Fix the coord in the sheet
  and rerun.
- An existing SupervoxID that differs from the fresh lookup is left as it is and reported in a
  `WARNING: Soma SupervoxID: ...` line. This usually means the stored supervoxel is stale. Use
  `--inplace` to overwrite those values.

Behaviour notes:

- Step 4 (Latest SegID / NucID) now reads the coords directly, so it no longer depends on the
  SupervoxID columns or on Step 3.
- Coords filled in from CellCoord after row matching also get their Latest SegID / NucID.

## Using it outside the spreadsheet

```python
SegIdFromCoord().resolve([(x, y, z), ...])  # look up only; returns {(x, y, z): {super_vox_id, seg_id, error_msg}}
SegIdFromCoord().update([(x, y, z), ...])   # look up and store in the table
SegIdFromCoord().update()                   # re-resolve every coord already in the table
```

Coords are voxel coords at the CloudVolume's mip, the same convention as `SupervoxelFromCoord`
and the spreadsheet's Soma / Nuc Coords.

## Not yet covered

- **bc_schema:** `update_all_bcs.yaml` runs Steps 3/4, and they stop with an error because
  bc_schema has no `SegIdFromCoord` yet. Adding it needs the same three lines as in
  `morph_schema.py` (`class SegIdFromCoord(tables.SegIdFromCoordTemplate): _cv = cv`), then
  declaring it as above. Glia skip Steps 3/4 by default, so they are unaffected.
- **`update_em_2p_mapping.py`** still uses the old `SupervoxelFromCoord` → `SupervoxelLineage`
  chain.
- The old supervoxel tables are unchanged and still populated by `populate_morph_schema.py`.
