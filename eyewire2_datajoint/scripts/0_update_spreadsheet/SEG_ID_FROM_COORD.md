# Coords → latest Seg ID (`update_seg_ids_from_coords.py`)

Use this to update **Latest SegID / Latest NucID** and **Soma / Nuc SupervoxID** in the main
spreadsheet from the Soma / Nuc coordinates. It only touches the spreadsheet: no database, and
independent of `../4_update_spreadsheet/update_spreadsheet.py`, which handles everything
based on the database (classifier predictions, layer weights, ...).

## Why not the supervoxel tables

The old path was coords → `SupervoxelFromCoord` (stored supervoxel) → `SupervoxelLineage`
(stored root). A redraw can orphan a stored supervoxel, so lookups through it start failing
even though the coordinate is still correct. Fixing that meant refreshing stale rows by hand.

The script never reuses a stored supervoxel. Every lookup:

1. reads the supervoxel at the coord from the current segmentation (parallel, 1000 coords per batch),
2. fetches that supervoxel's current root from the chunkedgraph (batched).

A failing coord is reported and never aborts the run. The lookup itself is
`eyewire2_datajoint/utils/seg_id_from_coord.py`.

## Running it

```bash
uv run eyewire2_datajoint/scripts/0_update_spreadsheet/update_seg_ids_from_coords.py --config eyewire2_datajoint/scripts/0_update_spreadsheet/update_ids_cells.yaml --verbose
```

- `--config` is one of `update_ids_cells.yaml`, `update_ids_bcs.yaml`, `update_ids_glia.yaml`
  (sheet directory and prefix, and `update.inplace`). Columns the sheet doesn't have (e.g. Nuc Coords in the BC sheet)
  are skipped.
- Without `--inplace` you get `NEW Latest SegID`, `NEW Latest NucID`, `NEW Soma SupervoxID` and
  `NEW Nuc SupervoxID` columns to review. With `--inplace` they overwrite the original columns.
- The output is `<sheet> with_ids.csv`, plus a `... report.csv` with the number of added and
  changed entries per column.
- Check the log for `could not be resolved to a seg id`. It lists the failing coords with
  the reason, e.g. `Supervoxel ID is 0 -- outside segmentation` (the coord is on background) or an
  out-of-bounds error. Those rows keep their old Latest SegID / NucID. Fix the coord in the sheet
  and rerun.
- An existing SupervoxID that differs from the fresh lookup is left as it is and reported in a
  `WARNING: Soma SupervoxID: ...` line. This usually means the stored supervoxel is stale. Use
  `--inplace` to overwrite those values.

## Together with `4_update_spreadsheet`

`update_spreadsheet.py` no longer touches Latest SegID / NucID or the SupervoxID columns. Its
Step 1 matches rows to cells by those IDs, so run this script first with `--inplace`, then
`update_spreadsheet.py`; it picks up the latest `with_ids` file. Soma Coords that
`update_spreadsheet.py` backfills from CellCoord get their IDs on the next run of this script.

## EM-2p-mapping sheet

`update_em_2p_mapping.py` uses the same lookup for its Latest SegID / NucID. It always
overwrites those two columns and leaves the SupervoxID columns alone.

## Coordinates

Coords are voxel coords at the CloudVolume's mip, as `cv[x, y, z]`, the same convention as the
spreadsheet's Soma / Nuc Coords.
