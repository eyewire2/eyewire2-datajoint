# Migration Plan: DataJoint v0.14.7 → v2.2.4 + schema field changes

## Progress

| Part | Status | Notes |
|------|--------|-------|
| A1 — `cell`/`ew`→`ds` in CellTemplate | ✅ Done | `cell` → `bigint unsigned`, `ew` → `ds`, validation updated |
| A2 — standalone `ew`→`ds` definitions | ✅ Done | spreadsheet, augmentation, surface, ribbon, ribbon_v3 |
| A3 — `cell`/`nuc` in SpreadsheetCell | ✅ Done | both → `bigint unsigned`; `_process_spreadsheet` updated |
| A4 — supervoxel IDs to bigint | ✅ Done | `super_vox_id`, `current_root`, `seg_id` all → `bigint unsigned` |
| A5 — method body `ew`→`ds` renames | ✅ Done | annotations, augmentation, density_polar/xy/xyz, mesh, sac, skel, skel_final |
| B1 — `blob`/`longblob`/`mediumblob` → `<blob>` | ✅ Done | 17 files, all definition strings |
| B2 — `int unsigned`→`int64`, `float`→`float32` | ✅ Done | 14 int + ~261 float replacements across 26 files |
| B3 — `fetch(format='frame')` → `to_pandas()` | ✅ Done | skel_final.py:122 |
| C — `<filepath@store>` definitions | ✅ Done | mesh→`@meshes`, skel→`@skels`, skel_final→`@skelfin`, annotations→`@json`, augmentation→`@swcaug`; Path compat fixes in skel/skel_final/mesh |
| D — `get_data_path(ew=…)` → `ds=…` | ✅ Done | utils/paths.py + 5 table files (notebooks deferred) |

---

## Context

Three independent changes are bundled:
1. **DataJoint v2 migration** — blob types must use `<blob>` codec markers or they silently return raw bytes; numeric types should use portable core types; some fetch APIs are deprecated.
2. **Schema field changes** — `cell` primary key changes from `varchar(31)` to `bigint unsigned` (18-digit neuroglancer segment IDs); `ew` (Eyewire version) renamed to `ds` (dataset ID) everywhere.
3. **External file paths** — replace `varchar(255)` file-path columns with `<filepath@store>` so DataJoint manages path resolution while files stay on disk and remain fully readable from outside.

Scope: all files under `eyewire2_datajoint/datajoint/tables/` and the two schemas `morph_schema.py` / `bc_schema.py`. Other schemas are left alone.

---

## Part A — `cell` → `bigint unsigned` and `ew` → `ds`

### A1. `tables/cell.py` — CellTemplate (primary key owner)

**Definition changes:**
```python
# Before
cell : varchar(31)  # ID of the cell, e.g. '720575940550422693'
ew: tinyint unsigned  # Eyewire version

# After
cell : bigint unsigned  # Neuroglancer segment ID, e.g. 720575940550422693
ds: tinyint unsigned  # Dataset ID, 1 for Eyewire 1, 2 for Eyewire 2, 3 and higher for other datasets
```

**Logic changes in `_add1_prepare(cell, ds)`:**
- Accept `cell` as `int` (not `str`); remove all string/prefix/whitespace checks
- Rename `ew` → `ds` throughout; update validation: `if ds < 1 or ds > 255`
- Return `{'cell': cell, 'ds': ds}`

### A2. Tables with a standalone `ew` field (NOT inherited FK) — definition + method updates

| File | Class | Change |
|------|-------|--------|
| `tables/spreadsheet.py` | `SpreadsheetTemplate` | `ew` → `ds` in definition + `add1()` |
| `tables/augmentation.py` | `AugmentParamsTemplate` | `ew` → `ds` in definition + `add1()` |
| `tables/surface.py` | `SACSurfaceTemplate` | `ew` → `ds` in definition + `add1()` |
| `tables/ribbon.py` | `RibbonTemplate` | `ew` → `ds` in definition (method code too if present) |
| `tables/ribbon_v3.py` | `RibbonTemplate` | `ew` → `ds` in definition |

### A3. `tables/spreadsheet.py` — SpreadsheetCellTemplate (standalone `cell` field)

This table defines `cell` independently (not as FK to CellTemplate):
```python
# Before
cell : varchar(18)  # ID of the cell, e.g. '720575940550422693'

# After
cell : bigint unsigned  # Neuroglancer segment ID
```

In `_process_spreadsheet()` (line 179): change
```python
result['cell'] = df_filt[cell_col].astype(str)
# →
result['cell'] = pd.to_numeric(df_filt[cell_col], errors='coerce').astype('Int64')
```
(nullable int to handle NaN cleanly before insert)

Also change the `nuc` nullable column in the same definition:
```python
# Before
nuc = NULL : varchar(18)  # ID of the nucleus, e.g. '720575940550422693'

# After
nuc = NULL : bigint unsigned  # Neuroglancer segment ID of the nucleus
```

### A4. `tables/supervoxel.py` — SupervoxelFromCoordTemplate and SupervoxelListTemplate

Both tables store neuroglancer supervoxel IDs as strings; change to integer:
```python
# Before
super_vox_id : varchar(18)

# After
super_vox_id : bigint unsigned  # Neuroglancer supervoxel ID
```

Also update `insert_from_coord()`: `'super_vox_id': str(sv_id)` → `'super_vox_id': int(sv_id)`.

### A5. `ew` variable renames in method bodies (fetch arguments, dict keys, restriction strings)

All `make()` and helper methods that do `fetch1('ew')` / `{'ew': ...}` / `"ew=2"` need updating:

| File | Lines (approx) | Change |
|------|----------------|--------|
| `tables/annotations.py` | 39, 41 | `fetch1('cell', 'ew', ...)` → `fetch1('cell', 'ds', ...)`; `get_data_path(ew=ew)` → `get_data_path(ew=ds)` |
| `tables/augmentation.py` | 269, 286 | same pattern |
| `tables/density_polar.py` | 128, 236 | `fetch1('ew', ...)` → `fetch1('ds', ...)` |
| `tables/density_xy.py` | 85 | same |
| `tables/density_xyz.py` | 84 | same |
| `tables/mesh.py` | 79, 135, 229 | `fetch1('cell', 'ew')` → `fetch1('cell', 'ds')`; `"ew=2"` → `"ds=2"`; `f"ew={ew}"` → `f"ds={ds}"` |
| `tables/sac.py` | 37–38 | `fetch1('spsh_id', 'ew')` → `fetch1('spsh_id', 'ds')`; dict key `'ew'` → `'ds'` |
| `tables/skel.py` | 92, 96, 118, 140 | `fetch1('cell', 'ew')` → `fetch1('cell', 'ds')`; `get_data_path(ew=ew)` → `get_data_path(ew=ds)`; `f"ew{ew}"` → `f"ds{ds}"` |
| `tables/skel_final.py` | 240, 270, 273 | `key["ew"]` → `key["ds"]`; `fetch1('cell', 'ew', ...)` → `fetch1('cell', 'ds', ...)`; `get_data_path(ew=ew)` → `get_data_path(ew=ds)` |

---

## Part B — DataJoint v2 Type Changes

### B1. Blob types — CRITICAL (missing markers cause silent deserialization failures)

Replace all `blob`, `longblob`, `mediumblob` with `<blob>` in every definition string.

Files affected (replace all occurrences within the `definition` property):

| File | Types to replace |
|------|-----------------|
| `tables/augmentation.py` | `mediumblob` × 3 |
| `tables/classifier.py` | `blob` × 1 |
| `tables/contact_area.py` | `longblob` × 4 |
| `tables/contact_ribbons.py` | `mediumblob` × 2, `longblob` × 1 |
| `tables/convex_hull.py` | `blob` × 1 |
| `tables/density_polar.py` | `blob` × 4, `longblob` × 1 |
| `tables/density_xy.py` | `longblob` × 1, `blob` × 1 |
| `tables/density_xyz.py` | `longblob` × 1, `blob` × 1 |
| `tables/density_z.py` | `longblob` × 1, `blob` × 1 |
| `tables/gauss_xy.py` | `blob` × 1 |
| `tables/morphopy_dists.py` | `blob` × 8+ |
| `tables/morphopy_sholl.py` | `blob` × 1 |
| `tables/skel.py` | `longblob` × 1 |
| `tables/skel_final.py` | `blob` × 1 (Soma part) |
| `tables/spreadsheet.py` | `longblob` × 1 |
| `tables/spline_z.py` | `blob` × 2 |
| `tables/warper.py` | `longblob` × 1 |

### B2. Numeric core types — recommended (not breaking, but improves portability)

In definition strings only: `int unsigned` → `int64`, `float` → `float32`. Apply as a bulk find-and-replace within `definition` f-strings only (not in Python code or docstrings). Skip `tinyint unsigned` and `smallint unsigned` — treat as native types for now.

### B3. API deprecation — one breaking call

`skel_final.py:122`: `fetch(format='frame')` → `to_pandas()`

All other `fetch('KEY')` / `fetch(as_dict=True)` etc. remain functional with a deprecation warning; fix opportunistically rather than blocking the migration.

---

## Part C — External file paths via `<filepath@store>`

### Why

DataJoint v2 introduces `<filepath@store>`: stores only a **relative path** in the DB (no duplication), file stays on disk at `store_root/relative_path`, fetch returns the full absolute path so all existing `open(mesh_file)` code continues to work.

Files outside the database can always read the path directly — DataJoint never owns or deletes the file.

### Store configuration

Add to `dj.config` (or a per-environment config file). The store name maps to a root directory; paths below are relative to that root.

```python
dj.config['stores'] = {
    'meshes':  {'protocol': 'file', 'location': '/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/mesh'},
    'skels':   {'protocol': 'file', 'location': '/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/swc'},
    'skelfin': {'protocol': 'file', 'location': '/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/swc-final'},
    'json':    {'protocol': 'file', 'location': '/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/json'},
    'swcaug':  {'protocol': 'file', 'location': '/gpfs01/berens/data/data/Eyewire2/morphologies-ew2/swc-aug'},
}
```

On Windows/local, use the same store names but point to `Y:/data/...`. Only the config changes per environment, never the code.

### Definition changes

| File | Column | Before | After |
|------|--------|--------|-------|
| `tables/mesh.py` | `mesh_file` | `varchar(255)` | `<filepath@meshes>` |
| `tables/skel.py` | `skel_file` | `varchar(255)` | `<filepath@skels>` |
| `tables/skel_final.py` | `skel_file` | `varchar(255)` | `<filepath@skelfin>` |
| `tables/annotations.py` | `json_file` | `varchar(255)` (if present) | `<filepath@json>` |
| `tables/augmentation.py` | `skel_file` | `varchar(255)` | `<filepath@swcaug>` |

### Insert/fetch behaviour

```python
# Insert — pass absolute path as today; DJ strips the store root and saves the relative part
self.insert1({**key, 'mesh_file': '/gpfs01/.../mesh/720575940550422693.obj.gz'})

# Fetch — returns pathlib.Path of the full absolute path; open() works unchanged
mesh_file = (Mesh & key).fetch1('mesh_file')   # → Path('/gpfs01/.../mesh/720575940550422693.obj.gz')
open(mesh_file, 'rb')   # works
```

### Code changes in make() methods

Fetch calls for `skel_file`, `mesh_file` etc. return `pathlib.Path` instead of `str`. Replace `.fetch1('skel_file')` usages in code where a string is expected with `str(...)` or use `Path` directly (both work for `open()`, `os.path.join()`, `os.path.exists()`). No other changes needed.

---

## Part D — `utils/paths.py` — rename `get_data_path` parameter

The `get_data_path` function currently accepts `ew` as a keyword argument. After the `ew` → `ds` rename, callers already pass `get_data_path(ew=ds)` which works but is confusing. Rename the parameter to `ds`:

```python
# Before
def get_data_path(ew=None, ew1=None):
    ...

# After
def get_data_path(ds=None, ew1=None):
    ...
```

Update all call sites (`ew=ds` → `ds=ds`):

| File | Call sites |
|------|------------|
| `tables/annotations.py` | `get_data_path(ew=ds)` → `get_data_path(ds=ds)` |
| `tables/augmentation.py` | same |
| `tables/mesh.py` | same (includes `get_data_path(ew=2)` → `get_data_path(ds=2)`) |
| `tables/skel.py` | same |
| `tables/skel_final.py` | same |

---

## Part E — Schema files

`morph_schema.py` and `bc_schema.py` do not directly reference `ew` or `cell` as field names in their own code — those propagate via FK from the table classes. **No changes needed** in the schema files themselves.

---

## Issues to note (out of scope, handle separately)

1. **55+ `.fetch()` call sites** — deprecated in v2; all emit warnings but none fail (except the `format='frame'` one fixed in B3). Fix in a follow-up pass.
2. **`ribbon_v3.py`** — deprecated file; `ew` → `ds` rename is applied for consistency even though the table is unused.
3. **Data migration** — this plan covers only the code (Phase I of the DJ v2 migration guide). The actual DB schema + data migration (Phase III) is a separate step once the code is validated on a test schema.

---

## Verification

1. Import both schemas: `from eyewire2_datajoint.datajoint.schemas.bc_schema import *` — no import errors.
2. Run `dj.Diagram(bc_schema)` / `dj.Diagram(morph_schema)` — diagrams render.
3. Insert a test cell: `Cell().add1(720575940550422693, 2)` — succeeds; fetch returns `ds=2`.
4. Attempt to insert with old string ID (`'720575940550422693'`) — expect type error.
5. Populate one `Skel` row; fetch `skel_file` — verify it returns a `Path`, file is readable, blob columns round-trip correctly (not raw bytes).
6. Access `skel_file` from outside the DB by reading the store config location + relative path — confirm file is readable.
