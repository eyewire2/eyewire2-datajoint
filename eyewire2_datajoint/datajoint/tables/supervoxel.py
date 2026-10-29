from abc import abstractmethod
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import datajoint as dj
import numpy as np
import pandas as pd


class SegIdFromCoordTemplate(dj.Manual):
    """
    Manual table mapping voxel coordinates to their latest root (segment) ID.

    Every `update()` re-reads the supervoxel at each coord from the current
    segmentation and then asks the chunkedgraph for its current root, both in
    batches. Unlike SupervoxelFromCoord -> SupervoxelLineage, a supervoxel ID is
    never reused from an earlier lookup: a local segmentation edit ("redraw")
    can orphan a stored supervoxel so it points nowhere, whereas the coordinate
    stays valid. The stored super_vox_id/seg_id are a record of the last lookup
    (see `resolved_at`), not an input to the next one.

    Subclass must set `database` and `_cv` (a graphene CloudVolume instance).
    """

    database = ""

    # --- subclass configuration -----------------------------------------
    _cv = None  # cloudvolume.CloudVolume instance (graphene) — set in subclass
    # --------------------------------------------------------------------

    @property
    def definition(self):
        return """
        seg_vox_x        : int64  # Voxel coordinate (at the CloudVolume's mip, as cv[x, y, z])
        seg_vox_y        : int64
        seg_vox_z        : int64
        ---
        super_vox_id = NULL : int64         # Supervoxel at the coord at resolved_at; NULL if lookup failed
        seg_id = NULL       : int64         # Root ID containing super_vox_id at resolved_at; NULL if lookup failed
        resolved_at         : datetime      # UTC time of the lookup
        error_msg = NULL    : varchar(255)  # Error message if lookup failed
        """

    def _read_supervoxels(self, coords, chunk_size, tqdm):
        """{coord: sv_id} and {coord: error} for the given unique (x, y, z) int tuples."""
        sv_at, errors = {}, {}
        chunks = [coords[i:i + chunk_size] for i in range(0, len(coords), chunk_size)]
        for chunk in tqdm(chunks, desc="[SegIdFromCoord] reading supervoxels"):
            try:
                # Concurrent single-voxel reads at the current mip, i.e. the same voxel
                # cv[x, y, z] reads (scattered_points would instead treat coords as mip 0).
                res = self._cv.image.download_points(chunk, self._cv.mip)
                sv_at.update({tuple(int(v) for v in pt): int(sv) for pt, sv in res.items()})
            except Exception:
                # One bad coord (e.g. out of bounds) fails the whole chunk -- isolate it.
                for x, y, z in chunk:
                    try:
                        sv_at[(x, y, z)] = int(self._cv[x, y, z].item())
                    except Exception as e:
                        errors[(x, y, z)] = f"supervoxel lookup failed: {e}"

        for coord in [c for c, sv in sv_at.items() if sv == 0]:
            del sv_at[coord]
            errors[coord] = "Supervoxel ID is 0 — outside segmentation"
        return sv_at, errors

    def _get_roots(self, sv_ids, chunk_size, tqdm):
        """{sv_id: root_id} and {sv_id: error} for the current (latest) roots."""
        sv_ids = sorted(set(sv_ids))
        roots, errors = {}, {}
        chunks = [sv_ids[i:i + chunk_size] for i in range(0, len(sv_ids), chunk_size)]
        for chunk in tqdm(chunks, desc="[SegIdFromCoord] fetching roots"):
            try:
                roots.update(zip(chunk, (int(r) for r in self._cv.get_roots(chunk))))
            except Exception:
                for sv_id in chunk:
                    try:
                        roots[sv_id] = int(self._cv.get_roots([sv_id])[0])
                    except Exception as e:
                        errors[sv_id] = f"root lookup failed: {e}"

        for sv_id in [s for s, r in roots.items() if r == 0]:
            del roots[sv_id]
            errors[sv_id] = "root lookup returned 0"
        return roots, errors

    def resolve(self, coords, chunk_size: int = 1000, display_progress: bool = True) -> dict:
        """Look up the current supervoxel and latest root ID at each voxel coord.

        Does not read or write the table — see `update()` for that.

        Args:
            coords: Iterable of (x, y, z) voxel coords. Duplicates are looked up once.
            chunk_size: Coords per batched supervoxel read (roots are fetched in
                batches 10x this size).
            display_progress: If True (default), show tqdm progress bars.

        Returns:
            {(x, y, z): {'super_vox_id': int | None, 'seg_id': int | None,
                         'error_msg': str | None}}
        """
        coords = sorted({tuple(int(v) for v in c) for c in coords})
        if not coords:
            return {}

        if display_progress:
            from tqdm import tqdm
        else:
            tqdm = lambda x, **kw: x  # noqa: E731

        sv_at, sv_errors = self._read_supervoxels(coords, chunk_size, tqdm)
        roots, root_errors = self._get_roots(sv_at.values(), chunk_size * 10, tqdm)

        results = {}
        for coord in coords:
            sv_id = sv_at.get(coord)
            seg_id = roots.get(sv_id) if sv_id is not None else None
            error = sv_errors.get(coord) if sv_id is None else root_errors.get(sv_id)
            results[coord] = {
                'super_vox_id': sv_id,
                'seg_id': seg_id,
                'error_msg': error[:255] if error else None,
            }

        n_ok = sum(r['seg_id'] is not None for r in results.values())
        print(f"[SegIdFromCoord.resolve] {n_ok}/{len(results)} coord(s) resolved to a root "
              f"({len(results) - n_ok} failed)")
        return results

    def update(self, coords=None, chunk_size: int = 1000, display_progress: bool = True) -> dict:
        """Resolve coords freshly (see `resolve()`) and upsert the results.

        Args:
            coords: Iterable of (x, y, z) voxel coords. If None, every coord already
                in the table is re-resolved.
            chunk_size, display_progress: Passed to `resolve()`.

        Returns:
            The `resolve()` result for the given coords.
        """
        if coords is None:
            coords = list(zip(*self.to_arrays('seg_vox_x', 'seg_vox_y', 'seg_vox_z'))) \
                if len(self) > 0 else []

        results = self.resolve(coords, chunk_size=chunk_size, display_progress=display_progress)

        resolved_at = datetime.now(tz=timezone.utc)
        rows = [
            {'seg_vox_x': x, 'seg_vox_y': y, 'seg_vox_z': z, **r, 'resolved_at': resolved_at}
            for (x, y, z), r in results.items()
        ]
        for i in range(0, len(rows), 5000):
            self.insert(rows[i:i + 5000], replace=True)
        print(f"[SegIdFromCoord.update] stored {len(rows)} coord(s)")
        return results


class SupervoxelFromCoordTemplate(dj.Manual):
    """
    Manual table holding supervoxel IDs.
    Optionally, together with the voxel coordinate they were looked up from.

    Rows are inserted via `insert_from_coord(vox, ...)`, which queries
    the segmentation CloudVolume at `vox` to resolve the supervoxel ID.
    The coordinate is stored alongside the ID for provenance.

    Subclass must set `database` and `_cv` (a CloudVolume instance
    pointing at the supervoxel/watershed layer).
    """

    database = ""

    # --- subclass configuration -----------------------------------------
    _cv = None           # cloudvolume.CloudVolume instance — set in subclass
    _sv_cache_csv = None  # optional path to a CSV cache of (x,y,z)->sv_id mappings
    # --------------------------------------------------------------------

    @property
    def definition(self):
        return """
        seg_vox_x        : int64  # Voxel coordinate used to look up the supervoxel ID
        seg_vox_y        : int64
        seg_vox_z        : int64
        ---
        kind                : enum('soma', 'nuc')  # Annotation this coord was looked up for
        super_vox_id = NULL : int64       # Neuroglancer supervoxel ID; NULL if lookup failed
        error_msg = NULL    : varchar(255) # Error message if lookup failed
        """

    def insert_from_coord(
            self,
            vox,
            kind: str,
            suppress_errors: bool = False,
            skip_duplicates: bool = False,
            verbose: bool = False,
    ):
        vox = np.asarray(vox).astype(int)
        if vox.shape != (3,):
            raise ValueError(f"vox must be a length-3 coordinate, got shape {vox.shape}")

        coord_key = {'seg_vox_x': int(vox[0]), 'seg_vox_y': int(vox[1]), 'seg_vox_z': int(vox[2])}

        # Coord is the PK — skip the expensive CV lookup if already known (success or failure).
        if len(self & coord_key) > 0:
            if skip_duplicates:
                if verbose:
                    print(f"[insert_from_coord] skipping duplicate coord {vox.tolist()}")
                return None
            raise dj.errors.DuplicateError(f"Row with coord {vox.tolist()} already exists.")

        try:
            sv_id = self._cv[vox[0], vox[1], vox[2]].item()
            if sv_id == 0:
                raise ValueError(
                    f"Supervoxel ID is 0 at voxel {vox.tolist()} — outside segmentation"
                )

            row = {**coord_key, 'kind': kind, 'super_vox_id': int(sv_id)}
            if verbose:
                print(f"[insert_from_coord] {row}")
            self.insert1(row, skip_duplicates=skip_duplicates)
            return row

        except Exception as e:
            if suppress_errors:
                print(f"[insert_from_coord] failed for vox {vox}: {e}")
                self.insert1({**coord_key, 'kind': kind, 'error_msg': str(e)[:255]}, skip_duplicates=True)
                return None
            raise

    def refresh_supervoxel(self, seg_vox_x, seg_vox_y, seg_vox_z, verbose=False):
        """Re-resolve the supervoxel ID for an existing voxel coordinate from the
        current segmentation and update the stored row in place.

        Useful when a stored super_vox_id has gone stale — e.g. a local
        segmentation edit ("redraw") replaced the supervoxel at that voxel with
        a new one, orphaning the old ID so chunkedgraph lineage lookups on it
        start failing (500 "Cannot find root id ...") even though the physical
        coordinate is still correct.

        Returns (old_sv_id, new_sv_id). new_sv_id is None if the fresh lookup
        itself fails (e.g. the coordinate is now outside the segmentation);
        the stored row is left untouched in that case.
        """
        coord_key = {'seg_vox_x': int(seg_vox_x), 'seg_vox_y': int(seg_vox_y), 'seg_vox_z': int(seg_vox_z)}
        old_sv_id = (self & coord_key).fetch1('super_vox_id')

        try:
            new_sv_id = int(self._cv[seg_vox_x, seg_vox_y, seg_vox_z].item())
            if new_sv_id == 0:
                raise ValueError(f"Supervoxel ID is 0 at voxel {coord_key} — outside segmentation")
        except Exception as e:
            if verbose:
                print(f"[refresh_supervoxel] fresh lookup failed for {coord_key}: {e}")
            return old_sv_id, None

        if new_sv_id != old_sv_id:
            self.update1({**coord_key, 'super_vox_id': new_sv_id, 'error_msg': None})
            if verbose:
                print(f"[refresh_supervoxel] {coord_key}: {old_sv_id} -> {new_sv_id}")

        return old_sv_id, new_sv_id

    # --- CSV cache helpers -----------------------------------------------

    def export_csv(self, path=None):
        """Sync this table's state into the CSV cache, keyed by coord (upsert).

        Unlike a plain append, a coord already present in the CSV has its
        cached `super_vox_id`/`error_msg` OVERWRITTEN with the current DB
        value. This matters because `refresh_supervoxel`/`refresh_stale` can
        correct a coord's `super_vox_id` in the DB after a redraw orphans the
        old id — without this, the CSV would freeze on the first-ever-resolved
        id forever and silently drift out of sync with the DB.
        Creates the file if it does not yet exist.

        Args:
            path: Destination path. Falls back to self._sv_cache_csv if None.
        """
        import os
        path = path or self._sv_cache_csv
        if path is None:
            raise ValueError("No path provided and _sv_cache_csv is not set on this table.")

        cols = ['seg_vox_x', 'seg_vox_y', 'seg_vox_z', 'super_vox_id', 'error_msg']
        df_table = pd.DataFrame(self.fetch(as_dict=True))[cols]

        if os.path.isfile(path):
            df_existing = pd.read_csv(path)[cols]
            key_cols = ['seg_vox_x', 'seg_vox_y', 'seg_vox_z']
            # concat with df_table last + keep='last' -> DB rows win on conflict
            combined = pd.concat([df_existing, df_table], ignore_index=True) \
                .drop_duplicates(subset=key_cols, keep='last')
            n_new = len(combined) - len(df_existing)
            combined.to_csv(path, index=False)
            print(f"[export_csv] synced {path}: {len(df_existing)} -> {len(combined)} rows "
                  f"({n_new} new, existing entries refreshed to current DB values)")
        else:
            df_table.to_csv(path, index=False)
            print(f"[export_csv] created {path} with {len(df_table)} rows")

    def _load_csv_cache(self, path=None) -> dict:
        """Load CSV cache as {(x, y, z): sv_id | None}.

        None means the coord was previously tried and failed permanently.
        Returns {} if the file is absent.
        """
        path = path or self._sv_cache_csv
        if not path:
            return {}
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            return {}
        df = df.dropna(subset=['seg_vox_x', 'seg_vox_y', 'seg_vox_z'])
        cache = {}
        for x, y, z, sv_id in zip(
            df['seg_vox_x'].astype(int),
            df['seg_vox_y'].astype(int),
            df['seg_vox_z'].astype(int),
            df['super_vox_id'],
        ):
            cache[(x, y, z)] = None if pd.isna(sv_id) else int(sv_id)
        n_ok = sum(v is not None for v in cache.values())
        print(f"[_load_csv_cache] loaded {len(cache)} entries from {path} "
              f"({n_ok} successful, {len(cache) - n_ok} failed)")
        return cache

    # --------------------------------------------------------------------

    def _target_coords(self, ds: int, spsh_id: int, spreadsheet_cell_tab) -> dict:
        """Soma + nucleus voxel coords annotated for (ds, spsh_id) in spreadsheet_cell_tab,
        mapped to the annotation kind ('soma' or 'nuc') they came from.

        If the same coordinate is annotated as both soma and nucleus (coincidental
        overlap), 'soma' wins.
        """
        spreadsheet_row_tab = spreadsheet_cell_tab & {'ds': ds, 'spsh_id': spsh_id}

        target_coords = {}

        nuc = spreadsheet_row_tab.fetch(
            'nuc_annot_x_vox', 'nuc_annot_y_vox', 'nuc_annot_z_vox', as_dict=True
        )
        for row in nuc:
            if row['nuc_annot_x_vox'] is not None:
                target_coords[(
                    int(row['nuc_annot_x_vox']),
                    int(row['nuc_annot_y_vox']),
                    int(row['nuc_annot_z_vox']),
                )] = 'nuc'

        soma = spreadsheet_row_tab.fetch(
            'soma_annot_x_vox', 'soma_annot_y_vox', 'soma_annot_z_vox', as_dict=True
        )
        for row in soma:
            if row['soma_annot_x_vox'] is not None:
                target_coords[(
                    int(row['soma_annot_x_vox']),
                    int(row['soma_annot_y_vox']),
                    int(row['soma_annot_z_vox']),
                )] = 'soma'

        return target_coords

    def _existing_coords(self) -> set:
        return set(zip(*[
            self.fetch('seg_vox_x').tolist(),
            self.fetch('seg_vox_y').tolist(),
            self.fetch('seg_vox_z').tolist(),
        ])) if len(self) > 0 else set()

    def add_from_spreadsheet(self, ds: int, spsh_id: int, spreadsheet_cell_tab,
                              display_progress: bool = True) -> int:
        """
        Insert supervoxel lookup coordinates from SpreadsheetRow soma and nucleus annotations.

        Fetches stored voxel coordinates and calls insert_from_coord() for each
        coordinate not already in the table. Non-destructive.

        Coords already present in the CSV cache are batch-inserted (cheap — no
        CloudVolume lookup needed). Only coords missing from the cache require a
        live, one-at-a-time CloudVolume lookup via insert_from_coord().

        Args:
            ds: Dataset ID.
            spsh_id: Spreadsheet ID.
            spreadsheet_cell_tab: SpreadsheetRow table class (unrestricted; restricted
                internally to ds/spsh_id).
            display_progress: If True (default), show a tqdm progress bar while
                inserting.

        Returns:
            Number of newly inserted supervoxel rows.
        """
        target_coords = self._target_coords(ds, spsh_id, spreadsheet_cell_tab)
        existing_coords = self._existing_coords()

        new_coords = {c: k for c, k in target_coords.items() if c not in existing_coords}
        print(f"[add_from_spreadsheet] {len(new_coords)} new coords to insert "
              f"(total target={len(target_coords)}, existing={len(existing_coords)})")

        csv_cache = self._load_csv_cache()
        cached_coords = [(c, k) for c, k in new_coords.items() if c in csv_cache]
        uncached_coords = [(c, k) for c, k in new_coords.items() if c not in csv_cache]
        print(f"[add_from_spreadsheet] {len(cached_coords)} coord(s) found in CSV cache "
              f"(fast batch insert), {len(uncached_coords)} require a live "
              f"CloudVolume lookup (slow, one at a time)")

        if display_progress:
            from tqdm import tqdm
        else:
            tqdm = lambda x, **kw: x  # noqa: E731

        n_failed = 0
        cached_rows = []
        for coord, kind in cached_coords:
            sv_id = csv_cache[coord]
            if sv_id is None:
                n_failed += 1  # known failure — re-record without hitting _cv
            cached_rows.append({
                'seg_vox_x': coord[0], 'seg_vox_y': coord[1], 'seg_vox_z': coord[2],
                'kind': kind, 'super_vox_id': sv_id,
            })

        n_inserted = len(cached_rows) - n_failed
        chunk_size = 5000
        chunks = [cached_rows[i:i + chunk_size] for i in range(0, len(cached_rows), chunk_size)]
        for chunk in tqdm(chunks, desc="[add_from_spreadsheet] batch-inserting cached coords"):
            self.insert(chunk, skip_duplicates=True)

        for coord, kind in tqdm(uncached_coords, desc="[add_from_spreadsheet] CloudVolume lookups"):
            result = self.insert_from_coord(coord, kind, skip_duplicates=True, suppress_errors=True)
            if result is not None:
                n_inserted += 1
            else:
                n_failed += 1

        print(f"[add_from_spreadsheet] inserted {n_inserted} supervoxels, "
              f"{n_failed} failed/skipped")
        return n_inserted

    def remove_not_in_spreadsheet(self, ds: int, spsh_id: int, spreadsheet_cell_tab,
                                   prompt: bool = True) -> int:
        """
        Delete supervoxel coords no longer annotated (as soma/nucleus) for (ds, spsh_id)
        in spreadsheet_cell_tab.

        Destructive — cascades to SupervoxelLineage for the removed coord(s).

        Args:
            ds: Dataset ID.
            spsh_id: Spreadsheet ID.
            spreadsheet_cell_tab: SpreadsheetRow table class (unrestricted; restricted
                internally to ds/spsh_id).
            prompt: If True (default), uses DataJoint's standard delete prompt and
                waits for interactive confirmation before deleting. If False, deletes
                without asking.

        Returns:
            Number of coords actually removed.
        """
        target_coords = self._target_coords(ds, spsh_id, spreadsheet_cell_tab)
        existing_coords = self._existing_coords()
        stale_coords = existing_coords - set(target_coords.keys())

        if not stale_coords:
            print(f"[remove_not_in_spreadsheet] no stale coords for ds={ds}, spsh_id={spsh_id}")
            return 0

        print(f"[remove_not_in_spreadsheet] {len(stale_coords)} stale coord(s) no longer "
              f"annotated for ds={ds}, spsh_id={spsh_id}")

        before = len(self)
        (self & [{'seg_vox_x': x, 'seg_vox_y': y, 'seg_vox_z': z} for x, y, z in stale_coords]).delete(prompt=prompt)
        after = len(self)
        n_removed = before - after
        print(f"[remove_not_in_spreadsheet] removed {n_removed} coord(s)")
        return n_removed

    def sync_from_spreadsheet(self, ds: int, spsh_id: int, spreadsheet_cell_tab,
                              add: bool = True, remove: bool = True, prompt: bool = True,
                              display_progress: bool = True) -> int:
        """
        Sync this table against a spreadsheet: add new coords and/or remove stale ones.

        Args:
            ds: Dataset ID.
            spsh_id: Spreadsheet ID.
            spreadsheet_cell_tab: SpreadsheetRow table class (unrestricted; restricted
                internally to ds/spsh_id).
            add: If True (default), insert coords annotated for (ds, spsh_id) that
                aren't in this table yet. See add_from_spreadsheet().
            remove: If True (default), delete coords no longer annotated for
                (ds, spsh_id). See remove_not_in_spreadsheet().
            prompt: Passed to remove_not_in_spreadsheet() — whether to wait for
                interactive confirmation before deleting. Ignored if remove=False.
            display_progress: Passed to add_from_spreadsheet() — whether to show a
                tqdm progress bar while inserting.

        Returns:
            Number of newly inserted supervoxel rows (0 if add=False).
        """
        n_inserted = 0
        if add:
            n_inserted = self.add_from_spreadsheet(ds, spsh_id, spreadsheet_cell_tab,
                                                    display_progress=display_progress)
        if remove:
            self.remove_not_in_spreadsheet(ds, spsh_id, spreadsheet_cell_tab, prompt=prompt)
        return n_inserted


class SupervoxelLineageTemplate(dj.Manual):
    """
    Master/part table that fetches and stores the chunkedgraph lineage
    for each supervoxel in the upstream manual table.

    Master : diagnostics about the last fetch (current root, timestamp, size).
    Lineage: every root ID that has ever contained this supervoxel.

    Subclass must set `_client` (CAVEclient) and implement `tab_sv`.

    Lineage for a fixed supervoxel is append-only: the set of root IDs it
    has belonged to grows monotonically with edits. `update_lineage()` can
    be called at any time to pull new nodes for existing rows.
    """

    database = ""

    # --- subclass configuration -----------------------------------------
    _client = None           # CAVEclient instance — set in subclass
    _lineage_cache_csv = None  # optional path to a CSV cache of lineage data
    _lineage_max_age_days = None  # if set (e.g. 122 ≈ 4 months), only nodes at
                                  # least this recent are inserted into the DB part
                                  # table; the CSV cache still keeps the complete
                                  # lineage. None disables date filtering. Only enable
                                  # this on subclasses that configure _lineage_cache_csv,
                                  # otherwise older nodes are dropped with no archive.
    _lineage_max_n = None         # if set (e.g. 10), at most this many seg_ids are
                                  # kept per supervoxel in the DB part table — the
                                  # newest by seg_timestamp, plus the current root
                                  # (always retained regardless of age/rank). Applied
                                  # after the date filter. The CSV cache still keeps
                                  # the complete lineage. None disables the cap. Only
                                  # enable on subclasses that configure
                                  # _lineage_cache_csv, otherwise nodes are dropped
                                  # with no archive.
    # --------------------------------------------------------------------

    @property
    def definition(self):
        return """
        super_vox_id     : int64     # Neuroglancer supervoxel ID
        ---
        current_root     : int64     # root ID at time of last fetch
        fetched_at       : datetime  # UTC time of last successful fetch
        n_nodes          : int16     # number of nodes in lineage at last fetch
        """

    class Lineage(dj.Part):
        definition = """
        -> master
        seg_id           : int64     # root ID (each edit creates a new one)
        ---
        seg_timestamp    : datetime           # when this root ID was created
        """

    @property
    @abstractmethod
    def tab_sv(self):
        pass

    # --- private helpers -------------------------------------------------

    def _fetch_lineage(self, sv_id: str) -> tuple[str, list[dict]]:
        """
        Returns (current_root_id, lineage_nodes) for a supervoxel.

        Nodes are dicts as returned by CAVE's chunkedgraph lineage graph,
        each carrying at least 'id' (root ID) and 'timestamp' (unix seconds).
        """
        current_root = self._client.chunkedgraph.get_root_id(int(sv_id))
        graph = self._client.chunkedgraph.get_lineage_graph(current_root)
        return int(current_root), graph['nodes']

    def _refresh_stale_supervoxel(self, sv_id: int, verbose=False):
        """Re-resolve every `tab_sv` voxel coord currently pointing at `sv_id`,
        in case a local segmentation edit ("redraw") orphaned it — see
        `SupervoxelFromCoordTemplate.refresh_supervoxel`. Updates `tab_sv` in
        place for any coord whose fresh lookup differs.

        Returns the fresh supervoxel ID if exactly one distinct value was
        found across all matching coords, else None (no coords, all fresh
        lookups failed, or the coords disagree on the fresh id).
        """
        coords = (self.tab_sv & {'super_vox_id': int(sv_id)}).fetch(
            'seg_vox_x', 'seg_vox_y', 'seg_vox_z')
        fresh_ids = set()
        for x, y, z in zip(*coords):
            _, new_id = self.tab_sv().refresh_supervoxel(x, y, z, verbose=verbose)
            if new_id is not None:
                fresh_ids.add(new_id)

        if len(fresh_ids) == 1:
            return fresh_ids.pop()
        if verbose:
            print(f"[sync_from_coords] refresh for sv {sv_id}: "
                  f"{len(fresh_ids)} distinct fresh id(s) across {len(coords[0])} coord(s)")
        return None

    @staticmethod
    def _node_to_row(key: dict, node: dict) -> dict:
        return {
            **key,
            'seg_id': int(node['id']),
            'seg_timestamp': datetime.fromtimestamp(
                node['timestamp'], tz=timezone.utc
            ),
        }

    # --- date filtering --------------------------------------------------

    @staticmethod
    def _to_utc(ts):
        """Coerce a datetime / pandas.Timestamp / string to a tz-aware UTC datetime."""
        if ts is None:
            return None
        if isinstance(ts, str):
            ts = pd.Timestamp(ts)
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts

    def _resolve_cutoff(self, cutoff=None, max_age_days=None):
        """Return the tz-aware UTC cutoff for DB inserts, or None for no filter.

        Lineage nodes whose ``seg_timestamp`` is older than the returned cutoff
        are excluded from the DB part table (but still archived to the CSV).

        Precedence: explicit ``cutoff`` > ``max_age_days`` > the class attribute
        ``_lineage_max_age_days``. Any of these being None means "no filter".
        """
        if cutoff is not None:
            return self._to_utc(cutoff)
        days = max_age_days if max_age_days is not None else self._lineage_max_age_days
        if days is None:
            return None
        return datetime.now(tz=timezone.utc) - timedelta(days=days)

    def _filter_rows_by_cutoff(self, rows, cutoff, keep_ids=frozenset(),
                               ensure_latest=True):
        """Keep rows at least as recent as ``cutoff``, plus any whose seg_id is in
        ``keep_ids`` (used to always retain the current root, regardless of age).

        If ``ensure_latest`` and nothing would otherwise survive, the single
        newest-by-timestamp row is kept — so a supervoxel with no seg_id inside
        the window still gets its latest lineage entry into the DB part table.
        """
        rows = list(rows)
        if cutoff is None:
            return rows
        keep_ids = {int(i) for i in keep_ids}
        kept = [
            r for r in rows
            if int(r['seg_id']) in keep_ids or self._to_utc(r['seg_timestamp']) >= cutoff
        ]
        if ensure_latest and rows and not kept:
            kept = [max(rows, key=lambda r: self._to_utc(r['seg_timestamp']))]
        return kept

    def _resolve_max_n(self, max_n=None):
        """Return the per-supervoxel node cap, or None for no cap.

        Precedence: explicit ``max_n`` argument > the class attribute
        ``_lineage_max_n``. Either being None means "no cap".
        """
        return max_n if max_n is not None else self._lineage_max_n

    def _cap_rows_by_max_n(self, rows, max_n, keep_ids=frozenset()):
        """Keep at most ``max_n`` rows per supervoxel — the newest by timestamp.

        Rows whose seg_id is in ``keep_ids`` (e.g. the current root) are always
        retained and count toward the cap; if they alone exceed ``max_n`` they
        are all kept anyway. ``max_n`` of None (or a non-positive value) means
        no cap.
        """
        rows = list(rows)
        if max_n is None or max_n <= 0 or len(rows) <= max_n:
            return rows
        keep_ids = {int(i) for i in keep_ids}
        forced = [r for r in rows if int(r['seg_id']) in keep_ids]
        rest = [r for r in rows if int(r['seg_id']) not in keep_ids]
        rest.sort(key=lambda r: self._to_utc(r['seg_timestamp']), reverse=True)
        slots = max(0, max_n - len(forced))
        return forced + rest[:slots]

    def _select_db_rows(self, rows, cutoff, keep_ids=frozenset(), max_n=None,
                        ensure_latest=True):
        """Apply both DB-window filters: date cutoff then per-supervoxel cap."""
        rows = self._filter_rows_by_cutoff(
            rows, cutoff, keep_ids=keep_ids, ensure_latest=ensure_latest)
        return self._cap_rows_by_max_n(rows, max_n, keep_ids=keep_ids)

    # --- CSV archive (concurrency-safe) ----------------------------------

    @contextmanager
    def _csv_lock(self, path):
        """Cross-process advisory lock on ``<path>.lock``.

        Serializes appends from parallel ``populate()`` workers so the CSV cache
        cannot be corrupted by interleaved writes. Uses ``fcntl`` on POSIX and
        ``msvcrt`` on Windows; degrades to a no-op if neither is available.
        """
        lock_path = str(path) + '.lock'
        f = open(lock_path, 'w')
        locked = False
        try:
            try:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX)
                locked = True
            except ImportError:
                try:
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                    locked = True
                except Exception:
                    pass
            yield
        finally:
            if locked:
                try:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_UN)
                except ImportError:
                    try:
                        import msvcrt
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    except Exception:
                        pass
            f.close()

    def _append_rows_to_csv(self, master_row, node_rows, path=None):
        """Append one supervoxel's lineage nodes to the CSV cache (append-only).

        No deduplication is done here — readers (``populate_from_csv`` /
        ``_load_csv_cache``) dedupe on load — which keeps this cheap and lets it
        run safely from parallel ``make()`` workers under ``_csv_lock``. Use
        ``compact_csv()`` to collapse accumulated duplicates.
        """
        import os
        path = path or self._lineage_cache_csv
        if not path or not node_rows:
            return
        export_cols = ['super_vox_id', 'current_root', 'fetched_at', 'seg_id', 'seg_timestamp']
        df = pd.DataFrame([
            {'super_vox_id': master_row['super_vox_id'],
             'current_root': master_row['current_root'],
             'fetched_at': master_row['fetched_at'],
             'seg_id': n['seg_id'],
             'seg_timestamp': n['seg_timestamp']}
            for n in node_rows
        ])[export_cols]
        block = df.to_csv(index=False, header=False)
        with self._csv_lock(path):
            need_header = (not os.path.isfile(path)) or os.path.getsize(path) == 0
            with open(path, 'a', newline='') as fh:
                if need_header:
                    fh.write(','.join(export_cols) + '\n')
                fh.write(block)

    # --- main entry point ------------------------------------------------

    def sync_from_coords(self, cutoff=None, max_n=None, archive_csv=True,
                         suppress_errors=True, display_progress=True, verbose=False,
                         refresh_stale=False) -> int:
        """Fetch and store lineage for every supervoxel in `tab_sv` not yet in this table.

        Replaces the old dj.Computed populate()/make() flow: many voxel coords in
        `tab_sv` (PK: seg_vox_x/y/z) can resolve to the same super_vox_id, so
        driving this off a `dj.U('super_vox_id')`-deduped key_source didn't fit
        DataJoint's populate() machinery cleanly. This does the same dedup by
        hand and fetches/inserts one row per new supervoxel.

        Per-supervoxel try/except: a CAVE failure on one supervoxel does not
        abort the batch (unless suppress_errors=False); the failure is printed
        and the next supervoxel is processed.

        If `refresh_stale` is True, a failed lineage fetch triggers a fresh
        CloudVolume lookup at the `tab_sv` voxel coord(s) for that supervoxel
        (see `_refresh_stale_supervoxel`) before giving up — this recovers from
        stale IDs left behind by a local segmentation edit ("redraw") that
        orphaned the old supervoxel, as opposed to an ordinary merge/split
        (which only creates new roots and never invalidates the supervoxel
        itself). `tab_sv` is updated in place when this happens.

        Returns the number of supervoxels newly inserted.
        """
        target_ids = set(int(v) for v in (
            dj.U('super_vox_id') & (self.tab_sv & 'super_vox_id IS NOT NULL')
        ).fetch('super_vox_id'))
        existing_ids = set(self.fetch('super_vox_id').tolist()) if len(self) > 0 else set()
        new_ids = target_ids - existing_ids

        print(f"[sync_from_coords] {len(new_ids)} new supervoxel(s) to fetch lineage for "
              f"(total target={len(target_ids)}, existing={len(existing_ids)})")
        if not new_ids:
            return 0

        cutoff = self._resolve_cutoff(cutoff)
        max_n = self._resolve_max_n(max_n)
        archive_csv = archive_csv and bool(self._lineage_cache_csv)

        if display_progress:
            from tqdm import tqdm
        else:
            tqdm = lambda x, **kw: x  # noqa: E731

        n_inserted = 0
        n_failed = 0
        n_refreshed = 0
        for sv_id in tqdm(sorted(new_ids), desc="[sync_from_coords] fetching lineage"):
            key = {'super_vox_id': int(sv_id)}
            if verbose:
                print(f"[sync_from_coords] fetching lineage for supervoxel {sv_id}")

            try:
                current_root, nodes = self._fetch_lineage(sv_id)
            except Exception as e:
                refreshed_id = self._refresh_stale_supervoxel(sv_id, verbose=verbose) \
                    if refresh_stale else None

                if refreshed_id is None or refreshed_id == sv_id:
                    n_failed += 1
                    msg = f"[sync_from_coords] lineage fetch failed for sv {sv_id}: {e}"
                    if suppress_errors:
                        print(msg)
                        continue
                    raise

                # tab_sv now points this coord at refreshed_id instead of sv_id. If
                # refreshed_id already has lineage (e.g. another coord resolved to it
                # earlier), there's nothing left to fetch — just skip.
                if len(self & {'super_vox_id': refreshed_id}) > 0:
                    n_refreshed += 1
                    continue

                try:
                    current_root, nodes = self._fetch_lineage(refreshed_id)
                except Exception as e2:
                    n_failed += 1
                    msg = (f"[sync_from_coords] lineage fetch failed for sv {sv_id} "
                           f"even after refresh to {refreshed_id}: {e2}")
                    if suppress_errors:
                        print(msg)
                        continue
                    raise
                n_refreshed += 1
                sv_id = refreshed_id
                key = {'super_vox_id': int(sv_id)}

            # A refresh can resolve to an id that's also its own entry in new_ids
            # (or the target of another coord's refresh earlier this run) — guard
            # against inserting the same super_vox_id twice regardless of which
            # iteration gets there first.
            if len(self & key) > 0:
                if verbose:
                    print(f"[sync_from_coords] sv {sv_id} already inserted this run — skipping duplicate")
                continue

            all_rows = [self._node_to_row(key, node) for node in nodes]
            master_row = {
                **key,
                'current_root': current_root,
                'fetched_at': datetime.now(tz=timezone.utc),
            }

            # Archive the COMPLETE lineage to the CSV cache before filtering, so no
            # seg_id is ever lost even though the DB only keeps a recent window.
            if archive_csv:
                self._append_rows_to_csv(master_row, all_rows)

            # Only recent nodes (plus the current root), capped at _lineage_max_n,
            # go into the DB — keeps the part table slim by dropping long-outdated
            # root IDs and bounding how many are kept per supervoxel.
            lineage_rows = self._select_db_rows(
                all_rows, cutoff, keep_ids={current_root}, max_n=max_n)

            self.insert1({**master_row, 'n_nodes': len(lineage_rows)})
            self.Lineage().insert(rows=lineage_rows)
            n_inserted += 1

        refreshed_note = f", {n_refreshed} resolved via ID refresh" if refresh_stale else ""
        print(f"[sync_from_coords] done: {n_inserted} supervoxel(s) inserted, "
              f"{n_failed} failed{refreshed_note}")
        return n_inserted

    # --- CSV cache helpers -----------------------------------------------

    def export_csv(self, path=None, source=None):
        """Append new lineage entries to the CSV cache (never overwrites).

        One row per lineage node; master fields (current_root, fetched_at) are
        repeated on each row. Deduplication key: (super_vox_id, seg_id).
        Creates the file if it does not yet exist.

        Args:
            path: Destination path. Falls back to self._lineage_cache_csv if None.
            source: Optional DataJoint table/expression with a super_vox_id attribute.
                If given, only entries whose super_vox_id is in source are exported.
        """
        import os
        path = path or self._lineage_cache_csv
        if path is None:
            raise ValueError("No path provided and _lineage_cache_csv is not set on this table.")

        export_cols = ['super_vox_id', 'current_root', 'fetched_at', 'seg_id', 'seg_timestamp']

        df_master = pd.DataFrame(self.fetch(as_dict=True))
        if df_master.empty:
            print("[export_csv] no rows to export")
            return
        df_nodes = pd.DataFrame(self.Lineage().fetch(as_dict=True))
        if df_nodes.empty:
            print("[export_csv] no lineage nodes to export")
            return
        df = df_master[['super_vox_id', 'current_root', 'fetched_at']].merge(
            df_nodes[['super_vox_id', 'seg_id', 'seg_timestamp']], on='super_vox_id'
        )[export_cols]

        if source is not None:
            source_ids = set(source.fetch('super_vox_id').tolist())
            df = df[df['super_vox_id'].isin(source_ids)]
            if df.empty:
                print("[export_csv] no matching rows for the given source — nothing to export")
                return

        if os.path.isfile(path):
            df_existing = pd.read_csv(path)
            existing_pairs = set(zip(
                df_existing['super_vox_id'].astype(int),
                df_existing['seg_id'].astype(int),
            ))
            table_pairs = list(zip(
                df['super_vox_id'].astype(int),
                df['seg_id'].astype(int),
            ))
            df_new = df[[p not in existing_pairs for p in table_pairs]]
            if df_new.empty:
                print(f"[export_csv] nothing new to append ({len(df_existing)} rows in {path})")
                return
            df_new.to_csv(path, mode='a', header=False, index=False)
            print(f"[export_csv] appended {len(df_new)} rows to {path} "
                  f"(total now {len(df_existing) + len(df_new)})")
        else:
            df.to_csv(path, index=False)
            print(f"[export_csv] created {path} with {len(df)} rows")

    def _load_csv_cache(self, path=None) -> dict:
        """Load lineage CSV cache.

        Returns:
            {super_vox_id: {'current_root': int, 'fetched_at': str,
                             'nodes': [{'seg_id': int, 'seg_timestamp': str}, ...]}}
            Returns {} if the file is absent.
        """
        path = path or self._lineage_cache_csv
        if not path:
            return {}
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            return {}

        df['super_vox_id'] = df['super_vox_id'].astype(int)
        df['seg_id'] = df['seg_id'].astype(int)
        df['current_root'] = df['current_root'].astype(int)

        cache = {}
        for sv_id, group in df.groupby('super_vox_id', sort=False):
            latest = group.sort_values('fetched_at').iloc[-1]
            cache[int(sv_id)] = {
                'current_root': int(latest['current_root']),
                'fetched_at': str(latest['fetched_at']),
                'nodes': group[['seg_id', 'seg_timestamp']].to_dict('records'),
            }
        print(f"[_load_csv_cache] loaded {len(cache)} lineage entries from {path}")
        return cache

    def compact_csv(self, path=None) -> int:
        """Rewrite the lineage CSV, collapsing duplicate (super_vox_id, seg_id)
        rows that append-only writes accumulate over time.

        For each duplicate pair the row with the latest fetched_at is kept.
        Written atomically via a temp file + os.replace, guarded by _csv_lock.

        Returns the number of rows in the compacted file.
        """
        import os
        path = path or self._lineage_cache_csv
        if not path:
            raise ValueError("No path provided and _lineage_cache_csv is not set on this table.")

        export_cols = ['super_vox_id', 'current_root', 'fetched_at', 'seg_id', 'seg_timestamp']
        with self._csv_lock(path):
            if not os.path.isfile(path):
                print(f"[compact_csv] {path} does not exist — nothing to do")
                return 0
            df = pd.read_csv(path)
            before = len(df)
            df = (df.sort_values('fetched_at')
                    .drop_duplicates(subset=['super_vox_id', 'seg_id'], keep='last'))
            df = df[export_cols]
            tmp = path + '.tmp'
            df.to_csv(tmp, index=False)
            os.replace(tmp, path)
        print(f"[compact_csv] {before} -> {len(df)} rows in {path}")
        return len(df)

    def populate_from_csv(self, path=None, source=None, cutoff=None, max_n=None,
                          verbose: bool = True) -> int:
        """Restore lineage entries from the CSV cache without querying CAVE.

        Inserts master + lineage rows for every supervoxel in the cache that is
        not yet in this table. Useful for rebuilding after a table drop.

        The CSV holds the complete lineage, but only nodes at least as recent as
        the date cutoff — capped at max_n per supervoxel, plus each supervoxel's
        current root — are inserted into the DB, matching the slim window used by
        make()/update_lineage().

        Args:
            path: CSV path. Falls back to self._lineage_cache_csv if None.
            source: Optional DataJoint table/expression with a super_vox_id attribute.
                If given, only entries whose super_vox_id is in source are restored.
            cutoff: Date cutoff for DB inserts (datetime/Timestamp/str). Falls back
                to _lineage_max_age_days. None (with the class attr also None)
                restores the full lineage.
            max_n: Max nodes kept per supervoxel in the DB. Falls back to
                _lineage_max_n. None (with the class attr also None) means no cap.
            verbose: If True (default), print progress and info messages.

        Returns:
            Number of master rows inserted.
        """
        if verbose:
            print(f"[populate_from_csv] restoring lineage from CSV cache {path or self._lineage_cache_csv}")
        cache = self._load_csv_cache(path)
        if not cache:
            if verbose:
                print("[populate_from_csv] cache empty or file not found — nothing to do")
            return 0

        if verbose:
            print(f"[populate_from_csv] {len(cache)} supervoxels in cache")
        if source is not None:
            source_ids = set(source.fetch('super_vox_id').tolist())
            cache = {sv_id: data for sv_id, data in cache.items() if sv_id in source_ids}

        existing_ids = set(self.fetch('super_vox_id').tolist())
        new_items = {sv_id: data for sv_id, data in cache.items() if sv_id not in existing_ids}

        if not new_items:
            if verbose:
                print("[populate_from_csv] all entries already present — nothing to do")
            return 0

        cutoff = self._resolve_cutoff(cutoff)
        max_n = self._resolve_max_n(max_n)

        master_rows = []
        lineage_rows = []
        for sv_id, data in new_items.items():
            nodes = self._select_db_rows(
                data['nodes'], cutoff, keep_ids={data['current_root']}, max_n=max_n)
            master_rows.append(
                {'super_vox_id': sv_id, 'current_root': data['current_root'],
                 'fetched_at': data['fetched_at'], 'n_nodes': len(nodes)})
            lineage_rows.extend(
                {'super_vox_id': sv_id, 'seg_id': n['seg_id'], 'seg_timestamp': n['seg_timestamp']}
                for n in nodes)

        if verbose:
            print(f"[populate_from_csv] inserting {len(master_rows)} master rows, "
                  f"{len(lineage_rows)} lineage nodes")

        self.insert(master_rows, skip_duplicates=True, allow_direct_insert=True)
        self.Lineage().insert(lineage_rows, skip_duplicates=True, allow_direct_insert=True)

        if verbose:
            print(f"[populate_from_csv] done.")

        return len(master_rows)

    # --- update path -----------------------------------------------------

    def update_lineage(self, keys=None, restriction=None, cutoff=None, max_n=None,
                       archive_csv=True, verbose=0, display_progress=True):
        """
        Re-query CAVE for every row in `self & restriction` (default: all
        rows) and append any new lineage nodes. Master diagnostics
        (`current_root`, `fetched_at`, `n_nodes`) are refreshed for every
        successfully fetched key, regardless of whether new nodes were found.

        Only nodes at least as recent as the date cutoff — capped at max_n per
        supervoxel, plus the current root — are inserted into the DB part table,
        keeping it slim. The full lineage — including nodes older than the cutoff
        — is appended to the CSV cache (append-only, deduped against what the
        cache already holds) so no seg_id is ever lost.

        Note this only ever *adds* rows; it never removes any that have fallen
        outside the window since a prior run. Use ``prune_lineage()`` to shrink
        supervoxels that already exceed the cutoff/max_n limits.

        Lineage for a fixed supervoxel is expected to be append-only. If a
        previously-stored `seg_id` is missing from a fresh fetch, this
        method raises — that indicates either a CAVE-side anomaly or a
        bug in our model of chunkedgraph semantics, and should be
        surfaced rather than silently papered over.

        Per-key try/except: a CAVE failure on one supervoxel does not
        abort the batch; the failure is printed and the next key is
        processed.

        Parameters
        ----------
        keys : list of dict, optional
            If given, only refresh these keys (each a dict with 'super_vox_id').
            Either `keys` or `restriction` can be given, but not both.
        restriction : DataJoint restriction, optional
            Restrict which rows to refresh. Defaults to all rows.
            Either `keys` or `restriction` can be given, but not both.
        cutoff : datetime / pandas.Timestamp / str, optional
            Date cutoff for DB inserts. Falls back to _lineage_max_age_days.
        max_n : int, optional
            Max nodes kept per supervoxel in the DB. Falls back to
            _lineage_max_n. None (with the class attr also None) means no cap.
        archive_csv : bool, default True
            If True and a CSV cache is configured, append newly-seen lineage
            nodes (regardless of age) to the cache.
        verbose : int, default 0
            0 — only the final summary and errors.
            1 — also print one line per key where new nodes were added.
            2 — also print one line per key with no changes.
        """
        if keys is not None:
            if restriction is not None:
                raise ValueError("Cannot specify both `keys` and `restriction`.")
        else:
            target = self if restriction is None else (self & restriction)
            keys = target.fetch('KEY')

        print(f"[update_lineage] starting refresh for {len(keys)} key(s)")
        if restriction is not None:
            print(f"[update_lineage] restriction: {restriction}")

        cutoff = self._resolve_cutoff(cutoff)
        max_n = self._resolve_max_n(max_n)
        archive_csv = archive_csv and bool(self._lineage_cache_csv)

        # seg_ids already archived to the CSV, keyed by super_vox_id, so we only
        # append genuinely-new nodes and don't bloat the cache with duplicates.
        csv_seen = {}
        if archive_csv:
            try:
                csv_seen = {
                    sv: {int(n['seg_id']) for n in data['nodes']}
                    for sv, data in self._load_csv_cache().items()
                }
            except Exception as e:  # noqa: BLE001
                print(f"[update_lineage] could not load CSV cache for archiving: {e}")

        n_checked = 0
        n_updated = 0
        n_unchanged = 0
        n_failed = 0
        total_new_nodes = 0

        if display_progress:
            from tqdm import tqdm
        else:
            tqdm = lambda x: x

        for key in tqdm(keys):
            n_checked += 1
            sv_id = key['super_vox_id']

            try:
                current_root, nodes = self._fetch_lineage(sv_id)
            except Exception as e:
                n_failed += 1
                print(f"[update_lineage] CAVE fetch failed for sv {sv_id}: {e}")
                continue

            fetched_at = datetime.now(tz=timezone.utc)
            all_rows = [self._node_to_row(key, node) for node in nodes]
            fresh_ids = {int(n['id']) for n in nodes}
            stored_ids = set(
                (self.Lineage & key).fetch('seg_id').tolist()
            )

            missing = stored_ids - fresh_ids
            if missing:
                raise RuntimeError(
                    f"Supervoxel {sv_id}: {len(missing)} previously-stored "
                    f"seg_id(s) are absent from the fresh lineage fetch "
                    f"(e.g. {sorted(missing)[:3]}). Lineage should be "
                    f"append-only for a fixed supervoxel — this indicates "
                    f"either a CAVE-side change or a model bug."
                )

            # Archive the complete lineage (all ages) to the CSV cache.
            if archive_csv:
                seen = csv_seen.get(int(sv_id), set())
                to_archive = [r for r in all_rows if int(r['seg_id']) not in seen]
                if to_archive:
                    self._append_rows_to_csv(
                        {'super_vox_id': int(sv_id), 'current_root': current_root,
                         'fetched_at': fetched_at},
                        to_archive,
                    )
                    csv_seen[int(sv_id)] = seen | {int(r['seg_id']) for r in to_archive}

            # DB only gets the recent window (plus current root), capped at
            # max_n; anything older than the cutoff (or beyond the cap) and not
            # already stored stays out of the part table. This never removes
            # already-stored rows — prune_lineage() does that.
            recent_rows = self._select_db_rows(
                all_rows, cutoff, keep_ids={current_root}, max_n=max_n)
            recent_ids = {int(r['seg_id']) for r in recent_rows}
            new_ids = recent_ids - stored_ids
            new_rows = [r for r in recent_rows if int(r['seg_id']) in new_ids]

            # Atomic per key: insert any new part rows + refresh master diagnostics.
            # We always refresh `fetched_at` so users can tell when a row was last
            # confirmed against CAVE, even if nothing changed.
            with self.connection.transaction:
                if new_rows:
                    self.Lineage().insert(rows=new_rows)
                self.update1({
                    **key,
                    'current_root': current_root,
                    'fetched_at': fetched_at,
                    'n_nodes': len(stored_ids | recent_ids),
                })

            if new_ids:
                n_updated += 1
                total_new_nodes += len(new_ids)
                if verbose >= 1:
                    print(
                        f"[update_lineage] sv {sv_id}: +{len(new_ids)} node(s), "
                        f"current_root now {current_root}"
                    )
            else:
                n_unchanged += 1
                if verbose >= 2:
                    print(
                        f"[update_lineage] sv {sv_id}: no new nodes "
                        f"(fetched_at refreshed)"
                    )
    
        print(
            f"[update_lineage] done: checked={n_checked} "
            f"updated={n_updated} (+{total_new_nodes} node(s)) "
            f"unchanged={n_unchanged} failed={n_failed}"
        )

    # --- pruning ---------------------------------------------------------

    def prune_lineage(self, restriction=None, cutoff=None, max_n=None,
                      prompt: bool = True, dry_run: bool = False,
                      batch_size: int = 5000, verbose: bool = True) -> int:
        """Delete DB lineage nodes that no longer satisfy the age / count limits.

        For each supervoxel, the rows kept are exactly those ``make()`` /
        ``update_lineage()`` would insert today: nodes at least as recent as the
        date cutoff, capped at ``max_n`` (newest first), plus the current root
        (always retained regardless of age or rank). Every other stored lineage
        node is deleted. Master ``n_nodes`` is refreshed for affected rows.

        Only the Lineage part rows are removed — master rows are left in place —
        so nothing is orphaned. The complete lineage remains in the CSV cache
        (if configured); this only trims the slim DB window that grew too large.

        Args:
            restriction: DataJoint restriction limiting which supervoxels to
                prune. Defaults to all rows.
            cutoff: Date cutoff (datetime/Timestamp/str). Falls back to
                _lineage_max_age_days. None (with the class attr also None)
                applies no date filter.
            max_n: Max nodes kept per supervoxel. Falls back to _lineage_max_n.
                None (with the class attr also None) applies no cap.
            prompt: If True (default), print the delete count and ask for
                interactive confirmation before deleting. Ignored if dry_run.
            dry_run: If True, only report what would be deleted; make no changes.
            batch_size: Number of (super_vox_id, seg_id) pairs deleted per query.
            verbose: If True (default), print progress and summary.

        Returns:
            Number of lineage nodes deleted (or that would be, if dry_run).
        """
        cutoff = self._resolve_cutoff(cutoff)
        max_n = self._resolve_max_n(max_n)
        if cutoff is None and max_n is None:
            print("[prune_lineage] neither a date cutoff nor a max_n is "
                  "configured — nothing to prune.")
            return 0

        master = self if restriction is None else (self & restriction)
        current_roots = {
            int(r['super_vox_id']): int(r['current_root'])
            for r in master.proj('current_root').fetch(as_dict=True)
        }
        if not current_roots:
            print("[prune_lineage] no matching supervoxels — nothing to do.")
            return 0

        lineage = self.Lineage & master.proj()
        df = pd.DataFrame(
            lineage.fetch('super_vox_id', 'seg_id', 'seg_timestamp', as_dict=True)
        )
        if df.empty:
            print("[prune_lineage] no lineage nodes for the selection — nothing to do.")
            return 0

        if verbose:
            print(f"[prune_lineage] evaluating {len(df)} lineage node(s) across "
                  f"{df['super_vox_id'].nunique()} supervoxel(s) "
                  f"(cutoff={cutoff}, max_n={max_n})")

        to_delete = []       # (super_vox_id, seg_id) pairs
        new_counts = {}      # super_vox_id -> kept count (only where it changed)
        for sv_id, group in df.groupby('super_vox_id'):
            sv_id = int(sv_id)
            rows = group.to_dict('records')
            kept = self._select_db_rows(
                rows, cutoff, keep_ids={current_roots.get(sv_id)}, max_n=max_n)
            kept_ids = {int(r['seg_id']) for r in kept}
            drop = [int(r['seg_id']) for r in rows if int(r['seg_id']) not in kept_ids]
            if drop:
                to_delete.extend((sv_id, seg_id) for seg_id in drop)
                new_counts[sv_id] = len(kept_ids)

        if not to_delete:
            print("[prune_lineage] all lineage nodes already satisfy the limits — "
                  "nothing to delete.")
            return 0

        print(f"[prune_lineage] {len(to_delete)} lineage node(s) across "
              f"{len(new_counts)} supervoxel(s) exceed the limits and would be deleted "
              f"({len(df) - len(to_delete)} would remain).")

        if dry_run:
            print("[prune_lineage] dry_run=True — no changes made.")
            return len(to_delete)

        if prompt:
            resp = input(f"[prune_lineage] delete {len(to_delete)} lineage node(s)? [y/N] ")
            if resp.strip().lower() not in ('y', 'yes'):
                print("[prune_lineage] aborted — no changes made.")
                return 0

        if verbose:
            from tqdm import tqdm
        else:
            tqdm = lambda x, **kw: x  # noqa: E731

        n_deleted = 0
        chunks = [to_delete[i:i + batch_size]
                  for i in range(0, len(to_delete), batch_size)]
        for chunk in tqdm(chunks, desc="[prune_lineage] deleting"):
            restr = [{'super_vox_id': sv, 'seg_id': sid} for sv, sid in chunk]
            (self.Lineage & restr).delete_quick()
            n_deleted += len(chunk)

        # Refresh master n_nodes for the supervoxels we trimmed.
        for sv_id, kept in tqdm(new_counts.items(), desc="[prune_lineage] updating n_nodes"):
            self.update1({'super_vox_id': sv_id, 'n_nodes': kept})

        print(f"[prune_lineage] done: deleted {n_deleted} lineage node(s), "
              f"trimmed {len(new_counts)} supervoxel(s).")
        return n_deleted