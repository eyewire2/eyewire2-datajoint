import gzip
import os
from abc import abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

import datajoint as dj
import trimesh

from eyewire2_datajoint.paths import get_data_dir
from eyewire2_datajoint.utils import load_mesh, load_skel
from eyewire2_datajoint.utils.e2006 import resolve_swc_path
from eyewire2_datajoint.utils.mesh_io import is_valid_mesh_npz, save_mesh_npz


class MeshTemplate(dj.Computed):
    database = ""
    _cv = None

    @property
    def definition(self):
        definition = f"""
        -> self.tab_cell
        ---
        mesh_file : <filepath@data>
        """
        return definition

    @property
    @abstractmethod
    def tab_cell(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_cell.proj()
        except (AttributeError, TypeError):
            pass

    @staticmethod
    def _get_data_dir(ds):
        return get_data_dir(ds=ds, kind='mesh')

    @staticmethod
    def _mesh_path(data_dir, cell):
        """Canonical mesh path for `cell` (NPZ; see eyewire2_datajoint.utils.mesh_io)."""
        return os.path.join(data_dir, f"{cell}.npz")

    @staticmethod
    def _save_mesh(mesh, mesh_file, faces=None):
        """Save a mesh to disk as .npz. Returns the path written."""
        return save_mesh_npz(mesh, mesh_file, faces=faces)

    @staticmethod
    def _legacy_paths(mesh_file):
        """Pre-NPZ paths for the same cell, newest format first."""
        stem = os.path.splitext(mesh_file)[0]
        return [stem + '.obj.gz', stem + '.obj']

    @staticmethod
    def _resolve_existing(mesh_file):
        """
        Check whether a mesh file already exists on disk.

        Returns the .npz path if present, else a legacy .obj.gz/.obj path if one exists
        (those are still readable via utils.load_mesh, so there is no need to convert or
        re-download on sight -- use `convert_existing` for a deliberate backfill).
        Returns None if nothing exists.
        """
        if os.path.exists(mesh_file):
            return mesh_file
        for legacy in MeshTemplate._legacy_paths(mesh_file):
            if os.path.exists(legacy):
                return legacy
        return None

    def _save_fetched_cells(self, mesh, cells, data_dir, verbose=False):
        """Save already-fetched CloudVolume meshes for `cells`. Returns {cell: saved_path}."""
        results = {}
        for cell in cells:
            cv_mesh = mesh[int(cell)]
            mesh_file = self._mesh_path(data_dir, cell)
            saved_path = self._save_mesh(cv_mesh.vertices, mesh_file, faces=cv_mesh.faces)
            if verbose > 1:
                print(f"Saved {saved_path}")
            results[cell] = saved_path
        return results

    def make(self, key, verbose=False, download_missing=True):
        cell, ds = (self.tab_cell & key).fetch1('cell', 'ds')

        if verbose:
            print(f"Processing cell {cell} with key {key}")

        data_dir = self._get_data_dir(ds)
        mesh_file = self._mesh_path(data_dir, cell)

        if verbose:
            print(f"Checking for existing mesh file: {mesh_file}")

        if ds == 1:  # Eyewire 1: mesh files are already downloaded
            existing = self._resolve_existing(mesh_file)
            if existing is None:
                raise FileNotFoundError(f"Mesh file {mesh_file} does not exist for cell {cell} with ds {ds}")
            mesh_file = existing
        elif ds == 3:  # mesh-less dataset: stub mesh built from the skeleton's own nodes
            existing = self._resolve_existing(mesh_file)
            if existing is not None:
                if verbose:
                    print(f"Skip: {existing}; already exists.")
                mesh_file = existing
            else:
                # `cell` is a pseudo id encoding (Helmstaedter cell_id, tracing suffix) --
                # see eyewire2_datajoint.utils.e2006 -- so resolve it to the actual
                # tracing's .swc file rather than assuming f"{cell}.swc" exists.
                swc_path = resolve_swc_path(cell, get_data_dir(ds, kind='skel_source'))
                if verbose:
                    print(f"Creating stub mesh from SWC: {swc_path}")

                stub_mesh = _stub_mesh_from_swc(swc_path)
                if stub_mesh is None:
                    if verbose:
                        print(f"Cannot create stub mesh for cell {cell} (ds={ds}); not enough nodes.")
                    return
                mesh_file = self._save_mesh(stub_mesh, mesh_file)
        else:
            existing = self._resolve_existing(mesh_file)
            if existing is not None:
                if verbose:
                    print(f"Skip: {existing}; already exists.")
                mesh_file = existing
            elif download_missing:
                if verbose:
                    print(f"Download: {mesh_file}")
                try:
                    mesh = self._cv.mesh.get(cell, remove_duplicate_vertices=True)
                    mesh_file = self._save_fetched_cells(mesh, [cell], data_dir, verbose)[cell]
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    print(e)
                    return
            else:
                if verbose:
                    print(f"Mesh file does not exist for cell {cell} (ds={ds}), download_missing=False")
                return

        self.insert1({**key, 'mesh_file': mesh_file}, skip_duplicates=True)

    def download_batches(self, ds=2, keys=None, batch_size=10, n_workers=4, verbose=False):
        """
        Download meshes in batches for ew={ds} cells.

        Downloading (network-bound, via CloudVolume) and compressing+writing
        (CPU/disk-bound) are pipelined: mesh writes for batch N are handed off
        to a pool of worker processes, and the main process moves on to
        downloading batch N+1 without waiting for them to finish.

        Parameters
        ----------
        ds : int, default=2
            Eyewire dataset version.
        keys : list of dict, optional
            List of keys to download. If None, uses all unpopulated keys.
        batch_size : int, default=10
            Number of cells to download per batch.
        n_workers : int, default=4
            Number of worker processes used to compress and write mesh files.
        verbose : bool, default=False
            Whether to print progress information.
        """
        if ds not in [2]:
            raise NotImplementedError(f"Batch download is only implemented for ds=2, not ds={ds}")

        if keys is None:
            keys = ((self.key_source - self) & f"ds={ds}").fetch('KEY')

        data_dir = self._get_data_dir(ds)

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            pending = []  # [(future, key), ...] mesh writes in flight

            def drain(block):
                """Insert rows for finished writes; if block, wait for all of them."""
                nonlocal pending
                still_pending = []
                inserts = []
                for fut, key in pending:
                    if block or fut.done():
                        try:
                            inserts.append({**key, 'mesh_file': fut.result()})
                        except Exception as e:
                            print(f"Error writing mesh for key {key}: {e}")
                    else:
                        still_pending.append((fut, key))
                pending = still_pending
                if inserts:
                    self.insert(inserts, skip_duplicates=True, allow_direct_insert=True)
                    if verbose > 1:
                        print(f"Inserted {len(inserts)} records into table")

            try:
                for i in range(0, len(keys), batch_size):
                    batch_keys = keys[i:i + batch_size]

                    # Pick up any writes from previous batches that finished
                    # in the background while we were downloading.
                    drain(block=False)

                    cells_to_download = []
                    batch_inserts = []
                    key_map = {}

                    for key in batch_keys:
                        cell = (self.tab_cell & key).fetch1('cell')
                        mesh_file = self._mesh_path(data_dir, cell)
                        key_map[cell] = key

                        existing = self._resolve_existing(mesh_file)
                        if existing is not None:
                            batch_inserts.append({**key, 'mesh_file': existing})
                        else:
                            cells_to_download.append(cell)

                    if verbose:
                        print(f"Batch {i // batch_size + 1}: {len(cells_to_download)} to download, {len(batch_inserts)} to skip")

                    if cells_to_download:
                        if verbose:
                            print(f"Downloading {len(cells_to_download)} cells...")
                        try:
                            mesh = self._cv.mesh.get(cells_to_download, remove_duplicate_vertices=True)
                        except (IndexError, KeyError):
                            print(f"Error fetching meshes for cells: {cells_to_download}. Skipping this batch.")
                            mesh = None

                        if mesh is not None:
                            for cell in cells_to_download:
                                cv_mesh = mesh[int(cell)]
                                mesh_file = self._mesh_path(data_dir, cell)
                                fut = executor.submit(
                                    _write_mesh_arrays,
                                    cv_mesh.vertices, cv_mesh.faces, mesh_file)
                                pending.append((fut, key_map[cell]))

                    if batch_inserts:
                        self.insert(batch_inserts, skip_duplicates=True, allow_direct_insert=True)
                        if verbose > 1:
                            print(f"Inserted {len(batch_inserts)} records into table")

                # Wait for the last batch's writes to finish and insert them.
                drain(block=True)
            except KeyboardInterrupt:
                executor.shutdown(wait=False, cancel_futures=True)
                raise

    def convert_existing(self, ds=2, n_workers=4, delete_source=False, verbose=False):
        """
        Convert legacy .obj/.obj.gz mesh files to .npz and keep mesh_file paths in sync.

        Runs in two phases:

        1. Convert phase: scan the mesh directory for `.obj`/`.obj.gz` files and convert
           them to `<cell>.npz` in parallel, skipping any cell whose `.npz` already
           exists. The source file is left in place unless `delete_source` is set, so an
           interrupted run is always safe to repeat.

        2. Heal phase: find table rows for this `ds` whose mesh_file still points at an
           `.obj`/`.obj.gz` and update them to the `.npz` path whenever that exists on
           disk. This covers both freshly converted files and orphaned rows from
           previously interrupted runs.

        Conversion preserves vertex and face order exactly, so the per-face masks that
        MeshPreproc stores alongside its meshes stay valid.

        Parameters
        ----------
        ds : int, default=2
            Which dataset to operate on.
        n_workers : int, default=4
            Number of worker processes for parallel conversion.
        delete_source : bool, default=False
            Remove the legacy .obj/.obj.gz file after a successful conversion. Leave
            False for a first pass; re-run with True once the new files are trusted.
        verbose : bool, default=False
            Print progress information.

        Returns
        -------
        dict
            {'converted': int, 'skipped': int, 'rows_updated': int,
             'errors': [(path, exception), ...]}
        """
        data_dir = self._get_data_dir(ds)

        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Data path {data_dir} does not exist.")

        errors = []
        converted_count = 0
        skipped_count = 0
        rows_updated = 0

        # ---------- Phase 1: convert legacy files in parallel ----------
        legacy_files = [
            os.path.join(data_dir, fname)
            for fname in os.listdir(data_dir)
            if fname.endswith('.obj') or fname.endswith('.obj.gz')
        ]

        if verbose:
            print(f"Found {len(legacy_files)} legacy .obj/.obj.gz files in {data_dir}")

        if legacy_files:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {
                    executor.submit(_convert_one_to_npz, f, delete_source): f
                    for f in legacy_files
                }
                try:
                    for fut in tqdm(as_completed(futures), total=len(futures),
                                    desc="Converting meshes", disable=not verbose):
                        src_file, status, payload = fut.result()
                        if status == 'converted':
                            converted_count += 1
                            if verbose > 1:
                                print(f"Converted: {src_file} -> {payload}")
                        elif status == 'skipped':
                            skipped_count += 1
                            if verbose > 1:
                                print(f"Skipped (npz exists): {src_file}")
                        else:  # 'error'
                            errors.append((src_file, payload))
                            if verbose:
                                print(f"Error converting {src_file}: {payload}")
                except KeyboardInterrupt:
                    for fut in futures:
                        fut.cancel()
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise

        # ---------- Phase 2: heal all table rows in one pass ----------
        # Any row for this ds whose mesh_file still points at a legacy path and whose
        # .npz sibling now exists on disk should be updated. This catches both freshly
        # converted files and orphans from prior interrupted runs.
        legacy_rows = (self & f"ds={ds}" & "mesh_file LIKE '%.obj%'").fetch(as_dict=True)

        if verbose:
            print(f"Heal phase: checking {len(legacy_rows)} rows with legacy paths")

        for row in legacy_rows:
            old_path = str(row['mesh_file'])
            npz_path = _npz_path_for(old_path)
            if os.path.exists(npz_path):
                key = {k: v for k, v in row.items() if k != 'mesh_file'}
                try:
                    self.update1({**key, 'mesh_file': npz_path})
                    rows_updated += 1
                    if verbose > 1:
                        print(f"Updated row: {old_path} -> {npz_path}")
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    errors.append((old_path, e))
                    if verbose:
                        print(f"Error updating row for {old_path}: {e}")

        # ---------- Summary ----------
        summary = {
            'converted': converted_count,
            'skipped': skipped_count,
            'rows_updated': rows_updated,
            'errors': errors,
        }

        if verbose or errors:
            print(
                f"\nSummary: converted={converted_count}, "
                f"skipped={skipped_count}, rows_updated={rows_updated}, "
                f"errors={len(errors)}"
            )
            if errors:
                print("\nErrors:")
                for path, err in errors:
                    print(f"  {path}: {err}")

        return summary

    def delete_converted_sources(self, ds=2, dry_run=True, verbose=False):
        """
        Delete legacy .obj/.obj.gz files whose `.npz` sibling already exists and is valid.

        Does not convert anything. A source is only removed after its `.npz` passes
        `is_valid_mesh_npz`, so legacy files without a (valid) `.npz` are left alone.
        Table rows are not touched; run `convert_existing` afterwards (or before) to
        point `mesh_file` at the `.npz` paths. Rows still pointing at a deleted
        legacy file are reported in the summary.

        Parameters
        ----------
        ds : int, default=2
            Which dataset to operate on.
        dry_run : bool, default=True
            Only report what would be deleted. Pass False to actually delete.
        verbose : bool, default=False
            Print progress information.

        Returns
        -------
        dict
            {'deleted': int, 'kept_no_npz': int, 'kept_invalid_npz': int,
             'bytes_freed': int, 'errors': [(path, exception), ...]}
        """
        data_dir = self._get_data_dir(ds)

        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Data path {data_dir} does not exist.")

        legacy_files = [
            os.path.join(data_dir, fname)
            for fname in os.listdir(data_dir)
            if fname.endswith('.obj') or fname.endswith('.obj.gz')
        ]

        deleted = kept_no_npz = kept_invalid = bytes_freed = 0
        errors = []

        for src in tqdm(legacy_files, desc="Checking legacy meshes", disable=not verbose):
            npz = _npz_path_for(src)
            if not os.path.exists(npz):
                kept_no_npz += 1
                continue
            try:
                if not is_valid_mesh_npz(npz):
                    kept_invalid += 1
                    continue
                size = os.path.getsize(src)
                if not dry_run:
                    os.remove(src)
                deleted += 1
                bytes_freed += size
            except Exception as e:
                errors.append((src, e))

        summary = {
            'deleted': deleted,
            'kept_no_npz': kept_no_npz,
            'kept_invalid_npz': kept_invalid,
            'bytes_freed': bytes_freed,
            'errors': errors,
        }

        if verbose or errors:
            print(
                f"\n{'[dry run] would delete' if dry_run else 'Deleted'} {deleted} files "
                f"({bytes_freed / 1e9:.2f} GB); kept {kept_no_npz} without npz, "
                f"{kept_invalid} with invalid npz; errors={len(errors)}"
            )
            for path, err in errors:
                print(f"  {path}: {err}")

        return summary

    def remove_corrupted_meshes(self, ds=2, restriction="", verbose=False):
        """
        Find mesh files for this ds that fail a full read (e.g. left truncated by an
        interrupted write) and remove them: deletes the DB row (cascading to downstream
        tables) and the bad file from disk, so a later populate()/download_batches()
        call re-downloads them.

        Parameters
        ----------
        ds : int, default=2
            Which dataset to check.
        verbose : bool, default=False
            Print progress information.

        Returns
        -------
        list of dict
            {'key':..., 'mesh_file':..., 'error':...} for each removed entry.
        """
        keys, mesh_files = (self & f"ds={ds}" & restriction).fetch('KEY', 'mesh_file')

        removed = []
        for key, mesh_file in tqdm(zip(keys, mesh_files), total=len(keys), desc="Checking mesh files"):
            mesh_file = mesh_file.full_path
            try:
                _verify_mesh_file(mesh_file)
            except Exception as e:
                if verbose:
                    print(f"Corrupt: {mesh_file} ({e})")
                (self & key).delete(prompt=False)
                if os.path.exists(mesh_file):
                    os.remove(mesh_file)
                removed.append({'key': key, 'mesh_file': mesh_file, 'error': e})

        if verbose:
            print(f"Removed {len(removed)} corrupted mesh(es)")

        return removed


def _npz_path_for(mesh_file):
    """The .npz path corresponding to a legacy .obj/.obj.gz mesh path."""
    stem = str(mesh_file)
    for suffix in ('.obj.gz', '.obj'):
        if stem.endswith(suffix):
            return stem[: -len(suffix)] + '.npz'
    return os.path.splitext(stem)[0] + '.npz'


def _verify_mesh_file(mesh_file):
    """Read `mesh_file` end to end, raising if it is unreadable or truncated.

    Format-aware: .npz needs both geometry arrays present and readable, .gz needs its
    stream to decompress cleanly, and an uncompressed legacy .obj just needs to be
    readable. Probing a plain .obj as gzip would report every healthy file as corrupt,
    and the caller deletes what this rejects.
    """
    mesh_file = str(mesh_file)

    if mesh_file.endswith('.npz'):
        if not is_valid_mesh_npz(mesh_file):
            raise ValueError("unreadable or incomplete mesh npz")
        return

    opener = gzip.open if mesh_file.endswith('.gz') else open
    with opener(mesh_file, 'rb') as f:
        while f.read(1 << 20):
            pass


def _stub_mesh_from_swc(swc_path):
    """Build a placeholder mesh (convex hull of the skeleton's own nodes) for a
    dataset that has no real mesh data.

    This is NOT real cell geometry -- it exists only so that Skel's foreign key
    to Mesh can be satisfied. Tables that need actual mesh geometry (SkelFinalCal,
    CellCoord, contact_area, and SkelFinal's soma-detection stage) must not be run
    for this dataset.
    """
    skel = load_skel(swc_path, target_unit='nm')
    if skel.nodes.shape[0] < 4:
        return None  # convex hull requires at least 4 non-coplanar points
    return trimesh.convex.convex_hull(skel.nodes)


def _write_mesh_arrays(vertices, faces, mesh_file):
    """Worker for parallel mesh writing. Writes `vertices`/`faces` to `mesh_file`."""
    return save_mesh_npz(vertices, mesh_file, faces=faces)


def _convert_one_to_npz(src_file, delete_source=False):
    """
    Worker for parallel legacy-to-npz conversion. Runs in a separate process.

    Returns a tuple (src_file, status, new_path_or_error) where status is one of:
      - 'converted': file was converted; new_path_or_error is the .npz path
      - 'skipped':   the .npz already existed; new_path_or_error is the .npz path
      - 'error':     an exception occurred; new_path_or_error is the exception
    """
    npz_file = _npz_path_for(src_file)
    try:
        if os.path.exists(npz_file):
            if delete_source and os.path.exists(src_file):
                os.remove(src_file)
            return (src_file, 'skipped', npz_file)

        # load_mesh reads via trimesh with process=False, so vertex and face order
        # carry over untouched -- required by MeshPreproc's per-face component masks.
        mesh = load_mesh(src_file)
        save_mesh_npz(mesh, npz_file, meta={'converted_from': os.path.basename(src_file)})

        if delete_source:
            os.remove(src_file)
        return (src_file, 'converted', npz_file)
    except Exception as e:
        return (src_file, 'error', e)
