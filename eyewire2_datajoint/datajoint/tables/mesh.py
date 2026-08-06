import gzip
import os
import shutil
from abc import abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

import datajoint as dj
import trimesh

from eyewire2_datajoint.paths import get_data_dir
from eyewire2_datajoint.utils import load_skel
from eyewire2_datajoint.utils.e2006 import resolve_swc_path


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
    def _save_mesh(mesh_obj, mesh_file):
        """Save mesh bytes to disk, compressed as .obj.gz."""
        mesh_file_gz = mesh_file + '.gz'
        _atomic_gzip_write(mesh_obj, mesh_file_gz)
        return mesh_file_gz

    @staticmethod
    def _compress_existing(mesh_file):
        """Compress an existing .obj file to .obj.gz and remove the original."""
        mesh_file_gz = mesh_file + '.gz'
        _atomic_gzip_copy(mesh_file, mesh_file_gz)
        os.remove(mesh_file)
        return mesh_file_gz

    @staticmethod
    def _resolve_existing(mesh_file):
        """
        Check whether a mesh file already exists on disk.

        Returns the .gz path if found. If only the uncompressed .obj exists,
        compresses it in place and returns the .gz path. Returns None if neither exists.
        """
        mesh_file_gz = mesh_file + '.gz'
        if os.path.exists(mesh_file_gz):
            return mesh_file_gz
        if os.path.exists(mesh_file):
            return MeshTemplate._compress_existing(mesh_file)
        return None

    def _save_fetched_cells(self, mesh, cells, data_dir, verbose=False):
        """Save already-fetched CloudVolume meshes for `cells`. Returns {cell: saved_path}."""
        results = {}
        for cell in cells:
            mesh_obj = mesh[int(cell)].to_obj()
            mesh_file = os.path.join(data_dir, f"{cell}.obj")
            saved_path = self._save_mesh(mesh_obj, mesh_file)
            if verbose > 1:
                print(f"Saved {saved_path}")
            results[cell] = saved_path
        return results

    def make(self, key, verbose=False, download_missing=True):
        cell, ds = (self.tab_cell & key).fetch1('cell', 'ds')

        if verbose:
            print(f"Processing cell {cell} with key {key}")

        data_dir = self._get_data_dir(ds)
        mesh_file = os.path.join(data_dir, f"{cell}.obj")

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

                mesh_obj = _stub_mesh_obj_from_swc(swc_path)
                if mesh_obj is None:
                    if verbose:
                        print(f"Cannot create stub mesh for cell {cell} (ds={ds}); not enough nodes.")
                    return
                mesh_file = self._save_mesh(mesh_obj, mesh_file)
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
                        mesh_file = os.path.join(data_dir, f"{cell}.obj")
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
                                mesh_obj = mesh[int(cell)].to_obj()
                                mesh_file = os.path.join(data_dir, f"{cell}.obj")
                                fut = executor.submit(_write_mesh_bytes, mesh_obj, mesh_file)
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

    def compress_existing(self, ds=2, n_workers=4, verbose=False):
        """
        Compress all previously downloaded uncompressed .obj mesh files to .obj.gz,
        and keep the table's mesh_file paths in sync.

        Runs in two phases:

        1. Compress phase: scan the mesh directory for `.obj` files and compress
           them to `.obj.gz` in parallel. If both `<cell>.obj` and `<cell>.obj.gz`
           already exist, the stray `.obj` is removed.

        2. Heal phase: find table rows for this `ds` whose mesh_file points to a
           `.obj` and update them to the `.gz` path whenever the `.gz` exists on
           disk. This covers both freshly compressed files and orphaned rows from
           previously interrupted runs.

        Parameters
        ----------
        ds : int, default=2
            Which dataset to operate on.
        n_workers : int, default=4
            Number of worker processes for parallel compression.
        verbose : bool, default=False
            Print progress information.

        Returns
        -------
        dict
            {'compressed': int, 'reconciled': int, 'rows_updated': int,
             'errors': [(path, exception), ...]}
        """
        data_root = dj.config.get_store_spec('data')['location']
        data_dir = os.path.join(data_root, f'morphologies-ew{ds}', 'mesh')

        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"Data path {data_dir} does not exist.")

        errors = []
        compressed_count = 0
        reconciled_count = 0
        rows_updated = 0

        # ---------- Phase 1: compress .obj files in parallel ----------
        obj_files = [
            os.path.join(data_dir, fname)
            for fname in os.listdir(data_dir)
            if fname.endswith('.obj')
        ]

        if verbose:
            print(f"Found {len(obj_files)} uncompressed .obj files in {data_dir}")

        if obj_files:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {
                    executor.submit(_compress_or_reconcile_one, f): f
                    for f in obj_files
                }
                try:
                    for fut in as_completed(futures):
                        obj_file, status, payload = fut.result()
                        if status == 'compressed':
                            compressed_count += 1
                            if verbose:
                                print(f"Compressed: {obj_file} -> {payload}")
                        elif status == 'reconciled':
                            reconciled_count += 1
                            if verbose:
                                print(f"Reconciled (removed stray .obj): {obj_file}")
                        else:  # 'error'
                            errors.append((obj_file, payload))
                            if verbose:
                                print(f"Error compressing {obj_file}: {payload}")
                except KeyboardInterrupt:
                    for fut in futures:
                        fut.cancel()
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise

        # ---------- Phase 2: heal all table rows in one pass ----------
        # Any row for this ew whose mesh_file ends in .obj and whose .gz sibling
        # now exists on disk should be updated. This catches both freshly
        # compressed files and orphans from prior interrupted runs.
        obj_rows = (self & f"ds={ds}" & "mesh_file LIKE '%.obj'").fetch(as_dict=True)

        if verbose:
            print(f"Heal phase: checking {len(obj_rows)} rows with .obj paths")

        for row in obj_rows:
            old_path = row['mesh_file']
            gz_path = str(old_path) + '.gz'
            if os.path.exists(gz_path):
                key = {k: v for k, v in row.items() if k != 'mesh_file'}
                try:
                    self.update1({**key, 'mesh_file': gz_path})
                    rows_updated += 1
                    if verbose:
                        print(f"Updated row: {old_path} -> {gz_path}")
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    errors.append((old_path, e))
                    if verbose:
                        print(f"Error updating row for {old_path}: {e}")

        # ---------- Summary ----------
        summary = {
            'compressed': compressed_count,
            'reconciled': reconciled_count,
            'rows_updated': rows_updated,
            'errors': errors,
        }

        if verbose or errors:
            print(
                f"\nSummary: compressed={compressed_count}, "
                f"reconciled={reconciled_count}, rows_updated={rows_updated}, "
                f"errors={len(errors)}"
            )
            if errors:
                print("\nErrors:")
                for path, err in errors:
                    print(f"  {path}: {err}")

        return summary

    def remove_corrupted_meshes(self, ds=2, restriction="", verbose=False):
        """
        Find mesh files for this ds that fail a full gzip decompression pass
        (e.g. left truncated by an interrupted write) and remove them: deletes
        the DB row (cascading to downstream tables) and the bad file from
        disk, so a later populate()/download_batches() call re-downloads them.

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
        from tqdm import tqdm

        keys, mesh_files = (self & f"ds={ds}" & restriction).fetch('KEY', 'mesh_file')

        removed = []
        for key, mesh_file in tqdm(zip(keys, mesh_files), total=len(keys), desc="Checking mesh files"):
            mesh_file = mesh_file.full_path
            try:
                with gzip.open(mesh_file, 'rb') as f:
                    while f.read(1 << 20):
                        pass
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


def _stub_mesh_obj_from_swc(swc_path):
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
    hull = trimesh.convex.convex_hull(skel.nodes)
    return hull.export(file_type='obj').encode('utf-8')


def _atomic_gzip_write(data, dest_path):
    """Gzip-write `data` to `dest_path` atomically (temp file + rename)."""
    tmp_path = f"{dest_path}.tmp{os.getpid()}"
    try:
        with gzip.open(tmp_path, 'wb') as f:
            f.write(data)
        os.replace(tmp_path, dest_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _atomic_gzip_copy(src_path, dest_path):
    """Gzip-compress `src_path` into `dest_path` atomically (temp file + rename)."""
    tmp_path = f"{dest_path}.tmp{os.getpid()}"
    try:
        with open(src_path, 'rb') as f_in, gzip.open(tmp_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.replace(tmp_path, dest_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _write_mesh_bytes(mesh_bytes, mesh_file):
    """Worker for parallel mesh writing. Gzip-compresses `mesh_bytes` to `mesh_file`.gz."""
    mesh_file_gz = mesh_file + '.gz'
    _atomic_gzip_write(mesh_bytes, mesh_file_gz)
    return mesh_file_gz


def _compress_or_reconcile_one(obj_file):
    """
    Worker for parallel compression. Runs in a separate process.

    Returns a tuple (obj_file, status, new_path_or_error) where status is one of:
      - 'compressed': file was compressed; new_path_or_error is the .gz path
      - 'reconciled': .gz already existed; stray .obj was removed; new_path_or_error is the .gz path
      - 'error':     an exception occurred; new_path_or_error is the exception
    """
    gz_file = obj_file + '.gz'
    try:
        if os.path.exists(gz_file):
            os.remove(obj_file)
            return (obj_file, 'reconciled', gz_file)
        _atomic_gzip_copy(obj_file, gz_file)
        os.remove(obj_file)
        return (obj_file, 'compressed', gz_file)
    except Exception as e:
        return (obj_file, 'error', e)
