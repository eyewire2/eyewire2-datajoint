import gzip
import os
import shutil
from abc import abstractmethod
from concurrent.futures import ProcessPoolExecutor, as_completed

import datajoint as dj

from eyewire2_datajoint.utils import get_data_path


class MeshTemplate(dj.Computed):
    database = ""
    _cv = None

    @property
    def definition(self):
        definition = f"""
        -> self.tab_cell
        ---
        mesh_file : <filepath@meshes>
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
    def _save_mesh(mesh_obj, mesh_file, compress):
        """Save mesh bytes to disk, optionally compressing to .obj.gz."""
        mesh_file_gz = mesh_file + '.gz'
        if compress:
            with gzip.open(mesh_file_gz, 'wb') as f:
                f.write(mesh_obj)
            return mesh_file_gz
        else:
            with open(mesh_file, 'wb') as f:
                f.write(mesh_obj)
            return mesh_file

    @staticmethod
    def _compress_existing(mesh_file):
        """Compress an existing .obj file to .obj.gz and remove the original."""
        mesh_file_gz = mesh_file + '.gz'
        with open(mesh_file, 'rb') as f_in:
            with gzip.open(mesh_file_gz, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)
        os.remove(mesh_file)
        return mesh_file_gz

    @staticmethod
    def _resolve_existing(mesh_file, compress):
        """
        Check whether a mesh file already exists on disk.

        Returns the path to the existing file (compressed or not) if found,
        or None if the file needs to be downloaded.
        If an uncompressed file exists and compress=True, it is compressed in place.
        """
        mesh_file_gz = mesh_file + '.gz'
        if compress and os.path.exists(mesh_file_gz):
            return mesh_file_gz
        if os.path.exists(mesh_file):
            if compress:
                return MeshTemplate._compress_existing(mesh_file)
            return mesh_file
        return None

    def make(self, key, verbose=False, download_missing=True, compress=True):
        cell, ds = (self.tab_cell & key).fetch1('cell', 'ds')

        location = os.path.join(get_data_path(ds=ds), 'mesh')
        if not os.path.isdir(location):
            raise FileNotFoundError(f"Data path {location} does not exist.")

        mesh_file = os.path.join(location, f"{cell}.obj")

        if ds == 2:
            existing = self._resolve_existing(mesh_file, compress)
            if existing is not None:
                if verbose:
                    print(f"Skip: {existing}; already exists.")
                mesh_file = existing
            elif download_missing:
                if verbose:
                    print(f"Download: {mesh_file}:")

                try:
                    mesh = self._cv.mesh.get(cell, remove_duplicate_vertices=True)
                    mesh_obj = mesh[int(cell)].to_obj()
                except KeyboardInterrupt:
                    raise KeyboardInterrupt
                except Exception as e:
                    print(e)
                    return

                mesh_file = self._save_mesh(mesh_obj, mesh_file, compress)
            else:
                return
        else:
            if not os.path.exists(mesh_file):
                raise FileNotFoundError(f"Mesh file {mesh_file} does not exist for cell {cell} with ds {ds}")

        self.insert1({
            **key,
            'mesh_file': mesh_file
        }, skip_duplicates=True)

    def download_batches(self, keys=None, batch_size=50, verbose=False, compress=True):
        """
        Download meshes in batches for ew=2 cells.

        Parameters
        ----------
        keys : list of dict, optional
            List of keys to download. If None, uses all unpopulated keys.
        batch_size : int, default=50
            Number of cells to download per batch.
        verbose : bool, default=False
            Whether to print progress information.
        compress : bool, default=False
            Whether to compress .obj files with gzip after saving.
        """
        # Get keys to process
        if keys is None:
            keys = ((self.key_source - self) & "ds=2").fetch('KEY')

        # Get location for ds=2
        location = os.path.join(get_data_path(ds=2), 'mesh')
        if not os.path.isdir(location):
            raise FileNotFoundError(f"Data path {location} does not exist.")

        # Process in batches
        for i in range(0, len(keys), batch_size):
            batch_keys = keys[i:i + batch_size]

            # Separate cells that need downloading from those that already exist
            cells_to_download = []
            batch_inserts = []
            key_map = {}  # Map cell_id to key

            for key in batch_keys:
                cell = (self.tab_cell & key).fetch1('cell')
                mesh_file = os.path.join(location, f"{cell}.obj")
                key_map[cell] = key

                existing = self._resolve_existing(mesh_file, compress)
                if existing is not None:
                    batch_inserts.append({**key, 'mesh_file': existing})
                else:
                    cells_to_download.append(cell)

            if verbose:
                print(
                    f"Batch {i // batch_size + 1}: {len(cells_to_download)} to download, {len(batch_inserts)} to skip")

            # Download batch
            if cells_to_download:
                try:
                    if verbose:
                        print(f"Downloading {len(cells_to_download)} cells...")

                    try:
                        mesh = self._cv.mesh.get(cells_to_download, remove_duplicate_vertices=True)
                    except (IndexError, KeyError):
                        print(f"Error fetching meshes for cells: {cells_to_download}. Skipping this batch.")
                        continue

                    for cell in cells_to_download:
                        mesh_obj = mesh[int(cell)].to_obj()
                        mesh_file = os.path.join(location, f"{cell}.obj")
                        mesh_file = self._save_mesh(mesh_obj, mesh_file, compress)

                        if verbose > 1:
                            print(f"Saved{'and compressed' if compress else ''}: {mesh_file}")

                        # Add to batch inserts
                        batch_inserts.append({**key_map[cell], 'mesh_file': mesh_file})

                except KeyboardInterrupt:
                    raise KeyboardInterrupt

            # Insert entire batch at once
            if batch_inserts:
                self.insert(batch_inserts, skip_duplicates=True, allow_direct_insert=True)
                if verbose > 1:
                    print(f"Inserted {len(batch_inserts)} records into table")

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
        location = os.path.join(get_data_path(ds=ds), 'mesh')
        if not os.path.isdir(location):
            raise FileNotFoundError(f"Data path {location} does not exist.")

        errors = []
        compressed_count = 0
        reconciled_count = 0
        rows_updated = 0

        # ---------- Phase 1: compress .obj files in parallel ----------
        obj_files = [
            os.path.join(location, fname)
            for fname in os.listdir(location)
            if fname.endswith('.obj')
        ]

        if verbose:
            print(f"Found {len(obj_files)} uncompressed .obj files in {location}")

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
        # Inline compression (equivalent to MeshTemplate._compress_existing) so
        # the worker doesn't need to import the class.
        with open(obj_file, 'rb') as f_in, gzip.open(gz_file, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(obj_file)
        return (obj_file, 'compressed', gz_file)
    except Exception as e:
        return (obj_file, 'error', e)
