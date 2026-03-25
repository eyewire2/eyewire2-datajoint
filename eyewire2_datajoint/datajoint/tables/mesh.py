import os
from abc import abstractmethod

import gzip
import shutil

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
        mesh_file : varchar(255)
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

    def make(self, key, verbose=False, download_missing=True):
        cell, ew = (self.tab_cell & key).fetch1('cell', 'ew')

        location = os.path.join(get_data_path(ew=ew), 'mesh')
        if not os.path.isdir(location):
            raise FileNotFoundError(f"Data path {location} does not exist.")

        mesh_file = os.path.join(location, f"{cell}.obj")

        if ew == 2:
            if os.path.exists(mesh_file):
                if verbose:
                    print(f"Skip: {mesh_file}; already exists.")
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

                with open(mesh_file, 'wb') as f:
                    f.write(mesh_obj)
            else:
                return
        else:
            if not os.path.exists(mesh_file):
                raise FileNotFoundError(f"Mesh file {mesh_file} does not exist for cell {cell} with ew {ew}")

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
            keys = ((self.key_source - self) & "ew=2").fetch('KEY')

        # Get location for ew=2
        location = os.path.join(get_data_path(ew=2), 'mesh')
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
                # Check for both compressed and uncompressed files
                mesh_file = os.path.join(location, f"{cell}.obj")
                mesh_file_gz = mesh_file + '.gz'
                key_map[cell] = key

                # Use compressed file if it exists and compress=True, otherwise use uncompressed
                if compress and os.path.exists(mesh_file_gz):
                    batch_inserts.append({
                        **key,
                        'mesh_file': mesh_file_gz
                    })
                elif os.path.exists(mesh_file):
                    batch_inserts.append({
                        **key,
                        'mesh_file': mesh_file
                    })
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
                    except IndexError:
                        print(f"Error fetching meshes for cells: {cells_to_download}. Skipping this batch.")
                        continue

                    for cell in cells_to_download:
                        mesh_obj = mesh[int(cell)].to_obj()
                        mesh_file = os.path.join(location, f"{cell}.obj")

                        # Save uncompressed file
                        with open(mesh_file, 'wb') as f:
                            f.write(mesh_obj)

                        # Compress if requested
                        if compress:
                            mesh_file_gz = mesh_file + '.gz'
                            with open(mesh_file, 'rb') as f_in:
                                with gzip.open(mesh_file_gz, 'wb') as f_out:
                                    shutil.copyfileobj(f_in, f_out)

                            # Remove uncompressed file and update path
                            os.remove(mesh_file)
                            mesh_file = mesh_file_gz

                            if verbose > 1:
                                print(f"Saved and compressed: {mesh_file}")
                        elif verbose > 1:
                            print(f"Saved: {mesh_file}")

                        # Add to batch inserts
                        batch_inserts.append({
                            **key_map[cell],
                            'mesh_file': mesh_file
                        })

                except KeyboardInterrupt:
                    raise KeyboardInterrupt

            # Insert entire batch at once
            if batch_inserts:
                self.insert(batch_inserts, skip_duplicates=True, allow_direct_insert=True)
                if verbose > 1:
                    print(f"Inserted {len(batch_inserts)} records into table")