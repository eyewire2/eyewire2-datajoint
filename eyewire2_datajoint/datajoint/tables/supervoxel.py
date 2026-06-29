from abc import abstractmethod
from datetime import datetime, timezone

import datajoint as dj
import numpy as np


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
    _cv = None  # cloudvolume.CloudVolume instance — set in subclass
    # --------------------------------------------------------------------

    @property
    def definition(self):
        return """
        super_vox_id     : bigint unsigned  # Neuroglancer supervoxel ID
        ---
        seg_vox_x = NULL : int64 # Optional coordinate of the voxel used to look up this supervoxel ID
        seg_vox_y = NULL : int64
        seg_vox_z = NULL : int64
        """

    def insert_from_coord(
            self,
            vox,
            suppress_errors: bool = False,
            skip_duplicates: bool = False,
            verbose: bool = False,
    ):
        try:
            vox = np.asarray(vox).astype(int)
            if vox.shape != (3,):
                raise ValueError(
                    f"vox must be a length-3 coordinate, got shape {vox.shape}"
                )

            # Check for coordinate-based duplicate before the expensive CV lookup.
            # Note: multiple supervoxel IDs could theoretically share the same coord
            # (if rows were inserted via different paths), so we use len() rather
            # than assuming a unique index on coords.
            coord_exists = len(
                self & {
                    'seg_vox_x': int(vox[0]),
                    'seg_vox_y': int(vox[1]),
                    'seg_vox_z': int(vox[2]),
                }
            ) > 0

            if coord_exists:
                if skip_duplicates:
                    if verbose:
                        print(f"[insert_from_coord] skipping duplicate coord {vox.tolist()}")
                    return None
                raise dj.errors.DuplicateError(
                    f"Row with coord {vox.tolist()} already exists."
                )

            sv_id = self._cv[vox[0], vox[1], vox[2]].item()
            if sv_id == 0:
                raise ValueError(
                    f"Supervoxel ID is 0 at voxel {vox.tolist()} — "
                    f"outside segmentation"
                )

            row = {
                'super_vox_id': int(sv_id),
                'seg_vox_x': int(vox[0]),
                'seg_vox_y': int(vox[1]),
                'seg_vox_z': int(vox[2]),
            }
            if verbose:
                print(f"[insert_from_coord] {row}")

            self.insert1(row, skip_duplicates=skip_duplicates)
            return row

        except Exception as e:
            if suppress_errors:
                print(f"[insert_from_coord] failed for vox {vox}: {e}")
                return None
            raise

    def sync_from_spreadsheet(self, spreadsheet_row_tab,
                              voxel_size_nm=(16, 16, 40), remove_stale=False):
        """
        Insert supervoxel lookup coordinates from SpreadsheetRow soma and nucleus annotations.

        Fetches stored µm coordinates, converts back to voxels, and calls
        insert_from_coord() for each coordinate not already in the table.

        Args:
            spreadsheet_row_tab: SpreadsheetRow table instance (may be pre-restricted).
            voxel_size_nm: (x, y, z) voxel sizes in nm; used for µm → voxel conversion.
            remove_stale: If True, delete rows whose coords are no longer in the
                spreadsheet (cascades to SupervoxelLineage — use with care).
        """
        import warnings

        def _um_to_vox(um_x, um_y, um_z):
            return (
                round(um_x * 1000 / voxel_size_nm[0]),
                round(um_y * 1000 / voxel_size_nm[1]),
                round(um_z * 1000 / voxel_size_nm[2]),
            )

        target_coords = set()

        soma = spreadsheet_row_tab.fetch(
            'soma_annot_x_um', 'soma_annot_y_um', 'soma_annot_z_um', as_dict=True
        )
        for row in soma:
            if row['soma_annot_x_um'] is not None:
                target_coords.add(_um_to_vox(
                    row['soma_annot_x_um'], row['soma_annot_y_um'], row['soma_annot_z_um']
                ))

        nuc = spreadsheet_row_tab.fetch(
            'nuc_annot_x_um', 'nuc_annot_y_um', 'nuc_annot_z_um', as_dict=True
        )
        for row in nuc:
            if row['nuc_annot_x_um'] is not None:
                target_coords.add(_um_to_vox(
                    row['nuc_annot_x_um'], row['nuc_annot_y_um'], row['nuc_annot_z_um']
                ))

        existing_coords = set(zip(*[
            self.fetch('seg_vox_x').tolist(),
            self.fetch('seg_vox_y').tolist(),
            self.fetch('seg_vox_z').tolist(),
        ])) if len(self) > 0 else set()

        new_coords = target_coords - existing_coords
        print(f"[sync_from_spreadsheet] {len(new_coords)} new coords to insert "
              f"(total target={len(target_coords)}, existing={len(existing_coords)})")

        n_inserted = 0
        for coord in new_coords:
            result = self.insert_from_coord(coord, skip_duplicates=True, suppress_errors=True)
            if result is not None:
                n_inserted += 1

        print(f"[sync_from_spreadsheet] inserted {n_inserted} supervoxels")

        if remove_stale:
            stale_coords = existing_coords - target_coords
            if stale_coords:
                warnings.warn(
                    f"[sync_from_spreadsheet] remove_stale=True: deleting {len(stale_coords)} "
                    f"stale coord(s) — this cascades to SupervoxelLineage."
                )
                _safemode = dj.config.get('safemode', True)
                dj.config['safemode'] = False
                try:
                    for x, y, z in stale_coords:
                        (self & {'seg_vox_x': x, 'seg_vox_y': y, 'seg_vox_z': z}).delete()
                finally:
                    dj.config['safemode'] = _safemode
                print(f"[sync_from_spreadsheet] deleted {len(stale_coords)} stale coord(s)")


class SupervoxelLineageTemplate(dj.Computed):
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
    _client = None  # CAVEclient instance — set in subclass
    # --------------------------------------------------------------------

    @property
    def definition(self):
        return """
        -> self.tab_sv
        ---
        current_root     : bigint unsigned     # root ID at time of last fetch
        fetched_at       : datetime           # UTC time of last successful fetch
        n_nodes          : smallint unsigned  # number of nodes in lineage at last fetch
        """

    class Lineage(dj.Part):
        definition = """
        -> master
        seg_id           : bigint unsigned     # root ID (each edit creates a new one)
        ---
        seg_timestamp    : datetime           # when this root ID was created
        """

    @property
    @abstractmethod
    def tab_sv(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_sv.proj()
        except (AttributeError, TypeError):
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

    @staticmethod
    def _node_to_row(key: dict, node: dict) -> dict:
        return {
            **key,
            'seg_id': int(node['id']),
            'seg_timestamp': datetime.fromtimestamp(
                node['timestamp'], tz=timezone.utc
            ),
        }

    # --- main entry point ------------------------------------------------

    def make(self, key, verbose=False):
        if verbose:
            print(f"Fetching lineage for supervoxel {key['super_vox_id']}")

        sv_id = key['super_vox_id']
        current_root, nodes = self._fetch_lineage(sv_id)

        master_row = {
            **key,
            'current_root': current_root,
            'fetched_at': datetime.now(tz=timezone.utc),
            'n_nodes': len(nodes),
        }
        lineage_rows = [self._node_to_row(key, node) for node in nodes]

        self.insert1(master_row)
        self.Lineage().insert(rows=lineage_rows)

    # --- update path -----------------------------------------------------

    def update_lineage(self, restriction=None, verbose=0, display_progress=True):
        """
        Re-query CAVE for every row in `self & restriction` (default: all
        rows) and append any new lineage nodes. Master diagnostics
        (`current_root`, `fetched_at`, `n_nodes`) are refreshed for every
        successfully fetched key, regardless of whether new nodes were found.
    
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
        restriction : DataJoint restriction, optional
            Restrict which rows to refresh. Defaults to all rows.
        verbose : int, default 0
            0 — only the final summary and errors.
            1 — also print one line per key where new nodes were added.
            2 — also print one line per key with no changes.
        """
        target = self if restriction is None else (self & restriction)
        keys = target.fetch('KEY')
    
        print(f"[update_lineage] starting refresh for {len(keys)} key(s)")
        if restriction is not None:
            print(f"[update_lineage] restriction: {restriction}")
    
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
    
            new_ids = fresh_ids - stored_ids
            new_rows = [
                self._node_to_row(key, node)
                for node in nodes
                if int(node['id']) in new_ids
            ]
    
            # Atomic per key: insert any new part rows + refresh master diagnostics.
            # We always refresh `fetched_at` so users can tell when a row was last
            # confirmed against CAVE, even if nothing changed.
            with self.connection.transaction:
                if new_rows:
                    self.Lineage().insert(rows=new_rows)
                self.update1({
                    **key,
                    'current_root': current_root,
                    'fetched_at': datetime.now(tz=timezone.utc),
                    'n_nodes': len(fresh_ids),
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