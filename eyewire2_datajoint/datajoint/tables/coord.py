from abc import abstractmethod
from datetime import datetime, timezone

import datajoint as dj
import numpy as np
import skeliner as sk

from eyewire2_datajoint.utils.io import load_mesh
from eyewire2_datajoint.utils.stem_finder import find_soma_coordinate


class CellCoordTemplate(dj.Computed):
    """
    Master/part table that finds, validates, and stores soma or axon stem
    coordinate.

    Master : validated voxel coordinate + supervoxel ID + diagnostics.
    Lineage: all root IDs in the supervoxel's edit history.

    Subclass must set _cv (CloudVolume) and _client (CAVEclient), and
    implement tab_mesh / tab_skel.  Override _cell_id_field if the
    primary-key field containing the cell ID has a different name.
    """

    database = ""

    # --- subclass configuration -----------------------------------------
    _voxel_size: np.ndarray = np.array([16, 16, 40])  # nm per voxel
    _voxel_bounds: np.ndarray = np.array(  # voxel space
        [[0, 0, 0], [81919, 81919, 2064]]
    )
    _cv = None  # cloudvolume.CloudVolume instance — set in subclass
    _client = None  # CAVEclient instance — set in subclass
    _n_candidates: int = 100
    _n_candidates_per_slice : int = 5
    _axon_direction: str = 'auto'
    _z_step : int = 150
    _cell_id_field: str = 'cell'  # PK field holding the numeric cell ID

    # --------------------------------------------------------------------

    @property
    def definition(self):
        return """
        -> self.tab_mesh
        -> self.tab_skel
        ---
        seg_vox_x        : int unsigned
        seg_vox_y        : int unsigned
        seg_vox_z        : int unsigned
        super_vox_id     : varchar(18)
        n_contours       : tinyint unsigned   # contour count at chosen z (1 = clean lumen)
        candidate_rank   : tinyint unsigned   # 0-indexed rank of first passing candidate
        """

    class Lineage(dj.Part):
        definition = """
        -> master
        seg_id           : varchar(18)        # root ID (each edit creates a new one)
        ---
        seg_timestamp    : datetime           # when this root ID was created
        """
        # is_current_root  : tinyint unsigned   # 1 for the root at time of insertion

    @property
    @abstractmethod
    def tab_mesh(self):
        pass

    @property
    @abstractmethod
    def tab_skel(self):
        pass

    @property
    def key_source(self):
        try:
            return self.tab_skel.proj() * self.tab_mesh.proj()
        except (AttributeError, TypeError):
            pass

    # --- private helpers -------------------------------------------------

    @staticmethod
    def _load_skel(path, target_unit='nm'):
        skel = sk.io.load_npz(path)
        skel.convert_unit(target_unit=target_unit)
        return skel

    def _to_vox(self, coord_nm: np.ndarray) -> np.ndarray:
        vox = coord_nm / self._voxel_size
        if self._voxel_bounds is not None:
            for i in range(3):
                vox[i] = np.clip(
                    vox[i], self._voxel_bounds[0][i], self._voxel_bounds[1][i]
                )
        return vox.astype(int)

    def _lookup_supervoxel(self, vox: np.ndarray) -> int:
        sv_id = self._cv[vox[0], vox[1], vox[2]].item()
        if sv_id == 0:
            raise ValueError(f"Supervoxel ID is 0 at voxel {vox} — outside segmentation")
        return sv_id

    def _get_lineage(self, sv_id: int) -> tuple[int, list[dict]]:
        """
        Returns (current_root_id, lineage_nodes).

        Note: we fetch the lineage of the *current* root of sv_id, then check
        whether the original cell_id appears anywhere in that lineage.  This
        handles the common case where the cell has been edited since annotation
        and the original cell_id is now a historical (non-current) root.
        """
        current_root = self._client.chunkedgraph.get_root_id(sv_id)
        graph = self._client.chunkedgraph.get_lineage_graph(current_root)
        return int(current_root), graph['nodes']

    # --- main entry point ------------------------------------------------

    def make(self, key, verbose=False, axon_direction=None):
        if verbose:
            print(f"Processing cell {key[self._cell_id_field]} with key {key}")
        cell_id = str(key[self._cell_id_field])

        # 1. Load mesh and skeleton
        mesh_file = (self.tab_mesh & key).fetch1('mesh_file')
        skel_file = (self.tab_skel & key).fetch1('skel_file')
        mesh = load_mesh(mesh_file)
        skel = self._load_skel(skel_file, target_unit='nm')

        if axon_direction is None:
            axon_direction = self._axon_direction

        # 2. Generate ranked (coord_nm, n_contours) candidates
        candidates, _ = find_soma_coordinate(
            mesh=mesh,
            skel=skel,
            axon_direction=axon_direction,
            z_step=self._z_step,
            n_candidates=self._n_candidates,
            points_per_slice=self._n_candidates_per_slice,
            verbose=verbose,
        )
        if not candidates:
            raise ValueError(f"No axon stem candidates found for cell {cell_id}")

        # 3. Pre-compute voxel coords and supervoxel IDs for all candidates
        #    upfront so the structure is explicit and easy to batch later.
        resolved = []  # list of (coord_nm, n_contours, vox, sv_id)
        for coord_nm, n_contours in candidates:
            vox = self._to_vox(coord_nm)
            if verbose:
                print(f"Candidate coord (nm): {coord_nm}, voxel: {vox}, contours: {n_contours}")
            try:
                sv_id = self._lookup_supervoxel(vox)
            except Exception:
                continue  # sv lookup failed (e.g. outside volume) — skip
            resolved.append((coord_nm, n_contours, vox, sv_id))

        if not resolved:
            raise ValueError(
                f"All {len(candidates)} candidates produced invalid supervoxel IDs "
                f"for cell {cell_id}"
            )

        # 4. Validate candidates against lineage.
        #    The CAVE call is only made once per unique supervoxel; if multiple
        #    candidates share the same sv_id (same mesh region) we reuse the
        #    cached result rather than hitting the API redundantly.
        lineage_cache: dict[int, tuple[int, list[dict]]] = {}

        chosen_coord_nm = chosen_vox = chosen_sv_id = None
        chosen_rank = chosen_n_contours = None
        chosen_root = chosen_nodes = None

        for rank, (coord_nm, n_contours, vox, sv_id) in enumerate(resolved):
            if sv_id not in lineage_cache:
                try:
                    lineage_cache[sv_id] = self._get_lineage(sv_id)
                except Exception:
                    continue  # CAVE call failed — skip this candidate

            current_root, nodes = lineage_cache[sv_id]
            lineage_ids = {str(n['id']) for n in nodes}

            if cell_id in lineage_ids:
                chosen_coord_nm = coord_nm
                chosen_vox = vox
                chosen_sv_id = sv_id
                chosen_rank = rank
                chosen_n_contours = n_contours
                chosen_root = current_root
                chosen_nodes = nodes
                break

        if chosen_coord_nm is None:
            raise ValueError(
                f"All {len(resolved)} candidates failed lineage validation "
                f"for cell {cell_id}"
            )

        # 5. Build rows
        master_row = {
            **key,
            'seg_vox_x': int(chosen_vox[0]),
            'seg_vox_y': int(chosen_vox[1]),
            'seg_vox_z': int(chosen_vox[2]),
            'super_vox_id': str(chosen_sv_id),
            'n_contours': int(chosen_n_contours),
            'candidate_rank': int(chosen_rank),
        }

        lineage_rows = [
            {
                **key,
                'seg_id': str(node['id']),
                'seg_timestamp': datetime.fromtimestamp(
                    node['timestamp'], tz=timezone.utc
                ),
                # 'is_current_root': int(str(node['id']) == str(chosen_root)),
            }
            for node in chosen_nodes
        ]

        # 6. Atomic insert — if Lineage.insert fails, master row is rolled back
        self.insert1(master_row)
        self.Lineage().insert(rows=lineage_rows)
