import numpy as np
import skeliner as sk
import trimesh
from cloudvolume import CloudVolume
from morphopy.computation.feature_presentation import compute_morphometric_statistics
from skeliner import Skeleton

from eyewire2_datajoint.datajoint.tables.convex_hull import compute_convex_hull_features
from eyewire2_datajoint.utils import skel_to_morphopy
from eyewire2_datajoint.utils.finalize_skeleton import finalize_skel
from eyewire2_datajoint.utils.postprocess import detect_axon

SKEL_KWS_RAW = dict(
    detect_soma=False,
    collapse_soma=False,
    bridge_gaps=False,
    prune_tiny_neurites=False,
    prune_drop_single_node_branches=False,
    soma_init_guess_axis="z",
    soma_init_guess_mode="max",
)

MORPHO_DISTS = {
    'branch_order': np.arange(0.5, 200.5 + 0.1, 10),
    'strahler_order': np.arange(0.5, 20.5 + 0.1, 1),
    'branch_angle': np.arange(0, 180 + 0.1, 10),
    'path_angle': np.arange(0, 180 + 0.1, 10),
    'root_angle': np.arange(0, 180 + 0.1, 10),
    'thickness': np.arange(0, 3 + 0.1, 0.1),
    'segment_length': 10. ** np.arange(-1, 3 + 0.1, 0.5),
    'path_length': 10. ** np.arange(-1, 3 + 0.1, 0.5),
    'radial_dist': 10. ** np.arange(-1, 3 + 0.1, 0.5),
    'sholl': 10 ** np.arange(0.1, 3 + 0.1, 0.2),
}

def process_cell(
        cell: str | trimesh.Trimesh,
        cv: CloudVolume,
        global_map: dict,
        *,
        cellclass: str | None = None,
        always_detect_axon : bool = True,
        soma_seed_point_nm: tuple[float, float, float] | None = None,
        skel_kws_raw: dict | None = None,
        verbose: bool = False
) -> tuple[Skeleton, dict, dict, dict]:
    """Process a cell's skeleton by finalizing it with various stages.
    """

    if skel_kws_raw is None:
        skel_kws_raw = SKEL_KWS_RAW.copy()

    # Mesh
    if isinstance(cell, trimesh.Trimesh):
        mesh = cell
    else:
        mesh = cv.mesh.get(cell, remove_duplicate_vertices=True)
        mesh = mesh[int(cell)].to_obj()

    # Skel
    skel_raw = sk.skeletonize(
        mesh,
        unit="nm",
        verbose=verbose,
        soma_seed_point=soma_seed_point_nm,
        postprocess=False,
        **skel_kws_raw
    )

    # Skel Final
    skel, modification_info = finalize_skel(
        skel=skel_raw,
        mesh=mesh,
        set_ntypes=True,
        ais_xyz_um=None,
        global_map=global_map,
        cellclass=cellclass,
        verbose=verbose,
        run_stage_soma=True,
        run_stage_warp=True,
        run_stage_class=True,
        run_stage_radii=False,
    )

    if always_detect_axon and (cellclass != 'RGC'):
        detect_axon(skel=skel, ais_xyz_um=None, verbose=verbose)

    # Morphopy - Start
    skel_root_ntype = skel.ntype[0]
    skel.ntype[0] = 1  # Set root to soma
    morph = skel_to_morphopy(skel=skel, soma_center=True)
    skel.ntype[0] = skel_root_ntype  # Restore original ntype
    dend_tree = morph.get_dendritic_tree()
    dend_tree_minor = dend_tree.get_topological_minor()

    ## MorphoPy statistics
    if len(morph.get_dendrite_nodes()) < 20:
        morpho_stats = None
    else:
        morpho_stats = dict(compute_morphometric_statistics(morph).iloc[0])

    ## Morphopy distributions + sholl
    if len(morph.get_dendrite_nodes()) < 20:
        morph_dists = None
    else:
        morph_dists = dict()
        for stat, bins in MORPHO_DISTS.items():
            if stat == 'sholl':
                dist, radii = dend_tree.get_sholl_intersection_profile(
                    proj='xy', steps=None, centroid='soma', radii=bins)
                morph_dists[stat] = {'dist': dist, 'radii': bins}
            else:
                tree_compute = dend_tree_minor if stat in [
                    'branch_order', 'strahler_order', 'root_angle'] else dend_tree
                dist, edges = tree_compute.get_histogram(stat, bins=bins)
                morph_dists[stat] = {'dist': dist, 'edges': edges}
    # Morphopy - End

    # Convex hull
    dend_mask = (skel.ntype == 3) | (skel.ntype == 4)
    dend_nodes = skel.nodes[dend_mask, :2]
    if dend_nodes.shape[0] < 3:  # Need at least 3 points to compute a convex hull
        hull_stats = None
    else:
        hull_stats = compute_convex_hull_features(dend_nodes)

    return skel, morpho_stats, morph_dists, hull_stats
