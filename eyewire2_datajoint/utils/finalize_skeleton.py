import numpy as np
import trimesh
from skeliner import Skeleton

from eyewire2_datajoint.utils.postprocess import detect_soma_and_connect_skeleton, warp_skeleton, \
    reroot_cellclass_based, postprocess_axon


def finalize_skel(
        skel: Skeleton,
        mesh: trimesh.Trimesh,
        *,
        global_map: dict,
        soma_seed_point_nm: np.ndarray | None = None,
        vanishing_point_xy: np.ndarray | None = None,
        drop_proximal_um: float = 150.0,
        max_angle_deg: float = 45.0,
        max_meanz_axon: float = -15,
        max_ais_dist_um: float | None = None,
        max_subtree_eval_um: float = 250.0,
        run_stage_soma: bool = True,
        run_stage_warp: bool = True,
        run_stage_reroot: bool = True,
        run_stage_axon: bool = True,
        verbose: bool = False,
) -> tuple[Skeleton, dict]:
    post_info = {}

    if run_stage_soma:
        if verbose:
            print("[finalize_skel] Finalizing skeleton - detect_soma_and_connect_skeleton...")

        skel.convert_unit(target_unit='nm')
        skel, post_info_soma = detect_soma_and_connect_skeleton(
            skel=skel,
            mesh=mesh,
            soma_seed_point=soma_seed_point_nm,
            verbose=verbose,
        )
        post_info['soma'] = post_info_soma

    if run_stage_warp:
        if verbose:
            print("[finalize_skel] Finalizing skeleton - warp_skeleton...")

        skel.convert_unit(target_unit='um')
        skel, post_info_warp = warp_skeleton(
            skel=skel,
            surface_mapping=global_map,
            verbose=verbose,
        )
        post_info['warp'] = post_info_warp

    if run_stage_reroot:
        assert run_stage_warp, "Rerooting requires warped skeleton."
        if verbose:
            print("[finalize_skel] Finalizing skeleton - rerooting based on soma presence...")
        skel.convert_unit(target_unit='um')
        skel = reroot_cellclass_based(skel, cellclass=None)

    if run_stage_axon:
        if verbose:
            print("[finalize_skel] Finalizing skeleton - postprocess_axon...")
        skel.convert_unit(target_unit='um')
        skel, post_info_axon = postprocess_axon(
            skel=skel,
            ais_xyz_um=None,
            vanishing_point_xy=vanishing_point_xy,
            drop_proximal_um=drop_proximal_um,
            max_angle_deg=max_angle_deg,
            max_meanz_axon=max_meanz_axon,
            max_ais_dist_um=max_ais_dist_um,
            max_subtree_eval_um=max_subtree_eval_um,
            verbose=verbose,
        )
        post_info['class'] = post_info_axon

    skel.convert_unit(target_unit='um')
    return skel, post_info
