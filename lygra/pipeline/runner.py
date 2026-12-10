# Copyright (c) Zhao-Heng Yin
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reusable entry points for the Lightning Grasp pipeline.

The pipeline is split into three stages so interactive front-ends can cache the
expensive ones:

    robot_ctx  = prepare_robot("allegro")                    # contact field build (slow, cache per hand)
    object_ctx = prepare_object(mesh_path, n_sample_point)   # point sampling (cache per object)
    result     = run_grasp_synthesis(robot_ctx, object_ctx)  # inference
"""

from dataclasses import dataclass
from typing import Any, Dict

import torch

from lygra.robot import build_robot
from lygra.contact_set import get_link_dependency_matrix
from lygra.kinematics import build_kinematics_tree
from lygra.mesh import get_urdf_mesh_decomposed, get_urdf_mesh_for_projection
from lygra.mesh_analyzer import get_support_point_mask
from lygra.utils.geom_utils import MeshObject
from lygra.memory import IKGPUBufferPool

from lygra.pipeline.module.object_placement import sample_object_pose, get_object_pose_sampling_args
from lygra.pipeline.module.contact_query import batch_object_all_contact_fields_interaction
from lygra.pipeline.module.contact_collection import sample_pose_and_contact_from_interaction
from lygra.pipeline.module.contact_optimization import search_contact_point
from lygra.pipeline.module.kinematics import batch_ik, batch_contact_adjustment
from lygra.pipeline.module.postprocess import batch_assign_free_finger_and_filter


RESULT_KEYS = (
    "q", "q_mask", "object_pose", "target_pos", "target_normal",
    "contact_pos", "contact_normal", "contact_link_id",
)


@dataclass
class RobotContext:
    name: str
    robot: Any
    tree: Any
    mesh_data_for_ik: Dict
    decomposed_static_mesh_data: Dict
    decomposed_mesh_data: Dict
    self_collision_link_pairs: torch.Tensor
    contact_field: Any
    contact_parent_ids: torch.Tensor
    dependency_matrix: torch.Tensor
    accel_structure: Any


@dataclass
class ObjectContext:
    mesh_path: str
    object: MeshObject
    points_all: torch.Tensor      # all sampled surface points  [N, 3]
    normals_all: torch.Tensor     # outward normals             [N, 3]
    points: torch.Tensor          # support-filtered points (candidate grasp points)
    normals: torch.Tensor
    zo_lr: float


def prepare_robot(robot_name, cf_accel='lbvhs2'):
    print(f"[prepare] Loading robot '{robot_name}'")
    robot = build_robot(robot_name)

    # Robot Structure.
    tree = build_kinematics_tree(
        urdf_path=robot.urdf_path,
        active_joint_names=robot.get_active_joints()
    )

    # Robot Mesh Data
    mesh_data_for_ik = get_urdf_mesh_for_projection(
        urdf_path=robot.urdf_path,
        tree=tree,
        config=robot.get_contact_field_config(),
        mesh_scale=robot.get_mesh_scale()
    )

    decomposed_static_mesh_data = get_urdf_mesh_decomposed(
        urdf_path=robot.urdf_path,
        tree=tree,
        override_link_names=robot.get_static_links(),
        mesh_scale=robot.get_mesh_scale()
    )

    decomposed_mesh_data = get_urdf_mesh_decomposed(
        urdf_path=robot.urdf_path,
        tree=tree,
        mesh_scale=robot.get_mesh_scale()
    )

    # Robot Collision & Kinematics Metadata
    self_collision_link_pairs = tree.get_self_collision_check_link_pairs(
        link_body_id=decomposed_mesh_data['link_body_id'],
        whitelist_link=[],
        whitelist_pairs=robot.get_white_list_pairs()
    )
    self_collision_link_pairs = torch.from_numpy(self_collision_link_pairs).cuda().int()

    print(f"[prepare] Building contact field for '{robot_name}'")
    contact_field = robot.get_contact_field()
    dependency_sets = tree.get_dependency_sets([robot.get_base_link()])

    contact_parent_links = contact_field.get_all_parent_link_names()
    contact_parent_ids = [tree.get_link_id(link) for link in contact_parent_links]
    contact_parent_ids = torch.tensor(contact_parent_ids).cuda()

    dependency_matrix = get_link_dependency_matrix(contact_field, dependency_sets)
    dependency_matrix = dependency_matrix.cuda()

    # Contact Field Acceleration Data Structure (LBVH-S2Bundle)
    print(f"[prepare] Building contact field acceleration structure ({cf_accel})")
    accel_structure = contact_field.generate_acceleration_structure(method=cf_accel)

    return RobotContext(
        name=robot_name,
        robot=robot,
        tree=tree,
        mesh_data_for_ik=mesh_data_for_ik,
        decomposed_static_mesh_data=decomposed_static_mesh_data,
        decomposed_mesh_data=decomposed_mesh_data,
        self_collision_link_pairs=self_collision_link_pairs,
        contact_field=contact_field,
        contact_parent_ids=contact_parent_ids,
        dependency_matrix=dependency_matrix,
        accel_structure=accel_structure,
    )


def prepare_object(mesh_path, n_sample_point=2048, zo_lr_sigma=5.0):
    print(f"[prepare] Loading object '{mesh_path}' ({n_sample_point} surface samples)")
    object = MeshObject(mesh_path)
    object_area = object.get_area()
    zo_lr = ((object_area / n_sample_point) ** 0.5) * zo_lr_sigma
    points, normals = object.sample_point_and_normal(count=n_sample_point)
    points_all = torch.from_numpy(points).cuda().float()
    normals_all = torch.from_numpy(normals).cuda().float()

    # Filtering
    support_point_mask = get_support_point_mask(points_all, normals_all, [0.01])[0]
    points = points_all[torch.where(support_point_mask)]            # good grasp point.
    normals = normals_all[torch.where(support_point_mask)]          # good_grasp_point.
    print(f"[prepare] {len(points)}/{n_sample_point} points kept as candidate grasp points")

    return ObjectContext(
        mesh_path=mesh_path,
        object=object,
        points_all=points_all,
        normals_all=normals_all,
        points=points,
        normals=normals,
        zo_lr=zo_lr,
    )


def _empty_result(tree, n_contact, device='cuda'):
    n_dof = tree.n_actuated_dof()
    return {
        "q": torch.zeros(0, n_dof, device=device),
        "q_mask": torch.zeros(0, n_dof, device=device),
        "object_pose": torch.zeros(0, 4, 4, device=device),
        "target_pos": torch.zeros(0, n_contact, 3, device=device),
        "target_normal": torch.zeros(0, n_contact, 3, device=device),
        "contact_pos": torch.zeros(0, n_contact, 3, device=device),
        "contact_normal": torch.zeros(0, n_contact, 3, device=device),
        "contact_link_id": torch.zeros(0, n_contact, dtype=torch.long, device=device),
    }


def run_grasp_synthesis(
    robot_ctx,
    object_ctx,
    batch_size_outer=128,
    batch_size_inner=128,
    n_contact=3,
    ik_finetune_iter=5,
    object_pose_sampling_strategy='canonical',
):
    """Run one forward pass of the pipeline.

    Returns:
        result dict with keys RESULT_KEYS (+ "mesh_buffer"). All poses / positions
        are expressed in the hand (base) frame. "object_pose" maps object mesh
        coordinates into the hand frame.
    """
    robot = robot_ctx.robot
    tree = robot_ctx.tree
    contact_field = robot_ctx.contact_field
    points, normals = object_ctx.points, object_ctx.normals

    # IK GPU buffer.
    gpu_memory_pool = IKGPUBufferPool(
        n_dof=tree.n_dof(),
        n_link=tree.n_link(),
        n_actuated_dof=tree.n_actuated_dof(),
        max_batch=min([batch_size_outer * batch_size_inner, 65536]),
        retry=10
    )

    # ---------------
    # Inference Stage
    # ---------------
    print("Launch Inference")
    with torch.no_grad():
        # Object Placement
        # Note: We put extra contact points in condition.
        # condition: [B, 1, 3] contact pos/normal, [B, 1] mask
        object_poses, condition = sample_object_pose(
            n=batch_size_outer,
            points=points,
            normals=normals,
            contact_field=contact_field,
            tree=tree,
            mesh_data=robot_ctx.decomposed_static_mesh_data,
            sampling_args=get_object_pose_sampling_args(object_pose_sampling_strategy, robot)
        )
        print(f"[stage] Sampled {len(object_poses)} collision-free object poses")

        # Contact Field BVH Traversal
        interaction_matrix_hand_point_idx = batch_object_all_contact_fields_interaction(
            object_pos=points,
            object_normal=normals,
            object_pose=object_poses,
            accel_structure=robot_ctx.accel_structure
        )

        interaction_matrix = (interaction_matrix_hand_point_idx >= 0).int()
        link_interaction_matrix = contact_field.reduce_link_interaction(interaction_matrix)

        # Get Contact Domain
        contact_domain_pos, contact_domain_normal, contact_domain_point_idx, \
        object_poses, contact_link_ids, condition, valid_outer_idx = \
        sample_pose_and_contact_from_interaction(
            n_contact=n_contact,
            interaction_matrix=link_interaction_matrix,
            dependency_matrix=robot_ctx.dependency_matrix,
            object_points=points,
            object_normals=normals,
            object_poses=object_poses,
            condition=condition
        )
        print(f"[stage] {len(object_poses)} object poses have a feasible contact domain")

        # Search Contact Points in Contact Domain
        target_contact_pos, target_contact_normal, target_contact_point_idx, \
        object_poses, target_contact_link_ids, target_batch_outer_ids = \
        search_contact_point(
            contact_domain_pos=contact_domain_pos,
            contact_domain_normal=contact_domain_normal,
            contact_domain_point_idx=contact_domain_point_idx,
            object_poses=object_poses,
            contact_ids=contact_link_ids,
            batch_size=batch_size_inner,
            return_hand_frame=True,
            condition=condition,
            zo_lr=object_ctx.zo_lr
        )
        print(f"[stage] {len(target_contact_pos)} contact sets pass the wrench score threshold")

        if len(target_contact_pos) == 0:
            print("Number of Solutions:", 0)
            return _empty_result(tree, n_contact)

        contact_ids, local_contact_ids = contact_field.sample_contact_ids(
            interaction_matrix=interaction_matrix[valid_outer_idx],
            interaction_matrix_hand_point_idx=interaction_matrix_hand_point_idx[valid_outer_idx],
            target_batch_outer_ids=target_batch_outer_ids,
            target_contact_link_ids=target_contact_link_ids,
            target_contact_point_idx=target_contact_point_idx
        )

        contact_pos_in_linkf, contact_normal_in_linkf = contact_field.sample_contact_geometry(contact_ids, local_contact_ids)

        # Kinematics Optimization (I)
        # Coarse IK. Might not align well.
        result = batch_ik(
            tree=tree,
            contact_ids=contact_ids,
            contact_parent_ids=robot_ctx.contact_parent_ids,
            contact_pos_in_linkf=contact_pos_in_linkf.float(),
            contact_normal_in_linkf=contact_normal_in_linkf.float(),
            target_contact_pos=target_contact_pos.float(),
            target_contact_normal=target_contact_normal.float(),
            object_pose=object_poses.float(),
            gpu_memory_pool=gpu_memory_pool
        )
        print(f"[stage] Coarse IK converged for {len(result['q'])} candidates")

        if len(result["q"]) == 0:
            print("Number of Solutions:", 0)
            return _empty_result(tree, n_contact)

        # Kinematics Optimization (II)
        # Finegrained Finger Pose by Iterative Projection + IK Adjustment.
        result = batch_contact_adjustment(
            tree=tree,
            mesh=robot_ctx.mesh_data_for_ik,
            q_init=result["q"],
            q_mask=result["q_mask"],
            contact_ids=contact_ids,
            contact_link_ids=result["contact_link_id"],
            contact_pos_in_linkf=result["contact_pos"],
            contact_normal_in_linkf=result["contact_normal"],
            target_contact_pos=result["target_pos"],
            target_contact_normal=result["target_normal"],
            object_pose=result["object_pose"],
            n_iter=ik_finetune_iter,
            gpu_memory_pool=gpu_memory_pool,
            ret_mesh_buffer=True
        )
        print(f"[stage] {len(result['q'])} candidates within contact tolerance after finetuning")

        # Postprocessing:
        # Search Free Finger Configuration & Remove Invalid Results (collision).
        # Hand-to-hand  -- AABB broad phase + GJK narrow phase
        # Hand-to-point -- AABB broad phase + halfplane-test narrow phase
        result = batch_assign_free_finger_and_filter(
            tree=tree,
            result=result,
            object_point=object_ctx.points_all,
            self_collision_link_pairs=robot_ctx.self_collision_link_pairs,
            decomposed_mesh_data=robot_ctx.decomposed_mesh_data
        )

    print("Number of Solutions:", len(result['q']))
    return result
