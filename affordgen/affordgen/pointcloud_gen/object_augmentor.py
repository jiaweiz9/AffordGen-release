import os
from typing import Literal, Union, cast
from concurrent.futures import ThreadPoolExecutor

import csv
import trimesh
import numpy as np
import zarr
import torch
import fpsample
from tqdm import tqdm
from termcolor import cprint

from ..utils.transforms import local_quat_to_world_quat, replay_trajectory_w_aligned_function_vector, to_new_poses, local_quat_to_world_quat_seq
from ..utils.transforms import quat_to_rpy_local, rpy_local_to_quat
from ..utils.misc import load_keypoints, load_keypoints_from_txt, make_random_pose
from ..common.planner.mplib_planner import MPLibPlanner
from ..common.renderer.parallel_renderer import ParallelRenderer
from ..common.config import SourceDemoConfig, NewDemoConfig
from ..pointcloud_gen.demo_parser import DemoParserResult
from ..utils.pcd_vis_o3d import run_pcd_vis_window

def dump_ik_failed_info(mesh_path, cur_init_pose):
    import json
    ik_failed_info = {
        "mesh_path": mesh_path,
        "init_pose": cur_init_pose.tolist(),
    }
    with open("ik_failed_info.json", "w") as f:
        json.dump(ik_failed_info, f)


def dump_ik_failed_info_two(mesh_path, cur_init_pose_l, cur_init_pose_r):
    import json
    ik_failed_info = {
        "mesh_path": mesh_path,
        "init_pose_l": cur_init_pose_l.tolist(),
        "init_pose_r": cur_init_pose_r.tolist(),
    }
    with open("ik_failed_info_two.json", "w") as f:
        json.dump(ik_failed_info, f)


def combine_paths(*path_dicts):
    full_path = np.concatenate([path_dict["ee_poses"] for path_dict in path_dicts], axis=0)
    full_qpos = np.concatenate([path_dict["position"] for path_dict in path_dicts], axis=0)
    return full_path, full_qpos


def compose_pointcloud_with_background(pointcloud_wo_bg, pointcloud_w_bg, bg_mask,  src_grasp_split, new_grasp_split, src_skill_split, new_skill_split):
    """Compose the simulated robot/object point cloud with the real static point cloud"""
    assert pointcloud_wo_bg.ndim == 3 and pointcloud_wo_bg.shape[2] == 6, "Simulated point cloud must be of shape (T, N, 6)"
    assert pointcloud_w_bg.ndim == 3 and pointcloud_w_bg.shape[2] == 6, "Background point cloud must be of shape (T, N, 6)"

    composed_pointcloud = np.zeros((pointcloud_wo_bg.shape[0], pointcloud_w_bg.shape[1], 6), dtype=np.float32)
    src_grasp_start_frame, src_grasp_end_frame = src_grasp_split
    new_grasp_start_frame, new_grasp_end_frame = new_grasp_split
    src_skill_start_frame, src_skill_end_frame = src_skill_split
    new_skill_start_frame, new_skill_end_frame = new_skill_split

    for step, pcd in enumerate(pointcloud_wo_bg):
        if step < new_grasp_start_frame:
            src_step = np.random.choice(src_grasp_start_frame)
        elif step >= new_grasp_start_frame and step < new_grasp_end_frame:
            src_step = src_grasp_start_frame + step - new_grasp_start_frame
        elif step >= new_grasp_end_frame and step < new_skill_start_frame:
            src_step = np.random.choice(np.arange(src_grasp_end_frame, src_skill_start_frame))
        elif step >= new_skill_start_frame and step < new_skill_end_frame:
            src_step = src_skill_start_frame + step - new_skill_start_frame
        else: # release time
            src_step = np.random.choice(np.arange(src_skill_end_frame, len(pointcloud_w_bg)))
        composed_pointcloud[step] = pointcloud_w_bg[src_step]
        sampled_indices = fpsample.fps_npdu_kdtree_sampling(
            pcd[:, :3], np.sum(~bg_mask[src_step])
        )
        composed_pointcloud[step][~bg_mask[src_step][..., 0]] = pcd[sampled_indices] 
    return composed_pointcloud

def compose_pointcloud_with_background_two_actor(pointcloud_wo_bg, pointcloud_w_bg, bg_mask,  src_grasp_split, new_grasp_split, src_skill_split, new_skill_split, src_release_time=None, new_release_time=None):
    """Compose the simulated robot/object point cloud with the real static point cloud"""
    assert pointcloud_wo_bg.ndim == 3 and pointcloud_wo_bg.shape[2] == 6, "Simulated point cloud must be of shape (T1, N, 6)"
    assert pointcloud_w_bg.ndim == 3 and pointcloud_w_bg.shape[2] == 6, "Background point cloud must be of shape (T2, N, 6)"
    assert len(src_grasp_split) == 2 and len(new_grasp_split) == 2 and len(src_skill_split) == 2 and len(new_skill_split) == 2, "src_grasp_split, new_grasp_split, src_skill_split, new_skill_split must be of length 2 for two actors"

    composed_pointcloud = np.zeros((pointcloud_wo_bg.shape[0], pointcloud_w_bg.shape[1], 6), dtype=np.float32)
    src_grasp_start_frame_l, src_grasp_end_frame_l = src_grasp_split[0]
    src_grasp_start_frame_r, src_grasp_end_frame_r = src_grasp_split[1]
    new_grasp_start_frame_l, new_grasp_end_frame_l = new_grasp_split[0]
    new_grasp_start_frame_r, new_grasp_end_frame_r = new_grasp_split[1]
    src_skill_start_frame_l, src_skill_end_frame_l = src_skill_split[0]
    src_skill_start_frame_r, src_skill_end_frame_r = src_skill_split[1]
    new_skill_start_frame_l, new_skill_end_frame_l = new_skill_split[0]
    new_skill_start_frame_r, new_skill_end_frame_r = new_skill_split[1]
    # src_release_time_l, src_release_time_r = src_release_time
    # new_release_time_l, new_release_time_r = new_release_time

    for step, pcd in enumerate(pointcloud_wo_bg):
        if step < new_grasp_start_frame_l: # pregrasp left trajectory
            src_step = np.random.choice(src_grasp_start_frame_l)

        elif step >= new_grasp_start_frame_l and step < new_grasp_end_frame_l: # **replay** grasp left trajectory
            src_step = src_grasp_start_frame_l + step - new_grasp_start_frame_l

        elif step >= new_grasp_end_frame_l and step < new_skill_start_frame_l: # grasp to skill trajectory left
            src_step = np.random.choice(np.arange(src_grasp_end_frame_l, src_skill_start_frame_l))

        elif step >= new_skill_start_frame_l and step < new_skill_end_frame_l: # **replay** skill trajectory left
            src_step = src_skill_start_frame_l + step - new_skill_start_frame_l

        elif step >= new_skill_end_frame_l and step < new_grasp_start_frame_r: # skill end to grasp right trajectory
            src_step = np.random.choice(np.arange(src_skill_end_frame_l, src_grasp_start_frame_r))

        elif step >= new_grasp_start_frame_r and step < new_grasp_end_frame_r: # **replay** grasp right trajectory
            src_step = src_grasp_start_frame_r + step - new_grasp_start_frame_r

        elif step >= new_grasp_end_frame_r and step < new_skill_start_frame_r: # grasp to skill right trajectory
            src_step = np.random.choice(np.arange(src_grasp_end_frame_r, src_skill_start_frame_r))

        elif step >= new_skill_start_frame_r and step < new_skill_end_frame_r: # **replay** skill trajectory right
            src_step = src_skill_start_frame_r + step - new_skill_start_frame_r

        else: # skill end to end trajectory
            src_step = np.random.choice(np.arange(src_skill_end_frame_r, len(pointcloud_w_bg)))

        composed_pointcloud[step] = pointcloud_w_bg[src_step]
        sampled_indices = fpsample.fps_npdu_kdtree_sampling(
            pcd[:, :3], np.sum(~bg_mask[src_step])
        )
        composed_pointcloud[step][~bg_mask[src_step][..., 0]] = pcd[sampled_indices] 
    return composed_pointcloud


def save_episodes(generated_episodes, save_root, save_poses=False):
    os.makedirs(save_root, exist_ok=True)
    cprint(f"Saving data to {save_root}", "green")
    save_dir = os.path.join(save_root, "demo.zarr")
    # self.replay_buffer.save_to_store(save_dir)

    zarr_root = zarr.group(save_dir)
    zarr_data = zarr_root.create_group('data')
    zarr_meta = zarr_root.create_group('meta')
    state_arrays = np.concatenate([ep["state"] for ep in generated_episodes], axis=0)
    point_cloud_arrays = np.concatenate([ep["pointcloud"] for ep in generated_episodes], axis=0)
    action_arrays = np.concatenate([ep["action"] for ep in generated_episodes], axis=0)
    episode_ends = []
    count = 0
    for ep in generated_episodes:
        count += len(ep["state"])
        episode_ends.append(count)
    episode_ends_arrays = np.array(episode_ends)
    print(episode_ends_arrays)

    compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    state_chunk_size = (100, state_arrays.shape[1])
    point_cloud_chunk_size = (100, point_cloud_arrays.shape[1], point_cloud_arrays.shape[2])
    action_chunk_size = (100, action_arrays.shape[1])
    zarr_data.create_dataset('state', data=state_arrays, chunks=state_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('point_cloud', data=point_cloud_arrays, chunks=point_cloud_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('action', data=action_arrays, chunks=action_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
    zarr_meta.create_dataset('episode_ends', data=episode_ends_arrays, dtype='int64', overwrite=True, compressor=compressor)

    cprint(f'-'*50, 'cyan')
    # print shape
    cprint(f'point_cloud shape: {point_cloud_arrays.shape}, range: [{np.min(point_cloud_arrays)}, {np.max(point_cloud_arrays)}]', 'green')
    cprint(f'state shape: {state_arrays.shape}, range: [{np.min(state_arrays)}, {np.max(state_arrays)}]', 'green')
    cprint(f'action shape: {action_arrays.shape}, range: [{np.min(action_arrays)}, {np.max(action_arrays)}]', 'green')
    cprint(f'Saved zarr file to {save_dir}', 'green')

    if save_poses:
        save_pose_path = os.path.join(save_root, "poses.json")
        succ_poses = []
        for idx, epi in enumerate(generated_episodes):
            pose = epi["init_pose"]
            succ_poses.append(
                    {
                        "id": idx,
                        "pose": [float(x) for x in pose]
                    }
                )
        import json
        with open(f"{save_pose_path}", "w", encoding="utf-8") as f:
                json.dump(succ_poses, f, indent=2, ensure_ascii=False)


def check_robot_pointcloud(qpos, renderer: ParallelRenderer):
    pcd = renderer.batch_render_single_demo_pointcloud(
        robot_qpos=qpos,
        object_pose=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        num_points=5000,
    )
    run_pcd_vis_window(pcd)


class ObjectPointCloudAugmentor():
    def __init__(
        self,
        src_demo_config: SourceDemoConfig,
        new_demo_config: NewDemoConfig,
        parsed_demo_result: DemoParserResult,
        debug: int = 1,
    ):
        self.src_demo_config = src_demo_config
        self.new_demo_config = new_demo_config
        self.parsed_demo_result = parsed_demo_result
        self.debug = debug

    def load_new_mesh(self):
        assert self.new_demo_config is not None, "Please provide new_demo_config to load new mesh"
        new_demo_config = self.new_demo_config
        self.new_mesh_init_poses = [] # Shape: (num_meshes, num_samples, num_actors, 7)
        self.new_afford_keypoint_pos_local = []
        self.new_function_keypoint_pos_local = []

        for mesh_idx in range(len(new_demo_config.new_object_mesh_paths)):
            episode_settings = np.zeros((new_demo_config.n_demos, len(new_demo_config.new_mesh_init_poses), 7), dtype=np.float32) # (num_samples, num_actors, 7)
            for actor_idx in range(len(new_demo_config.new_mesh_init_poses)):
                new_mesh_init_pose = new_demo_config.new_mesh_init_poses[actor_idx]
                new_mesh_init_pose[2] = new_demo_config.new_object_heights[mesh_idx]
                random_pose_per_mesh = make_random_pose(
                    init_pose=new_mesh_init_pose,
                    x_vec_range=new_demo_config.x_ranges[actor_idx],
                    y_vec_range=new_demo_config.y_ranges[actor_idx],
                    w_vec_range=new_demo_config.w_ranges[actor_idx],
                    num_samples=new_demo_config.n_demos
                )
                episode_settings[:, actor_idx, :] = np.array(random_pose_per_mesh)

            if new_demo_config.load_new_mesh_keypoint_from_model:
                loaded_keypoints = load_keypoints_from_txt(os.path.join(os.path.dirname(new_demo_config.new_object_mesh_paths[mesh_idx]), f"{new_demo_config.model_name}_keypoint.txt"))
            else:
                loaded_keypoints = load_keypoints_from_txt(os.path.join(os.path.dirname(new_demo_config.new_object_mesh_paths[mesh_idx]), "keypoint.txt"))
            self.new_afford_keypoint_pos_local.append(loaded_keypoints['afford pos'] * new_demo_config.new_mesh_scales[mesh_idx])
            self.new_function_keypoint_pos_local.append(loaded_keypoints['function pos'] * new_demo_config.new_mesh_scales[mesh_idx])
            
            self.new_mesh_init_poses.append(episode_settings)
        self.new_mesh_init_poses = np.array(self.new_mesh_init_poses)

        cprint(f"Generated {len(self.new_mesh_init_poses[0])} random poses for {len(self.new_mesh_init_poses)} meshes, shape: {self.new_mesh_init_poses.shape}", "green")


    def get_planner(self):
        return MPLibPlanner(robot_config=self.src_demo_config.robot_config)

    def get_renderer(
        self, 
        parallel_envs: int = 128, 
        demos_per_mesh: int = 10, 
        obs_mode: Literal["pointcloud", "rgbd"] = "pointcloud",
        two_actor: bool = False,
    ):
        return ParallelRenderer(
            robot_config=self.src_demo_config.robot_config,
            render_config=self.src_demo_config.render_config,
            parallel_envs=parallel_envs,
            demos_per_mesh=demos_per_mesh,
            obs_mode=obs_mode,
            mesh_paths=self.new_demo_config.new_object_mesh_paths,
            mesh_scales=self.new_demo_config.new_mesh_scales,
            two_actor=two_actor,
        )
    
    def _generate_demo_pointcloud(self, full_qpos, full_actor_poses, renderer: ParallelRenderer):
        if len(full_actor_poses.shape) == 3 and full_actor_poses.shape[1] == 2:
            new_pointcloud = renderer.batch_render_single_demo_pointcloud_two_actor(
                robot_qpos=full_qpos,
                object_pose_l=full_actor_poses[:, 0, :],
                object_pose_r=full_actor_poses[:, 1, :],
                num_points=5000,
            )
        else:
            new_pointcloud = renderer.batch_render_single_demo_pointcloud(
                robot_qpos=full_qpos,
                object_pose=full_actor_poses,
                num_points=5000,
            )
        assert new_pointcloud.shape[0] == full_qpos.shape[0], f"New pointcloud shape {new_pointcloud.shape} doesn't match full_qpos shape {full_qpos.shape}"
        assert new_pointcloud.shape[1] == 5000, f"New pointcloud shape {new_pointcloud.shape} doesn't match 5000 points"
        assert new_pointcloud.shape[2] == 6, f"New pointcloud shape {new_pointcloud.shape} doesn't match 6 channels"
        return new_pointcloud

    def _generate_demo_states(self, full_path, grasp_time: list[int] | int, release_time: list[int] | int):
        if isinstance(grasp_time, int) and isinstance(release_time, int):
            grasp_time = [grasp_time]
            release_time = [release_time]

        states = np.zeros((full_path.shape[0], 7), dtype=np.float32)
        states[:, :6] = quat_to_rpy_local(full_path)
        
        last_release_time = 0
        grasp_time_list = cast(list[int], grasp_time)
        release_time_list = cast(list[int], release_time)

        for index in range(len(cast(list[int], grasp_time))):
            states[last_release_time: grasp_time_list[index], 6] = 1.0
            states[grasp_time_list[index]: release_time_list[index], 6] = 0.0
            states[release_time_list[index]:, 6] = 1.0
            last_release_time = release_time_list[index]
        return states

    def _generate_demo_actions(self, full_path, grasp_time: list[int] | int, release_time: list[int] | int):
        if isinstance(grasp_time, int) and isinstance(release_time, int):
            grasp_time = [grasp_time]
            release_time = [release_time]

        new_actions = np.zeros((full_path.shape[0], 7), dtype=np.float32)
        new_actions[:-1, :6] = quat_to_rpy_local(full_path[1:])  
        new_actions[-1, :6] = new_actions[-2, :6]

        last_release_time = 0
        grasp_time_list = cast(list[int], grasp_time)
        release_time_list = cast(list[int], release_time)

        for index in range(len(cast(list[int], grasp_time))):
            new_actions[last_release_time: grasp_time_list[index], 6] = 1.0
            new_actions[grasp_time_list[index]: release_time_list[index], 6] = -1.0
            new_actions[release_time_list[index]:, 6] = 1.0
            last_release_time = release_time_list[index]
        return new_actions

    def _compute_actor_poses(
        self, 
        object_init_pose, 
        ee_poses,
        grasp_time,
        release_time,
    ):
        full_actor_poses = np.zeros((len(ee_poses), 7), dtype=np.float32)
        full_actor_poses[grasp_time: release_time] = to_new_poses(
            reference_poses=ee_poses[grasp_time: release_time],
            target_pose=object_init_pose,
            anchor_pose=ee_poses[grasp_time],
            quat=True,
        ).copy()
        full_actor_poses[:grasp_time] = object_init_pose
        full_actor_poses[release_time:] = full_actor_poses[release_time-1]
        return full_actor_poses


    def augment_pointcloud_demo_by_parallel_renderering(self, num_episodes_per_compose: int = 20):
        """Render new point cloud for multiple objects and multiple demos
        """
        parsed_demo_result: DemoParserResult = self.parsed_demo_result
        assert parsed_demo_result.traj_id is not None, "Please parse the demo first using parse_demo()"
        assert all(v is not None for v in [
            parsed_demo_result.ee_states,
            parsed_demo_result.pointclouds,
            parsed_demo_result.actions,
            parsed_demo_result.bg_masks,

            parsed_demo_result.src_grasp_time_in_segment,
            parsed_demo_result.src_grasp_pose_local,
            parsed_demo_result.src_release_pose_world,
            parsed_demo_result.grasp_seg_ee_offset_local,
            parsed_demo_result.skill_seg_func_world,

            parsed_demo_result.src_grasp_split,
            parsed_demo_result.src_skill_split,
        ]), "Please ensure the demo is correctly annotated"

        planner = self.get_planner()
        renderer = self.get_renderer(obs_mode="pointcloud")

        src_grasp_segment_ee_local_offset = parsed_demo_result.grasp_seg_ee_offset_local
        src_skill_segment_func_world = parsed_demo_result.skill_seg_func_world
        src_grasp_time_in_segment = parsed_demo_result.src_grasp_time_in_segment
        src_release_pose_world = parsed_demo_result.src_release_pose_world

        new_obj_init_poses: np.ndarray = np.array(self.new_mesh_init_poses)
        assert new_obj_init_poses.shape[2] == 1, "Only one actor is supported for single actor demo"
        new_obj_init_poses = new_obj_init_poses.squeeze(2)

        new_afford_keypoint_pos_local = self.new_afford_keypoint_pos_local
        new_function_keypoint_pos_local = self.new_function_keypoint_pos_local

        total_episodes = len(new_obj_init_poses) * len(new_obj_init_poses[0])

        assert parsed_demo_result.ee_states is not None, "ee_states must not be None"
        if len(parsed_demo_result.ee_states) == 0:
            raise RuntimeError("parsed_demo_result.ee_states is empty")
        start_ee_pose = parsed_demo_result.ee_states[0]
        start_joints = planner.compute_ik(start_ee_pose)
        if start_joints is None:
            raise RuntimeError(f"Failed to compute IK for start_ee_pose: {start_ee_pose}")
        if len(start_joints) == 0:
            raise RuntimeError(f"compute_ik returned empty array for start_ee_pose: {start_ee_pose}")

        gen_episodes = []
        gen_episodes_per_batch = []

        for new_afford_pos_local, new_function_pos_local, mesh_idx in zip(new_afford_keypoint_pos_local, new_function_keypoint_pos_local, range(len(new_afford_keypoint_pos_local))):

            # 1. Obtain the new grasp segment ee poses and skill segment ee poses in world frame
            new_grasp_segment_ee_local = cast(np.ndarray, src_grasp_segment_ee_local_offset)
            new_grasp_segment_ee_local[..., :3] += new_afford_pos_local 
            if src_grasp_time_in_segment is None:
                raise RuntimeError("src_grasp_time_in_segment is None")
            if src_grasp_time_in_segment < 0 or src_grasp_time_in_segment >= len(new_grasp_segment_ee_local):
                raise RuntimeError(f"src_grasp_time_in_segment ({src_grasp_time_in_segment}) is out of bounds for new_grasp_segment_ee_local (length: {len(new_grasp_segment_ee_local)})")
            new_grasp_pose_local = new_grasp_segment_ee_local[src_grasp_time_in_segment]

            new_func_pose_local = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            new_func_pose_local[:3] += new_function_pos_local
            new_skill_segment_ee_world = to_new_poses(
                reference_poses=cast(np.ndarray, src_skill_segment_func_world), 
                target_pose=new_grasp_pose_local, 
                anchor_pose=new_func_pose_local,
                quat=True,
            )

            for i, new_obj_init_pose in enumerate(new_obj_init_poses[mesh_idx]):
                cprint(f"Planning new demo path {i+1}/{len(new_obj_init_poses[mesh_idx])} for trajectory ID {mesh_idx * len(new_obj_init_poses[0]) + i} with new object initial pose: {new_obj_init_pose} ...", 'green')
                try:
                    new_grasp_segment_ee_world = local_quat_to_world_quat_seq(new_grasp_segment_ee_local, new_obj_init_pose)
                    cprint("\rSegment transfer complete.", "green", end="")

                    # 2. Plan to grasp segment ee starting pose from initial pose
                    pregrasp_path_dict = planner.plan_to_pose(
                        target_pose=new_grasp_segment_ee_world[0],
                        cur_joints=start_joints,
                        wrt_world=True,
                    )
                    if len(pregrasp_path_dict["position"]) == 0:
                        raise RuntimeError(f"Pregrasp path planning returned empty position array. Status: {pregrasp_path_dict.get('status', 'Unknown')}")
                    cprint(f"\rStart to grasp path planning complete.", "green", end="")

                    # 3. Compute the grasp segment path dict
                    if len(new_grasp_segment_ee_world) == 0:
                        raise RuntimeError("new_grasp_segment_ee_world is empty")
                    grasp_segment_path_dict = planner.compute_sequential_ik(
                        pose_sequence=new_grasp_segment_ee_world,
                        start_qpos=pregrasp_path_dict["position"][-1],
                        wrt_world=True,
                    )

                    if len(grasp_segment_path_dict["position"]) == 0:
                        raise RuntimeError(f"Grasp segment IK returned empty position array. Status flags: {grasp_segment_path_dict.get('status_flags', 'Unknown')}")
                    cprint(f"\rCompute grasp segment path dict complete.", "green", end="")

                    # 4. Plan to skill segment ee starting pose from grasp segment ee ending pose
                    if len(new_skill_segment_ee_world) == 0:
                        raise RuntimeError("new_skill_segment_ee_world is empty")
                    
                    grasp_to_skill_path_dict = planner.plan_to_pose(
                        target_pose=new_skill_segment_ee_world[0],
                        cur_joints=grasp_segment_path_dict["position"][-1],
                        wrt_world=True,
                    )
                    if len(grasp_to_skill_path_dict["position"]) == 0:
                        raise RuntimeError(f"Grasp to skill path planning returned empty position array. Status: {grasp_to_skill_path_dict.get('status', 'Unknown')}")
                    cprint(f"\rGrasp to skill path planning complete.", "green", end="")

                    # 5. Compute the skill segment path dict
                    skill_segment_path_dict = planner.compute_sequential_ik(
                        pose_sequence=new_skill_segment_ee_world,
                        start_qpos=grasp_to_skill_path_dict["position"][-1],
                        wrt_world=True,
                    )
                    if len(skill_segment_path_dict["position"]) == 0:
                        raise RuntimeError(f"Skill segment IK returned empty position array. Status flags: {skill_segment_path_dict.get('status_flags', 'Unknown')}")
                    cprint(f"\rCompute skill segment path dict complete.", "green", end="")

                    # 6. From skill segment ee ending pose, plan to release pose
                    skill_to_release_path_dict = planner.plan_to_pose(
                        target_pose=src_release_pose_world,
                        cur_joints=skill_segment_path_dict["position"][-1],
                        wrt_world=True,
                    )
                    if len(skill_to_release_path_dict["position"]) == 0:
                        raise RuntimeError(f"Skill to release path planning returned empty position array. Status: {skill_to_release_path_dict.get('status', 'Unknown')}")
                    cprint(f"\rSkill to release path planning complete.", "green", end="")

                    # 5. Combine all paths
                    full_path, full_qpos = combine_paths(pregrasp_path_dict, grasp_segment_path_dict, grasp_to_skill_path_dict, skill_segment_path_dict, skill_to_release_path_dict)
                    new_grasp_split = (len(pregrasp_path_dict["position"]), len(pregrasp_path_dict["position"]) + len(grasp_segment_path_dict["position"]))
                    new_skill_split = (len(pregrasp_path_dict["position"]) + len(grasp_segment_path_dict["position"]) + len(grasp_to_skill_path_dict["position"]), len(pregrasp_path_dict["position"]) + len(grasp_segment_path_dict["position"]) + len(grasp_to_skill_path_dict["position"]) + len(skill_segment_path_dict["position"]))

                    full_path = planner.to_world_base(full_path)

                    new_grasp_time, new_release_time = src_grasp_time_in_segment + len(pregrasp_path_dict["position"]) - 1, len(full_qpos) - 1
                    full_actor_poses = self._compute_actor_poses(new_obj_init_pose, full_path, new_grasp_time, new_release_time)

                    full_qpos = np.concatenate([full_qpos, np.zeros((full_qpos.shape[0], 2))], axis=1)
                    full_qpos[:, -2:] = 0.04
                    full_qpos[new_grasp_time:-1, -2:] = 0.005

                except Exception as e:
                    cprint(f"Failed to plan path for demo {i} for mesh {mesh_idx} due to error: {e}", "red")
                    if self.debug > 2:
                        raise e
                    continue
            
                cprint(f"\rPlan path complete.", "green")

                new_pointcloud = self._generate_demo_pointcloud(full_qpos, full_actor_poses, renderer)
                new_actions = self._generate_demo_actions(full_path, new_grasp_time, new_release_time)
                new_states = self._generate_demo_states(full_path, new_grasp_time, new_release_time)
                new_episode = {
                    "pointcloud_wo_bg": new_pointcloud,
                    "action": new_actions,
                    "state": new_states,
                    "src_grasp_split": parsed_demo_result.src_grasp_split,
                    "src_skill_split": parsed_demo_result.src_skill_split,
                    "new_grasp_split": new_grasp_split,
                    "new_skill_split": new_skill_split,

                }
                gen_episodes_per_batch.append(new_episode)

                if len(gen_episodes_per_batch) >= num_episodes_per_compose or (mesh_idx == len(new_afford_keypoint_pos_local) - 1 and i == len(new_obj_init_poses[mesh_idx]) - 1):
                    cprint(f"\rGenerating demo data...", "green", end="")
                    # composed_pointcloud = compose_pointcloud_with_background(gen_episodes_per_batch["pointcloud_wo_bg"], pointcloud_w_bg, bg_mask, src_grasp_split, new_grasp_split, src_skill_split, new_skill_split)
                    with ThreadPoolExecutor(max_workers=min(len(gen_episodes_per_batch), os.cpu_count() or 64)) as executor:
                        futures = [executor.submit(
                            compose_pointcloud_with_background, 
                            ep["pointcloud_wo_bg"], 
                            parsed_demo_result.pointclouds,  # src_pointcloud_w_bg
                            parsed_demo_result.bg_masks,  # src_bg_mask
                            ep["src_grasp_split"],  # src_grasp_split
                            ep["new_grasp_split"],  # new_grasp_split
                            ep["src_skill_split"],  # src_skill_split
                            ep["new_skill_split"],  # new_skill_split
                        ) for ep in gen_episodes_per_batch]
                    results = [future.result() for future in futures]

                    for i, result in enumerate(results):
                        gen_episodes_per_batch[i].pop("pointcloud_wo_bg")
                        gen_episodes_per_batch[i]["pointcloud"] = result
                    
                    gen_episodes.extend(gen_episodes_per_batch)
                    gen_episodes_per_batch = []
                    cprint(f"Complete.", "green")
            renderer.reset_next_mesh()
        return gen_episodes


    def augment_pointcloud_demo_two_actor_by_parallel_renderering(self, num_episodes_per_compose: int = 20):
        """Render new pointcloud for multiple objects with two actors
        """
        parsed_demo_result: DemoParserResult = self.parsed_demo_result
        assert parsed_demo_result.traj_id is not None, "Please parse the demo first using parse_demo()"
        assert all(v is not None for v in [
            parsed_demo_result.ee_states,
            parsed_demo_result.pointclouds,
            parsed_demo_result.actions,
            parsed_demo_result.bg_masks,

            parsed_demo_result.src_grasp_time_in_segment_l,
            parsed_demo_result.src_release_pose_world_l,
            parsed_demo_result.src_grasp_time_in_segment_r,
            parsed_demo_result.src_release_pose_world_r,
            parsed_demo_result.src_grasp_pose_local_l,
            parsed_demo_result.src_grasp_pose_local_r,
            parsed_demo_result.grasp_seg_ee_offset_local_l,
            parsed_demo_result.grasp_seg_ee_offset_local_r,
            parsed_demo_result.skill_seg_func_world_l,
            parsed_demo_result.skill_seg_func_world_r,

            parsed_demo_result.src_grasp_split_l,
            parsed_demo_result.src_grasp_split_r,
            parsed_demo_result.src_skill_split_l,
            parsed_demo_result.src_skill_split_r,

        ]), "Please ensure the demo is correctly annotated"

        planner = self.get_planner()
        renderer = self.get_renderer(obs_mode="pointcloud", two_actor=True)

        # Process left actor
        src_grasp_segment_ee_local_offset_l = parsed_demo_result.grasp_seg_ee_offset_local_l
        src_skill_segment_func_world_l = parsed_demo_result.skill_seg_func_world_l
        src_grasp_time_in_segment_l = parsed_demo_result.src_grasp_time_in_segment_l
        src_release_pose_world_l = parsed_demo_result.src_release_pose_world_l
        # Process right actor
        src_grasp_segment_ee_local_offset_r = parsed_demo_result.grasp_seg_ee_offset_local_r
        src_skill_segment_func_world_r = parsed_demo_result.skill_seg_func_world_r
        src_grasp_time_in_segment_r = parsed_demo_result.src_grasp_time_in_segment_r
        src_release_pose_world_r = parsed_demo_result.src_release_pose_world_r

        cprint(src_release_pose_world_l, "red")
        cprint(src_release_pose_world_r, "red")

        new_obj_init_poses: np.ndarray = np.array(self.new_mesh_init_poses)
        assert new_obj_init_poses.shape[2] == 2, "Only two actors are supported for two actor demo"
        cprint(new_obj_init_poses.shape, "red")

        new_afford_keypoint_pos_local = self.new_afford_keypoint_pos_local
        new_function_keypoint_pos_local = self.new_function_keypoint_pos_local

        total_episodes = len(new_obj_init_poses) * len(new_obj_init_poses[0])

        assert parsed_demo_result.ee_states is not None, "ee_states must not be None"
        if len(parsed_demo_result.ee_states) == 0:
            raise RuntimeError("parsed_demo_result.ee_states is empty")
        start_ee_pose = parsed_demo_result.ee_states[0]
        start_joints = planner.compute_ik(start_ee_pose)
        if start_joints is None:
            raise RuntimeError(f"Failed to compute IK for start_ee_pose: {start_ee_pose}")
        if len(start_joints) == 0:
            raise RuntimeError(f"compute_ik returned empty array for start_ee_pose: {start_ee_pose}")

        gen_episodes = []
        gen_episodes_per_batch = []

        for new_afford_pos_local, new_function_pos_local, mesh_idx in zip(new_afford_keypoint_pos_local, new_function_keypoint_pos_local, range(len(new_afford_keypoint_pos_local))):

            # 1. Obtain the new grasp segment ee poses and skill segment ee poses in world frame

            # Process left actor grasp segment
            new_grasp_segment_ee_local_l = cast(np.ndarray, src_grasp_segment_ee_local_offset_l)
            new_grasp_segment_ee_local_l[..., :3] += new_afford_pos_local 
            if src_grasp_time_in_segment_l is None:
                raise RuntimeError("src_grasp_time_in_segment_l is None")
            if src_grasp_time_in_segment_l < 0 or src_grasp_time_in_segment_l >= len(new_grasp_segment_ee_local_l):
                raise RuntimeError(f"src_grasp_time_in_segment ({src_grasp_time_in_segment_l}) is out of bounds for new_grasp_segment_ee_local (length: {len(new_grasp_segment_ee_local_l)})")
            new_grasp_pose_local_l = new_grasp_segment_ee_local_l[src_grasp_time_in_segment_l]

            # Process right actor grasp segment
            new_grasp_segment_ee_local_r = cast(np.ndarray, src_grasp_segment_ee_local_offset_r)
            new_grasp_segment_ee_local_r[..., :3] += new_afford_pos_local
            if src_grasp_time_in_segment_r is None:
                raise RuntimeError("src_grasp_time_in_segment_r is None")
            if src_grasp_time_in_segment_r < 0 or src_grasp_time_in_segment_r >= len(new_grasp_segment_ee_local_r):
                raise RuntimeError(f"src_grasp_time_in_segment ({src_grasp_time_in_segment_r}) is out of bounds for new_grasp_segment_ee_local (length: {len(new_grasp_segment_ee_local_r)})")
            new_grasp_pose_local_r = new_grasp_segment_ee_local_r[src_grasp_time_in_segment_r]

            new_func_pose_local = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            new_func_pose_local[:3] += new_function_pos_local
            # Process left actor skill segment
            new_skill_segment_ee_world_l = to_new_poses(
                reference_poses=cast(np.ndarray, src_skill_segment_func_world_l), 
                target_pose=new_grasp_pose_local_l, 
                anchor_pose=new_func_pose_local,
                quat=True,
            )
            # Process right actor skill segment
            new_skill_segment_ee_world_r = to_new_poses(
                reference_poses=cast(np.ndarray, src_skill_segment_func_world_r), 
                target_pose=new_grasp_pose_local_r, 
                anchor_pose=new_func_pose_local,
                quat=True,
            )

            for i, new_obj_init_pose in enumerate(new_obj_init_poses[mesh_idx]):
                cprint(f"Planning new demo path {i+1}/{len(new_obj_init_poses[mesh_idx])} for trajectory ID {mesh_idx * len(new_obj_init_poses[0]) + i} with new object initial pose: {new_obj_init_pose} ...", 'green')
                try:
                    new_obj_init_pose_l, new_obj_init_pose_r = new_obj_init_pose[0], new_obj_init_pose[1]

                    new_grasp_segment_ee_world_l = local_quat_to_world_quat_seq(new_grasp_segment_ee_local_l, new_obj_init_pose_l)
                    cprint("\rLeft Grasp segment transfer complete.", "green", end="")

                    # 2. Plan to grasp segment ee starting pose from initial pose
                    pregrasp_path_dict_l = planner.plan_to_pose(
                        target_pose=new_grasp_segment_ee_world_l[0],
                        cur_joints=start_joints,
                        wrt_world=True,
                    )
                    if len(pregrasp_path_dict_l["position"]) == 0:
                        raise RuntimeError(f"Pregrasp path planning returned empty position array. Status: {pregrasp_path_dict_l.get('status', 'Unknown')}")
                    cprint(f"\rStart to grasp path planning complete.", "green", end="")

                    # 3. Compute the grasp segment path dict
                    if len(new_grasp_segment_ee_world_l) == 0:
                        raise RuntimeError("new_grasp_segment_ee_world_l is empty")
                    grasp_segment_path_dict_l = planner.compute_sequential_ik(
                        pose_sequence=new_grasp_segment_ee_world_l,
                        start_qpos=pregrasp_path_dict_l["position"][-1],
                        wrt_world=True,
                    )

                    if len(grasp_segment_path_dict_l["position"]) == 0:
                        raise RuntimeError(f"Grasp segment IK returned empty position array. Status flags: {grasp_segment_path_dict_l.get('status_flags', 'Unknown')}")
                    cprint(f"\rCompute grasp segment path dict complete.", "green", end="")

                    # 4. Plan to skill segment ee starting pose from grasp segment ee ending pose
                    if len(new_skill_segment_ee_world_l) == 0:
                        raise RuntimeError("new_skill_segment_ee_world is empty")
                    
                    grasp_to_skill_path_dict_l = planner.plan_to_pose(
                        target_pose=new_skill_segment_ee_world_l[0],
                        cur_joints=grasp_segment_path_dict_l["position"][-1],
                        wrt_world=True,
                    )
                    if len(grasp_to_skill_path_dict_l["position"]) == 0:
                        raise RuntimeError(f"Grasp to skill path planning returned empty position array. Status: {grasp_to_skill_path_dict_l.get('status', 'Unknown')}")
                    cprint(f"\rGrasp to skill path planning complete.", "green", end="")

                    # 5. Compute the skill segment path dict
                    skill_segment_path_dict_l = planner.compute_sequential_ik(
                        pose_sequence=new_skill_segment_ee_world_l,
                        start_qpos=grasp_to_skill_path_dict_l["position"][-1],
                        wrt_world=True,
                    )
                    if len(skill_segment_path_dict_l["position"]) == 0:
                        raise RuntimeError(f"Skill segment IK returned empty position array. Status flags: {skill_segment_path_dict_l.get('status_flags', 'Unknown')}")
                    cprint(f"\rCompute skill segment path dict complete.", "green", end="")

                    # 6. From skill segment ee ending pose, plan to release pose
                    skill_to_release_path_dict_l = planner.plan_to_pose(
                        target_pose=src_release_pose_world_l,
                        cur_joints=skill_segment_path_dict_l["position"][-1],
                        wrt_world=True,
                    )
                    if len(skill_to_release_path_dict_l["position"]) == 0:
                        raise RuntimeError(f"Skill to release path planning returned empty position array. Status: {skill_to_release_path_dict_l.get('status', 'Unknown')}")
                    cprint(f"\rSkill to release path planning complete.", "green", end="")

                    # Process right actor grasp segment
                    # 7. From left release pose to right grasp segment
                    new_grasp_segment_ee_world_r = local_quat_to_world_quat_seq(new_grasp_segment_ee_local_r, new_obj_init_pose_r)
                    cprint("\rRight Grasp Segment transfer complete.", "green", end="")

                    # 8. Plan to grasp segment ee starting pose from initial pose
                    pregrasp_path_dict_r = planner.plan_to_pose(
                        target_pose=new_grasp_segment_ee_world_r[0],
                        cur_joints=skill_to_release_path_dict_l["position"][-1],
                        wrt_world=True,
                    )
                    if len(pregrasp_path_dict_r["position"]) == 0:
                        raise RuntimeError(f"Pregrasp path planning returned empty position array. Status: {pregrasp_path_dict_r.get('status', 'Unknown')}")
                    cprint(f"\rStart to grasp path planning complete.", "green", end="")

                    # 9. Compute the grasp segment path dict
                    if len(new_grasp_segment_ee_world_r) == 0:
                        raise RuntimeError("new_grasp_segment_ee_world_r is empty")
                    grasp_segment_path_dict_r = planner.compute_sequential_ik(
                        pose_sequence=new_grasp_segment_ee_world_r,
                        start_qpos=pregrasp_path_dict_r["position"][-1],
                        wrt_world=True,
                    )

                    if len(grasp_segment_path_dict_r["position"]) == 0:
                        raise RuntimeError(f"Grasp segment IK returned empty position array. Status flags: {grasp_segment_path_dict_r.get('status_flags', 'Unknown')}")
                    cprint(f"\rCompute grasp segment path dict complete.", "green", end="")

                    # 10. Plan to skill segment ee starting pose from grasp segment ee ending pose
                    if len(new_skill_segment_ee_world_r) == 0:
                        raise RuntimeError("new_skill_segment_ee_world_r is empty")
                    
                    grasp_to_skill_path_dict_r = planner.plan_to_pose(
                        target_pose=new_skill_segment_ee_world_r[0],
                        cur_joints=grasp_segment_path_dict_r["position"][-1],
                        wrt_world=True,
                    )
                    if len(grasp_to_skill_path_dict_r["position"]) == 0:
                        raise RuntimeError(f"Grasp to skill path planning returned empty position array. Status: {grasp_to_skill_path_dict_r.get('status', 'Unknown')}")
                    cprint(f"\rGrasp to skill path planning complete.", "green", end="")


                    # 11. Compute the right skill segment path dict
                    skill_segment_path_dict_r = planner.compute_sequential_ik(
                        pose_sequence=new_skill_segment_ee_world_r,
                        start_qpos=grasp_to_skill_path_dict_r["position"][-1],
                        wrt_world=True,
                    )
                    if len(skill_segment_path_dict_r["position"]) == 0:
                        raise RuntimeError(f"Skill segment IK returned empty position array. Status flags: {skill_segment_path_dict_r.get('status_flags', 'Unknown')}")
                    cprint(f"\rCompute skill segment path dict complete.", "green", end="")

                    # 12. From skill segment ee ending pose to right release pose
                    skill_to_release_path_dict_r = planner.plan_to_pose(
                        target_pose=src_release_pose_world_r,
                        cur_joints=skill_segment_path_dict_r["position"][-1],
                        wrt_world=True,
                    )
                    if len(skill_to_release_path_dict_r["position"]) == 0:
                        raise RuntimeError(f"Skill to release path planning returned empty position array. Status: {skill_to_release_path_dict_r.get('status', 'Unknown')}")
                    cprint(f"\rSkill to release path planning complete.", "green", end="")

                    # 13. Combine all paths
                    full_path, full_qpos = combine_paths(
                        pregrasp_path_dict_l, 
                        grasp_segment_path_dict_l, 
                        grasp_to_skill_path_dict_l, 
                        skill_segment_path_dict_l, 
                        skill_to_release_path_dict_l, 
                        pregrasp_path_dict_r, 
                        grasp_segment_path_dict_r, 
                        grasp_to_skill_path_dict_r, 
                        skill_segment_path_dict_r, 
                        skill_to_release_path_dict_r,
                    )
                    full_path = planner.to_world_base(full_path)
                    new_grasp_split_l = (
                        len(pregrasp_path_dict_l["position"]), 
                        len(pregrasp_path_dict_l["position"]) + len(grasp_segment_path_dict_l["position"]),
                    )
                    new_skill_split_l = (
                        len(pregrasp_path_dict_l["position"]) + len(grasp_segment_path_dict_l["position"]) + len(grasp_to_skill_path_dict_l["position"]),
                        len(pregrasp_path_dict_l["position"]) + len(grasp_segment_path_dict_l["position"]) + len(grasp_to_skill_path_dict_l["position"]) + len(skill_segment_path_dict_l["position"])
                    )
                    new_release_time_l = new_skill_split_l[1] + len(skill_to_release_path_dict_l["position"])
                    new_grasp_time_l = src_grasp_time_in_segment_l + len(pregrasp_path_dict_l["position"]) - 1

                    new_grasp_split_r = (
                        len(pregrasp_path_dict_r["position"]) + new_release_time_l,
                        len(pregrasp_path_dict_r["position"]) + len(grasp_segment_path_dict_r["position"]) + new_release_time_l,
                    )
                    new_skill_split_r = (
                        len(pregrasp_path_dict_r["position"]) + new_release_time_l + len(grasp_segment_path_dict_r["position"]) + len(grasp_to_skill_path_dict_r["position"]),
                        len(pregrasp_path_dict_r["position"]) + new_release_time_l + len(grasp_segment_path_dict_r["position"]) + len(grasp_to_skill_path_dict_r["position"]) + len(skill_segment_path_dict_r["position"]),
                    )
                    new_release_time_r = new_skill_split_r[1] + len(skill_to_release_path_dict_r["position"])
                    new_grasp_time_r = new_grasp_split_r[0] + src_grasp_time_in_segment_r - 1
    
                    full_actor_poses_l = self._compute_actor_poses(new_obj_init_pose_l, full_path, new_grasp_time_l, new_release_time_l)
                    full_actor_poses_r = self._compute_actor_poses(new_obj_init_pose_r, full_path, new_grasp_time_r, new_release_time_r)
                    full_actor_poses = np.concatenate([full_actor_poses_l[:, None, :], full_actor_poses_r[:, None, :]], axis=1)

                    full_qpos = np.concatenate([full_qpos, np.zeros((full_qpos.shape[0], 2))], axis=1)
                    full_qpos[:, -2:] = 0.04
                    full_qpos[new_grasp_split_l[0]:new_release_time_l, -2:] = 0.005
                    full_qpos[new_grasp_split_r[0]:new_release_time_r, -2:] = 0.005

                except Exception as e:
                    cprint(f"Failed to plan path for demo {i} for mesh {mesh_idx} due to error: {e}", "red")
                    if self.debug > 2:
                        raise e
                    continue
            
                cprint(f"\rPlan path complete.", "green")

                new_pointcloud = self._generate_demo_pointcloud(full_qpos, full_actor_poses, renderer)
                new_actions = self._generate_demo_actions(
                    full_path, 
                    [new_grasp_time_l, new_grasp_time_r], 
                    [new_release_time_l, new_release_time_r]
                )
                new_states = self._generate_demo_states(
                    full_path, 
                    [new_grasp_time_l, new_grasp_time_r], 
                    [new_release_time_l, new_release_time_r]
                )
                new_episode = {
                    "pointcloud_wo_bg": new_pointcloud,
                    "action": new_actions,
                    "state": new_states,
                    "src_grasp_split": (parsed_demo_result.src_grasp_split_l, parsed_demo_result.src_grasp_split_r),
                    "src_skill_split": (parsed_demo_result.src_skill_split_l, parsed_demo_result.src_skill_split_r),
                    "new_grasp_split": (new_grasp_split_l, new_grasp_split_r),
                    "new_skill_split": (new_skill_split_l, new_skill_split_r),

                }
                gen_episodes_per_batch.append(new_episode)

                if len(gen_episodes_per_batch) >= num_episodes_per_compose or (mesh_idx == len(new_afford_keypoint_pos_local) - 1 and i == len(new_obj_init_poses[mesh_idx]) - 1):
                    cprint(f"\rGenerating demo data...", "green", end="")
                    with ThreadPoolExecutor(max_workers=min(len(gen_episodes_per_batch), os.cpu_count() or 64)) as executor:
                        futures = [executor.submit(
                            compose_pointcloud_with_background_two_actor, 
                            ep["pointcloud_wo_bg"], 
                            parsed_demo_result.pointclouds,  # src_pointcloud_w_bg
                            parsed_demo_result.bg_masks,  # src_bg_mask
                            ep["src_grasp_split"],  # src_grasp_split
                            ep["new_grasp_split"],  # new_grasp_split
                            ep["src_skill_split"],  # src_skill_split
                            ep["new_skill_split"],  # new_skill_split
                        ) for ep in gen_episodes_per_batch]
                    results = [future.result() for future in futures]

                    for i, result in enumerate(results):
                        gen_episodes_per_batch[i].pop("pointcloud_wo_bg")
                        gen_episodes_per_batch[i]["pointcloud"] = result
                    
                    gen_episodes.extend(gen_episodes_per_batch)
                    gen_episodes_per_batch = []
                    cprint(f"Complete.", "green")
        
        return gen_episodes

    def augment_rgbd_demo_by_parallel_renderering(self, num_episodes_per_compose: int = 20):
        """Render new RGBD for multiple objects and multiple demos
        """
        pass