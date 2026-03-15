from dataclasses import dataclass
import os

import zarr
import csv
import numpy as np
import torch
from typing import Optional, Sequence, Union, Tuple
from termcolor import cprint

from numpy.typing import NDArray

from ..utils.transforms import  world_quat_to_local_quat, to_new_tcp_states, world_quat_to_local_quat_seq, to_new_poses, rpy_local_to_quat
from ..utils.misc import load_keypoints, load_keypoints_from_txt
from ..common.config import SourceDemoConfig, NewDemoConfig

link8_to_tcp = np.array([
    [ 0.7071068,  -0.7071068, 0.0,    0.0],
    [ 0.7071068,  0.7071068, 0.0,    0.0],
    [ 0.0,        0.0,       1.0,   -0.103],
    [0.0,         0.0,       0.0,    1.0]
]) # link 8 to tcp when link 8 is identity pose
tcp_to_link8 = np.linalg.inv(link8_to_tcp)

def get_grasp_time(actions: np.ndarray):
    for i in range(len(actions)):
        if actions[i, -1] == -1:
            return i + 1
    raise ValueError("No grasp time found in the actions")

def get_release_time(actions: np.ndarray):
    for i in reversed(range(len(actions))):
        if actions[i, -1] == -1:
            return i + 1
    raise ValueError("No release time found in the actions")

@dataclass
class DemoParserResult:
    traj_id: Optional[int] = None
    ee_states: Optional[np.ndarray] = None
    gripper_states: Optional[np.ndarray] = None
    actions: Optional[np.ndarray] = None
    pointclouds: Optional[np.ndarray] = None
    bg_masks: Optional[np.ndarray] = None

    # Single object demo parser result
    src_grasp_split: Optional[Tuple[int, int]] = None
    src_skill_split: Optional[Tuple[int, int]] = None

    src_grasp_time_in_segment: Optional[int] = None
    src_release_pose_world: Optional[np.ndarray] = None
    src_grasp_pose_local: Optional[np.ndarray] = None
    grasp_seg_ee_offset_local: Optional[np.ndarray] = None
    skill_seg_func_world: Optional[np.ndarray] = None

    # Two object demo parser result
    src_grasp_split_l: Optional[Tuple[int, int]] = None
    src_grasp_split_r: Optional[Tuple[int, int]] = None
    src_skill_split_l: Optional[Tuple[int, int]] = None
    src_skill_split_r: Optional[Tuple[int, int]] = None

    src_grasp_time_in_segment_l: Optional[int] = None
    src_release_pose_world_l: Optional[np.ndarray] = None
    src_grasp_time_in_segment_r: Optional[int] = None
    src_release_pose_world_r: Optional[np.ndarray] = None
    src_grasp_pose_local_l: Optional[np.ndarray] = None
    src_grasp_pose_local_r: Optional[np.ndarray] = None
    grasp_seg_ee_offset_local_l: Optional[np.ndarray] = None
    grasp_seg_ee_offset_local_r: Optional[np.ndarray] = None
    skill_seg_func_world_l: Optional[np.ndarray] = None
    skill_seg_func_world_r: Optional[np.ndarray] = None


class DemoParser:
    def __init__(
        self, 
        src_demo_config: SourceDemoConfig, 
        debug: int = 0,
    ) -> None:
        self.src_demo_config: SourceDemoConfig = src_demo_config
        self.debug = debug
        self.parsed_demo_result = DemoParserResult()
    
    def get_parsed_demo_result(self):
        return self.parsed_demo_result

    def load_demo(self, traj_id: int):
        if self.src_demo_config.src_demo_path.endswith('.zarr'):
            self._load_demo_from_zarr(traj_id)
        elif self.src_demo_config.src_demo_path.endswith('.h5') or self.src_demo_config.src_demo_path.endswith('.hdf5'):
            self._load_demo_from_h5(traj_id)
        else:
            raise ValueError(f"Unsupported demo file format: {self.src_demo_config.src_demo_path}")


    def _load_demo_from_zarr(self, traj_id: int):
        if not os.path.exists(self.src_demo_config.src_demo_path):
            raise FileNotFoundError(f"Demo file not found: {self.src_demo_config.src_demo_path}")
        demo_data = zarr.open(self.src_demo_config.src_demo_path, mode='r')
        traj_end, traj_start = demo_data["meta/episode_ends"][traj_id], demo_data["meta/episode_ends"][traj_id - 1] if traj_id > 0 else 0
        ee_states_rpy = demo_data["data/state"][traj_start: traj_end, :6]

        ee_states = rpy_local_to_quat(ee_states_rpy)
        ee_states = to_new_tcp_states(
            new_tcp_pose_2_old_tcp_pose=tcp_to_link8,
            old_ee_states=ee_states,
            quat=True
        )
        ee_states[..., :3] -= np.array(self.src_demo_config.robot_config.base_xyz, dtype=np.float32)
        # ----------------------------------------------------------------------
        zarr_root = zarr.open(self.src_demo_config.src_demo_path, mode='r')
        traj_starts = np.array(zarr_root["meta/episode_ends"][:], dtype=np.int32).copy()
        traj_starts[0] = 0
        traj_starts[1:] = traj_starts[0:-1]

        gripper_states = np.asarray(demo_data["data/state"][traj_start: traj_end, 6:7])
        actions = np.asarray(demo_data["data/action"][traj_start: traj_end])
        pointclouds = np.asarray(demo_data["data/point_cloud"][traj_start: traj_end])
        masks = np.asarray(demo_data["data/mask"][traj_start: traj_end])

        self.parsed_demo_result.traj_id = traj_id
        self.parsed_demo_result.ee_states = ee_states
        self.parsed_demo_result.gripper_states = gripper_states
        self.parsed_demo_result.actions = actions
        self.parsed_demo_result.pointclouds = pointclouds
        # Assume the robot is 1, actors are 2, background (goals and other objects) are 3
        self.parsed_demo_result.bg_masks = masks == 3  

        if self.debug>=1:
            cprint(f"pointclouds shape: {pointclouds.shape}", 'yellow')
            cprint(f"action_seq shape: {actions.shape}", 'yellow')
            cprint(f"ee_states shape: {ee_states.shape}", 'yellow')
            cprint(f"masks shape: {masks.shape}", 'yellow')
            robot_point_num = np.sum(masks[0] == 1)
            cprint(f"robot_point_num first frame: {robot_point_num}", 'yellow')
            object_point_num = np.sum(masks[0] == 2)
            cprint(f"object_point_num first frame: {object_point_num}", 'yellow')
            target_point_num = np.sum(masks[0] == 3)
            cprint(f"backgournd_point_num first frame: {target_point_num}", 'yellow')


    def _load_demo_from_h5(self, traj_id: int):
        import h5py
        with h5py.File(self.src_demo_config.src_demo_path, 'r') as f:
            print(f"Reading trajectory {traj_id} data from {self.src_demo_config.src_demo_path}")
            pcd = np.asarray(f[f"traj_{traj_id}/obs/pointcloud/xyzw"])[..., :3]
            pcd_rgb = np.asarray(f[f"traj_{traj_id}/obs/pointcloud/rgb"])
            pcd_seg = np.asarray(f[f"traj_{traj_id}/obs/pointcloud/segmentation"])
            actions = np.asarray(f[f"traj_{traj_id}/actions"])
            ee_states = np.asarray(f[f"traj_{traj_id}/obs/extra/tcp_pose"])
            masks = np.asarray(f[f"traj_{traj_id}/obs/pointcloud/mask"])
            # gripper_states = np.asarray(f[f"traj_{traj_id}/obs/extra/qpos"])[..., -1:]
        pointclouds = np.concatenate([pcd, pcd_rgb], axis=-1)
        # ee_states[..., :3] -= np.array(self.src_demo_config.robot_config.base_xyz, dtype=np.float32)

        # def get_pointcloud_mask():
        #     """Get the point cloud mask for the object in the trajectory."""
        #     tool_mask = pcd_seg == 18
        #     goal_mask = pcd_seg == 28 # 28 for teapot, 38 for mug, 58 for shoe
        #     robot_mask = np.zeros_like(pcd_seg, dtype=bool)
        #     for i in range(1, 16):
        #         robot_mask |= (pcd_seg == i)
        #     background_mask = ~(tool_mask | goal_mask | robot_mask)
        #     cprint(f"robot points: {np.sum(robot_mask)}, tool points: {np.sum(tool_mask)}, goal points: {np.sum(goal_mask)}, background points: {np.sum(background_mask)}", "red")
        #     return robot_mask * 1 + tool_mask * 2 + goal_mask * 3

        # masks = get_pointcloud_mask()

        self.parsed_demo_result.traj_id = traj_id
        self.parsed_demo_result.ee_states = ee_states
        # self.parsed_demo_result.gripper_states = gripper_states
        self.parsed_demo_result.actions = actions
        self.parsed_demo_result.pointclouds = pointclouds
        self.parsed_demo_result.bg_masks = masks == 3

        if self.debug>=1:
            cprint(f"pointclouds shape: {pointclouds.shape}", 'yellow')
            cprint(f"action_seq shape: {actions.shape}", 'yellow')
            cprint(f"ee_states shape: {ee_states.shape}", 'yellow')
            cprint(f"masks shape: {masks.shape}", 'yellow')
            robot_point_num = np.sum(masks[0] == 1)
            cprint(f"robot_point_num first frame: {robot_point_num}", 'yellow')
            object_point_num = np.sum(masks[0] == 2)
            cprint(f"object_point_num first frame: {object_point_num}", 'yellow')
            target_point_num = np.sum(masks[0] == 3)
            cprint(f"backgournd_point_num first frame: {target_point_num}", 'yellow')
    

    def parse_demo_single(self):
        traj_id = self.parsed_demo_result.traj_id
        src_object_init_pose = self.src_demo_config.src_object_init_poses[0]
        src_mesh_path = self.src_demo_config.src_mesh_paths[0]
        src_mesh_scale = self.src_demo_config.src_mesh_scales[0]
        skill_split = self.src_demo_config.skill_splits[0]
        grasp_split = self.src_demo_config.grasp_splits[0]

        assert self.parsed_demo_result.traj_id is not None, "Please load the demo first using load_demo()"
        assert self.parsed_demo_result.pointclouds is not None, "Please load the demo first using load_demo()"
        assert self.parsed_demo_result.actions is not None, "Please load the demo first using load_demo()"
        assert self.parsed_demo_result.ee_states is not None, "Please load the demo first using load_demo()"
        src_actions = self.parsed_demo_result.actions
        src_ee_states = self.parsed_demo_result.ee_states

        if len(src_object_init_pose) != 7:
            raise ValueError("Source object initial pose must be a list of 7 floats [x, y, z, qw, qx, qy, qz]")
        src_object_init_pose = np.array(src_object_init_pose, dtype=np.float32)

        # ----------------------------------------------------------------------
        # Load local keypoint (human annotated) poses
        # ----------------------------------------------------------------------
        cprint(f"Loading local affording point and function point from {src_mesh_path}", "yellow")
        keypoint_path = os.path.join(os.path.dirname(src_mesh_path), "keypoint.txt")
        keypoints = load_keypoints_from_txt(keypoint_path) 
        afford_pos_local = keypoints['afford pos'] * src_mesh_scale
        function_pos_local = keypoints['function pos'] * src_mesh_scale

        # ----------------------------------------------------------------------
        # Compute local offset
        # ----------------------------------------------------------------------
        if len(skill_split) != 2:
            raise ValueError("Please provide a valid skill split list with two elements [start, end]")
        src_grasp_start_frame, src_grasp_end_frame = grasp_split
        src_skill_start_frame, src_skill_end_frame = skill_split

        src_grasp_time_in_segment, src_release_time = get_grasp_time(src_actions[src_grasp_start_frame:src_grasp_end_frame]), get_release_time(src_actions) # (int,) Grasp and release time in the action sequence
        src_grasp_time = src_grasp_start_frame + src_grasp_time_in_segment

        # Grasp segment local offset
        src_grasp_split_ee_world = src_ee_states[src_grasp_start_frame: src_grasp_end_frame]
        src_grasp_split_local = world_quat_to_local_quat_seq(src_grasp_split_ee_world, src_object_init_pose)
        grasp_split_offset_local = src_grasp_split_local.copy() 
        grasp_split_offset_local[..., :3] -= afford_pos_local
        src_grasp_pose_local = src_grasp_split_local[src_grasp_time_in_segment]
        src_grasp_pose_world = src_grasp_split_ee_world[src_grasp_time_in_segment]

        # Skill segment world 
        src_skill_split_ee_world = src_ee_states[src_skill_start_frame: src_skill_end_frame]
        # src_skill_split_ee_local = world_quat_to_local_quat(src_skill_split_ee_world, src_object_init_pose)
        src_function_pose_local = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        src_function_pose_local[:3] += function_pos_local
        # src_skill_split_function_local = to_new_poses(
        #     reference_poses=src_skill_split_ee_local.copy(),
        #     target_pose=src_function_pose_local,
        #     anchor_pose=src_grasp_pose_local,
        #     quat=True,
        # )
        # src_skill_split_function_offset_local = src_skill_split_function_local - src_function_pose_local
        src_skill_split_function_world = to_new_poses(
            reference_poses=src_skill_split_ee_world.copy(),
            target_pose=src_function_pose_local,
            anchor_pose=src_grasp_pose_local,
            quat=True,
        )

        if self.debug >= 1:
            cprint(f"Parsed demo for trajectory ID {traj_id}", "yellow")
            cprint(f"Grasp Time: {src_grasp_time}, Release Time: {src_release_time}", "yellow")
            cprint(f"Grasp split local offset shape: {grasp_split_offset_local.shape}", "yellow")
            cprint(f"Source Grasp Pose local: {src_grasp_pose_local}", "yellow")
            # cprint(f"Source Skill Split Function Local Offset shape: {src_skill_split_function_offset_local.shape}, value: {src_skill_split_function_offset_local[::10]}", "yellow")
            cprint(f"Source Skill Split Function World shape: {src_skill_split_function_world.shape}", "yellow")
        
        self.parsed_demo_result.src_grasp_time_in_segment = src_grasp_time - src_grasp_start_frame
        self.parsed_demo_result.src_release_pose_world = src_ee_states[src_release_time]
        self.parsed_demo_result.src_grasp_pose_local = src_grasp_pose_local
        self.parsed_demo_result.grasp_seg_ee_offset_local = grasp_split_offset_local
        self.parsed_demo_result.skill_seg_func_world = src_skill_split_function_world
        self.parsed_demo_result.src_grasp_split = (src_grasp_start_frame, src_grasp_end_frame)
        self.parsed_demo_result.src_skill_split = (src_skill_start_frame, src_skill_end_frame)
        return self.parsed_demo_result


    def parse_demo_two(self):
        traj_id = self.parsed_demo_result.traj_id
        src_object_init_pose_l = self.src_demo_config.src_object_init_poses[0]
        src_object_init_pose_r = self.src_demo_config.src_object_init_poses[1]
        src_mesh_path_l = self.src_demo_config.src_mesh_paths[0]
        src_mesh_path_r = self.src_demo_config.src_mesh_paths[1]
        src_mesh_scale_l = self.src_demo_config.src_mesh_scales[0]
        src_mesh_scale_r = self.src_demo_config.src_mesh_scales[1]
        grasp_split_l = self.src_demo_config.grasp_splits[0]
        skill_split_l = self.src_demo_config.skill_splits[0]
        grasp_split_r = self.src_demo_config.grasp_splits[1]
        skill_split_r = self.src_demo_config.skill_splits[1]

        assert self.parsed_demo_result.traj_id is not None, "Please load the demo first using load_demo()"
        assert self.parsed_demo_result.actions is not None, "Please load the demo first using load_demo()"
        assert self.parsed_demo_result.ee_states is not None, "Please load the demo first using load_demo()"
        assert self.parsed_demo_result.pointclouds is not None, "Please load the demo first using load_demo()"
        assert self.parsed_demo_result.ee_states is not None, "Please load the demo first using load_demo()"
        src_actions = self.parsed_demo_result.actions
        src_ee_states = self.parsed_demo_result.ee_states

        if len(src_object_init_pose_l) != 7 or len(src_object_init_pose_r) != 7:
            raise ValueError("Source object initial pose must be a list of 7 floats [x, y, z, qw, qx, qy, qz]")
        src_object_init_pose_l = np.array(src_object_init_pose_l, dtype=np.float32)
        src_object_init_pose_r = np.array(src_object_init_pose_r, dtype=np.float32)

        # ----------------------------------------------------------------------
        # Load local keypoint (human annotated) poses
        # ----------------------------------------------------------------------
        cprint(f"Loading local affording point and function point from {src_mesh_path_l} and {src_mesh_path_r}", "yellow")
        keypoint_path_l = os.path.join(os.path.dirname(src_mesh_path_l), "keypoint.txt")
        keypoint_path_r = os.path.join(os.path.dirname(src_mesh_path_r), "keypoint.txt")
        keypoints_l = load_keypoints_from_txt(keypoint_path_l)
        keypoints_r = load_keypoints_from_txt(keypoint_path_r)
        afford_pos_local_l = keypoints_l['afford pos'] * src_mesh_scale_l
        function_pos_local_l = keypoints_l['function pos'] * src_mesh_scale_l
        afford_pos_local_r = keypoints_r['afford pos'] * src_mesh_scale_r
        function_pos_local_r = keypoints_r['function pos'] * src_mesh_scale_r

        # ----------------------------------------------------------------------
        # Compute local offset
        # ----------------------------------------------------------------------
        # src_grasp_time_l = get_grasp_time(src_actions[grasp_split_start_l : grasp_split_end_l])
        # src_release_time_l = get_release_time(src_actions[skill_split_end_l : grasp_split_start_r])
        # src_grasp_time_r = get_grasp_time(src_actions[grasp_split_start_r : grasp_split_end_r])
        # src_release_time_r = get_release_time(src_actions[skill_split_end_r:])
        if len(grasp_split_l) != 2 or len(skill_split_l) != 2 or len(grasp_split_r) != 2 or len(skill_split_r) != 2:
            raise ValueError("Please provide a valid grasp split and skill split list with two elements [start, end]")
        src_grasp_start_frame_l, src_grasp_end_frame_l = grasp_split_l
        src_skill_start_frame_l, src_skill_end_frame_l = skill_split_l
        src_grasp_start_frame_r, src_grasp_end_frame_r = grasp_split_r
        src_skill_start_frame_r, src_skill_end_frame_r = skill_split_r

        src_grasp_time_in_segment_l = get_grasp_time(src_actions[src_grasp_start_frame_l : src_grasp_end_frame_l])
        src_grasp_time_l = src_grasp_start_frame_l + src_grasp_time_in_segment_l

        src_release_time_l = get_release_time(
            src_actions[src_skill_start_frame_l: src_grasp_start_frame_r]
        ) + src_skill_start_frame_l

        src_grasp_time_in_segment_r = get_grasp_time(src_actions[src_grasp_start_frame_r : src_grasp_end_frame_r])
        src_grasp_time_r = src_grasp_start_frame_r + src_grasp_time_in_segment_r
        src_release_time_r = get_release_time(
            src_actions[src_skill_start_frame_r:]) + src_skill_start_frame_r

        # Grasp segment local offset
        src_grasp_split_ee_world_l = src_ee_states[src_grasp_start_frame_l : src_grasp_end_frame_l]
        src_grasp_split_local_l = world_quat_to_local_quat_seq(src_grasp_split_ee_world_l, src_object_init_pose_l)
        grasp_split_offset_local_l = src_grasp_split_local_l.copy() 
        grasp_split_offset_local_l[..., :3] -= afford_pos_local_l
        src_grasp_pose_local_l = src_grasp_split_local_l[src_grasp_time_in_segment_l]
        src_grasp_pose_world_l = src_grasp_split_ee_world_l[src_grasp_time_in_segment_l]

        src_grasp_split_ee_world_r = src_ee_states[src_grasp_start_frame_r : src_grasp_end_frame_r]
        src_grasp_split_local_r = world_quat_to_local_quat_seq(src_grasp_split_ee_world_r, src_object_init_pose_r)
        grasp_split_offset_local_r = src_grasp_split_local_r.copy() 
        grasp_split_offset_local_r[..., :3] -= afford_pos_local_r
        src_grasp_pose_local_r = src_grasp_split_local_r[src_grasp_time_in_segment_r]
        src_grasp_pose_world_r = src_grasp_split_ee_world_r[src_grasp_time_in_segment_r]

        # Skill segment world
        src_skill_split_ee_world_l = src_ee_states[src_skill_start_frame_l : src_skill_end_frame_l]
        src_function_pose_local_l = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        src_function_pose_local_l[:3] += function_pos_local_l
        src_skill_split_function_world_l = to_new_poses(
            reference_poses=src_skill_split_ee_world_l.copy(),
            target_pose=src_function_pose_local_l,
            anchor_pose=src_grasp_pose_local_l,
            quat=True,
        )
        src_skill_split_ee_world_r = src_ee_states[src_skill_start_frame_r : src_skill_end_frame_r]
        src_function_pose_local_r = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        src_function_pose_local_r[:3] += function_pos_local_r
        src_skill_split_function_world_r = to_new_poses(
            reference_poses=src_skill_split_ee_world_r.copy(),
            target_pose=src_function_pose_local_r,
            anchor_pose=src_grasp_pose_local_r,
            quat=True,
        )

        if self.debug >= 1:
            cprint(f"Parsed demo for trajectory ID {traj_id}", "yellow")
            cprint(f"Grasp time Left: {src_grasp_time_l}, Release time Left: {src_release_time_l}", "yellow")
            cprint(f"Grasp time Right: {src_grasp_time_r}, Release time Right: {src_release_time_r}", "yellow")
            cprint(f"Grasp split local offset Shape Left: {grasp_split_offset_local_l.shape}, Right: {grasp_split_offset_local_r.shape}", "yellow")
            cprint(f"Source Grasp Pose Local Left: {src_grasp_pose_local_l}, Right: {src_grasp_pose_local_r}", "yellow")
            cprint(f"Source Skill Split Function World Left: {src_skill_split_function_world_l.shape}, Right: {src_skill_split_function_world_r.shape}", "yellow")
        
        # Save to parsed demo result
        self.parsed_demo_result.src_grasp_time_in_segment_l = src_grasp_time_in_segment_l
        self.parsed_demo_result.src_release_pose_world_l = src_ee_states[src_release_time_l]
        self.parsed_demo_result.src_grasp_pose_local_l = src_grasp_pose_local_l
        self.parsed_demo_result.grasp_seg_ee_offset_local_l = grasp_split_offset_local_l
        self.parsed_demo_result.skill_seg_func_world_l = src_skill_split_function_world_l
        self.parsed_demo_result.src_grasp_split_l = (src_grasp_start_frame_l, src_grasp_end_frame_l)
        self.parsed_demo_result.src_skill_split_l = (src_skill_start_frame_l, src_skill_end_frame_l)

        self.parsed_demo_result.src_grasp_time_in_segment_r = src_grasp_time_r - src_grasp_start_frame_r
        self.parsed_demo_result.src_release_pose_world_r = src_ee_states[src_release_time_r]
        self.parsed_demo_result.src_grasp_pose_local_r = src_grasp_pose_local_r
        self.parsed_demo_result.grasp_seg_ee_offset_local_r = grasp_split_offset_local_r
        self.parsed_demo_result.skill_seg_func_world_r = src_skill_split_function_world_r
        self.parsed_demo_result.src_grasp_split_r = (src_grasp_start_frame_r, src_grasp_end_frame_r)
        self.parsed_demo_result.src_skill_split_r = (src_skill_start_frame_r, src_skill_end_frame_r)
        return self.parsed_demo_result