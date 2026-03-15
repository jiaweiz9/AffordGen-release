from dataclasses import dataclass
from typing import Optional, Sequence, Union
import numpy as np

@dataclass
class RobotConfig:
    urdf_path: str
    base_xyz: Sequence[float]
    base_quat: Sequence[float]
    init_qpos: Sequence[float]
    move_group: str
    srdf_path: str = ""

    package_keyword_replacement: str = ""
    # control_freq: Optional[float] = 10
    estimated_step_size: float = 0.02 # in meters
    joint_vel_limits: Optional[Union[Sequence[float], np.ndarray]] = None
    joint_acc_limits: Optional[Union[Sequence[float], np.ndarray]] = None

@dataclass
class RenderConfig:
    workspace: list[list[float]] # workspace is the bounding box of the point cloud
    # Camera parameters
    resolution: tuple[int, int]
    near: float
    far: float
    type: str = "Depth" # "PointCloud", "RGBD"
    intrinsic: Optional[np.ndarray] = None
    extrinsic: Optional[np.ndarray] = None

@dataclass
class SourceDemoConfig:
    robot_config: RobotConfig
    render_config: RenderConfig
    src_demo_path: str
    src_mesh_paths: list[str] # Shape: n
    src_mesh_scales: list[float] # Shape: n
    src_object_init_poses: list[list[float]] # Shape: (n, 7)
    skill_splits: list[list[int]] # Shape: (n, 2)
    grasp_splits: list[list[int]] # Shape: (n, 2)

@dataclass
class NewDemoConfig:
    new_object_mesh_paths: list[str] # Shape: n
    new_object_heights: list[float] # Shape: n
    new_mesh_scales: list[float] # Shape: n
    new_mesh_init_poses: list[list[float]] # Shape: (num_actors, 7)
    x_ranges: list[list[float]] # Shape: (num_actors, 2)
    y_ranges: list[list[float]] # Shape: (num_actors, 2)
    w_ranges: list[list[float]] # Shape: (num_actors, 2)
    n_demos: int
    model_name: str
    load_new_mesh_keypoint_from_model: bool

# @dataclass
# class NewDemoConfigParallel:
#     new_object_mesh_path_list: list[str]
#     new_object_height_list: list[float]
#     new_mesh_scale_list: list[float]
#     new_mesh_init_pose: list[float]
#     x_range: list[float]
#     y_range: list[float]
#     w_range: list[float]
#     n_samples_per_mesh: int
#     load_new_mesh_keypoint_from_model: bool
#     model_name: str
#     new_mesh_height_dim: Optional[list[int]] 
#     random_resize_scale: Optional[list[float]] = None
#     is_sim: bool = True

# @dataclass
# class NewDemoTwoConfigParallel:
#     new_object_mesh_path_list: list[str]
#     new_object_height_list: list[float]
#     new_mesh_scale_list: list[float]
#     new_mesh_init_pose_l: list[float]
#     new_mesh_init_pose_r: list[float]
#     x_range: list[float]
#     y_range: list[float]
#     w_range: list[float]
#     n_samples_per_mesh: int
#     load_new_mesh_keypoint_from_model: bool
#     model_name: str
#     new_mesh_height_dim: Optional[list[int]] 
#     random_resize_scale: Optional[list[float]] = None
#     is_sim: bool = True