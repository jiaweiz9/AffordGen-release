import os
from typing import List, Union, Tuple
import trimesh
import json, pathlib, enum
from concurrent.futures import ProcessPoolExecutor  

import sapien
from mani_skill.utils import sapien_utils
import numpy as np
from sapien import Pose as SapienPose
from mani_skill.utils.structs.pose import Pose as ManiSkillPose

def add_random_to_dimension(
    data: List[List[float]], 
    dims: List[int], 
    scale: Union[float, List[float]],  
    mode: str = 'norm', 
    repeat: int = 1
) -> List[List[float]]:
    if not data:
        return []
    
    n_features = len(data[0])
    for dim in dims:
        if dim >= n_features or dim < 0:
            raise ValueError(f"dim index {dim} out of (0-{n_features-1})")
    
    if isinstance(scale, (int, float)):
        scales = [float(scale)] * len(dims)
    elif isinstance(scale, list):
        if len(scale) != len(dims):
            raise ValueError("scale length should match dims length")
        scales = [float(s) for s in scale]
    else:
        raise TypeError("scale must be float or list of floats")
    
    new_data = []
    for _ in range(repeat):
        for sample in data:
            new_sample = sample.copy()
            for dim, current_scale in zip(dims, scales):
                if mode == 'norm':
                    perturbation = np.random.normal(0, current_scale)
                elif mode == 'uniform':
                    perturbation = np.random.uniform(-current_scale, current_scale)
                else:
                    raise ValueError("mode should be 'norm' or 'uniform'")
                
                new_sample[dim] += perturbation
            
            new_data.append(new_sample)
    
    return new_data


def make_xy_grid_pose(
    x_list: List[float],
    y_list: List[float],
    pose_init: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    # z_list: List[float] = None,
    # w_list: List[float] = None,
):
    grid = []
    for x in x_list:
        for y in y_list:
            pose = pose_init.copy()
            pose[0] += x
            pose[1] += y
            grid.append(pose)
    return grid

def sample_from_combined_intervals(a, b, c, d):
    length_ab = b - a
    length_cd = d - c
    total_length = length_ab + length_cd
    
    if np.random.rand() < length_ab / total_length:
        return np.random.uniform(a, b)
    else:
        return np.random.uniform(c, d)


def make_random_pose(
    init_pose: List[float],
    x_vec_range: List[float] = [-0.1, 0.1],
    y_vec_range: List[float] = [-0.1, 0.1],
    w_vec_range: Union[List[float], List[List[float]]] = [-np.pi / 2, np.pi / 2],
    num_samples: int = 10
):
    sampled_poses = []
    init_rot_sapien = SapienPose(
        q=np.array(init_pose[3:7])
    )
    for _ in range(num_samples):
        x_vec = np.random.uniform(x_vec_range[0], x_vec_range[1])
        y_vec = np.random.uniform(y_vec_range[0], y_vec_range[1])
        if isinstance(w_vec_range[0], list) and isinstance(w_vec_range[1], list):
            w_vec = sample_from_combined_intervals(
                w_vec_range[0][0], w_vec_range[0][1],
                w_vec_range[1][0], w_vec_range[1][1]
            )
            random_dq = np.array([np.cos(w_vec / 2), 0.0, 0.0, np.sin(w_vec / 2)])
        else:
            w_vec = np.random.uniform(w_vec_range[0], w_vec_range[1])
            random_dq = np.array([np.cos(w_vec / 2), 0.0, 0.0, np.sin(w_vec / 2)])

        new_pos = [init_pose[0] + x_vec, init_pose[1] + y_vec, init_pose[2]]
        new_rot = SapienPose(q=random_dq) * init_rot_sapien
        sampled_poses.append(np.array([*new_pos, *new_rot.get_q()]))
    return sampled_poses


def load_keypoints(obj_path):# -> dict[str, np.ndarray]:
    folder = os.path.dirname(obj_path)
    keypoint_path = os.path.join(folder, "keypoint.txt")
    keypoints = {}
    
    if os.path.exists(keypoint_path):
        with open(keypoint_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or ':' not in line:
                    continue
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                
                try:
                    if key.endswith('index'):
                        keypoints[key] = np.array(value.split(',')).astype(int)
                    else:
                        keypoints[key] = np.array(value).astype(np.float32)
                except Exception as e:
                    print(f"Parse Keypoint file error:{line} - {str(e)}")
    return keypoints


def save_keypoints_to_txt(keypoints: dict, filepath: str):
    """
    afford index: <index>
    function index: <index>
    afford pos: <x> <y> <z>
    function pos: <x> <y> <z>

    Args:
        keypoints (dict): Dictionary containing keypoint information.
                          Must contain four keys: 'afford index', 'function index', 
                          'afford pos', 'function pos'.
        filepath (str): Output txt file path.
    """
    keypoint_path = os.path.join(os.path.dirname(filepath), "keypoint.txt")
    try:
        # Convert numpy arrays to space-separated strings
        afford_pos_str = ' '.join(map(str, keypoints['afford pos']))
        function_pos_str = ' '.join(map(str, keypoints['function pos']))

        # Open file in 'w' (write) mode, with statement ensures file is properly closed
        with open(keypoint_path, 'w', encoding='utf-8') as f:
            f.write(f"afford index: {keypoints['afford index']}\n")
            f.write(f"function index: {keypoints['function index']}\n")
            f.write(f"afford pos: {afford_pos_str}\n")
            f.write(f"function pos: {function_pos_str}\n")
        
        print(f"Keypoints successfully saved to: {keypoint_path}")

    except KeyError as e:
        print(f"Error: Missing key {e} in dictionary. Cannot save file.")
    except Exception as e:
        print(f"Unknown error occurred while saving file: {e}")


def load_keypoints_from_txt(filepath: str):
    """
    Args:
        filepath (str): Path to the txt file storing keypoint information.

    Returns:
        dict: Dictionary containing keypoint information.
    """
    keypoint_path = filepath
    if not os.path.exists(keypoint_path):
        print(f"Error: File does not exist at '{keypoint_path}'")
        raise FileNotFoundError(f"Keypoint file not found: {keypoint_path}")

    keypoints = {}
    
    try:
        with open(keypoint_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
            # Create a temporary dictionary to store parsed strings
            parsed_data = {}
            for line in lines:
                if ':' in line:
                    key, value = line.split(':', 1)
                    parsed_data[key.strip()] = value.strip()

            # Convert parsed strings back to original data types
            keypoints['afford index'] = int(parsed_data.get('afford index', -1))
            keypoints['function index'] = int(parsed_data.get('function index', -1))
            
            # Parse numpy arrays
            afford_pos_list = [float(x) for x in parsed_data['afford pos'].split()]
            keypoints['afford pos'] = np.array(afford_pos_list)
            
            function_pos_list = [float(x) for x in parsed_data['function pos'].split()]
            keypoints['function pos'] = np.array(function_pos_list)

        print(f"Successfully loaded keypoints from {keypoint_path}.")
        return keypoints
    except Exception as e:
        print(f"Error reading keypoint file: {e}")
        raise e

def collect_obj_paths_from_folder(folder: str) -> List[str]:
    # collect all .obj files in the folder, up to 2 levels of subfolders
    obj_paths = []
    for root, _, files in os.walk(folder):
        for file in files:
            if (file.endswith('.obj') or file.endswith('.glb')) and 'urdf' not in file.lower():
                obj_paths.append(os.path.join(root, file))
                if len(obj_paths) >= 1000:  # limit to 1000 files
                    break
        if len(obj_paths) >= 1000:
            break
    return obj_paths

def generate_random_scales(num_scales: int, min: float, max: float):
    scale_list = []
    for i in range(num_scales):
        scale = np.random.uniform(min, max)
        scale_list.append(scale)
    return scale_list


def prepare_mesh_scale(init_scale: float, independent: bool, random_resize_scale: List[float], num_scales: int):
    if isinstance(init_scale, float):
        base_scale = [init_scale for _ in range(3)]
    elif isinstance(init_scale, list) and len(init_scale) == 3:
        base_scale = init_scale
    else:
        raise ValueError("init_scale must be a float or a list of three floats")
    
    scales = []
    if random_resize_scale is not None and len(random_resize_scale) == 2:
        if independent:
            scales = [
                [base_scale[0] * np.random.uniform(*random_resize_scale),
                 base_scale[1] * np.random.uniform(*random_resize_scale),
                 base_scale[2] * np.random.uniform(*random_resize_scale)]
                for _ in range(num_scales)
            ]
        else:
            for _ in range(num_scales):
                scale_factor = np.random.uniform(*random_resize_scale)
                scales.append([base_scale[0] * scale_factor,
                               base_scale[1] * scale_factor,
                               base_scale[2] * scale_factor]) 
    else:
        scales = [base_scale for _ in range(num_scales)]
    
    return scales

_global_dim = [0, 1]

def _get_height_global(obj_path, scale):
    try:
        if isinstance(scale, (int, float)):
            mesh = trimesh.load(obj_path, force='mesh')
            print(mesh.bounding_box.bounds)
            return -mesh.bounding_box.bounds[_global_dim[0]][_global_dim[1]] * scale
        elif len(scale) == 3:
            mesh = trimesh.load(obj_path, force='mesh')
            print(mesh.bounding_box.bounds)
            return -mesh.bounding_box.bounds[_global_dim[0]][_global_dim[1]] * scale[_global_dim[1]]
        else:
            raise ValueError("scale must be a float or a list of three floats")
    except Exception as e:
        print(f"Failed to load {obj_path}: {e}")
        return 0.0

def compute_obj_heights(
    obj_paths: List[str],
    scales: List[float] = 1.0,
    dim: List[int] = [0, 1],
    num_workers: int = 16,
):
    global _global_dim
    _global_dim = dim

    if isinstance(scales, (int, float)):
        scales = [float(scales) for _ in range(len(obj_paths))]
    assert len(obj_paths) == len(scales), "obj_paths and scales must have the same length"
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        heights = list(executor.map(_get_height_global, obj_paths, scales))
    return heights


def apply_random_scale(
    obj_paths: List[str],
    dim: List[int] = [0, 1],
    num_workers: int = 16,
    center_height_range: List[float] = [0.025, 0.11],
):
    center_heights = compute_obj_heights(
        obj_paths=obj_paths,
        scales=1.0,
        dim=dim,
        num_workers=num_workers,
    )
    new_scales = []
    new_heights = []
    for h in center_heights:
        target_h = np.random.uniform(center_height_range[0], center_height_range[1])
        if h > 0:
            new_scale = target_h / h
        else:
            new_scale = 1.0
        new_scales.append(new_scale)
        new_heights.append(h * new_scale)
    return new_scales, new_heights



def json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pathlib.Path):
        return str(o)
    if isinstance(o, enum.Enum):
        return o.value
    return str(o) 


def compute_intrinsic(resolution: Tuple[int, int], fov: Tuple[float, float]):
    width, height = resolution
    fx = width / (2 * np.tan(fov[0] / 2))
    fy = height / (2 * np.tan(fov[1] / 2))
    cx = width / 2
    cy = height / 2
    intrinsic = np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1]
    ])
    return intrinsic


def compute_extrinsic(eye: List[float], target: List[float]):
    pose: ManiSkillPose = sapien_utils.look_at(eye, target)
    return pose.to_transformation_matrix().cpu().numpy()[0]