import numpy as np
import torch
import transforms3d
from termcolor import cprint

from .torch_jit_utils import matrix_to_quaternion

def quat_to_matrix_batch(q):
    N, D = q.shape
    assert D == 4, "Input must be a batch of quaternions"

    # Normalize quaternion
    q = q / np.linalg.norm(q, axis=1, keepdims=True) 

    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # Calculate matrix elements
    m00 = 1 - 2*y**2 - 2*z**2
    m01 = 2*x*y - 2*w*z
    m02 = 2*x*z + 2*w*y

    m10 = 2*x*y + 2*w*z
    m11 = 1 - 2*x**2 - 2*z**2
    m12 = 2*y*z - 2*w*x

    m20 = 2*x*z - 2*w*y
    m21 = 2*y*z + 2*w*x
    m22 = 1 - 2*x**2 - 2*y**2

    # Create rotation matrix
    matrix = np.stack([m00, m01, m02, m10, m11, m12, m20, m21, m22], axis=1).reshape(N, 3, 3)
    return matrix


def quat_pose_to_trans_mat(pose_quat: np.ndarray):
    if len(pose_quat.shape) == 1:
        assert pose_quat.shape[0] == 7, "Input must be a 7-element array representing a pose."
        pose_mat = np.zeros((4, 4))
        pose_mat[:3, :3] = quat_to_matrix_batch(pose_quat[None, 3:7])[0]
        pose_mat[:3, 3] = pose_quat[:3]
        pose_mat[3, 3] = 1.0
        return pose_mat
    
    elif len(pose_quat.shape) == 2:
        assert pose_quat.shape[1] == 7, "Input must be a Nx7 array where N is the number of poses."
        pose_mat = np.zeros((pose_quat.shape[0], 4, 4))
        pose_mat[:, :3, :3] = quat_to_matrix_batch(pose_quat[:, 3:7])
        pose_mat[:, :3, 3] = pose_quat[:, :3]
        pose_mat[:, 3, 3] = 1.0
        return pose_mat
    
    else:
        raise ValueError(f"Invalid input shape: {pose_quat.shape}")


def local_quat_to_world_quat(local_quat: np.ndarray, ref_global_pose: np.ndarray):
    """
    Convert a local quaternion to a global quaternion using a transformation matrix.
    
    Args:
        local_quat (numpy.array): Local quaternion pose in format [x, y, z, rw, rx, ry, rz]
        global_pose (numpy.array): Global transformation matrix in format [4, 4] or quat_pose in format [x, y, z, rw, rx, ry, rz]
    Returns:
        numpy.array: Global quaternion pose in format [x, y, z, rw, rx, ry, rz]
    """
    local_mat = quat_pose_to_trans_mat(local_quat)
    if len(ref_global_pose.shape) == 1:
        ref_global_mat = quat_pose_to_trans_mat(ref_global_pose)
    elif len(ref_global_pose.shape) == 2:
        ref_global_mat = ref_global_pose
    global_mat = ref_global_mat @ local_mat
    return trans_mat_to_quat_pose(global_mat)


def world_quat_to_local_quat(world_quat: np.ndarray, ref_global_pose: np.ndarray):
    """
    Convert a global quaternion to a local quaternion relative to a reference frame.

    Args:
        world_quat (numpy.array): Global quaternion pose in format [x, y, z, rw, rx, ry, rz].
        ref_global_pose (numpy.array): Global transformation matrix of the reference frame in format 
                                     [4, 4] or its quat_pose in format [x, y, z, rw, rx, ry, rz].

    Returns:
        numpy.array: Local quaternion pose in format [x, y, z, rw, rx, ry, rz].
    """
    world_mat = quat_pose_to_trans_mat(world_quat)

    if len(ref_global_pose.shape) == 1:
        ref_global_mat = quat_pose_to_trans_mat(ref_global_pose)
    elif len(ref_global_pose.shape) == 2:
        ref_global_mat = ref_global_pose
    ref_global_mat_inv = np.linalg.inv(ref_global_mat)
    local_mat = ref_global_mat_inv @ world_mat
    return trans_mat_to_quat_pose(local_mat)


def local_quat_to_world_quat_seq(local_quat_seq: np.ndarray, ref_global_pose: np.ndarray):
    local_mat_seq = quat_pose_to_trans_mat(local_quat_seq)
    if len(ref_global_pose.shape) == 1:
        ref_global_mat = quat_pose_to_trans_mat(ref_global_pose)
    elif len(ref_global_pose.shape) == 2:
        ref_global_mat = ref_global_pose
    global_mat_seq = ref_global_mat[None, :, :] @ local_mat_seq
    return trans_mat_to_quat_pose(global_mat_seq)


def world_quat_to_local_quat_seq(world_quat_seq: np.ndarray, ref_global_pose: np.ndarray):
    world_mat_seq = quat_pose_to_trans_mat(world_quat_seq)
    if len(ref_global_pose.shape) == 1:
        ref_global_mat = quat_pose_to_trans_mat(ref_global_pose)
    elif len(ref_global_pose.shape) == 2:
        ref_global_mat = ref_global_pose
    ref_global_mat_inv = np.linalg.inv(ref_global_mat)
    local_mat_seq = ref_global_mat_inv[None, :, :] @ world_mat_seq
    return trans_mat_to_quat_pose(local_mat_seq)


def local_pos_to_world_pos(local_pos: np.ndarray, ref_global_pose: np.ndarray):
    local_pos = np.concatenate([local_pos, np.array([1.0])]) if local_pos.ndim == 1 else np.concatenate([local_pos, np.ones((local_pos.shape[0], 1))], axis=-1)
    if len(ref_global_pose.shape) == 1:
        ref_global_mat = quat_pose_to_trans_mat(ref_global_pose)
    elif len(ref_global_pose.shape) == 2:
        ref_global_mat = ref_global_pose
    global_pos = ref_global_mat @ local_pos.T
    return global_pos[:3].T if local_pos.ndim == 1 else global_pos[:, :3]


def trans_mat_to_quat_pose(pose_mat: np.ndarray):
    if len(pose_mat.shape) == 2:
        assert pose_mat.shape == (4, 4), "Input must be a 4x4 transformation matrix."
        quat = np.zeros(7)
        quat[:3] = pose_mat[:3, 3]
        quat[3:7] = transforms3d.quaternions.mat2quat(pose_mat[:3, :3])
        return quat
    
    elif len(pose_mat.shape) == 3:
        assert pose_mat.shape[1:] == (4, 4), "Input must be a Nx4x4 array where N is the number of poses."
        quats = np.zeros((pose_mat.shape[0], 7))
        quats[:, :3] = pose_mat[:, :3, 3]
        quats[:, 3:7] = matrix_to_quaternion(torch.tensor(pose_mat[:, :3, :3])).numpy()
        return quats
    else:
        raise ValueError(f"Invalid input shape: {pose_mat.shape}")


def quat_to_rpy_local(poses):
    quat_poses = poses.copy()
    rpy_poses = np.zeros((quat_poses.shape[0], 6))
    rpy_poses[:, :3] = quat_poses[:, :3] 
    for i in range(quat_poses.shape[0]):
        rpy_pose_r, rpy_pose_p, rpy_pose_y = transforms3d.euler.quat2euler(quat_poses[i, 3:], axes='rxyz')
        rpy_poses[i, 3] = rpy_pose_r % (2 * np.pi)  
        rpy_poses[i, 4] = rpy_pose_p
        rpy_poses[i, 5] = rpy_pose_y
    return rpy_poses


def quat_to_rpy_global(poses):
    quat_poses = poses.copy()
    rpy_poses = np.zeros((quat_poses.shape[0], 6))
    rpy_poses[:, :3] = quat_poses[:, :3] 
    for i in range(quat_poses.shape[0]):
        rpy_pose_r, rpy_pose_p, rpy_pose_y = transforms3d.euler.quat2euler(quat_poses[i, 3:], axes='sxyz')
        rpy_poses[i, 3] = rpy_pose_r % (2 * np.pi)
        rpy_poses[i, 4] = rpy_pose_p
        rpy_poses[i, 5] = rpy_pose_y
    return rpy_poses

def rpy_local_to_quat(poses):
    rpy_poses = poses.copy()
    quat_poses = np.zeros((rpy_poses.shape[0], 7))
    quat_poses[:, :3] = rpy_poses[:, :3]
    for i in range(rpy_poses.shape[0]):
        quat = transforms3d.euler.euler2quat(rpy_poses[i, 3], rpy_poses[i, 4], rpy_poses[i, 5], axes='rxyz')
        quat_poses[i, 3:] = quat
    return quat_poses

def rpy_global_to_quat(poses):
    rpy_poses = poses.copy()
    quat_poses = np.zeros((rpy_poses.shape[0], 7))
    quat_poses[:, :3] = rpy_poses[:, :3]
    for i in range(rpy_poses.shape[0]):
        quat = transforms3d.euler.euler2quat(rpy_poses[i, 3], rpy_poses[i, 4], rpy_poses[i, 5], axes='sxyz')
        quat_poses[i, 3:] = quat
    return quat_poses


def to_new_tcp_states(new_tcp_pose_2_old_tcp_pose: np.ndarray, old_ee_states: np.ndarray, quat: bool = True):
    """
    Transform old end-effector states to new end-effector states.
    """
    assert new_tcp_pose_2_old_tcp_pose.shape == (4, 4)
    assert old_ee_states.shape[1] == 7
    return to_new_poses(old_ee_states, new_tcp_pose_2_old_tcp_pose, np.eye(4), quat=quat)


def to_new_poses(reference_poses: np.ndarray, target_pose: np.ndarray, anchor_pose: np.ndarray, quat: bool = False) -> np.ndarray:
    """
    Compute new `target_pose` sequence when `anchor_pose` follows `reference_poses`, where `target_pose` and `anchor_pose` are relatively static during moving.
    """
    target_pose = quat_pose_to_trans_mat(target_pose) if target_pose.ndim == 1 else target_pose
    anchor_pose = quat_pose_to_trans_mat(anchor_pose) if anchor_pose.ndim == 1 else anchor_pose
    reference_poses = quat_pose_to_trans_mat(reference_poses) if reference_poses.ndim == 2 else reference_poses
    T_B_to_A = np.linalg.inv(anchor_pose) @ target_pose  # T_B_to_A = poseB^{-1} * poseA
    poseA_seq = reference_poses @ T_B_to_A
    
    return trans_mat_to_quat_pose(poseA_seq) if quat else poseA_seq


def action_interpolate_quat(
    start_pose: np.ndarray,
    end_pose: np.ndarray,
    num_steps: int,
):
    """Slerp interpolation between two quaternion poses.

    Args:
        start_pose (np.ndarray): `(x, y, z, rw, rx, ry, rz)` format.
        end_pose (np.ndarray): `(x, y, z, rw, rx, ry, rz)` format.
        timesteps (int): Number of timesteps to interpolate.
    """
    start_quat = start_pose[3:]
    end_quat = end_pose[3:]
    start_pos = start_pose[:3]
    end_pos = end_pose[:3]

    interpolated_poses = []
    for t in range(num_steps):
        ratio = t / (num_steps - 1)
        interpolated_quat = slerp(start_quat, end_quat, ratio)
        interpolated_pos = lerp(start_pos, end_pos, ratio)
        interpolated_poses.append(np.concatenate([interpolated_pos, interpolated_quat]))

    return np.array(interpolated_poses)


def slerp(q0, q1, t):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = np.dot(q0, q1)
    dot = np.clip(dot, -1.0, 1.0) 
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    theta = np.arccos(dot)
    if theta < 1e-4:
        return q0
    # Slerp
    a = np.sin((1 - t) * theta) / np.sin(theta)
    b = np.sin(t * theta) / np.sin(theta)
    return a * q0 + b * q1


def lerp(p0, p1, t):
    return (1 - t) * p0 + t * p1



def replay_trajectory_w_aligned_function_vector(
    old_afford_path, 
    old_function_vector, 
    old_afford_vector, 
    new_function_vector, 
    new_afford_vector,
    save_ref_func_path=False,
):
    old_afford_path_mat = quat_pose_to_trans_mat(old_afford_path)
    old_function_vector_mat = quat_pose_to_trans_mat(old_function_vector)
    old_afford_vector_mat = quat_pose_to_trans_mat(old_afford_vector)
    new_function_vector_mat = quat_pose_to_trans_mat(new_function_vector)
    new_afford_vector_mat = quat_pose_to_trans_mat(new_afford_vector)

    reference_func_vectors_world = to_new_poses(
        reference_poses=old_afford_path_mat,
        target_pose=old_function_vector_mat,
        anchor_pose=old_afford_vector_mat, # (4, 4)
    )
    cprint(f"Last Reference function vectors in world frame: {reference_func_vectors_world[-1]}", "red")
    new_afford_path_mat = to_new_poses(
        reference_poses=reference_func_vectors_world,
        target_pose=new_afford_vector_mat, # (4, 4)
        anchor_pose=new_function_vector_mat, # (4, 4)
    )
    if not save_ref_func_path:
        return trans_mat_to_quat_pose(new_afford_path_mat)
    else:
        return trans_mat_to_quat_pose(new_afford_path_mat), reference_func_vectors_world


def abs_quat_real_part(quat_pose):
    """Ensure the real part of the quaternion is non-negative."""
    assert quat_pose.shape[-1] == 7, "Quaternion pose should have 7 dimensions (x, y, z, qw, qx, qy, qz)"
    real_part = quat_pose[..., 3]
    negative_mask = real_part < 0
    quat_pose[negative_mask, 3:] *= -1  # Flip the quaternion if the real part is negative

    return quat_pose