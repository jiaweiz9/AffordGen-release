# provide some torch/numpy implementations for point cloud processing
# @Yanjie Ze
import torch
import numpy as np
import pytorch3d.ops as torch3d_ops

def farthest_point_sampling(pointcloud, num_points=1024):
    """Sample point cloud to a given number with **farthest point sampling**.

    Args:
        pointcloud (torch.Tensor or np.ndarray): Shape of (num_cloud, N, D).
        num_points (int, optional): Defaults to 1024.
        use_cuda (bool, optional): Defaults to True.

    Returns:
        sampled_pointcloud (torch.Tensor or np.ndarray): Shape of (num_cloud, num_points, D).
        indices (np.ndarray): Shape of (num_cloud, num_points).
    """
    if len(pointcloud.shape) == 2: 
        pointcloud = pointcloud[None, :, :]  # Add batch dimension
    assert len(pointcloud.shape) == 3, "pointcloud should be of shape (num_cloud, num_points, D)"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pointcloud_tensor = torch.from_numpy(pointcloud).to(device) if isinstance(pointcloud, np.ndarray) else pointcloud.to(device)
    points_xyz = pointcloud_tensor[..., :3] 
    K = num_points
    sampled_points, indices = torch3d_ops.sample_farthest_points(points=points_xyz, K=K, random_start_point=True) 
    indices_np = indices.cpu().numpy()
    indices_exp = indices[:, :, None].expand(-1, -1, pointcloud.shape[2]).to(pointcloud_tensor.device)

    sampled_pcd_tensor = torch.gather(pointcloud_tensor, dim=1, index=indices_exp)
    sampled_pcd = sampled_pcd_tensor.cpu().numpy() if isinstance(pointcloud, np.ndarray) else sampled_pcd_tensor.to(pointcloud.device)
    
    return sampled_pcd, indices_np


def farthest_point_sampling_heterogeneous(pointclouds, nums):
    """Sample multiple point clouds to a list of numbers with **farthest point sampling**.

    Args:
        pointclouds (torch.Tensor): Shape of (num_cloud, N, D).
        nums (torch.Tensor): Shape of (num_cloud,).
    Returns:
        sampled_pointclouds (torch.Tensor): Shape of (num_cloud, num_points, D).
        indices (np.ndarray): Shape of (num_cloud, num_points).
    """
    assert isinstance(nums, torch.Tensor)
    assert len(pointclouds) == len(nums)
    points_xyz = pointclouds[..., :3]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sampled_points, indices = torch3d_ops.sample_farthest_points(points=points_xyz, K=nums, random_start_point=True)
    return sampled_points, indices



def voxel_grid_sampling(pointcloud, grid_size=0.005):
    """
    A simple grid sampling function for point clouds.

    Args:
        pointcloud (torch.Tensor or np.ndarray): Shape of (N, D).
        grid_size (float, optional): Size of the voxel grid. Defaults to 0.005.

    Returns:
        sampled_pointcloud (torch.Tensor or np.ndarray): Shape of (num_points, D).
        indices (np.ndarray): Shape of (num_points).
    """
    assert len(pointcloud.shape) == 2, "pointcloud should be of shape (N, D)"
    pointcloud_np = pointcloud.cpu().numpy() if isinstance(pointcloud, torch.Tensor) else pointcloud

    coords = pointcloud_np[:, :3]
    scaled_coords = coords / grid_size
    grid_coords = np.floor(scaled_coords).astype(int)
    
    # Create unique grid keys
    keys = grid_coords[:, 0] + grid_coords[:, 1] * 10000 + grid_coords[:, 2] * 100000000
    
    # Select unique points based on grid keys
    _, indices = np.unique(keys, return_index=True)
    
    return pointcloud[indices], indices


def pad_or_sample_to_num(points, num_points):
    """
    Pads or samples points to a fixed number of points.

    Args:
        points (torch.Tensor): Input point cloud of shape (N, D). 
        num_points (int): Desired number of points.

    Returns:
        torch.Tensor: Point cloud of shape (num_points, D).
    """
    assert len(points.shape) == 2, "points should be of shape (N, D)"
    if isinstance(points, torch.Tensor):
        if points.shape[0] < num_points:
            padding = torch.zeros(num_points - points.shape[0], points.shape[1]).to(points.device)
            return torch.cat([points, padding], dim=0)
        else:
            indices = torch.randperm(points.shape[0])[:num_points]
            return points[indices]
    else:
        if points.shape[0] < num_points:
            padding = np.zeros((num_points - points.shape[0], points.shape[1]))
            return np.concatenate([points, padding], axis=0)
        else:
            indices = np.random.choice(points.shape[0], num_points)
            return points[indices]


def shuffle(points):
    """
    A simple shuttle function for point clouds.

    Args:
        points (torch.Tensor or np.ndarray): Shape of (N, D).
    
    Returns:
        shuffled_points (torch.Tensor or np.ndarray): Shape of (N, D).
    """
    if isinstance(points, torch.Tensor):
        return points[torch.randperm(points.shape[0])]
    else:
        return points[np.random.permutation(points.shape[0])]


def multiplicative_gaussian_noise(shape, noise_level=1.0):
    noise = np.random.randn(*shape) * 0.01 * noise_level
    return 1 + noise


def redensify_pointcloud(points: np.ndarray, upsample_factor=2, num_points=1024):
    upsampled_points = np.tile(points, (upsample_factor, 1)) # (num_points * upsample_factor, 3)
    upsampled_points = upsampled_points * multiplicative_gaussian_noise(upsampled_points.shape, noise_level=0.5)
    resampled_points, indices = farthest_point_sampling(upsampled_points, num_points=num_points, use_cuda=True)
    return resampled_points, indices % points.shape[0]


def crop(pointcloud, workspace):
    """Crop the pointcloud within the given workspace (only x axis considered since the pointcloud are in world frame).

    Args:
        pointcloud (torch.tensor or np.ndarray): Shape of (num_cloud, num_points, D).
        workspace (torch.tensor or np.ndarray): Tuple shape of (3, 2) representing the workspace limits in x, y, z axis.

    Returns:
        cropped_pointcloud (torch.tensor or np.ndarray): Shape of (num_cloud, cropped_num_points, D).
    """
    if isinstance(pointcloud, np.ndarray):
        pointcloud = torch.from_numpy(pointcloud)
    assert len(pointcloud.shape) == 3, "pointcloud should be of shape (num_cloud, num_points, D)"

    pointcloud_xyz = pointcloud[..., :3]
    indices_in_workspace = torch.where(
        (pointcloud_xyz[..., 0] >= workspace[0][0])
        & (pointcloud_xyz[..., 0] <= workspace[0][1])
        & (pointcloud_xyz[..., 1] >= workspace[1][0])
        & (pointcloud_xyz[..., 1] <= workspace[1][1])
        & (pointcloud_xyz[..., 2] >= workspace[2][0])
        & (pointcloud_xyz[..., 2] <= workspace[2][1])
    )
    cropped_pointcloud = pointcloud[indices_in_workspace]
    if len(cropped_pointcloud.shape) == 2:
        cropped_pointcloud = cropped_pointcloud.unsqueeze(0)
    return cropped_pointcloud


def segment(pointcloud, mask):
    """Crop the pointcloud within the given workspace (only x axis considered since the pointcloud are in world frame).

    Args:
        pointcloud (torch.tensor or np.ndarray): Shape of (num_cloud, num_points, D).
        mask (torch.tensor or np.ndarray): Shape of (num_cloud, num_points, 1) representing the mask for segmentation. 1 for object, 0 for background.

    Returns:
        cropped_pointcloud (torch.tensor or np.ndarray): Shape of (num_cloud, cropped_num_points, D).
    """
    if isinstance(pointcloud, np.ndarray):
        pointcloud = torch.from_numpy(pointcloud)
    assert len(pointcloud.shape) == 3, f"pointcloud should be of shape (num_cloud, num_points, D), but got {pointcloud.shape}"
    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)
    assert len(mask.shape) == 3, f"mask should be of shape (num_cloud, num_points, 1), but got {mask.shape}"

    relevant_indices = torch.where(mask == 1)
    segmented_pointcloud = pointcloud[relevant_indices[0], relevant_indices[1]]
    if len(segmented_pointcloud.shape) == 2:
        segmented_pointcloud = segmented_pointcloud.unsqueeze(0)
    return segmented_pointcloud

def crop_np(pointcloud, workspace):
    pointcloud_xyz = pointcloud[..., :3]
    indices_in_workspace = np.where(
        (pointcloud_xyz[..., 0] >= workspace[0][0])
        & (pointcloud_xyz[..., 0] <= workspace[0][1])
        & (pointcloud_xyz[..., 1] >= workspace[1][0])
        & (pointcloud_xyz[..., 1] <= workspace[1][1])
        & (pointcloud_xyz[..., 2] >= workspace[2][0])
        & (pointcloud_xyz[..., 2] <= workspace[2][1])
    )
    cropped_pointcloud = pointcloud[indices_in_workspace]
    return cropped_pointcloud

def segment_np(pointcloud, mask):
    if len(mask.shape) == 3:
        mask = mask.squeeze(-1)
    indices_in_workspace = np.where(mask == 1)
    segmented_pointcloud = pointcloud[indices_in_workspace[0]]
    return segmented_pointcloud

# provide some torch/numpy implementations for point cloud processing
# @Yanjie Ze

def shuffle_point_numpy(point_cloud, deep=True):
    B, N, C = point_cloud.shape
    indices = np.random.permutation(N)
    if deep:
        shuffled_point_cloud = np.stack([
            point_cloud[i, np.random.permutation(N), :] for i in range(B)
        ], axis=0)
        return shuffled_point_cloud
    else:
        return point_cloud[:, indices]

def pad_point_numpy(point_cloud, num_points):
    B, N, C = point_cloud.shape
    if num_points > N:
        num_pad = num_points - N
        pad_points = np.zeros((B, num_pad, C))
        point_cloud = np.concatenate([point_cloud, pad_points], axis=1)
        point_cloud = shuffle_point_numpy(point_cloud)
    return point_cloud

def uniform_sampling_numpy(point_cloud, num_points):
    B, N, C = point_cloud.shape
    # padd if num_points > N
    if num_points > N:
        return pad_point_numpy(point_cloud, num_points)
    
    # random sampling
    indices = np.random.permutation(N)[:num_points]
    sampled_points = point_cloud[:, indices]
    return sampled_points

def shuffle_point_torch(point_cloud):
    B, N, C = point_cloud.shape
    indices = torch.randperm(N)
    return point_cloud[:, indices]

def pad_point_torch(point_cloud, num_points):
    B, N, C = point_cloud.shape
    device = point_cloud.device
    if num_points > N:
        num_pad = num_points - N
        pad_points = torch.zeros(B, num_pad, C).to(device)
        point_cloud = torch.cat([point_cloud, pad_points], dim=1)
        point_cloud = shuffle_point_torch(point_cloud)
    return point_cloud

def uniform_sampling_torch(point_cloud, num_points):
    B, N, C = point_cloud.shape
    device = point_cloud.device
    # padd if num_points > N
    if num_points == N:
        return point_cloud
    if num_points > N:
        return pad_point_torch(point_cloud, num_points)
    
    # random sampling
    indices = torch.randperm(N)[:num_points]
    sampled_points = point_cloud[:, indices]
    return sampled_points
