import gymnasium as gym
import torch
import numpy as np
import pytorch3d.ops as torch3d_ops
import open3d as o3d
from termcolor import cprint
from functools import partial
from maniaug3d.common.pointcloud.pointcloud_process import PointCloudProcessor
from maniaug3d.common.pointcloud.pointcloud_sampling import uniform_sampling_torch
from maniaug3d.common.pointcloud.pointcloud_sampling import (
    farthest_point_sampling,
    voxel_grid_sampling,
    pad_or_sample_to_num,
    multiplicative_gaussian_noise,
    crop,
    segment,
    crop_np,
    segment_np,
    shuffle
)

@DeprecationWarning
class PointCloudPreDownSampleWrapper(gym.Wrapper):
    def __init__(
        self, 
        env, 
        num_points,
        zfar=None,
        znear=None,
        workspace=None,
    ):
        super().__init__(env)
        self.num_points = num_points
        self.zfar = zfar
        self.znear = znear
        self.workspace = workspace 
        if self.zfar and self.znear:
            self.crop = partial(self.crop_frustrum, zfar=self.zfar, znear=self.znear)
        elif self.workspace:
            self.crop = partial(self.crop_workspace, workspace=self.workspace)
        else:
            raise ValueError("Either zfar and znear or workspace must be provided.")
    
    def crop_workspace(self, pointcloud, workspace):
        """Crop the pointcloud within the given workspace (only x axis considered since the pointcloud are in world frame).

        Args:
            pointcloud (torch.tensor): Shape of (num_env, num_points, 8).
            workspace (torch.tensor): Tuple shape of (3, 2) representing the workspace limits in x, y, z axis.

        Returns:
            cropped_pointcloud (torch.tensor): Shape of (num_env, cropped_num_points, 8).
        """
        pointcloud_xyz = pointcloud[..., :3]
        indices_in_workspace = torch.where(
            (pointcloud_xyz[..., 0] >= workspace[0][0])
            & (pointcloud_xyz[..., 0] <= workspace[0][1])
        )
        cropped_pointcloud = pointcloud[indices_in_workspace]
        if len(cropped_pointcloud.shape) == 2:
            cropped_pointcloud = cropped_pointcloud.unsqueeze(0)
        return cropped_pointcloud
    

    def crop_frustrum(self, pointcloud, zfar=0.5, znear=0.01):
        pointcloud_xyz = pointcloud[..., :3]
        indices_in_frustrum = torch.where(
            (pointcloud_xyz[..., 2] >= znear)
            & (pointcloud_xyz[..., 2] <= zfar)
        )
        cropped_pointcloud = pointcloud[indices_in_frustrum]
        if len(cropped_pointcloud.shape) == 2:
            cropped_pointcloud = cropped_pointcloud.unsqueeze(0)
        return cropped_pointcloud
    
    def reset(
        self,
        *args,
        seed,
        options,
        **kwargs,
    ):
        obs, info = super().reset(*args, seed=seed, options=options, **kwargs)
        obs_with_props = torch.concat([
            obs["pointcloud"]["xyzw"],
            obs["pointcloud"]["rgb"],
            obs["pointcloud"]["segmentation"]
        ], dim=-1)
        cropped_obs = self.crop(obs_with_props)
        downsampled_obs = uniform_sampling_torch(cropped_obs, num_points=self.num_points)
        obs["pointcloud"]["xyzw"] = downsampled_obs[..., :4]
        obs["pointcloud"]["rgb"] = downsampled_obs[..., 4:7]
        obs["pointcloud"]["segmentation"] = downsampled_obs[..., 7:8]

        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        obs_with_props = torch.concat([
            obs["pointcloud"]["xyzw"],
            obs["pointcloud"]["rgb"],
            obs["pointcloud"]["segmentation"]
        ], dim=-1)

        cropped_obs = self.crop(obs_with_props)
        downsampled_obs = uniform_sampling_torch(cropped_obs, num_points=self.num_points)

        obs["pointcloud"]["xyzw"] = downsampled_obs[..., :4]
        obs["pointcloud"]["rgb"] = downsampled_obs[..., 4:7]
        obs["pointcloud"]["segmentation"] = downsampled_obs[..., 7:8]

        return obs, reward, terminated, truncated, info


class PointCloudDownSampleWrapper(gym.Wrapper):
    def __init__(
        self, 
        env, 
        num_points,
        crop_method='crop',
        downsample_method='voxel',
        noise_level=1.0,
    ):
        super().__init__(env)
        self.num_points = num_points
        self.crop_method = crop_method
        self.downsample_method = downsample_method
        self.noise_level = noise_level
        self.workspace = self.env.unwrapped.WORKSPACE
        self.robot_indices = self.env.unwrapped.ROBOT_INDICES
        self.tool_indices = self.env.unwrapped.TOOL_INDICES
        self.goal_indices = self.env.unwrapped.GOAL_INDICES
        self.task_relevant_indices = self.robot_indices + self.tool_indices + self.goal_indices
    
    def _crop(self, pointcloud, workspace=None, mask=None):
        if self.crop_method == "crop":
            assert workspace is not None, "Workspace must be provided for cropping."
            pointcloud = crop(pointcloud, workspace=workspace)
            return pointcloud
        
        elif self.crop_method == "segment":
            raise NotImplementedError
            assert mask is not None, "Mask must be provided for segmentation."
            pointcloud = segment(pointcloud, mask=mask)
            return pointcloud

        else:
            raise ValueError(f"Unknown crop method: {self.crop_method}")

    def _downsample(self, pointcloud):
        if self.downsample_method == "farthest":
            sampled_points, indices = farthest_point_sampling(pointcloud, num_points=self.num_points)
            
        elif self.downsample_method == "voxel":
            grid_points, indices = voxel_grid_sampling(pointcloud[0])
            sampled_indices = np.random.choice(grid_points.shape[0], self.num_points, replace=True)
            sampled_points = grid_points[sampled_indices]
            sampled_points = sampled_points.unsqueeze(0)
        
        elif self.downsample_method == "uniform":
            sampled_points = uniform_sampling_torch(pointcloud, num_points=self.num_points)

        sampled_points = shuffle(sampled_points.squeeze(0)).unsqueeze(0) #jiawei(6.19): duplicate shuffle maybe

        return sampled_points

    def get_task_relevant_mask(self, segmentation):
        """Get a mask for task-relevant objects based on their segmentation indices."""
        mask = torch.zeros_like(segmentation, dtype=torch.bool)
        for idx in self.task_relevant_indices:
            mask |= (segmentation == idx)
        return mask
    
    def reset(
        self,
        *args,
        seed,
        options,
        **kwargs,
    ):
        obs, info = super().reset(*args, seed=seed, options=options, **kwargs)
        obs_with_props = torch.concat([
            obs["pointcloud"]["xyzw"],
            obs["pointcloud"]["rgb"],
            obs["pointcloud"]["segmentation"]
        ], dim=-1)

        segmentation = obs_with_props[..., 7:8]
        mask = self.get_task_relevant_mask(segmentation)
        out_obs = self._crop(obs_with_props, workspace=self.workspace, mask=mask)
        out_obs = self._downsample(out_obs)

        if self.noise_level > 0:
            noise = multiplicative_gaussian_noise(out_obs[..., :3].shape, noise_level=self.noise_level)
            out_obs[..., :3] *= torch.from_numpy(noise).to(out_obs.device)

        obs["pointcloud"]["xyzw"] = out_obs[..., :4]
        obs["pointcloud"]["rgb"] = out_obs[..., 4:7]
        obs["pointcloud"]["segmentation"] = out_obs[..., 7:8]

        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        obs_with_props = torch.concat([
            obs["pointcloud"]["xyzw"],
            obs["pointcloud"]["rgb"],
            obs["pointcloud"]["segmentation"]
        ], dim=-1)

        segmentation = obs_with_props[..., 7:8]
        mask = self.get_task_relevant_mask(segmentation)
        out_obs = self._crop(obs_with_props, workspace=self.workspace, mask=mask)
        out_obs = self._downsample(out_obs)

        if self.noise_level > 0:
            noise = multiplicative_gaussian_noise(out_obs[..., :3].shape, noise_level=self.noise_level)
            out_obs[..., :3] *= torch.from_numpy(noise).to(out_obs.device)

        obs["pointcloud"]["xyzw"] = out_obs[..., :4]
        obs["pointcloud"]["rgb"] = out_obs[..., 4:7]
        obs["pointcloud"]["segmentation"] = out_obs[..., 7:8]

        return obs, reward, terminated, truncated, info



if __name__ == "__main__":
    from simulation.envs.tasks.teapot_env import KettleEnv
    from maniaug3d.common.visual.visualization import PointCloudTrajVisualizer
    env = gym.make(
        "Kettle",
        obs_mode="pointcloud",
        control_mode="pd_ee_pose",
        render_mode="rgb_array",
        reward_mode="none",
        enable_shadow=True,
        object_id=4,
    )

    # --------------------------------------------------------------------------
    # Test Pre-DownSampleWrapper
    # --------------------------------------------------------------------------
    env = PointCloudDownSampleWrapper(
        env,
        num_points=1024,
        crop_method='crop',
        downsample_method='uniform',
        noise_level=1.0,
    )
   
    pcd = {}
    for _ in range(8):
        obs, info = env.reset(seed=0, options=dict(grid=True))
        print(obs["pointcloud"]["xyzw"].shape)
        print(obs["pointcloud"]["rgb"].shape)
        for i in range(10):
            action = np.random.randn(7) * 0.01
            obs, reward, terminated, truncated, info = env.step(action)
            points = obs["pointcloud"]["xyzw"][0, :, :3].cpu().numpy()
            rgb = obs["pointcloud"]["rgb"][0].cpu().numpy() / 255.0
            print("rgb shape:", rgb.shape)
            pcd[i] = (points, rgb)
        
        viewer = PointCloudTrajVisualizer(pcd, add_frame_axis=True)
        viewer.run()