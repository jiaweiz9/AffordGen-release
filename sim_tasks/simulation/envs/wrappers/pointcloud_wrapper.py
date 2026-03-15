import gymnasium as gym
import torch
import numpy as np
import open3d as o3d
from termcolor import cprint
from functools import partial
from fpsample import fps_npdu_kdtree_sampling
# from simulation.utils.pointcloud_sampling import (
#     farthest_point_sampling, voxel_grid_sampling, uniform_sampling_torch, shuffle, multiplicative_gaussian_noise, crop
# )

class PointCloudDownSampleWrapper(gym.Wrapper):
    def __init__(
        self, 
        env, 
        num_points,
        crop_method='crop',
        downsample_method='farthest',
        noise_level=1.0,
    ):
        super().__init__(env)
        self.num_points = num_points
        self.crop_method = crop_method
        self.downsample_method = downsample_method
        self.noise_level = noise_level
        self.workspace = self.env.unwrapped.WORKSPACE
    
    def _crop(self, pointcloud, workspace=None):
        assert self.crop_method == "crop", "Only 'crop' method is supported in this wrapper."
        assert workspace is not None, "Workspace must be provided for cropping."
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
        

    def _downsample(self, pointcloud):
        if self.downsample_method == "farthest":
            # sampled_points, indices = farthest_point_sampling(pointcloud, num_points=self.num_points)
            sampled_indices = fps_npdu_kdtree_sampling(pointcloud[0, :, :3].cpu().numpy(), self.num_points)
            
        # elif self.downsample_method == "voxel":
        #     grid_points, indices = voxel_grid_sampling(pointcloud[0])
        #     sampled_indices = np.random.choice(grid_points.shape[0], self.num_points, replace=True)
        #     sampled_points = grid_points[sampled_indices]
        #     sampled_points = sampled_points.unsqueeze(0)
        
        # elif self.downsample_method == "uniform":
        #     sampled_points = uniform_sampling_torch(pointcloud, num_points=self.num_points)
        sampled_points = pointcloud[:, sampled_indices, :]

        # sampled_points = shuffle(sampled_points.squeeze(0)).unsqueeze(0) #jiawei(6.19): duplicate shuffle maybe

        return sampled_points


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

        out_obs = self._crop(obs_with_props, workspace=self.workspace)

        # if self.noise_level > 0:
        #     noise = multiplicative_gaussian_noise(out_obs[..., :3].shape, noise_level=self.noise_level)
            # out_obs[..., :3] *= torch.from_numpy(noise).to(out_obs.device)
        out_obs = self._downsample(out_obs)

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

        out_obs = self._crop(obs_with_props, workspace=self.workspace)

        # if self.noise_level > 0:
        #     noise = multiplicative_gaussian_noise(out_obs[..., :3].shape, noise_level=self.noise_level)
        #     out_obs[..., :3] *= torch.from_numpy(noise).to(out_obs.device)
        out_obs = self._downsample(out_obs)

        obs["pointcloud"]["xyzw"] = out_obs[..., :4]
        obs["pointcloud"]["rgb"] = out_obs[..., 4:7]
        obs["pointcloud"]["segmentation"] = out_obs[..., 7:8]

        return obs, reward, terminated, truncated, info



# if __name__ == "__main__":
#     from simulation.envs.tasks.teapot_env import TeapotEnv
#     from affordaug3d.common.pcd_traj_vis import PointCloudTrajVisualizerLocal
#     env = gym.make(
#         "teapot",
#         obs_mode="pointcloud",
#         control_mode="pd_ee_pose",
#         render_mode="rgb_array",
#         reward_mode="none",
#         enable_shadow=True,
#         object_id=4,
#     )

#     # --------------------------------------------------------------------------
#     # Test Pre-DownSampleWrapper
#     # --------------------------------------------------------------------------
#     env = PointCloudDownSampleWrapper(
#         env,
#         num_points=1024,
#         crop_method='crop',
#         downsample_method='uniform',
#         noise_level=1.0,
#     )
   
#     pcd = {}
#     for _ in range(8):
#         obs, info = env.reset(seed=0, options=dict(grid=True))
#         print(obs["pointcloud"]["xyzw"].shape)
#         print(obs["pointcloud"]["rgb"].shape)
#         for i in range(10):
#             action = np.random.randn(7) * 0.01
#             obs, reward, terminated, truncated, info = env.step(action)
#             points = obs["pointcloud"]["xyzw"][0, :, :3].cpu().numpy()
#             rgb = obs["pointcloud"]["rgb"][0].cpu().numpy() / 255.0
#             print("rgb shape:", rgb.shape)
#             pcd[i] = (points, rgb)
        
#         viewer = PointCloudTrajVisualizerLocal(pcd, add_frame_axis=True)
#         viewer.run()