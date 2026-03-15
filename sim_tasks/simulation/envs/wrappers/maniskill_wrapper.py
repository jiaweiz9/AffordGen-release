import gymnasium as gym
import torch
import numpy as np
from diffusion_policy_3d.common.pytorch_util import dict_apply
from transforms3d.euler import quat2euler
from affordaug3d.utils.transforms import abs_quat_real_part

class Maniskill2DP3Wrapper(gym.Wrapper):
    """Wrapper for Maniskill environment to be compatible with DP3 input and output format.
    """
    def __init__(self, env: gym.Env, use_point_rgb=True, agent_mode: str = 'ee_pose'):
        """
        Args:
            env (gym.Env): Internal Maniskill environment.
            use_point_rgb (bool, optional): Determine whether to use point cloud RGB. If true, the input `point_cloud` field will have shape (num_points, 6), or it will have shape (num_points, 3).
            agent_mode (str, optional): Determine the input state `agent_pos` format.
                - 'ee_pose' (default): 6D pose of the end-effector (x, y, z, roll, pitch, yaw).
                - 'ee_pose_quat': 7D pose of the end-effector (x, y, z, qw, qx, qy, qz).
                - 'ee_gripper': 7D pose of the end-effector (x, y, z, roll, pitch, yaw, gripper_state).
                - 'ee_gripper_quat': 8D pose of the end-effector (x, y, z, qw, qx, qy, qz, gripper_state).
                - 'qpos': 9D joint position.
        """
        super().__init__(env)
        assert env.unwrapped.obs_mode == 'pointcloud'
        self.num_points = env.num_points
        self.agent_mode = agent_mode
        self.use_point_rgb = use_point_rgb
        assert agent_mode in [
            'ee_pose',
            'ee_pose_quat',
            'ee_gripper',
            'ee_gripper_quat',
            'qpos'
        ]
        if agent_mode == 'ee_pose':
            self.agent_pos_dim = 6
        elif agent_mode == 'ee_pose_quat':
            self.agent_pos_dim = 7
        elif agent_mode == "ee_gripper":
            self.agent_pos_dim = 7
        elif agent_mode == "ee_gripper_quat":
            self.agent_pos_dim = 8
        elif agent_mode == "qpos":
            self.agent_pos_dim = 9
        
        if use_point_rgb:
            self.pointcloud_dim = 6
        else:
            self.pointcloud_dim = 3


        self._observation_space = gym.spaces.Dict({
            'agent_pos': gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.agent_pos_dim,),
                dtype=np.float32
            ),
            'point_cloud': gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.num_points, self.pointcloud_dim),
                dtype=np.float32
            ),
        })
    
    @property
    def observation_space(self):
        return self._observation_space
    
    def _obs_refactor(self, obs):
        obs_pointcloud_pos = obs['pointcloud']['xyzw'][..., :3]
        obs_pointcloud_rgb = obs['pointcloud']['rgb']
        if self.use_point_rgb:
            obs_pointcloud = torch.cat([obs_pointcloud_pos, obs_pointcloud_rgb], dim=-1).squeeze(0)
            assert obs_pointcloud.shape[-1] == 6
        else:
            obs_pointcloud = obs_pointcloud_pos.squeeze(0)
            assert obs_pointcloud.shape[-1] == 3
        obs_pointcloud = obs_pointcloud.cpu().numpy()
        
        obs_agent_tcp_pose = abs_quat_real_part(obs['extra']['tcp_pose'])
        obs_agent_euler_np_r, obs_agent_euler_np_p, obs_agent_euler_np_y = quat2euler(obs_agent_tcp_pose[..., 3:].squeeze(0).cpu().numpy(), axes='rxyz')
        obs_agent_euler_np_r = obs_agent_euler_np_r % (2 * np.pi)   
        obs_agent_euler_np = np.array([
            obs_agent_euler_np_r,
            obs_agent_euler_np_p,
            obs_agent_euler_np_y
        ])
        obs_agent_euler = torch.tensor(obs_agent_euler_np).to(obs_agent_tcp_pose.device).reshape(obs_agent_tcp_pose[..., :3].shape)
        obs_agent_qpos = obs['agent']['qpos']

        # Attention!!
        gripper_state = torch.zeros_like(obs_agent_qpos[..., -1:]) 
        gripper_state[obs_agent_qpos[..., -1:] > 0.03] = 1.0 

        if self.agent_mode == 'ee_pose':
            obs_agent_pos = torch.cat([
                obs_agent_tcp_pose[..., :3],
                obs_agent_euler
            ], dim=-1).squeeze(0)
            assert obs_agent_pos.shape[-1] == 6

        elif self.agent_mode == 'ee_pose_quat':
            obs_agent_pos = obs_agent_tcp_pose.squeeze(0)
            assert obs_agent_pos.shape[-1] == 7

        elif self.agent_mode == 'ee_gripper':
            obs_agent_pos = torch.cat([
                obs_agent_tcp_pose[..., :3],
                obs_agent_euler,
                # obs_agent_qpos[..., -1:] # gripper state
                gripper_state
            ], dim=-1).squeeze(0)
            assert obs_agent_pos.shape[-1] == 7
        
        elif self.agent_mode == 'ee_gripper_quat':
            obs_agent_pos = torch.cat([
                obs_agent_tcp_pose,
                # obs_agent_qpos[..., -1:] # gripper state
                gripper_state
            ], dim=-1).squeeze(0)
            assert obs_agent_pos.shape[-1] == 8
        
        elif self.agent_mode == 'qpos':
            obs_agent_pos = obs_agent_qpos.squeeze(0)
            assert obs_agent_pos.shape[-1] == 9
            
        obs_agent_pos = obs_agent_pos.cpu().numpy()
        obs_dict = {
            'agent_pos': obs_agent_pos,
            'point_cloud': obs_pointcloud
        }
        return obs_dict
    
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        def tensor_to_numpy(x):
            if isinstance(x, torch.Tensor):
                return x.cpu().numpy()
            else:
                return x
        info_np = dict_apply(info, tensor_to_numpy)
        return self._obs_refactor(obs), info_np

    def step(self, action):
        action = torch.tensor(action).to(self.env.device)
        obs, reward, terminater, truncated, info = super().step(action)
        reward = reward.cpu().numpy().item()
        terminater = terminater.cpu().numpy().item()
        truncated = truncated.cpu().numpy().item()
        def tensor_to_numpy(x):
            if isinstance(x, torch.Tensor):
                return x.cpu().numpy()
            else:
                return x
        info = dict_apply(info, tensor_to_numpy)
        return self._obs_refactor(obs), reward, terminater, truncated, info
    
    def render(self, mode='rgb_array'):
        if mode == 'rgb_array':
            assert self.env.render_mode == mode, "Environment render mode should be rgb array to allow recording runner rollout video"
            img_tensor = self.env.render()
            img_np = img_tensor.squeeze(0).cpu().numpy() # (H, W, C)
            return img_np
        else:
            return super().render(mode=mode)
