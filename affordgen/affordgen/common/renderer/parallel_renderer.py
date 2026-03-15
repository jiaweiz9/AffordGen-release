import copy
import re
from typing import Optional, Sequence, Union, Literal, Dict, Any, cast
import gc

from torch import Tensor
import torch
import numpy as np
import sapien
from termcolor import cprint

from sapien.wrapper.actor_builder import Vec3
import mani_skill.envs.utils.randomization as randomization
from mani_skill.utils import sapien_utils
from mani_skill.utils.building.actors.common import build_box, ActorBuilder
from mani_skill.agents.robots import SO100, Fetch, Panda, XArm6Robotiq
from mani_skill.envs.sapien_env import BaseEnv, BaseAgent
from mani_skill.envs.tasks.tabletop.pick_cube_cfgs import PICK_CUBE_CONFIGS
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array, SimConfig
from mani_skill.utils.structs.actor import Actor

from ..config import RobotConfig, RenderConfig

class ManiSkillParallelRendererEnv(BaseEnv):
    SUPPORTED_ROBOTS = [
        "panda",
        "panda_robotiq"
    ]
    def __init__(
        self, 
        *args,
        robot_config: RobotConfig,
        render_config: RenderConfig,
        num_envs: int = 1024,
        object_mesh_paths: Sequence[str] = ["assets/objects/teapot/google_scan-teapot_0170/Aligned.obj"],
        object_scales: Union[Sequence[float], Sequence[Sequence[float]]] = [0.001],
        demos_per_mesh: int = 10,
        two_actor: bool = False,
        obs_mode: Literal["pointcloud", "rgbd"] = "pointcloud",
        **kwargs
    ):
        self.robot_base_xyz = robot_config.base_xyz
        self.robot_base_quat = robot_config.base_quat
        self.render_config = copy.deepcopy(render_config)
        self.object_mesh_paths = object_mesh_paths
        self.object_scales = object_scales
        assert obs_mode in ["pointcloud", "rgbd"], f"obs_mode must be either 'pointcloud' or 'rgbd', got {obs_mode}"
        if obs_mode == "rgbd":
            obs_mode_struct = "rgb+depth+segmentation"
        else:
            obs_mode_struct = "pointcloud"

        assert len(object_mesh_paths) == len(object_scales) 

        self.demos_per_mesh = demos_per_mesh
        self.num_envs = num_envs
        self.cur_reconfig_idx = 0
        self.demos_per_reconfig = self.demos_per_mesh
        self.reconfig_times = len(self.object_mesh_paths)
        no_gravity_sim_config = SimConfig()
        no_gravity_sim_config.scene_config.gravity = np.array([0.0, 0.0, 0.0])
        self.two_actor = two_actor

        super().__init__(
            *args, 
            num_envs=self.num_envs, 
            sim_config=no_gravity_sim_config, 
            obs_mode=obs_mode_struct, 
            enhanced_determinism=True,
            robot_uids="panda",
            **kwargs
        )
    @property
    def _default_sensor_configs(self):
        assert self.render_config.intrinsic is not None
        fx = self.render_config.intrinsic[0][0]
        fy = self.render_config.intrinsic[1][1]
        cx = self.render_config.intrinsic[0][2]
        cy = self.render_config.intrinsic[1][2]
        fov = 2 * np.arctan2(self.render_config.resolution[1], 2 * fy)
        assert self.render_config.extrinsic is not None
        pose_sapien = sapien.Pose(self.render_config.extrinsic)
        pose = Pose.create(pose_sapien)
        
        cam_config = CameraConfig(
            uid="base_camera", 
            pose=pose, 
            width=self.render_config.resolution[0], 
            height=self.render_config.resolution[1], 
            fov=fov,
            near=self.render_config.near, 
            far=self.render_config.far
        )
        return [cam_config]

    def _load_agent(self, options: dict, initial_agent_poses: Optional[Union[sapien.Pose, Pose]] = None, build_separate: bool = False):
        super()._load_agent(options, sapien.Pose(
            p=list(self.robot_base_xyz), 
            q=list(self.robot_base_quat)
        ))
        cprint("Reconfigure agent success", "yellow")

    def _load_scene(self, options: dict):
        """
            logic: if num_envs >= num_meshes, then load each mesh k copies
                    else if num_envs < num_meshes, then load first num_envs meshes only each time

            if num_envs < num_meshes: 
                num_reconfigs = num_meshes // num_envs
                num_demos_per_reconfig = demos_per_mesh
                cur_reconfig_idx = 0
                for j in range(num_envs):
                    load mesh (cur_reconfig_idx * num_envs + j) % num_meshes to env j
                cur_reconfig_idx = (cur_reconfig_idx + 1) % reconfig_times
                check cur_reconfig_idx < num_reconfigs else break

            else: # num_envs >= num_meshes 
                num_demos_per_reconfig = demos_per_mesh // (num_envs // num_meshes)
                num_reconfigs = 1
                for j in range(num_envs):
                    load mesh (j % num_meshes) to env j
                break
        """
        path_to_envs: Dict[str, Sequence[int]] = dict()
        path_to_envs = dict()
        path_to_envs[self.object_mesh_paths[self.cur_reconfig_idx % len(self.object_mesh_paths)]] = list(range(self.num_envs))
        self.cur_reconfig_idx += 1

        if self.two_actor:
            self._load_objects_two(path_to_envs)
        else:
            self._load_objects(path_to_envs)
        cprint("Reconfigure Scene success", "yellow")


    def _load_objects(self, path_to_env: dict):
        self._objects: Sequence[Actor] = []
        index = 0
        for mesh_path, env_indices in path_to_env.items():
            mesh_idx = self.object_mesh_paths.index(mesh_path)
            scale = self.object_scales[mesh_idx]
            if isinstance(scale, (int, float)):
                scale = [scale, scale, scale]
            
            object_builder: ActorBuilder = self.scene.create_actor_builder()
            object_builder.set_scene_idxs(env_indices)
            object_builder.add_visual_from_file(
                filename=mesh_path,
                pose=sapien.Pose(
                    p=[0.0, 0.0, 0.0],
                    q=[1.0, 0.0, 0.0, 0.0]
                ),
                scale=tuple(scale)
            )
            object_ = object_builder.build_kinematic(f"object_{index}")
            self.remove_from_state_dict_registry(object_)
            self._objects.append(object_)
            # print(f"Object {mesh_path} loaded to {env_indices}.")
            index += 1
        self.objects = Actor.merge(self._objects, "object")
        self.add_to_state_dict_registry(self.objects)

    def _load_objects_two(self, path_to_env:dict):
        self._objects_l: Sequence[Actor] = []
        self._objects_r: Sequence[Actor] = []
        index = 0
        for mesh_path, env_indices in path_to_env.items():
            mesh_idx = self.object_mesh_paths.index(mesh_path)
            scale = self.object_scales[mesh_idx]
            if isinstance(scale, (int, float)):
                scale = [scale, scale, scale]
            
            object_builder: ActorBuilder = self.scene.create_actor_builder()
            object_builder.set_scene_idxs(env_indices)
            object_builder.add_visual_from_file(
                filename=mesh_path,
                pose=sapien.Pose(
                    p=[0.0, 0.0, 0.0],
                    q=[1.0, 0.0, 0.0, 0.0]
                ),
                scale=tuple(scale)
            )
            object_l_ = object_builder.build_kinematic(f"object_l_{index}")
            self.remove_from_state_dict_registry(object_l_)
            self._objects_l.append(object_l_)
            cprint(f"Object {mesh_path} loaded to {env_indices} as l obj.", "green")

            object_r_ = object_builder.build_kinematic(f"object_r_{index}")
            self.remove_from_state_dict_registry(object_r_)
            self._objects_r.append(object_r_)
            cprint(f"Object {mesh_path} loaded to {env_indices} as r obj.", "green")
            index += 1
        self.objects_l = Actor.merge(self._objects_l, "object_l")
        self.add_to_state_dict_registry(self.objects_l)
        self.objects_r = Actor.merge(self._objects_r, "object_r")
        self.add_to_state_dict_registry(self.objects_r)


    def _initialize_episode(self, env_idx: Tensor, options: Dict):
        with torch.device(self.device):
            b = len(env_idx)
            xyz = torch.tensor([0.0, 0.0, 0.036], device=self.device)
            qs = torch.tensor([0.707, 0.707, 0.0, 0.0], device=self.device)
            if self.two_actor:
                self.objects_l.set_pose(Pose.create_from_pq(xyz, qs))
                self.objects_r.set_pose(Pose.create_from_pq(xyz, qs))
            else:
                self.objects.set_pose(Pose.create_from_pq(xyz, qs))


    def _crop_to_fixed_count(self, obs: Union[dict, Any], num_points: int=5000):
        xyzw: torch.Tensor = obs["pointcloud"]['xyzw']  # (N, P, 4)
        rgb: torch.Tensor = obs["pointcloud"]['rgb']    # (N, P, 3)
        # Ensure tensors on target device
        if xyzw.device != torch.device(self.device):
            xyzw = xyzw.to(self.device)
        if rgb.device != torch.device(self.device):
            rgb = rgb.to(self.device)

        # Workspace bounds
        x_min, x_max = self.render_config.workspace[0]
        y_min, y_max = self.render_config.workspace[1]
        z_min, z_max = self.render_config.workspace[2]

        # Build crop mask retaining batch dimension: (N, P)
        crop_mask = (xyzw[..., 0] > x_min) & (xyzw[..., 0] < x_max) & \
                    (xyzw[..., 1] > y_min) & (xyzw[..., 1] < y_max) & \
                    (xyzw[..., 2] > z_min) & (xyzw[..., 2] < z_max)

        per_env_points = []  # list of (5000, 6)
        num_samples = num_points
        for env_idx in range(self.num_envs):
            env_mask = crop_mask[env_idx]  # (P,)
            env_xyz_all = xyzw[env_idx][env_mask][:, :3]  # (K, 3) K may be 0
            env_rgb_all = rgb[env_idx][env_mask]         # (K, 3)

            K = env_xyz_all.shape[0]
            if K == 0:
                # No points after crop -> fill zeros
                env_pc = torch.zeros((num_samples, 6), device=self.device, dtype=xyzw.dtype)
            else:
                # Sample with replacement to fixed size
                sample_idx = torch.randint(0, K, (num_samples,), device=self.device)
                env_pc = torch.cat([env_xyz_all[sample_idx], env_rgb_all[sample_idx]], dim=-1)
            per_env_points.append(env_pc)
        per_env_points = torch.stack(per_env_points, dim=0)  # (num_envs, 5000, 6)
        return per_env_points
    

    def parallel_render_pointcloud_one_demo(self, robot_qpos, object_pose, num_points: int = 5000):
        assert robot_qpos.shape[0] % self.num_envs == 0, f"The batch size of robot_qpos {robot_qpos.shape[0]} must be a multiple of the number of envs {self.num_envs}"
        assert robot_qpos.shape[:1] == object_pose.shape[:1], f"robot joint shape {robot_qpos.shape} doesn't match the object pose shape {object_pose.shape}"

        k_step = robot_qpos.shape[0] // self.num_envs
        pointcloud = torch.zeros((robot_qpos.shape[0], num_points, 6), device='cpu', pin_memory=True)

        self.reset()
        state_dict: dict[str, Any] = cast(dict[str, Any], self.get_state_dict())
        for step in range(k_step):
            with torch.no_grad():
                state_dict["actors"]['object'][..., :7] = object_pose[step*self.num_envs:(step+1)*self.num_envs, :]
                state_dict["articulations"]['panda'][..., 13:22] = robot_qpos[step*self.num_envs:(step+1)*self.num_envs, :]
                self.set_state_dict(state_dict)
                self.scene.update_render()
                obs = self.get_obs()
                cur_step_pcd = self._crop_to_fixed_count(obs, num_points=num_points) # (num_envs, num_points, 6)
                cur_step_pcd_cpu = cur_step_pcd.detach().to('cpu')
                del cur_step_pcd

                pointcloud[step*self.num_envs:(step+1)*self.num_envs] = cur_step_pcd_cpu
                del obs, cur_step_pcd_cpu
                torch.cuda.empty_cache()
        return pointcloud

    def parallel_render_pointcloud_one_demo_two_actor(self, robot_qpos, object_l_pose, object_r_pose, num_points: int = 5000):
        assert robot_qpos.shape[0] % self.num_envs == 0, f"The batch size of robot_qpos {robot_qpos.shape[0]} must be a multiple of the number of envs {self.num_envs}"
        assert robot_qpos.shape[:1] == object_l_pose.shape[:1] == object_r_pose.shape[:1], f"robot joint shape {robot_qpos.shape} doesn't match the object pose shape {object_l_pose.shape} and {object_r_pose.shape}"
        assert self.two_actor == True

        k_step = robot_qpos.shape[0] // self.num_envs
        pointcloud = torch.zeros((robot_qpos.shape[0], num_points, 6), device='cpu', pin_memory=True)

        self.reset()
        state_dict: dict[str, Any] = cast(dict[str, Any], self.get_state_dict())
        for step in range(k_step):
            with torch.no_grad():
                state_dict["actors"]['object_l'][..., :7] = object_l_pose[step*self.num_envs:(step+1)*self.num_envs, :]
                state_dict["actors"]['object_r'][..., :7] = object_r_pose[step*self.num_envs:(step+1)*self.num_envs, :]
                state_dict["articulations"]['panda'][..., 13:22] = robot_qpos[step*self.num_envs:(step+1)*self.num_envs, :]
                self.set_state_dict(state_dict)
                self.scene.update_render()
                obs = self.get_obs()
                cur_step_pcd = self._crop_to_fixed_count(obs, num_points=num_points) # (num_envs, num_points, 6)
                cur_step_pcd_cpu = cur_step_pcd.detach().to('cpu')
                del cur_step_pcd

                pointcloud[step*self.num_envs:(step+1)*self.num_envs] = cur_step_pcd_cpu
                del obs, cur_step_pcd_cpu
                torch.cuda.empty_cache()
        return pointcloud
    
    def parallel_render_rgbd(self, robot_qpos, object_pose):
        assert robot_qpos.shape[0] % self.num_envs == 0, f"The batch size of robot_qpos {robot_qpos.shape[0]} must be a multiple of the number of envs {self.num_envs}"
        assert robot_qpos.shape[:1] == object_pose.shape[:1], f"robot joint shape {robot_qpos.shape} doesn't match the object pose shape {object_pose.shape}"

        k_step = robot_qpos.shape[0] // self.num_envs
        rgb_frames = torch.zeros((robot_qpos.shape[0], self.render_config.resolution[0], self.render_config.resolution[1], 3), device='cpu', pin_memory=True)
        depth_frames = torch.zeros((robot_qpos.shape[0], self.render_config.resolution[0], self.render_config.resolution[1], 1), device='cpu', pin_memory=True)
        segmentation_frames = torch.zeros((robot_qpos.shape[0], self.render_config.resolution[0], self.render_config.resolution[1], 1), device='cpu', pin_memory=True)

        self.reset()
        state_dict: dict[str, Any] = cast(dict[str, Any], self.get_state_dict())
        for step in range(k_step):
            with torch.no_grad():
                state_dict["actors"]['object'][..., :7] = object_pose[step*self.num_envs:(step+1)*self.num_envs, :]
                state_dict["articulations"]['panda'][..., 13:22] = robot_qpos[step*self.num_envs:(step+1)*self.num_envs, :]
                self.set_state_dict(state_dict)
                self.scene.update_render()
                obs = cast(dict[str, Any], self.get_obs())
                obs = obs["sensor_data"]["base_camera"]
                cur_step_rgb = obs["rgb"] # (num_envs, H, W, 3)
                cur_step_depth = obs["depth"] # (num_envs, H, W, 1)
                cur_step_segmentation = obs["segmentation"] # (num_envs, H, W, 1)
                cur_step_rgb_cpu = cur_step_rgb.detach().to('cpu')
                cur_step_depth_cpu = cur_step_depth.detach().to('cpu')
                cur_step_segmentation_cpu = cur_step_segmentation.detach().to('cpu')
                del cur_step_rgb, cur_step_depth, cur_step_segmentation

                rgb_frames[step*self.num_envs:(step+1)*self.num_envs] = cur_step_rgb_cpu
                depth_frames[step*self.num_envs:(step+1)*self.num_envs] = cur_step_depth_cpu
                segmentation_frames[step*self.num_envs:(step+1)*self.num_envs] = cur_step_segmentation_cpu
                del obs, cur_step_rgb_cpu, cur_step_depth_cpu, cur_step_segmentation_cpu
                torch.cuda.empty_cache()
        return rgb_frames, depth_frames, segmentation_frames

    def parallel_render_rgbd_two_actor(self, robot_qpos, object_l_pose, object_r_pose):
        assert robot_qpos.shape[0] % self.num_envs == 0, f"The batch size of robot_qpos {robot_qpos.shape[0]} must be a multiple of the number of envs {self.num_envs}"
        assert robot_qpos.shape[:1] == object_l_pose.shape[:1] == object_r_pose.shape[:1], f"robot joint shape {robot_qpos.shape} doesn't match the object pose shape {object_l_pose.shape} and {object_r_pose.shape}"
        assert self.two_actor == True

        k_step = robot_qpos.shape[0] // self.num_envs
        rgb_frames = torch.zeros((robot_qpos.shape[0], self.render_config.resolution[0], self.render_config.resolution[1], 3), device='cpu', pin_memory=True)
        depth_frames = torch.zeros((robot_qpos.shape[0], self.render_config.resolution[0], self.render_config.resolution[1], 1), device='cpu', pin_memory=True)
        segmentation_frames = torch.zeros((robot_qpos.shape[0], self.render_config.resolution[0], self.render_config.resolution[1], 1), device='cpu', pin_memory=True)
        self.reset()
        state_dict: dict[str, Any] = cast(dict[str, Any], self.get_state_dict())
        for step in range(k_step):
            with torch.no_grad():
                state_dict["actors"]['object_l'][..., :7] = object_l_pose[step*self.num_envs:(step+1)*self.num_envs, :]
                state_dict["actors"]['object_r'][..., :7] = object_r_pose[step*self.num_envs:(step+1)*self.num_envs, :]
                state_dict["articulations"]['panda'][..., 13:22] = robot_qpos[step*self.num_envs:(step+1)*self.num_envs, :]
                self.set_state_dict(state_dict)
                self.scene.update_render()
                obs = cast(dict[str, Any], self.get_obs())
                cur_step_rgb = obs["rgb"] # (num_envs, H, W, 3)
                cur_step_depth = obs["depth"] # (num_envs, H, W, 1)
                cur_step_segmentation = obs["segmentation"] # (num_envs, H, W, 1)
                cur_step_rgb_cpu = cur_step_rgb.detach().to('cpu')
                cur_step_depth_cpu = cur_step_depth.detach().to('cpu')
                cur_step_segmentation_cpu = cur_step_segmentation.detach().to('cpu')
                del cur_step_rgb, cur_step_depth, cur_step_segmentation

                rgb_frames[step*self.num_envs:(step+1)*self.num_envs] = cur_step_rgb_cpu
                depth_frames[step*self.num_envs:(step+1)*self.num_envs] = cur_step_depth_cpu
                segmentation_frames[step*self.num_envs:(step+1)*self.num_envs] = cur_step_segmentation_cpu
                del obs, cur_step_rgb_cpu, cur_step_depth_cpu, cur_step_segmentation_cpu
                torch.cuda.empty_cache()
        return rgb_frames, depth_frames, segmentation_frames


class ParallelRenderer():
    def __init__(
            self,
            robot_config: RobotConfig,
            render_config: RenderConfig,
            parallel_envs: int = 256,
            demos_per_mesh: int = 10,
            obs_mode: Literal["pointcloud", "rgbd"] = "pointcloud",
            mesh_paths: Sequence[str] = ["assets/objects/teapot/google_scan-teapot_0170/Aligned.obj"],
            mesh_scales: Sequence[float] = [0.001],
            two_actor: bool = False,
        ) -> None:
        self.robot_config = robot_config
        self.render_config = render_config
        self.parallel_envs = parallel_envs
        self.demos_per_mesh = demos_per_mesh
        self.obs_mode: Literal["pointcloud", "rgbd"] = obs_mode

        if two_actor:
            self.env = ManiSkillParallelRendererEnv(
                robot_config=self.robot_config,
                render_config=self.render_config,
                num_envs=self.parallel_envs,
                object_mesh_paths=mesh_paths,
                object_scales=mesh_scales,
                demos_per_mesh=self.demos_per_mesh,
                two_actor=True,
                obs_mode=self.obs_mode,
            )
        else:
            self.env = ManiSkillParallelRendererEnv(
                robot_config=self.robot_config,
                render_config=self.render_config,
                num_envs=self.parallel_envs,
                object_mesh_paths=mesh_paths,
                object_scales=mesh_scales,
                demos_per_mesh=self.demos_per_mesh,
                two_actor=False,
                obs_mode=self.obs_mode,
            )

        
    @DeprecationWarning
    def batch_render_multiple_demo_pointcloud(
        self,
        robot_qpos_seq: Sequence[Sequence[np.ndarray]], 
        object_pose_seq: Sequence[Sequence[np.ndarray]],
    ):
        """
        Batch render variable-length robot joint and object pose trajectories for heterogeneous meshes into point cloud sequences through **step-wise** rendering which renders single mesh each step but render num_envs steps.

        Args:
            robot_qpos_seq: List (num_meshs) of List (num_demos) of np.ndarray (T_i, D)
            object_pose_seq: List (num_meshs) of List (num_demos) of np.ndarray (T_i, 7)

        Returns:
            List (num_meshs) of List (num_demos) of np.ndarray (T_i, 5000, 6)
        """
        
        assert len(robot_qpos_seq) == len(object_pose_seq), "robot_qpos_seq and object_pose_seq lengths mismatch"
        for mesh_qpos_seq, mesh_pose_seq in zip(robot_qpos_seq, object_pose_seq):
            assert len(mesh_qpos_seq) == len(mesh_pose_seq), "robot_qpos_seq and object_pose_seq lengths mismatch for each mesh"
        num_demos_set = set([len(mesh_qpos_seq) for mesh_qpos_seq in robot_qpos_seq])
        if len(num_demos_set) != 1:
            raise ValueError(f"All meshes must have the same number of demos, got: {num_demos_set}")
        num_meshes = len(robot_qpos_seq)
        num_demos = len(robot_qpos_seq[0])
        batch_envs = self.parallel_envs
        device = torch.device(self.env.device)
        result: list[list[np.ndarray]] = []
        for m in range(num_meshes):
            mesh_list: list[np.ndarray] = []
            self.env.reset(options={"reconfigure": True})
            for d in range(num_demos):
                rq = robot_qpos_seq[m][d].astype(np.float32)
                op = object_pose_seq[m][d].astype(np.float32)
                T = rq.shape[0]
                D = rq.shape[1]
                assert rq.shape[0] == op.shape[0], f"Length mismatch at mesh {m}, demo {d}: robot {rq.shape[0]} vs object {op.shape[0]}"
                assert op.shape[1] == 7, f"object pose last dim must be 7 at mesh {m}, demo {d}"

                # Pad time to multiple of batch_envs
                remainder = T % batch_envs
                n_extra = 0 if remainder == 0 else (batch_envs - remainder)
                T_pad = T + n_extra

                r_pad = np.zeros((T_pad, D), dtype=np.float32)
                o_pad = np.zeros((T_pad, 7), dtype=np.float32)
                o_pad[..., 3] = 1.0  # Default quat w=1
                r_pad[:T] = rq
                o_pad[:T] = op
                r_tensor = torch.from_numpy(r_pad).to(device)  # (T_pad, D)
                o_tensor = torch.from_numpy(o_pad).to(device)  # (T_pad, 7)
                # Step-wise rendering
                pcd_steps: list[torch.Tensor] = []

                pcd = self.env.parallel_render_pointcloud_one_demo(r_tensor, o_tensor) 
                # (T_pad, 5000, 6)
                pcd = pcd[:T]  # (T, 5000, 6)
                mesh_list.append(pcd.detach().cpu().numpy())  # (T, 5000, 6)
            result.append(mesh_list)
        return result
    
    @DeprecationWarning
    def batch_render_multiple_demo_pointcloud_two_actor(
        self,
        robot_qpos_seq: Sequence[Sequence[np.ndarray]], 
        object_l_pose_seq: Sequence[Sequence[np.ndarray]],
        object_r_pose_seq: Sequence[Sequence[np.ndarray]]
    ):
        """
        Batch render variable-length robot joint and object pose trajectories for heterogeneous meshes into point cloud sequences through **step-wise** rendering which renders single mesh each step but render num_envs steps.

        Args:
            robot_qpos_seq: List (num_meshs) of List (num_demos) of np.ndarray (T_i, D)
            object_pose_seq: List (num_meshs) of List (num_demos) of np.ndarray (T_i, 7)

        Returns:
            List (num_meshs) of List (num_demos) of np.ndarray (T_i, 5000, 6)
        """

        assert len(robot_qpos_seq) == len(object_l_pose_seq) == len(object_r_pose_seq), "robot_qpos_seq and object_l_pose_seq lengths mismatch"
        for mesh_qpos_seq, mesh_l_pose_seq, mesh_r_pose_seq in zip(robot_qpos_seq, object_l_pose_seq, object_r_pose_seq):
            assert len(mesh_qpos_seq) == len(mesh_l_pose_seq) == len(mesh_r_pose_seq), "robot_qpos_seq and object_l_pose_seq lengths mismatch for each mesh"
        num_demos_set = set([len(mesh_qpos_seq) for mesh_qpos_seq in robot_qpos_seq])
        if len(num_demos_set) != 1:
            raise ValueError(f"All meshes must have the same number of demos, got: {num_demos_set}")
        num_meshes = len(robot_qpos_seq)
        num_demos = len(robot_qpos_seq[0])
        batch_envs = self.parallel_envs
        device = torch.device(self.env.device)
        result: list[list[np.ndarray]] = []
        for m in range(num_meshes):
            mesh_list: list[np.ndarray] = []
            self.env.reset(options={"reconfigure": True})
            for d in range(num_demos):
                rq = robot_qpos_seq[m][d].astype(np.float32)
                opl = object_l_pose_seq[m][d].astype(np.float32)
                opr = object_r_pose_seq[m][d].astype(np.float32)
                T = rq.shape[0]
                D = rq.shape[1]
                assert rq.shape[0] == opl.shape[0] == opr.shape[0], f"Length mismatch at mesh {m}, demo {d}: robot {rq.shape[0]} vs object {opl.shape[0]} and {opr.shape[0]}"
                assert opl.shape[1] == 7 == opr.shape[1], f"object pose last dim must be 7 at mesh {m}, demo {d}"

                # Pad time to multiple of batch_envs
                remainder = T % batch_envs
                n_extra = 0 if remainder == 0 else (batch_envs - remainder)
                T_pad = T + n_extra

                r_pad = np.zeros((T_pad, D), dtype=np.float32)
                o_l_pad = np.zeros((T_pad, 7), dtype=np.float32)
                o_r_pad = np.zeros((T_pad, 7), dtype=np.float32)
                o_l_pad[..., 3] = 1.0  # Default quat w=1
                o_r_pad[..., 3] = 1.0  # Default quat w=1
                r_pad[:T] = rq
                o_l_pad[:T] = opl
                o_r_pad[:T] = opr
                r_tensor = torch.from_numpy(r_pad).to(device)  # (T_pad, D)
                o_l_tensor = torch.from_numpy(o_l_pad).to(device)  # (T_pad, 7)
                o_r_tensor = torch.from_numpy(o_r_pad).to(device)  # (T_pad, 7)
                # Step-wise rendering
                pcd_steps: list[torch.Tensor] = []

                pcd = self.env.parallel_render_pointcloud_one_demo_two_actor(r_tensor, o_l_tensor, o_r_tensor) 
                # (T_pad, 5000, 6)
                pcd = pcd[:T]  # (T, 5000, 6)
                mesh_list.append(pcd.detach().cpu().numpy())  # (T, 5000, 6)
            result.append(mesh_list)
        return result

    def reset_next_mesh(self):
        self.env.reset(options={"reconfigure": True})

    def batch_render_single_demo_pointcloud(
        self,
        robot_qpos: np.ndarray, 
        object_pose: np.ndarray,
        num_points: int = 5000
    ):
        batch_envs = self.parallel_envs
        device = torch.device(self.env.device)

        rq = robot_qpos.astype(np.float32)
        op = object_pose.astype(np.float32)
        T = rq.shape[0]
        D = rq.shape[1]

        # Pad time to multiple of batch_envs
        remainder = T % batch_envs
        n_extra = 0 if remainder == 0 else (batch_envs - remainder)
        T_pad = T + n_extra

        r_pad = np.zeros((T_pad, D), dtype=np.float32)
        o_pad = np.zeros((T_pad, 7), dtype=np.float32)
        o_pad[..., 3] = 1.0  # Default quat w=1
        r_pad[:T] = rq
        o_pad[:T] = op
        r_tensor = torch.from_numpy(r_pad).to(device)  # (T_pad, D)
        o_tensor = torch.from_numpy(o_pad).to(device)  # (T_pad, 7)
        # Step-wise rendering

        pcd = self.env.parallel_render_pointcloud_one_demo(r_tensor, o_tensor, num_points=num_points) 
        # (T_pad, num_points, 6)
        pcd = pcd[:T]  # (T, num_points, 6)
        pcd_cpu = pcd.detach().to('cpu', non_blocking=True).contiguous()
        del pcd
        gc.collect()
        return pcd_cpu.numpy()  # (T, num_points, 6)
    

    def batch_render_single_demo_pointcloud_two_actor(
        self,
        robot_qpos: np.ndarray, 
        object_pose_l: np.ndarray,
        object_pose_r: np.ndarray,
        num_points: int = 5000
    ):
        batch_envs = self.parallel_envs
        device = torch.device(self.env.device)

        rq = robot_qpos.astype(np.float32)
        op_l = object_pose_l.astype(np.float32)
        op_r = object_pose_r.astype(np.float32)
        T = rq.shape[0]
        D = rq.shape[1]

        # Pad time to multiple of batch_envs
        remainder = T % batch_envs
        n_extra = 0 if remainder == 0 else (batch_envs - remainder)
        T_pad = T + n_extra

        r_pad = np.zeros((T_pad, D), dtype=np.float32)
        o_pad_l = np.zeros((T_pad, 7), dtype=np.float32)
        o_pad_r = np.zeros((T_pad, 7), dtype=np.float32)
        o_pad_l[..., 3] = 1.0  # Default quat w=1
        o_pad_r[..., 3] = 1.0  # Default quat w=1
        r_pad[:T] = rq
        o_pad_l[:T] = op_l
        o_pad_r[:T] = op_r
        r_tensor = torch.from_numpy(r_pad).to(device)  # (T_pad, D)
        o_tensor_l = torch.from_numpy(o_pad_l).to(device)  # (T_pad, 7)
        o_tensor_r = torch.from_numpy(o_pad_r).to(device)  # (T_pad, 7)
        # Step-wise rendering

        pcd = self.env.parallel_render_pointcloud_one_demo_two_actor(r_tensor, o_tensor_l, o_tensor_r, num_points=num_points) 
        # (T_pad, num_points, 6)
        pcd = pcd[:T]  # (T, num_points, 6)
        pcd_cpu = pcd.detach().to('cpu', non_blocking=True).contiguous()
        del pcd
        gc.collect()
        return pcd_cpu.numpy()  # (T, num_points, 6)


    def batch_render_single_demo_rgbd(
        self,
        robot_qpos: np.ndarray, 
        object_pose: np.ndarray
    ):
        batch_envs = self.parallel_envs
        device = torch.device(self.env.device)
        
        rq = robot_qpos.astype(np.float32)
        op = object_pose.astype(np.float32)
        T = rq.shape[0]
        D = rq.shape[1]

        # Pad time to multiple of batch_envs
        remainder = T % batch_envs
        n_extra = 0 if remainder == 0 else (batch_envs - remainder)
        T_pad = T + n_extra

        r_pad = np.zeros((T_pad, D), dtype=np.float32)
        o_pad = np.zeros((T_pad, 7), dtype=np.float32)
        o_pad[..., 3] = 1.0  # Default quat w=1
        r_pad[:T] = rq
        o_pad[:T] = op
        r_tensor = torch.from_numpy(r_pad).to(device)  # (T_pad, D)
        o_tensor = torch.from_numpy(o_pad).to(device)  # (T_pad, 7)
        # Step-wise rendering

        rgb_frames, depth_frames, segmentation_frames = self.env.parallel_render_rgbd(r_tensor, o_tensor)
        # (T_pad, H, W, 3)
        rgb_frames = rgb_frames[:T]  # (T, H, W, 3)
        depth_frames = depth_frames[:T]  # (T, H, W, 1)
        segmentation_frames = segmentation_frames[:T]  # (T, H, W, 1)
        rgb_frames_cpu = rgb_frames.detach().to('cpu', non_blocking=True).contiguous()
        depth_frames_cpu = depth_frames.detach().to('cpu', non_blocking=True).contiguous()
        segmentation_frames_cpu = segmentation_frames.detach().to('cpu', non_blocking=True).contiguous()
        del rgb_frames, depth_frames, segmentation_frames
        gc.collect()
        return rgb_frames_cpu.numpy(), depth_frames_cpu.numpy(), segmentation_frames_cpu.numpy()  # (T, H, W, 3), (T, H, W, 1), (T, H, W, 1)


    def batch_render_single_demo_rgbd_two_actor(
        self,
        robot_qpos: np.ndarray, 
        object_pose_l: np.ndarray,
        object_pose_r: np.ndarray
    ):
        batch_envs = self.parallel_envs
        device = torch.device(self.env.device)
        
        rq = robot_qpos.astype(np.float32)
        op_l = object_pose_l.astype(np.float32)
        op_r = object_pose_r.astype(np.float32)
        T = rq.shape[0]
        D = rq.shape[1]

        # Pad time to multiple of batch_envs
        remainder = T % batch_envs
        n_extra = 0 if remainder == 0 else (batch_envs - remainder)
        T_pad = T + n_extra
        
        r_pad = np.zeros((T_pad, D), dtype=np.float32)
        o_pad_l = np.zeros((T_pad, 7), dtype=np.float32)
        o_pad_r = np.zeros((T_pad, 7), dtype=np.float32)
        o_pad_l[..., 3] = 1.0  # Default quat w=1
        o_pad_r[..., 3] = 1.0  # Default quat w=1
        r_pad[:T] = rq
        o_pad_l[:T] = op_l
        o_pad_r[:T] = op_r
        r_tensor = torch.from_numpy(r_pad).to(device)  # (T_pad, D)
        o_tensor_l = torch.from_numpy(o_pad_l).to(device)  # (T_pad, 7)
        o_tensor_r = torch.from_numpy(o_pad_r).to(device)  # (T_pad, 7)
        # Step-wise rendering
        
        rgb_frames, depth_frames, segmentation_frames = self.env.parallel_render_rgbd_two_actor(r_tensor, o_tensor_l, o_tensor_r)
        # (T_pad, H, W, 3)
        rgb_frames = rgb_frames[:T]  # (T, H, W, 3)
        depth_frames = depth_frames[:T]  # (T, H, W, 1)
        segmentation_frames = segmentation_frames[:T]  # (T, H, W, 1)
        rgb_frames_cpu = rgb_frames.detach().to('cpu', non_blocking=True).contiguous()
        depth_frames_cpu = depth_frames.detach().to('cpu', non_blocking=True).contiguous()
        segmentation_frames_cpu = segmentation_frames.detach().to('cpu', non_blocking=True).contiguous()
        del rgb_frames, depth_frames, segmentation_frames
        gc.collect()
        return rgb_frames_cpu.numpy(), depth_frames_cpu.numpy(), segmentation_frames_cpu.numpy()  # (T, H, W, 3), (T, H, W, 1), (T, H, W, 1)

