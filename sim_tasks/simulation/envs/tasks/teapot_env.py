from typing import Any, Dict, Union, List
import numpy as np
import sapien
import torch
import os
from pathlib import Path
from omegaconf import OmegaConf
from termcolor import cprint
import mani_skill.envs.utils.randomization as randomization
from mani_skill.agents.robots import Fetch, Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import SimConfig
from transforms3d.euler import quat2euler

from affordgen.affordgen.utils.misc import make_random_pose

@register_env("teapot", max_episode_steps=1000)
class TeapotEnv(BaseEnv):

    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ["none"]
    agent: Union[Panda]


    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.0, config_path="config/env_configs/teapot.yaml", **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        sim_pkg_root_path = Path(__file__).parent.parent.parent
        self.config = OmegaConf.load(sim_pkg_root_path / config_path).Teapot
        # pop some keyward arguments
        self.object_id = kwargs.pop("object_id", 0)
        self.goal_id = kwargs.pop("goal_id", 0)
        self.traj_obj_info = None
        my_sim_config = SimConfig()
        my_sim_config.default_materials_config.dynamic_friction = 2.0
        my_sim_config.default_materials_config.static_friction = 2.0
        my_sim_config.scene_config.contact_offset = 0.001
        my_sim_config.control_freq = 10
        self.WORKSPACE = self.config.workspace
        cprint(f"Workspace: {self.WORKSPACE}", "green")
        # self._grid_placement()

        super().__init__(*args, robot_uids=robot_uids, **kwargs, sim_config=my_sim_config)

    @property
    def _default_sensor_configs(self):
        comera_eye = self.config.camera.eye
        camera_target = self.config.camera.target
        height = self.config.camera.resolution[0]
        width = self.config.camera.resolution[1]
        fov = self.config.camera.fov
        near = self.config.camera.near
        far = self.config.camera.far
        cprint(f"Sensor camera eye: {comera_eye}, target: {camera_target}", "green")
        pose = sapien_utils.look_at(eye=comera_eye, target=camera_target)
        return [CameraConfig("base_camera", pose, height, width, fov, near, far)]

    @property
    def _default_human_render_camera_configs(self):
        # Now we use the same camera as the sensor camera for rendering
        comera_eye = self.config.camera.eye
        camera_target = self.config.camera.target
        height = self.config.camera.render_size
        width = self.config.camera.render_size
        fov = self.config.camera.fov
        near = self.config.camera.near
        far = self.config.camera.far
        pose = sapien_utils.look_at(eye=comera_eye, target=camera_target)
        return CameraConfig("render_camera", pose, height, width, fov, near, far)
    
    # @property
    # def _object_links(self):
    #     return self.object.get_links()

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))
        print(f"Robot action space is {self.agent.action_space}")

    # def _grid_placement(self):
    #     self.obj_pose_grid = []
    #     for x in self.config.grid.x:
    #         for y in self.config.grid.y:
    #             self.obj_pose_grid.append(
    #                 (x, y, 0.0, 0.0)
    #             )
    #     self.grid_index = 0


    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        def build_obj(config, name, fix_root=False):
            if config.type == "articulation": 
                loader = self.scene.create_urdf_loader()
                loader.fix_root_link = False
                loader.scale = config.scale
                loader.set_density(config.density)
                builder = loader.parse(config.path)["articulation_builders"][0]
                pos = config.position
                rot = config.orientation
                builder.set_initial_pose(sapien.Pose(
                        p=pos,
                        q=rot
                    )
                )
                return builder.build(name)
            elif config.type == "actor":
                builder = self.scene.create_actor_builder()
                # check whether the scale is a single float or a list of 3 floats
                if isinstance(config.scale, (int, float)):
                    scale = np.ones(3) * config.scale
                elif OmegaConf.is_list(config.scale) and len(config.scale) == 3:
                    scale = np.array(config.scale)
                else:
                    raise ValueError(f"Invalid scale: {config.scale}")
                builder.add_convex_collision_from_file(
                    filename=config.path,
                    scale=scale,
                )
                builder.add_visual_from_file(
                    filename=config.path,
                    scale=scale,
                )
                builder.set_initial_pose(
                    sapien.Pose(
                        p=config.position,
                        q=config.orientation
                    )
                )
                if fix_root:
                    return builder.build_static(name)
                else:
                    return builder.build(name)
                
        if options.get("object_id", None) is not None:
            self.object_id = options["object_id"]
        self.object = build_obj(self.config.objects[self.object_id], self.config.objects[self.object_id].name)
        self.goal_obj = build_obj(self.config.goals[self.goal_id], self.config.goals[self.goal_id].name, fix_root=True)
        cprint(f"Reconfigure to object id: {self.object_id}", "green")


    @property
    def obj_init_config_pose(self):
        return sapien.Pose(
            p=self.config.objects[self.object_id].position,
            q=self.config.objects[self.object_id].orientation
        )
    
    @property
    def _goal_pos(self):
        return self.goal_obj.pose.p


    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            init_qpos = np.array(self.config.robot.qpos)
            self.agent.reset(init_qpos)

            if options.get("grid", False): # Deprecated
                offset_px, offset_py, offset_pz, offset_theta = self.obj_pose_grid[self.grid_index % len(self.obj_pose_grid)]

                # --------------------------------------------------------------
                # Add randomness to the object position and orientation
                # --------------------------------------------------------------
                if options.get("noise", False):
                    offset_px += (self._batched_episode_rng[env_idx].uniform(-0.01, 0.01, (b, 1)) * 1.0).squeeze()
                    offset_py += (self._batched_episode_rng[env_idx].uniform(-0.01, 0.01, (b, 1)) * 1.0).squeeze()
                # --------------------------------------------------------------
                print(f"Random object position: ({offset_px}, {offset_py}, {offset_pz}), theta: {offset_theta}")
                random_p = np.array([offset_px, offset_py, 0])
                import random
                random_theta = random.uniform(0, np.pi)
                random_q = np.array([np.cos(random_theta / 2), 0.0, 0.0, np.sin(random_theta / 2)])
                random_pose = sapien.Pose(p=random_p, q=random_q) 
                # random_pose_q = sapien.Pose(q=random_q)
                self.grid_index += 1
                cur_init_pose = random_pose * self.obj_init_config_pose

            else:
                cur_init_pose_ = self.__make_random_pose(
                    env_idx,
                    init_pose=[*self.obj_init_config_pose.get_p(), *self.obj_init_config_pose.get_q()],
                    x_vec_range=self.config.random.x,
                    y_vec_range=self.config.random.y,
                    w_vec_range=self.config.random.w,
                    num_samples=1
                )[0]
                cur_init_pose = sapien.Pose(
                    p=cur_init_pose_[:3],
                    q=cur_init_pose_[3:7]
                )
            
            if options.get("obj_pose", None) is not None:
                pq = np.asarray(options["obj_pose"], dtype=np.float32).reshape(7)
                cur_init_pose= sapien.Pose(p=pq[:3], q=pq[3:7])
                
            print(f"Object init_pos: {cur_init_pose}")

            self.object.set_pose(Pose.create(cur_init_pose))
            self._is_poured = torch.zeros((self.num_envs,), dtype=torch.bool)
            self._init_quat = self.object.pose.q.clone()

    def _get_obs_extra(self, info: Dict) -> Dict[str, torch.Tensor]:
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            obj_pose=self.object.pose.raw_pose,
            is_grasped=info["is_grasped"],
        )
        if "state" in self.obs_mode:
            obs.update(
                tcp_to_obj_pos=self.object.pose.p - self.agent.tcp.pose.p,
            )
        return obs

    def evaluate(self):
        is_robot_static = self.agent.is_static(0.2)

        if self.elapsed_steps == 10:
            self.traj_obj_info = self.obj_pose

        return {
            "success": self._is_success(), 
            "is_pouring": self._is_pouring(),
            "is_robot_static": is_robot_static,
            "is_grasped": self._is_grasped(),
            "tcp_pose": self.agent.tcp.pose.raw_pose,
        }

    def _is_success(self):
        # z = self.object.pose.p[..., 2]
        # return (z < self.config.objects[self.object_id].position[2] + 0.03) & self._is_poured
        return self._is_poured

    def _is_grasped(self):
        # for link in self._object_links:
        #     if self.agent.is_grasping(link):
        #         return True
        return False
    
    def _is_pouring(self):
        ANGLE_MIN_RAD = torch.tensor(10.0 / 180.0 * np.pi, device=self.device, dtype=torch.float32)
        R_GOAL = torch.tensor(0.13, device=self.device, dtype=torch.float32)
        H_MIN = torch.tensor(0.01, device=self.device, dtype=torch.float32)
        H_MAX = torch.tensor(1.50, device=self.device, dtype=torch.float32) 
        EPS = 1e-6
        q0 = self._init_quat
        q1 = self.object.pose.q
        q0 = q0 / (q0.norm(dim=-1, keepdim=True) + EPS)
        q1 = q1 / (q1.norm(dim=-1, keepdim=True) + EPS)
        dot = (q0 * q1).sum(dim=-1).abs().clamp(-1.0, 1.0)       
        delta_ang = 2.0 * torch.arccos(dot)     
        angle_ok = delta_ang > ANGLE_MIN_RAD 
        func_pos = self._function_pos()
        goal_p = self.goal_obj.pose.p
        dist_xy = torch.linalg.norm(func_pos[:, :2] - goal_p[:, :2], dim=-1)
        pos_ok = dist_xy < R_GOAL 
        z_ok = (func_pos[:, 2] > goal_p[:, 2] + H_MIN) & (func_pos[:, 2] < goal_p[:, 2] + H_MAX)
        pouring = angle_ok & pos_ok & z_ok
        self._is_poured |= pouring
        return pouring
    
    def __make_random_pose(
        self,
        env_idx: torch.Tensor,
        init_pose: List[float],
        x_vec_range: List[float] = [-0.1, 0.1],
        y_vec_range: List[float] = [-0.1, 0.1],
        w_vec_range: List[float] = [0, np.pi],
        num_samples: int = 10
    ):
        sampled_poses = []
        init_rot_sapien = sapien.Pose(
            q=np.array(init_pose[3:7])
        )
        for _ in range(num_samples):
            x_vec = float(self._batched_episode_rng[env_idx].uniform(x_vec_range[0], x_vec_range[1]))
            y_vec = float(self._batched_episode_rng[env_idx].uniform(y_vec_range[0], y_vec_range[1]))
            w_vec = float(self._batched_episode_rng[env_idx].uniform(w_vec_range[0], w_vec_range[1]))
            random_dq = np.array([np.cos(w_vec / 2), 0.0, 0.0, np.sin(w_vec / 2)])

        new_pos = [init_pose[0] + x_vec, init_pose[1] + y_vec, init_pose[2]]
        new_rot = sapien.Pose(q=random_dq) * init_rot_sapien
        sampled_poses.append([*new_pos, *new_rot.get_q()])
        return sampled_poses
    
    @property
    def oracle_scale_factor(self):
        if isinstance(self.config.objects[self.object_id].scale, (int, float)):
            return [self.config.objects[self.object_id].scale] * 3
        elif OmegaConf.is_list(self.config.objects[self.object_id].scale) and len(self.config.objects[self.object_id].scale) == 3:
            # If the scale is a list of 3 floats, return the average scale
            return list(self.config.objects[self.object_id].scale)
        else:
            raise ValueError(f"Invalid scale: {self.config.objects[self.object_id].scale}")
    
    @property
    def oracle_afford_local_pos(self):
        return self.config.objects[self.object_id].afford_pos
    
    @property
    def oracle_func_local_pos(self):
        return self.config.objects[self.object_id].function_pos
    
    @property
    def oracle_gripper_target_closing(self):
        return self.config.objects[self.object_id].target_closing
    
    @property
    def oracle_gripper_center_offset(self):
        return self.config.objects[self.object_id].center_offset
    
    @property
    def obj_pose(self):
        return self.object.pose.to_transformation_matrix().cpu().numpy()[0]
    
    def _afford_pos(self) -> torch.Tensor:
        relative = self.oracle_afford_local_pos
        scale = self.oracle_scale_factor 
        rot_mat = self.object.pose.to_transformation_matrix()
        local_x = rot_mat[:, :3, 0]
        local_y = rot_mat[:, :3, 1]
        local_z = rot_mat[:, :3, 2]
        return rot_mat[:, :3, 3] + local_x * relative[0] * scale[0] + local_y * relative[1] * scale[1] + local_z * relative[2] * scale[2]
    
    def _function_pos(self) -> torch.Tensor:
        relative = self.oracle_func_local_pos
        scale = self.oracle_scale_factor
        rot_mat = self.object.pose.to_transformation_matrix()
        local_x = rot_mat[:, :3, 0]
        local_y = rot_mat[:, :3, 1]
        local_z = rot_mat[:, :3, 2]
        return rot_mat[:, :3, 3] + local_x * relative[0] * scale[0] + local_y * relative[1] * scale[1] + local_z * relative[2] * scale[2]
    
    def _function_vector(self) -> torch.Tensor:
        function_pos = self._function_pos()
        obj_pos = self.object.pose.p
        return function_pos - obj_pos
