from typing import Any, Dict, Union
from itertools import combinations
import numpy as np
from pathlib import Path

import sapien
import torch
import torch.random
from transforms3d.euler import euler2quat
from omegaconf import OmegaConf
from mani_skill.agents.robots import Fetch, Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import Array, GPUMemoryConfig, SimConfig

@register_env("Brush", max_episode_steps=1000)
class BrushEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ["none"]
    agent: Union[Panda]
    WORKSPACE = [[-0.5, 0.5], [-0.5, 0.5], [0.01, 0.4]]

    goal_dis = 0.15

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.0, config_path="config/env_configs/brush.yaml", **kwargs):
        sim_pkg_root_path = Path(__file__).parent.parent.parent
        self.config = OmegaConf.load(sim_pkg_root_path / config_path).Brush
        self.robot_init_qpos_noise = robot_init_qpos_noise
        # pop some keyward arguments
        self.object_id = kwargs.pop("object_id", 0)
        # self.goal_id = kwargs.pop("goal_id", 0)
        my_sim_config = SimConfig()
        my_sim_config.default_materials_config.dynamic_friction = 10.0
        my_sim_config.default_materials_config.static_friction = 10.0
        my_sim_config.default_materials_config.restitution = 0.7
        my_sim_config.scene_config.contact_offset = 0.001
        my_sim_config.scene_config
        self._grid_placement()
        self.traj_obj_info = None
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
    
    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _grid_placement(self):
        self.obj_pose_grid = [
            (x, y, z, w)
            for x in self.config.grid.x
            for y in self.config.grid.y
            for z in self.config.grid.z
            for w in self.config.grid.w
        ]
        self.grid_index = 0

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
                
                material_cfg = config.get("material", None)
                if material_cfg is not None:
                    material = sapien.physx.PhysxMaterial(
                        static_friction=material_cfg["static_friction"],
                        dynamic_friction=material_cfg["dynamic_friction"],
                        restitution=material_cfg["restitution"]
                    )
                else:
                    material = None
                
                builder.add_convex_collision_from_file(
                    filename=config.path,
                    scale=scale,
                    material=material,
                )
                builder.add_visual_from_file(
                    filename=config.visual_path,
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
        self.object = build_obj(self.config.objects[self.object_id], self.config.objects[self.object_id].name)
        # self.goal_obj = build_obj(self.config.goals[self.goal_id], self.config.goals[self.goal_id].name, fix_root=True)

        self.cubeA = actors.build_cube(
            self.scene,
            half_size=0.005,
            color=[1, 0, 0, 1],
            name="cubeA",
            initial_pose=sapien.Pose(p=[0.075, 0.075, 0.01]),
        )
        self.cubeB = actors.build_cube(
            self.scene,
            half_size=0.005,
            color=[0, 1, 0, 1],
            name="cubeB",
            initial_pose=sapien.Pose(p=[-0.325, 0.075, 0.01]),
        )
        self.cubeC = actors.build_cube(
            self.scene,
            half_size=0.005,
            color=[0, 0, 1, 1],
            name="cubeC",
            initial_pose=sapien.Pose(p=[0.075, -0.325, 0.01]),
        )
        self.cubeD = actors.build_cube(
            self.scene,
            half_size=0.005,
            color=[0, 1, 1, 1],
            name="cubeD",
            initial_pose=sapien.Pose(p=[-0.325, -0.325, 0.01]),
        )
    print("scene loaded")
        
    @property
    def obj_init_config_pose(self):
        return sapien.Pose(
            p=self.config.objects[self.object_id].position,
            q=self.config.objects[self.object_id].orientation
        )

    # @property
    # def _goal_pos(self):
    #     return self.goal_obj.pose.p

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            init_qpos = np.array(self.config.robot.qpos)
            self.agent.reset(init_qpos)

            if not options.get("grid", False):
                cur_init_pose = self.obj_init_config_pose
            else:
                random_px, random_py, random_pz, random_theta = self.obj_pose_grid[self.grid_index % len(self.obj_pose_grid)]

                # --------------------------------------------------------------
                # Add randomness to the object position and orientation
                # --------------------------------------------------------------
                # random_theta += self._batched_episode_rng[env_idx].uniform(-np.pi/12, np.pi/12)[0]
                if not options.get("noise", False):
                    # random_px += self._batched_episode_rng[env_idx].randn(1)[0] * 0.01
                    # random_py += self._batched_episode_rng[env_idx].randn(1)[0] * 0.01
                    random_px += (self._batched_episode_rng[env_idx].uniform(-0.01, 0.01, (b, 1)) * 1.0).squeeze()
                    random_py += (self._batched_episode_rng[env_idx].uniform(-0.01, 0.01, (b, 1)) * 1.0).squeeze()
                # --------------------------------------------------------------
                print(f"Placing object at {random_px}, {random_py}, {random_pz}")

                random_p = np.array([random_px, random_py, 0])
                random_q = np.array([np.cos(random_theta / 2), 0.0, 0.0, np.sin(random_theta / 2)])
                random_pose_p = sapien.Pose(p=random_p)
                random_pose_q = sapien.Pose(q=random_q)
                self.grid_index += 1
                cur_init_pose = random_pose_q * random_pose_p * self.obj_init_config_pose

            print(f"Object initial pose: {cur_init_pose.p}")
            self.object.set_pose(Pose.create(cur_init_pose))
            self._is_cut = torch.zeros((self.num_envs,), dtype=torch.bool)
    
    def _get_obs_extra(self, info: Dict) -> Dict[str, torch.Tensor]:
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            obj_pose=self.object.pose.raw_pose,
            # is_cleaned=info["is_cleaned"],
        )
        if "state" in self.obs_mode:
            obs.update(
                tcp_pose=self.agent.tcp.pose.raw_pose,
                tcp_to_obj_pos=self.object.pose.p - self.agent.tcp.pose.p,
            )
        return obs

    def evaluate(self):
        is_robot_static = self.agent.is_static(0.2)
        if self.elapsed_steps == 10:
            self.traj_obj_info = self.obj_pose
        return {
            # "success": self._is_success(), 
            "is_cleaned": self.is_cleaned(),
            "is_robot_static": is_robot_static,
            "tcp_pose": self.agent.tcp.pose.raw_pose,
        }
    
    def is_cleaned(self):
        positions = [np.array(self.cubeA.pose.p),
                     np.array(self.cubeB.pose.p),
                     np.array(self.cubeC.pose.p),
                     np.array(self.cubeD.pose.p)]

        max_dist = max(np.linalg.norm(p1 - p2) for p1, p2 in combinations(positions, 2))
        if max_dist < self.goal_dis:
            self.is_cleaned = torch.ones((self.num_envs,), dtype=torch.bool)
        return self.is_cleaned
    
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