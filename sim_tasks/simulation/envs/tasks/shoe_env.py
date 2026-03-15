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

@register_env("shoe", max_episode_steps=1000)
class ShoeEnv(BaseEnv):

    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ["none"]
    agent: Union[Panda]


    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.0, config_path="config/env_configs/shoe.yaml", **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        sim_pkg_root_path = Path(__file__).parent.parent.parent
        self.config = OmegaConf.load(sim_pkg_root_path / config_path).Shoe
        # pop some keyward arguments
        self.object_id = kwargs.pop("object_id", 0)
        self.goal_id = kwargs.pop("goal_id", 0)
        self.traj_obj_info = None
        my_sim_config = SimConfig()
        my_sim_config.default_materials_config.dynamic_friction = 0.5
        my_sim_config.default_materials_config.static_friction = 0.5
        my_sim_config.scene_config.contact_offset = 0.001
        my_sim_config.control_freq = 10
        self.WORKSPACE = self.config.workspace
        cprint(f"Workspace: {self.WORKSPACE}", "green")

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
    
    @property
    def _object_left_links(self):
        return self.object_left.get_links()
    @property
    def _object_right_links(self):
        return self.object_right.get_links()

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))
        print(f"Robot action space is {self.agent.action_space}")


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
                return builder.build(name, fix_root_link=fix_root)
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
        self.object_left = build_obj(self.config.objects[self.object_id].left, self.config.objects[self.object_id].left.name)
        self.object_right = build_obj(self.config.objects[self.object_id].right, self.config.objects[self.object_id].right.name)
        self.goal_obj = build_obj(self.config.goals[self.goal_id], self.config.goals[self.goal_id].name, fix_root=False)

        print("scene loaded")
    
    @property
    def obj_init_config_pose_left(self):
        return sapien.Pose(
            p=self.config.objects[self.object_id].left.position,
            q=self.config.objects[self.object_id].left.orientation
        )
    @property
    def obj_init_config_pose_right(self):
        return sapien.Pose(
            p=self.config.objects[self.object_id].right.position,
            q=self.config.objects[self.object_id].right.orientation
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

            cur_init_pose_left = self.__make_random_pose(
                env_idx,
                init_pose=[*self.obj_init_config_pose_left.get_p(), *self.obj_init_config_pose_left.get_q()],
                x_vec_range=self.config.random.x,
                y_vec_range=self.config.random.y,
                w_vec_range=self.config.random.w,
                num_samples=1
            )[0]
            cur_init_pose_left = sapien.Pose(
                p=cur_init_pose_left[:3],
                q=cur_init_pose_left[3:7]
            )

            cur_init_pose_right = self.__make_random_pose(
                env_idx,
                init_pose=[*self.obj_init_config_pose_right.get_p(), *self.obj_init_config_pose_right.get_q()],
                x_vec_range=self.config.random.x,
                y_vec_range=self.config.random.y,
                w_vec_range=self.config.random.w,
                num_samples=1
            )[0]
            cur_init_pose_right = sapien.Pose(
                p=cur_init_pose_right[:3],
                q=cur_init_pose_right[3:7]
            )

            if options.get("obj_pose_left", None) is not None:
                pq = np.asarray(options["obj_pose_left"], dtype=np.float32).reshape(7)
                cur_init_pose_left = sapien.Pose(p=pq[:3], q=pq[3:7])
                print(f"Override left init_pos: {cur_init_pose_left}")
            if options.get("obj_pose_right", None) is not None:
                pq = np.asarray(options["obj_pose_right"], dtype=np.float32).reshape(7)
                cur_init_pose_right = sapien.Pose(p=pq[:3], q=pq[3:7])
                print(f"Override right init_pos: {cur_init_pose_right}")

            cprint(f"Object left init_pos: {cur_init_pose_left}", "green")
            cprint(f"Object right init_pos: {cur_init_pose_right}", "green")

            self.object_left.set_pose(Pose.create(cur_init_pose_left))
            self.object_right.set_pose(Pose.create(cur_init_pose_right))
            self._is_placed_left = torch.zeros((self.num_envs,), dtype=torch.bool)
            self._is_placed_right = torch.zeros((self.num_envs,), dtype=torch.bool)

            # cprint(f"is placed left: {self.is_placed_left().cpu().numpy()}, is placed right: {self.is_placed_right().cpu().numpy()}", "yellow")


    def _get_obs_extra(self, info: Dict) -> Dict[str, torch.Tensor]:
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            obj_left_pose=self.object_left.pose.raw_pose,
            obj_right_pose=self.object_right.pose.raw_pose,
        )
        if "state" in self.obs_mode:
            obs.update(
                tcp_to_obj_pos=self.object_left.pose.p - self.agent.tcp.pose.p,
            )
        return obs

    def evaluate(self):
        is_robot_static = self.agent.is_static(0.2)

        if self.elapsed_steps == 10:
            self.traj_obj_info = self.obj_pose_left
        
        self.is_placed_left()
        self.is_placed_right()

        return {
            "success": self._is_success(), 
            "fail": self._is_fail(),
            "is_robot_static": is_robot_static,
            "tcp_pose": self.agent.tcp.pose.raw_pose,
            "left_success": self._is_placed_left,
            "right_success": self._is_placed_right,
        }

    def _is_success(self):
        return torch.logical_and(self._is_placed_left, self._is_placed_right)
    
    def _is_fail(self):
        if self.elapsed_steps >= 130:
            return torch.logical_not(self._is_placed_left)
        return torch.tensor([False])


    def _is_grasped_left(self):
        for link in self._object_left_links:
            if self.agent.is_grasping(link):
                return True
        return False

    def _is_grasped_right(self):
        for link in self._object_right_links:
            if self.agent.is_grasping(link):
                return True
        return False


    def is_placed_left(self):
        links = self.object_left.get_links()
        for link in links:
            contact_force = self.scene.get_pairwise_contact_forces(
                link,
                self.goal_obj
            )
            if self.elapsed_steps > 50:
                _cur_placed_left = torch.logical_and(contact_force.norm(dim=1) > 0.2, self.object_left.pose.p[..., :2].dist(self._goal_pos[..., :2]) < 0.25)
                self._is_placed_left = torch.logical_or(_cur_placed_left, self._is_placed_left)
        return self._is_placed_left


    def is_placed_right(self):
        links = self.object_right.get_links()
        for link in links:
            contact_force = self.scene.get_pairwise_contact_forces(
                link,
                self.goal_obj
            )
            if self.elapsed_steps > 50:
                _cur_placed_right = torch.logical_and(contact_force.norm(dim=1) > 0.2, self.object_right.pose.p[..., :2].dist(self._goal_pos[..., :2]) < 0.25)
                self._is_placed_right = torch.logical_or(_cur_placed_right, self._is_placed_right)
        return self._is_placed_right

    
    def __make_random_pose(
        self,
        env_idx: torch.Tensor,
        init_pose: List[float],
        x_vec_range: List[float] = [-0.1, 0.1],
        y_vec_range: List[float] = [-0.1, 0.1],
        w_vec_range: List[float] = [-np.pi / 2, np.pi / 2],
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
        if isinstance(self.config.objects[self.object_id].left.scale, (int, float)):
            return [self.config.objects[self.object_id].left.scale] * 3
        elif OmegaConf.is_list(self.config.objects[self.object_id].left.scale) and len(self.config.objects[self.object_id].left.scale) == 3:
            # If the scale is a list of 3 floats, return the average scale
            return list(self.config.objects[self.object_id].left.scale)
        else:
            raise ValueError(f"Invalid scale: {self.config.objects[self.object_id].left.scale}")

    @property
    def oracle_afford_local_pos(self):
        return self.config.objects[self.object_id].left.afford_pos
    
    @property
    def oracle_func_local_pos(self):
        return self.config.objects[self.object_id].left.function_pos

    @property
    def oracle_gripper_target_closing(self):
        return self.config.objects[self.object_id].left.target_closing

    @property
    def oracle_gripper_center_offset(self):
        return self.config.objects[self.object_id].left.center_offset

    @property
    def obj_pose_left(self):
        return self.object_left.pose.to_transformation_matrix().cpu().numpy()[0]

    @property
    def obj_pose_right(self):
        return self.object_right.pose.to_transformation_matrix().cpu().numpy()[0]

    def _afford_pos_left(self) -> torch.Tensor:
        relative = self.oracle_afford_local_pos
        scale = self.oracle_scale_factor
        rot_mat = self.object_left.pose.to_transformation_matrix()
        local_x = rot_mat[:, :3, 0]
        local_y = rot_mat[:, :3, 1]
        local_z = rot_mat[:, :3, 2]
        return rot_mat[:, :3, 3] + local_x * relative[0] * scale[0] + local_y * relative[1] * scale[1] + local_z * relative[2] * scale[2]

    def _afford_pos_right(self) -> torch.Tensor:
        relative = self.oracle_afford_local_pos
        scale = self.oracle_scale_factor
        rot_mat = self.object_right.pose.to_transformation_matrix()
        local_x = rot_mat[:, :3, 0]
        local_y = rot_mat[:, :3, 1]
        local_z = rot_mat[:, :3, 2]
        return rot_mat[:, :3, 3] + local_x * relative[0] * scale[0] + local_y * relative[1] * scale[1] + local_z * relative[2] * scale[2]

    def _function_pos_left(self) -> torch.Tensor:
        relative = self.oracle_func_local_pos
        scale = self.oracle_scale_factor
        rot_mat = self.object_left.pose.to_transformation_matrix()
        local_x = rot_mat[:, :3, 0]
        local_y = rot_mat[:, :3, 1]
        local_z = rot_mat[:, :3, 2]
        return rot_mat[:, :3, 3] + local_x * relative[0] * scale[0] + local_y * relative[1] * scale[1] + local_z * relative[2] * scale[2]
    
    def _function_pos_right(self):
        relative = self.oracle_func_local_pos
        scale = self.oracle_scale_factor
        rot_mat = self.object_right.pose.to_transformation_matrix()
        local_x = rot_mat[:, :3, 0]
        local_y = rot_mat[:, :3, 1]
        local_z = rot_mat[:, :3, 2]
        return rot_mat[:, :3, 3] + local_x * relative[0] * scale[0] + local_y * relative[1] * scale[1] + local_z * relative[2] * scale[2]
    
    # def _function_vector(self) -> torch.Tensor:
    #     function_pos = self._function_pos()
    #     obj_pos = self.object.pose.p
    #     return function_pos - obj_pos