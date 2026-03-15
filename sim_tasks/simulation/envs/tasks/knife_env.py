from typing import Any, Dict, Union, List

import numpy as np
import sapien
import torch
from omegaconf import OmegaConf
from pathlib import Path
import sapien
import mani_skill.envs.utils.randomization as randomization
from mani_skill.agents.robots import Fetch, Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.building.actors import common
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import SimConfig
from affordgen.affordgen.utils.misc import make_random_pose
import trimesh
import os

def get_mesh_width(mesh_path: str, scale: float) -> float:
    """
    Calculate the width of a mesh from its bounding box.
    If the path is a URDF file, look for OBJ files in the same directory.
    
    Args:
        mesh_path: Path to the mesh file (could be URDF or OBJ)
        scale: Scale factor applied to the mesh
        
    Returns:
        Width of the mesh (x-axis dimension) after scaling
    """
    try:
        # If it's a URDF file, look for OBJ files in the same directory
        if mesh_path.endswith('.urdf'):
            mesh_dir = os.path.dirname(os.path.dirname(mesh_path))
            # Look for common OBJ file names in the same directory
            obj_candidates = [
                os.path.join(mesh_dir, 'object.obj'),
                os.path.join(mesh_dir, 'Aligned.obj'),
            ]
            
            obj_path = None
            for candidate in obj_candidates:
                if os.path.exists(candidate):
                    obj_path = candidate
                    break
            
            if obj_path is None:
                print(f"No OBJ file found in {mesh_dir}, using fallback width")
                return 0.02
        else:
            obj_path = mesh_path
        
        mesh = trimesh.load(obj_path, force='mesh')
        
        # Get the full bounding box
        bbox = mesh.bounding_box.bounds
        min_corner, max_corner = bbox
        
        # y_center = (min_corner[1] + max_corner[1]) / 2
        # y_range = max_corner[1] - min_corner[1]
        z_range = max_corner[2] - min_corner[2]
        # y_center_min = y_center - y_range / 10
        # y_center_max = y_center + y_range / 10

        y_center_min = max_corner[1] - (max_corner[1] - min_corner[1]) * 0.25
        y_center_max = max_corner[1] - (max_corner[1] - min_corner[1]) * 0.1
        
        # Filter vertices in the center region
        center_vertices = mesh.vertices[
            (mesh.vertices[:, 1] >= y_center_min) & 
            (mesh.vertices[:, 1] <= y_center_max)
        ]
        
        if len(center_vertices) > 0:
            # Calculate thickness in center region (z-axis dimension)
            center_thickness_min, center_thickness_max = center_vertices[:, 0].min(), center_vertices[:, 0].max()
        else:
            # Fallback to full thickness if no vertices in center region
            center_thickness_min, center_thickness_max = max_corner[2] - min_corner[2], max_corner[2] - min_corner[2]

        return center_thickness_min * scale, center_thickness_max * scale
    
    except Exception as e:
        print(f"Failed to load mesh {mesh_path}: {e}")
        return 0.01, 0.01, 0.03

@register_env("knife", max_episode_steps=1000)
class KnifeEnv(BaseEnv):

    SUPPORTED_ROBOTS = ["panda"]
    SUPPORTED_REWARD_MODES = ["none"]
    agent: Union[Panda]

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.0, config_path="config/env_configs/knife.yaml", **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        sim_pkg_root_path = Path(__file__).parent.parent.parent
        self.config = OmegaConf.load(sim_pkg_root_path / config_path).Knife
        # pop some keyward arguments
        self.object_id = kwargs.pop("object_id", 0)
        self.goal_id = kwargs.pop("goal_id", 0)
        my_sim_config = SimConfig()
        my_sim_config.default_materials_config.dynamic_friction = 0.3
        my_sim_config.default_materials_config.static_friction = 0.3
        my_sim_config.default_materials_config.restitution = 0
        my_sim_config.scene_config.contact_offset = 0.001
        my_sim_config.scene_config
        self.WORKSPACE = self.config.workspace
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
        print(f"Robot action space is {self.agent.action_space}")
    

    def build_constraint_link(self, half_sizes, color, name, initial_pose):
        builder = self.scene.create_actor_builder()
        builder.add_box_collision(
            half_size=half_sizes,
            material=sapien.pysapien.physx.PhysxMaterial(
                static_friction=0.1, dynamic_friction=0.1, restitution=0
            ),
        )
        builder.add_box_visual(
            half_size=half_sizes,
            material=sapien.render.RenderMaterial(
                base_color=color,
            ),
        )

        return builder.build_static(name)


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
                scale = np.ones(3) * config.scale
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
        self.object = build_obj(self.config.objects[self.object_id], self.config.objects[self.object_id].name)
        self.goal_obj = build_obj(self.config.goals[self.goal_id], self.config.goals[self.goal_id].name, fix_root=True)

        object_height = self.config.objects[self.object_id].position[2]
        block_half_size = np.array([0.005, 0.02, object_height / 2 ])

        # self.left_block = common.build_box(
        #         self.scene,
        #         half_sizes=block_half_size,
        #         color=np.array([255, 0, 0, 0]) / 255.0,
        #         name="left_block",
        #         body_type="static",
        #         add_collision=True,
        #         initial_pose=sapien.Pose(
        #             p=[0,0,0],
        #             q=[1,0,0,0]
        #         )
        # )
            
        # self.right_block = common.build_box(
        #         self.scene,
        #         half_sizes=block_half_size,
        #         color=np.array([0, 255, 0, 0]) / 255.0,
        #         name="right_block", 
        #         body_type="static",
        #         add_collision=True,
        #         initial_pose=sapien.Pose(
        #             p=[0,0,0],
        #             q=[1,0,0,0]
        #         )
        # )
        self.left_block = self.build_constraint_link(
            half_sizes=block_half_size,
            color=np.array([255, 0, 0, 0]) / 255,
            name="left_block",
            initial_pose=sapien.Pose(
                p=[0,0,0],
                q=[1,0,0,0]
            )
        )

        self.right_block = self.build_constraint_link(
            half_sizes=block_half_size,
            color=np.array([0, 255, 0, 0]) / 255,
            name="right_block",
            initial_pose=sapien.Pose(
                p=[0,0,0],
                q=[1,0,0,0]
            )
        )
        print("scene loaded")
    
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

            cur_init_pose_ = self.__make_random_pose(
                    env_idx,
                    init_pose=[*self.obj_init_config_pose.get_p(), *self.obj_init_config_pose.get_q()],
                    x_vec_range=[-0.1, 0.1],
                    y_vec_range=[-0.05, 0.05],
                    w_vec_range=[-1.57,1.57],
                    num_samples=1
            )[0]

            cur_init_pose = sapien.Pose(
                    p=cur_init_pose_[:3],
                    q=cur_init_pose_[3:7]
            )
                
            print(f"Object_pos: {cur_init_pose}")
            self.object.set_pose(Pose.create(cur_init_pose))
            
            # Create support blocks based on current knife position
            knife_rot_mat = cur_init_pose.to_transformation_matrix()[:3, :3]

            mesh_path = self.config.objects[self.object_id].path
            mesh_scale = self.config.objects[self.object_id].scale
            offset_distance_min, offset_distance_max = get_mesh_width(mesh_path, mesh_scale)

            left_offset_local = np.array([offset_distance_min - 0.01, 0.05, 0])
            left_offset_world = knife_rot_mat @ left_offset_local
            left_block_pos = cur_init_pose.p + left_offset_world
            left_block_pos[2] = cur_init_pose.p[2] / 2 

            right_offset_local = np.array([offset_distance_max + 0.01, 0.05, 0])
            right_offset_world = knife_rot_mat @ right_offset_local
            right_block_pos = cur_init_pose.p + right_offset_world
            right_block_pos[2] = cur_init_pose.p[2] / 2

            self.left_block.set_pose(sapien.Pose(p=left_block_pos, q=cur_init_pose.q))
            self.right_block.set_pose(sapien.Pose(p=right_block_pos, q=cur_init_pose.q))
            
            
            self._is_cut = torch.zeros((self.num_envs,), dtype=torch.bool)

    def _get_obs_extra(self, info: Dict) -> Dict[str, torch.Tensor]:
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            obj_pose=self.object.pose.raw_pose,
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
            "success": self._is_success(), 
            # "is_cutting": self._is_cutting(),
            "is_robot_static": is_robot_static,
            # "is_grasped": self._is_grasped(),
            "tcp_pose": self.agent.tcp.pose.raw_pose,
        }

    def _is_success(self):
        # z = self.object.pose.p[..., 2]
        # return (z < 0.12) & self._is_cut
        return self._is_cut

    def _is_grasped(self):
        return self.agent.is_grasping(self.object)
    
    def _is_cutting(self):
        cut_force = self.scene.get_pairwise_contact_forces(
            self.object,
            self.goal_obj
        )
        is_cutting = cut_force.norm(dim=1) > 0.5 and self._is_grasped()
        self._is_cut = torch.logical_or(self._is_cut, is_cutting)
        return is_cutting
    
    def __make_random_pose(
        self,
        env_idx: torch.Tensor,
        init_pose: List[float],
        x_vec_range: List[float] = [-0.1, 0.1],
        y_vec_range: List[float] = [-0.1, 0.1],
        w_vec_range: List[float] = [0, 0],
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
        return self.config.objects[self.object_id].scale
    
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
        return rot_mat[:, :3, 3] + local_x * relative[0] * scale + local_y * relative[1] * scale + local_z * relative[2] * scale

    def _afford_closing(self) -> torch.Tensor:
        return self.rotate(self.oracle_gripper_target_closing, shift=False)

    def _function_pos(self) -> torch.Tensor:
        relative = self.oracle_func_local_pos
        scale = self.oracle_scale_factor
        rot_mat = self.object.pose.to_transformation_matrix()
        local_x = rot_mat[:, :3, 0]
        local_y = rot_mat[:, :3, 1]
        local_z = rot_mat[:, :3, 2]
        return rot_mat[:, :3, 3] + local_x * relative[0] * scale + local_y * relative[1] * scale + local_z * relative[2] * scale
    
    def _function_vector(self) -> torch.Tensor:
        function_pos = self._function_pos()
        obj_pos = self.object.pose.p
        return function_pos - obj_pos