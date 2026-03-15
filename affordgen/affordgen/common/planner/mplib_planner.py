import copy
from typing import Optional, Sequence, Union, Literal, Dict, cast

import numpy as np
from termcolor import cprint
from mplib.planner import Planner
from scipy.spatial.transform import Rotation as R, Slerp
from transforms3d.quaternions import qconjugate, qinverse, qmult, qeye, quat2mat
from mani_skill.utils.geometry.geometry import get_axis_aligned_bbox_for_actor

from ..config import RobotConfig
from ...utils.transforms import slerp, lerp, action_interpolate_quat

class MPLibPlanner():
    def __init__(
        self, 
        robot_config: RobotConfig,
        **kwargs
    ):
        """Initialize the MPLibPlanner. Note that there is an internal robot instance which is stopped at the current qpos.

        Args:
            robot_config (RobotConfig): The robot configuration
            **kwargs: Additional arguments for the planner
        """
        self.robot_config = copy.deepcopy(robot_config)
        self.robot_planner = Planner(
            urdf=self.robot_config.urdf_path, 
            move_group=self.robot_config.move_group, 
            srdf=self.robot_config.srdf_path,
            package_keyword_replacement=self.robot_config.package_keyword_replacement, 
            joint_vel_limits=self.robot_config.joint_vel_limits, 
            joint_acc_limits=self.robot_config.joint_acc_limits, 
            **kwargs
        )
        self.set_robot_base()
        cprint(f"Initialized MPLibPlanner with move group: {self.robot_config.move_group}", "yellow")
        self.reset_robot()

    def _pad_qpos(self, qpos):
        """Pad the move_group qpos to the full robot qpos"""
        qpos = self.robot_planner.pad_qpos(qpos, self.robot_planner.robot)
        return qpos

    def reset_robot(self):
        qpos = np.array(self.robot_config.init_qpos, dtype=np.float64)
        # Reshape to column vector (n, 1) as required by set_qpos
        if qpos.ndim == 1:
            qpos = qpos[:, np.newaxis]
        # Type assertion: qpos is now shape (n, 1) as required by set_qpos
        self.robot_planner.robot.set_qpos(cast(np.ndarray, qpos), full=True)  # type: ignore[arg-type]
        cprint(f"Planner reset to initial qpos, end effector pose: {self.get_current_ee_pose()}", "yellow")
    
    def get_current_ee_pose(self):
        return self.robot_planner.pinocchio_model.get_link_pose(
            self.robot_planner.link_name_2_idx[self.robot_planner.move_group]
        )
    
    def compute_ee_pose(self, qpos):
        """Compute the end effector pose from the given qpos."""
        self.robot_planner.pinocchio_model.compute_forward_kinematics(qpos)
        return self.robot_planner.pinocchio_model.get_link_pose(
            self.robot_planner.link_name_2_idx[self.robot_config.move_group]
        )
    
    def set_robot_base(self):
        self.robot_planner.set_base_pose(
            np.concatenate([
                np.array(self.robot_config.base_xyz), 
                np.array(self.robot_config.base_quat)
            ])
        )
    
    def to_robot_root_base(self, pose):
        pose = pose.copy()
        pose[..., :3] -= np.array(self.robot_config.base_xyz)
        return pose

    def to_world_base(self, pose):
        pose = pose.copy()
        pose[..., :3] += np.array(self.robot_config.base_xyz)
        return pose

    def update_pointcloud_to_planner(self, pointcloud):
        """Update the point cloud in the planner."""
        self.robot_planner.update_point_cloud(pointcloud)
        cprint(f"Updated point cloud with shape: {pointcloud.shape}", "green")
    
    def estimate_step_number(self, start_pose, target_pose):
        """Estimate the number of steps required to plan to the target pose."""
        xyz_distance = np.linalg.norm(start_pose[:3] - target_pose[:3])
        # rpy_distance = np.linalg.norm(R.from_quat(start_pose[3:]).as_euler('xyz') - R.from_quat(target_pose[3:]).as_euler('xyz'))
        # print(f"XYZ distance: {xyz_distance}, RPY distance: {rpy_distance}")
        # steps = (xyz_distance + rpy_distance / 50.0) / self.robot_config.estimated_step_size
        steps = xyz_distance / self.robot_config.estimated_step_size
        return int(np.ceil(steps))


    def plan_to_pose(self, target_pose, cur_joints=None, use_point_cloud=False, use_attach=False, wrt_world=True, verbose=False):
        if cur_joints is None:
            start_pose = self.get_current_ee_pose()
        else:
            start_pose = self.compute_ee_pose(self._pad_qpos(cur_joints))

        # steps = self.estimate_step_number(start_pose, target_pose)
        steps = 10

        result = self.robot_planner.plan_screw(
            target_pose,
            self.robot_planner.robot.get_qpos() if cur_joints is None else self._pad_qpos(cur_joints),
            time_step=1.0 / steps,
            use_point_cloud=use_point_cloud,
            use_attach=use_attach,
            wrt_world=wrt_world,
        )
        if result["status"] != "Success":
            self.reset_robot()
            ik_mask = np.ones(len(self.robot_planner.robot.get_qpos()), dtype=bool)
            ik_mask[self.robot_planner.move_group_joint_indices] = False

            result = self.robot_planner.plan_qpos_to_pose(
                target_pose,
                self.robot_planner.robot.get_qpos() if cur_joints is None else self._pad_qpos(cur_joints),
                mask=ik_mask.tolist(),
                time_step=1.0 / steps,
                use_point_cloud=use_point_cloud,
                use_attach=use_attach,
                planner_name="RRTConnect",
                wrt_world=wrt_world,
                verbose=verbose,
            )
        ee_poses = []
        if result["status"] != "Success":
            raise RuntimeError(f"Failed to plan to pose: {result['status']}")
        for i in range(len(result["position"])):
            qpos = self._pad_qpos(result["position"][i])
            self.robot_planner.pinocchio_model.compute_forward_kinematics(qpos)
            ee_index = self.robot_planner.link_name_2_idx[self.robot_planner.move_group]
            current_p = self.robot_planner.pinocchio_model.get_link_pose(ee_index)
            ee_poses.append(current_p) 

        # if wrt_world:
        #     ee_poses = self.to_world_base(np.array(ee_poses).reshape(-1, 7))
        # else:
        #     ee_poses = np.array(ee_poses).reshape(-1, 7)
        
        shortened_result = {
            "status": result["status"],
            "position": result["position"],
            "ee_poses": ee_poses,
        }
        return shortened_result


    @DeprecationWarning
    def plan_to_grasp(self, grasp_pose, cur_joints=None, use_point_cloud=True, use_attach=False, wrt_world=True, verbose=False, z_dist=0.3):
        # first plan to pre-grasp pose (3cm above along gripper z-axis)
        pre_grasp_pose = grasp_pose.copy()
        z_vector = quat2mat(pre_grasp_pose[3:])[:, 2] * z_dist
        pre_grasp_pose[:3] -= z_vector

        result_1 = self.plan_to_pose(target_pose=pre_grasp_pose, cur_joints=cur_joints, use_point_cloud=use_point_cloud, use_attach=use_attach, wrt_world=wrt_world, verbose=verbose)
        if result_1["status"] != "Success":
            cprint(f"Failed to plan to pre-grasp pose: {result_1['status']}", "red")
            return result_1
        # then plan to grasp pose
        result_2 = self.plan_to_pose(target_pose=grasp_pose, cur_joints=result_1["position"][-1], use_point_cloud=use_point_cloud, use_attach=use_attach, wrt_world=wrt_world, verbose=verbose)
        if result_2["status"] != "Success":
            cprint(f"Failed to plan to grasp pose: {result_2['status']}", "red")
            return result_2

        # stay 3 steps for stablizing graspness
        result_2["position"] = result_2["position"].tolist() + [result_2["position"][-1]] * 3
        result_2["ee_poses"] = result_2["ee_poses"].tolist() + [result_2["ee_poses"][-1]] * 3

        return {
            "status": "Success",
            "position": np.concatenate([result_1["position"], result_2["position"]], axis=0),
            "ee_poses": np.concatenate([result_1["ee_poses"], result_2["ee_poses"]], axis=0),
        }
    
    def _align_vector_rotation(self, v_from, v_to):
        """Compute rotation matrix that rotates v_from to v_to."""
        v_from = v_from / np.linalg.norm(v_from)
        v_to = v_to / np.linalg.norm(v_to)

        cross = np.cross(v_from, v_to)
        dot = np.dot(v_from, v_to)

        if np.linalg.norm(cross) < 1e-8:
            # Parallel vectors
            if dot > 0:
                return np.eye(3)
            else:
                # 180 deg rotation around any orthogonal vector
                axis = np.array([1,0,0]) if abs(v_from[0]) < 0.9 else np.array([0,1,0])
                axis = axis - axis.dot(v_from) * v_from
                axis = axis / np.linalg.norm(axis)
                return R.from_rotvec(np.pi * axis).as_matrix()
        else:
            skew = np.array([
                [0, -cross[2], cross[1]],
                [cross[2], 0, -cross[0]],
                [-cross[1], cross[0], 0]
            ])
            I = np.eye(3)
            return I + skew + skew @ skew * ((1 - dot) / (np.linalg.norm(cross) ** 2))


    def compute_ik(
        self,
        pose: Union[np.ndarray, Sequence[float]],
        start_qpos: Optional[np.ndarray] = None,
        wrt_world: bool = True
    ):
        if start_qpos is None:
            start_qpos = self.robot_planner.robot.get_qpos()
        start_qpos = self._pad_qpos(start_qpos)
        if wrt_world:
            pose = self.robot_planner.transform_goal_to_wrt_base(pose)
        status, ik_results = self.robot_planner.IK(
            goal_pose=pose,
            start_qpos=start_qpos,
            threshold=1e-3
        )
        if status != "Success" or len(ik_results) == 0:
            print(f"IK failed: {status}")
            return None
        best_solution = self._select_closest_solution(ik_results, start_qpos)
        return best_solution


    def compute_sequential_ik(self, pose_sequence, start_qpos, wrt_world=True):
        """
        Args:
            pose_sequence: np.ndarray, shape (N, 7) - [x,y,z,qw,qx,qy,qz]
            start_qpos: initial joint configuration
        
        Returns:
            qpos_sequence: np.ndarray, shape (N, M) - joint configurations for each pose
            success_flags: list of bool - whether IK was successful for each pose
        """
        qpos_sequence = []
        success_flags = []
        current_qpos = self._pad_qpos(start_qpos.copy())
        # if wrt_world:
        #     pose_sequence = self.to_robot_root_base(pose_sequence)
        
        for i, target_pose in enumerate(pose_sequence):
            if wrt_world:
                target_pose = self.robot_planner.transform_goal_to_wrt_base(target_pose)
            status, ik_results = self.robot_planner.IK(
                goal_pose=target_pose,
                start_qpos=current_qpos,
                threshold=1e-3
            )
            
            if status == "Success" and len(ik_results) > 0:
                best_solution = self._select_closest_solution(ik_results, current_qpos)
                qpos_sequence.append(best_solution)
                current_qpos = best_solution 
                success_flags.append(True)
            else:
                print(f"IK failed for pose {i}: {status}")
                success_flags.append(False)
                if len(qpos_sequence) > 0:
                    qpos_sequence.append(qpos_sequence[-1]) 
                else:
                    qpos_sequence.append(current_qpos) 
        ee_poses = []
        for qpos in qpos_sequence:
            self.robot_planner.pinocchio_model.compute_forward_kinematics(qpos)
            ee_poses.append(
                self.robot_planner.pinocchio_model.get_link_pose(
                    self.robot_planner.link_name_2_idx[self.robot_planner.move_group]
                )
            )
        # if wrt_world:
        #     ee_poses = self.to_world_base(np.array(ee_poses))
        # else:
        #     ee_poses = np.array(ee_poses)
        
        return {
            "status_flags": success_flags,
            "position": np.array(qpos_sequence)[:, self.robot_planner.move_group_joint_indices],
            "ee_poses": ee_poses
        }

    def _select_closest_solution(self, ik_results, current_qpos):
        if len(ik_results) == 1:
            return ik_results[0]
        min_distance = float('inf')
        best_solution = ik_results[0]
        for solution in ik_results:
            distance = np.linalg.norm(solution - current_qpos)
            if distance < min_distance:
                min_distance = distance
                best_solution = solution
        return best_solution
