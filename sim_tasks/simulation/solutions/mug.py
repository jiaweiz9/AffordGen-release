import gymnasium as gym
import numpy as np
import sapien
from termcolor import cprint

from mani_skill.examples.motionplanning.panda.motionplanner import \
    PandaArmMotionPlanningSolver

def solve(env, seed=None, debug=False, vis=False):
    assert env.unwrapped.control_mode in [
        "pd_joint_pos",
        "pd_joint_pos_vel",
    ], env.unwrapped.control_mode

    planner = PandaArmMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
        joint_vel_limits=0.75,
        joint_acc_limits=0.75,
    )
    # print("Planner set up")

    env = env.unwrapped
    FINGER_LENGTH = 0.025

    # -------------------------------------------------------------------------- #
    # Grasp mug rim
    # -------------------------------------------------------------------------- #
    cprint(f"afford pos: {env._afford_pos()}", "red")
    center = env._afford_pos()[0] + np.array(env.oracle_gripper_center_offset)
    
    # Grasp pose for the rim
    approaching = env.object.pose.to_transformation_matrix()[0, :3, :3].cpu().numpy() @ np.array([0., -1.0, 0.0])  # approach from above
    print("approaching:", approaching)
    target_closing = env.object.pose.to_transformation_matrix()[0, :3, :3].cpu().numpy() @ np.array([1, 0.,0.])
    grasp_pose = env.agent.build_grasp_pose(approaching, target_closing, center)
    print(grasp_pose)

    # -------------------------------------------------------------------------- #
    # Reach
    # -------------------------------------------------------------------------- #
    reach_pose = grasp_pose * sapien.Pose([0.00, 0, -0.1])
    res = planner.move_to_pose_with_screw(reach_pose)
    if res == -1: return res

    # ------------------------------------idx_dim < index_size && "index out of bounds"` failed.-------------------------------------- #
    # Grasp
    # -------------------------------------------------------------------------- #
    res = planner.move_to_pose_with_screw(grasp_pose)
    if res == -1:
        res = planner.move_to_pose_with_RRTConnect(grasp_pose)
    if res == -1: return res
    planner.close_gripper(gripper_state=-1)

    # -------------------------------------------------------------------------- #
    # Lift
    # -------------------------------------------------------------------------- #
    lift_pose = sapien.Pose([0, 0, 0.15]) * grasp_pose
    res = planner.move_to_pose_with_screw(lift_pose)
    if res == -1: 
        res = planner.move_to_pose_with_RRTConnect(lift_pose)
    if res == -1: return res

    # -------------------------------------------------------------------------- #
    # Rotate
    # -------------------------------------------------------------------------- # 
    # Clockwise 90 degrees rotation around Z-axis
    angle_rad = np.radians(-90)  # Convert 90 degrees to radians
    orientation = np.array([np.cos(angle_rad/2), 0, 0, np.sin(angle_rad/2)])  # quaternion for 90° clockwise rotation
    hang_orientation = [1.5427e-08, 0.965925, -5.75736e-08, 0.258822]
    rotate_pose = sapien.Pose(lift_pose.p, hang_orientation)
    res = planner.move_to_pose_with_screw(rotate_pose)
    if res == -1: 
        res = planner.move_to_pose_with_RRTConnect(rotate_pose)
    if res == -1: return res

    # -------------------------------------------------------------------------- #
    # Move to Pre-Hang  (Rack: [-0.1, -0.334, 0.232])
    # -------------------------------------------------------------------------- #

    # Calculate hanging position relative to goal
    hang_position = env._goal_pos.cpu().numpy()[0]
    
    cprint(f"Hang pos: {hang_position}", "green")
        
    afford_2_func = (env._afford_pos() - env._function_pos()).cpu().numpy()[0, :3]
    print(afford_2_func)
    pre_hang_pose = sapien.Pose(p=[hang_position[0] + afford_2_func[0] + 0.015 , hang_position[1] + 0.3 , hang_position[2] + afford_2_func[2] + 0.06], q=rotate_pose.q)
    print(pre_hang_pose)
    res = planner.move_to_pose_with_screw(pre_hang_pose)
    if res == -1: 
        res = planner.move_to_pose_with_RRTConnect(pre_hang_pose)
    if res == -1: return res

    # -------------------------------------------------------------------------- #
    # Lower to final hanging position
    # -------------------------------------------------------------------------- #
    final_hang_pose = sapien.Pose([0.0, -0.2, -0.]) * pre_hang_pose
    print(final_hang_pose)
    print(pre_hang_pose)
    res = planner.move_to_pose_with_screw(final_hang_pose)
    if res == -1: 
        res = planner.move_to_pose_with_RRTConnect(final_hang_pose)
    if res == -1: return res

    # -------------------------------------------------------------------------- #
    # Release
    # -------------------------------------------------------------------------- #
    planner.open_gripper()

    planner.close()
    return res

def main(
    num_trajs=50,
    seed=0,
    obj_id=0,
    vis=False,
    out_dir="demo",
    obs_mode="none",
):
    from mani_skill.utils.wrappers.record import RecordEpisode
    import h5py
    import json
    from tqdm import tqdm
    import mani_skill.trajectory.utils as trajectory_utils
    env = gym.make(
        "mug",
        obs_mode=obs_mode,
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        reward_mode="none",
        enable_shadow=False,
        object_id=obj_id,
    )
    env = RecordEpisode(
        env,
        output_dir=f"{out_dir}",
        trajectory_name="trajectory",
        save_video=False,
        info_on_video=False,
        source_type="teleoperation",
        source_desc="teleoperation via the click+drag system"
    )
        
    # num_trajs = 0
    seed = seed
    obj_pose_ls = []
    env.reset(seed=seed, options=dict())
    for i in tqdm(range(num_trajs)):
        code = solve(env, debug=False, vis=vis)
        seed += 1
        if code != -1 and env.traj_obj_info is not None:
            obj_pose_ls.append(env.traj_obj_info)
        env.reset(seed=seed, options=dict(
            # grid=True,
            # noise=True
        ))
        if code == -1:
            print("Failed")
            continue
        # num_trajs += 1
    h5_file_path = env._h5_file.filename
    json_file_path = env._json_path
    env.close()
    del env
    print(f"Trajectories saved to {h5_file_path}")
    # print("Saving videos to tele_out")
    if len(obj_pose_ls) > 0:
        print(f"obj pose stats: {np.array(obj_pose_ls).mean(0)[:3, 3]}")
    else:
        print("No successful trajectories recorded")
    
if __name__ == "__main__":
    import simulation.envs
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_trajs", type=int, default=50)
    parser.add_argument("--obj_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vis", action="store_true")
    parser.add_argument("--out_dir", type=str, default="tele_out")
    parser.add_argument("--obs_mode", type=str, default="none")
    args = parser.parse_args()
    main(
        num_trajs=args.num_trajs,
        obj_id=args.obj_id,
        seed=args.seed,
        out_dir=args.out_dir,
        obs_mode=args.obs_mode,
        vis=args.vis,
    )