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

    approaching = np.array([0, 0, -1]) # approach along the z-axis
    target_closing = env.object.pose.to_transformation_matrix()[0, :3, :3].cpu().numpy() @ np.array(env.oracle_gripper_target_closing)
    cprint(f"afford pos: {env._afford_pos()}", "red")
    center = env._afford_pos()[0] + np.array(env.oracle_gripper_center_offset)
    grasp_pose = env.agent.build_grasp_pose(approaching, target_closing, center)

    # -------------------------------------------------------------------------- #
    # Reach
    # -------------------------------------------------------------------------- #
    reach_pose = grasp_pose * sapien.Pose([0.00, 0, -0.15])
    res = planner.move_to_pose_with_screw(reach_pose)
    if res == -1: return res

    # -------------------------------------------------------------------------- #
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

    # # -------------------------------------------------------------------------- #
    # # Move to Pre-Pour
    # # -------------------------------------------------------------------------- #
    goal_pos = env._goal_pos.cpu().numpy()[0]
    afford_2_func = np.linalg.norm((env._afford_pos() - env._function_pos()).cpu().numpy()[0, :2]) 
    # print("afford_2_func:", afford_2_func)
    pre_pour_pose = sapien.Pose(
        p=[goal_pos[0], goal_pos[1] + afford_2_func + 0.05, 0.35],
        q=[0, 0.73, -0.7, 0]
    )
    res = planner.move_to_pose_with_screw(pre_pour_pose)
    if res == -1: 
        res = planner.move_to_pose_with_RRTConnect(pre_pour_pose)
    if res == -1: return res


    # # -------------------------------------------------------------------------- #
    # # Pour
    # # -------------------------------------------------------------------------- #
    func_vec = env._function_vector().cpu().numpy()[0]
    # theta = -np.arccos((func_vec *  np.array([[0, 0, -1]])).sum() / np.linalg.norm(func_vec)) + 1.57
    theta = -0.4
    # print("theta:", theta)
    rotation_quat = np.array([np.cos(theta), 0, np.sin(theta), 0])  
    
    final_pose = pre_pour_pose * sapien.Pose(
        p=[0.07, 0, 0],
        q=rotation_quat
    )
    res = planner.move_to_pose_with_screw(final_pose)
    if res == -1: 
        res = planner.move_to_pose_with_RRTConnect(final_pose)
    if res == -1: return res
    
    # # -------------------------------------------------------------------------- #
    # # Move to Upright
    # # -------------------------------------------------------------------------- #
    upright_pose = sapien.Pose(
        p=[0, 0.10, 0],
    ) * pre_pour_pose
    res = planner.move_to_pose_with_screw(upright_pose)
    if res == -1:
        res = planner.move_to_pose_with_RRTConnect(upright_pose)
    if res == -1: return res

    # -------------------------------------------------------------------------- #
    # Lower
    # -------------------------------------------------------------------------- #
    lower_pose = sapien.Pose([0, 0.0, -0.15]) * upright_pose
    res = planner.move_to_pose_with_screw(lower_pose)
    if res == -1: 
        res = planner.move_to_pose_with_RRTConnect(lower_pose)
    if res == -1: return res

    planner.close()
    
    planner.open_gripper()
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
        "teapot",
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
    print(f"obj pose stats: {np.array(obj_pose_ls).mean(0)[:3, 3]}")
    # trajectory_data = h5py.File(h5_file_path)
    # with open(json_file_path, "r") as f:
    #     json_data = json.load(f)
    # env = gym.make(
    #     "Kettle",
    #     obs_mode="none",
    #     control_mode="pd_joint_pos",
    #     render_mode="rgb_array",
    #     reward_mode="none",
    #     human_render_camera_configs=dict(shader_pack="rt-fast")
    # )
    # env = RecordEpisode(
    #     env,
    #     output_dir="tele_out",
    #     trajectory_name="trajectory",
    #     save_video=True,
    #     info_on_video=False,
    #     save_trajectory=False,
    #     video_fps=30
    # )
    # for episode in json_data["episodes"]:
    #     print(episode["reset_kwargs"])
    #     traj_id = f"traj_{episode['episode_id']}"
    #     data = trajectory_data[traj_id]
    #     env.reset(**episode["reset_kwargs"])
    #     env_states_list = trajectory_utils.dict_to_list_of_dicts(data["env_states"])

    #     env.base_env.set_state_dict(env_states_list[0])
    #     for action in np.array(data["actions"]):
    #         env.step(action)

    # trajectory_data.close()
    # env.close()
    # del env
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