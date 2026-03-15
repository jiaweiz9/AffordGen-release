import multiprocessing as mp
import os
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, Optional

import gymnasium as gym
import h5py
import zarr
import numpy as np
import tyro
import json
from tqdm import tqdm

import mani_skill.envs
from mani_skill.trajectory import utils as trajectory_utils
from mani_skill.trajectory.merge_trajectory import merge_trajectories
from mani_skill.trajectory.utils.actions import conversion as action_conversion
from mani_skill.utils import common, io_utils, wrappers
from simulation.envs.wrappers.pointcloud_wrapper import PointCloudDownSampleWrapper
from simulation.envs.wrappers.maniskill_wrapper import Maniskill2DP3Wrapper
import simulation.envs
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--env_name", type=str, default="knife-2", help="Environment name")
parser.add_argument("--demo_path", type=str, help="Path to the demo data")
parser.add_argument("--object_id", type=int, default=0, help="object ID")
parser.add_argument("--stats_succ", '-s', action='store_true', help="Whether to use success stats")

args = parser.parse_args()

np.set_printoptions(formatter={'float': lambda x: f'{x:.5f}'})
demo_data = zarr.open(args.demo_path, mode="r")

obj_poses = os.path.join(os.path.dirname(args.demo_path), "poses.json")
obj_poses_new = f"{args.demo_path}_poses.json"
if os.path.exists(obj_poses):
    poses = json.load(open(obj_poses, "r"))
elif os.path.exists(obj_poses_new):
    poses = json.load(open(obj_poses_new, "r"))
else:
    poses = None

env = gym.make(
    args.env_name,
    obs_mode="pointcloud",
    control_mode="pd_ee_pose",
    render_mode="human" if not args.stats_succ else "rgb_array",
    reward_mode="none",
    enable_shadow=False,
    object_id=args.object_id,
)
print(f"robot config {env.agent.controllers}", "green")
env=Maniskill2DP3Wrapper(
    env=PointCloudDownSampleWrapper(
            env=env,
            num_points=1024,
            crop_method="crop",
            downsample_method="farthest",
            noise_level=0,
        ),
    use_point_rgb=False,
    agent_mode="ee_gripper",
)

seed = 4242

if poses is None:
    env.reset(seed=seed)
else:
    first_pose = poses[0]['pose']
    env.reset(seed=seed, options={
        "obj_pose": first_pose,
        "obj_pose_left": first_pose,
    })

episode_i = 0
num_of_succ = 0
cur_success = False
for i in tqdm(range(len(demo_data["data/action"]))):
    action = demo_data["data/action"][i]
    
    obs, reward, terminated, truncated, info = env.step(action=action)
    print(f"Step {i}")
    print(f"Action: {action}")

    if i % 2 == 0:
        print(f"States: {demo_data['data/state'][i]}")
        print(f"Obs (agent qpos): {obs['agent_pos']}")

    if args.stats_succ:
        if info["success"]:
            cur_success = True
    else:
        env.render_human()
    # input()
    if i == demo_data["meta/episode_ends"][episode_i]:
        episode_i += 1
        if args.stats_succ and cur_success:
            num_of_succ += 1
            cur_success = False
            print(f"Episode {episode_i} success")
        seed += 1

        if poses is None:
            env.reset(seed=seed)
        else:
            env.reset(seed=seed, options={
                "obj_pose": poses[episode_i]['pose'],
                "obj_pose_left": poses[episode_i]['pose'],
            })
        print("Episode ends")
        input("Press enter to continue...")

print(f"Total number of episodes: {episode_i}")
if args.stats_succ:
    print(f"Total number of success: {num_of_succ}")
    print(f"Success rate: {num_of_succ / episode_i:.2f}")