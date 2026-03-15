from typing import List
import os

import numpy as np
import time
import torch
import tqdm
import zarr
import gymnasium as gym
from termcolor import cprint

from diffusion_policy_3d.gym_util.dp_wrapper import MultiStepWrapper
from diffusion_policy_3d.policy.base_policy import BasePolicy
from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.env_runner.base_runner import BaseRunner
import diffusion_policy_3d.common.logger_util as logger_util

from real_franka.franka_env import PandaGripperEnv
from affordaug3d.common.pcd_traj_vis import run_pcd_vis_window

np.set_printoptions(precision=4, suppress=True, floatmode='fixed')

class PandaRunner(BaseRunner):
    def __init__(self,
                 output_dir,
                 eval_episodes=20,
                 max_steps=200,
                 n_obs_steps=8,
                 n_action_steps=8,
                 fps=10,
                 crf=22,
                 tqdm_interval_sec=5.0,
                 task_name=None,
                 grid=False,
                 use_point_rgb=False,
                 num_points=2048,
                 ):
        super().__init__(output_dir)
        self.task_name = task_name

        steps_per_render = max(10 // fps, 1)

        def env_fn():
            env = PandaGripperEnv()
            return MultiStepWrapper(
                   env,
                   n_obs_steps=n_obs_steps,
                   n_action_steps=n_action_steps,
                   max_episode_steps=max_steps,
                   reward_agg_method='sum',
               )
        self.eval_episodes = eval_episodes
        self.env = env_fn()

        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.tqdm_interval_sec = tqdm_interval_sec
        self.grid = grid

        self.logger_util_test = logger_util.LargestKRecorder(K=3)
        self.logger_util_test10 = logger_util.LargestKRecorder(K=5)
        self.eval_videos = []

    def run(self, policy: BasePolicy, seed=0, noise=False, eval_video=False):
        device = policy.device
        dtype = policy.dtype
        env = self.env

        seed = seed
        
        for episode_idx in tqdm.tqdm(range(self.eval_episodes), desc=f"Eval in Real {self.task_name} Pointcloud Env",
                                     leave=False, mininterval=self.tqdm_interval_sec):
                
            # start rollout
            obs, info = env.reset()
            policy.reset()

            done = False
            actual_step_count = 0
            # episode_pcd = []
            while not done:
                # create obs dict
                np_obs_dict = dict(obs)
                # for key, value in np_obs_dict.items():
                    # print(f"Key: {key}, Value: {value.shape}, Dtype: {value.dtype}")

                # device transfer
                obs_dict = dict_apply(np_obs_dict,
                                      lambda x: torch.from_numpy(x).to(
                                          device=device))

                # run policy
                with torch.no_grad():
                    obs_dict_input = {}  # flush unused keys
                    obs_dict_input['point_cloud'] = obs_dict['point_cloud'].unsqueeze(0)
                    obs_dict_input['agent_pos'] = obs_dict['agent_pos'].unsqueeze(0)

                    cprint(f"Current state: {obs_dict_input['agent_pos'].squeeze(0).cpu().numpy()}", "green")

                    action_dict = policy.predict_action(obs_dict_input)

                    # episode_pcd.append(obs_dict_input['point_cloud'].squeeze(0).cpu().numpy())
                    

                # device_transfer
                np_action_dict = dict_apply(action_dict,
                                            lambda x: x.detach().to('cpu').numpy())

                action = np_action_dict['action_pred'].squeeze(0)
                cprint(action, "red")
                # step env
                obs, reward, terminated, truncated, info = env.step(action)
                actual_step_count += 1
                if terminated or truncated:
                    done = True

            cprint(f"Eval episode {episode_idx} finished, actual step count: {actual_step_count}", 'yellow')

            # episode_pcd = np.concatenate(episode_pcd, axis=0)
            # run_pcd_vis_window(episode_pcd)

            seed += 1

        # log
        log_data = dict()
        # self.save_episodes(save_root=f"results/eval_real_saving_{time.strftime('%m%d%H%M')}", pointcloud=episode_pcd)

        # log_data['mean_n_goal_achieved'] = np.mean(all_goal_achieved)
        # log_data['mean_success_rates'] = np.mean(all_success_rates)

        # log_data['test_mean_score'] = np.mean(all_success_rates)

        # cprint(f"test_mean_score: {np.mean(all_success_rates)}", 'green')

        # self.logger_util_test.record(np.mean(all_success_rates))
        # self.logger_util_test10.record(np.mean(all_success_rates))
        # log_data['SR_test_L3'] = self.logger_util_test.average_of_largest_K()
        # log_data['SR_test_L5'] = self.logger_util_test10.average_of_largest_K()


        _, _ = env.reset()
        # clear memory
        del env

        return log_data

    def stop(self):
        self.env: PandaGripperEnv
        self.env.stop()
        return self.env.get_full_obs()
    

    def mug_ending(self):
        self.env: PandaGripperEnv
        actions = zarr.open("real_demo/mug/mug_endding/demo_single_episode_11181932.zarr")['data/action'][:] 
        ending = actions[20:]
        ending[:, 2] += 0.025 # lift up a bit
        # for action in ending:
        cprint("Executing mug ending sequence...", "magenta")

        # interpolate actions
        current_state = self.env.get_robot_state()
        def interpolate_actions(start, end, steps=3):
            interpolated = []
            start_pos = start[:3]
            end_pos = end[:3]
            for i in range(1, steps + 1):
                alpha = i / steps
                interp_action = (1 - alpha) * start_pos + alpha * end_pos
                interpolated.append(interp_action)
            interpolated = np.array(interpolated)
            interpolated_pose = np.concatenate([interpolated, np.tile(end[3:], (steps, 1))], axis=-1)
            return interpolated_pose
        interpolate_states = interpolate_actions(current_state, ending[0])
        interpolate_states[:, -1] = -1.0  # keep gripper closed during interpolation

        obsp, rewp, trunp, termp, infop = self.env.step(interpolate_states)

        obs, rew, trun, term, info = self.env.step(ending)
    
    def teapot_ending(self):
        self.env: PandaGripperEnv
        actions = zarr.open("real_demo/teapot/teapot_ending/demo_single_episode_11201439.zarr")['data/action'][:] 
        ending = actions[47:]
        ending[:, 2] += 0.025 # lift up a bit
        # for action in ending:
        cprint("Executing teapot ending sequence...", "magenta")

        # interpolate actions
        current_state = self.env.get_robot_state()
        def interpolate_actions(start, end, steps=3):
            interpolated = []
            start_pos = start[:6]
            end_pos = end[:6]
            for i in range(1, steps + 1):
                alpha = i / steps
                interp_action = (1 - alpha) * start_pos + alpha * end_pos
                interpolated.append(interp_action)
            interpolated = np.array(interpolated)
            interpolated_pose = np.concatenate([interpolated, np.tile(end[6:], (steps, 1))], axis=-1)
            return interpolated_pose
        interpolate_states = interpolate_actions(current_state, ending[0])
        interpolate_states[:, -1] = -1.0  # keep gripper closed during interpolation

        obsp, rewp, trunp, termp, infop = self.env.step(interpolate_states)

        obs, rew, trun, term, info = self.env.step(ending)
    
    def knife_ending(self):
        self.env: PandaGripperEnv
        actions = zarr.open("real_demo/knife/knife_ending/demo_single_episode_11201518.zarr")['data/action'][:] 
        ending = actions[65:]
        # ending[:, 2] += 0.025 # lift up a bit
        # for action in ending:
        cprint("Executing knife ending sequence...", "magenta")

        # interpolate actions
        current_state = self.env.get_robot_state()
        def interpolate_actions(start, end, steps=3):
            interpolated = []
            start_pos = start[:6]
            end_pos = end[:6]
            for i in range(1, steps + 1):
                alpha = i / steps
                interp_action = (1 - alpha) * start_pos + alpha * end_pos
                interpolated.append(interp_action)
            interpolated = np.array(interpolated)
            interpolated_pose = np.concatenate([interpolated, np.tile(end[6:], (steps, 1))], axis=-1)
            return interpolated_pose
        interpolate_states = interpolate_actions(current_state, ending[0])
        interpolate_states[:, -1] = -1.0  # keep gripper closed during interpolation

        obsp, rewp, trunp, termp, infop = self.env.step(interpolate_states)

        obs, rew, trun, term, info = self.env.step(ending)
    
    def shoe_ending(self):

        # interpolate actions
        current_state = self.env.get_robot_state()

        # release and lift up
        release_action = current_state.copy()
        release_action[-1] = 1.0  # open gripper

        lift_action = current_state.copy()
        lift_action[-1] = 1.0  # keep gripper open
        lift_actions = [release_action, release_action]
        for i in range(1, 4):
            lift_action_i = lift_action.copy()
            lift_action_i[2] += 0.02 * i  # lift up
            lift_action_i[1] -= 0.003 * i  # move back slightly
            lift_actions.append(lift_action_i)

        lift_actions = np.array(lift_actions)

        obsp, rewp, trunp, termp, infop = self.env.step(lift_actions)


    def save_episodes(self, save_root, pointcloud):
        os.makedirs(save_root, exist_ok=True)
        cprint(f"Saving data to {save_root}", "green")
        save_dir = os.path.join(save_root, "demo.zarr")
        
        zarr_root = zarr.group(save_dir)
        zarr_data = zarr_root.create_group('data')
        zarr_meta = zarr_root.create_group('meta')
        point_cloud_arrays = pointcloud
        episode_ends = []
        count = 0
        count += len(pointcloud)
        episode_ends.append(count)
        episode_ends_arrays = np.array(episode_ends)

        compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
        point_cloud_chunk_size = (100, point_cloud_arrays.shape[1], point_cloud_arrays.shape[2])
        zarr_data.create_dataset('point_cloud', data=point_cloud_arrays, chunks=point_cloud_chunk_size, dtype='float32', overwrite=True, compressor=compressor)
        zarr_meta.create_dataset('episode_ends', data=episode_ends_arrays, dtype='int64', overwrite=True, compressor=compressor)

        cprint(f'-'*50, 'cyan')
        # print shape
        cprint(f'point_cloud shape: {point_cloud_arrays.shape}, range: [{np.min(point_cloud_arrays)}, {np.max(point_cloud_arrays)}]', 'green')