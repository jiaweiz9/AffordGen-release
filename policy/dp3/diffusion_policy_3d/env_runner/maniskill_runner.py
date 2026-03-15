from typing import List

import wandb
import numpy as np
import torch
import tqdm
import gymnasium as gym
from mani_skill.envs.sapien_env import BaseEnv
from termcolor import cprint
import multiprocessing as mp
import concurrent.futures
from itertools import product

from simulation.envs.wrappers.maniskill_wrapper import Maniskill2DP3Wrapper
from simulation.envs.wrappers.pointcloud_wrapper import PointCloudDownSampleWrapper
from diffusion_policy_3d.gym_util.dp_wrapper import MultiStepWrapper, SimpleVideoRecordingWrapper
from diffusion_policy_3d.policy.base_policy import BasePolicy
from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.env_runner.base_runner import BaseRunner
import diffusion_policy_3d.common.logger_util as logger_util

class ManiskillRunner(BaseRunner):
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
                 object_id=0,
                 object_test_list:List[int]=[],
                 log_wandb=False,
                 grid=False,
                 crop_method='crop',
                 downsample_method='farthest',
                 noise_level=0.0,
                 agent_mode='ee_gripper',
                 use_point_rgb=False,
                 num_points=1024,
                 vis=False
                 ):
        super().__init__(output_dir)
        self.task_name = task_name
        self.object_id = object_id
        self.object_test_list = object_test_list
        self.num_points = num_points
        self.crop_method = crop_method
        self.downsample_method = downsample_method
        self.noise_level = noise_level
        self.agent_mode = agent_mode
        self.use_point_rgb = use_point_rgb
        self.steps_per_render = max(10 // fps, 1)
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps

        self.vis = vis
       
        self.eval_episodes = eval_episodes
        # self.env = env_fn()

        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.tqdm_interval_sec = tqdm_interval_sec
        self.log_wandb = log_wandb
        self.grid = grid

        self.logger_util_test = logger_util.LargestKRecorder(K=3)
        self.logger_util_test10 = logger_util.LargestKRecorder(K=5)
        self.eval_videos = []
    
    def env_fn(self, device_id=None):

        if device_id is None:
            sim_backend = "auto"
            render_backend = "gpu"
        else:
            assert isinstance(device_id, int)
            sim_backend = "physx_cuda:{}".format(device_id)
            render_backend = "sapien_cuda:{}".format(device_id)

        env: BaseEnv = gym.make(
            self.task_name,
            obs_mode="pointcloud",
            control_mode="pd_ee_pose",
            render_mode="rgb_array",
            object_id=self.object_id,
            sim_backend=sim_backend,
            render_backend=render_backend
        )
        return MultiStepWrapper(
                SimpleVideoRecordingWrapper(
                    env=Maniskill2DP3Wrapper(
                        env=PointCloudDownSampleWrapper(
                            env=env,
                            num_points=self.num_points,
                            crop_method=self.crop_method,
                            downsample_method=self.downsample_method,
                            noise_level=self.noise_level,
                        ),
                        use_point_rgb=self.use_point_rgb,
                        agent_mode=self.agent_mode,
                    ),
                steps_per_render= self.steps_per_render,
                ),
                n_obs_steps=self.n_obs_steps,
                n_action_steps=self.n_action_steps,
                max_episode_steps=self.max_steps,
                reward_agg_method='sum',
            )

    def run(self, policy: BasePolicy, seed=0, noise=False, eval_video=False):
        device = policy.device
        dtype = policy.dtype
        env = self.env_fn()

        all_goal_achieved = []
        all_success_rates = []
        seed = seed
        if not self.object_test_list:
            self.object_test_list = [self.object_id]


        for object_id in self.object_test_list:
            env.reset(
                options={
                    "reconfigure": True,
                    "object_id": object_id
                }
            )
            for episode_idx in tqdm.tqdm(range(self.eval_episodes), desc=f"Eval in Maniskill {self.task_name} Pointcloud Env",
                                        leave=False, mininterval=self.tqdm_interval_sec):
                    
                # start rollout
                obs, info = env.reset(
                    seed=seed, 
                    options=dict(
                        grid=self.grid,
                        noise=noise,
                    )
                )
                if self.vis:
                    env.render_human()

                policy.reset()

                done = False
                num_goal_achieved = 0
                actual_step_count = 0

                while not done:
                    # create obs dict
                    np_obs_dict = dict(obs)
                    # device transfer
                    obs_dict = dict_apply(np_obs_dict,
                                        lambda x: torch.from_numpy(x).to(
                                            device=device))

                    # run policy
                    with torch.no_grad():
                        obs_dict_input = {}  # flush unused keys
                        obs_dict_input['point_cloud'] = obs_dict['point_cloud'].unsqueeze(0)
                        obs_dict_input['agent_pos'] = obs_dict['agent_pos'].unsqueeze(0)
                        action_dict = policy.predict_action(obs_dict_input)
                        

                    # device_transfer
                    np_action_dict = dict_apply(action_dict,
                                                lambda x: x.detach().to('cpu').numpy())

                    # action = np_action_dict['action'].squeeze(0)
                    action = np_action_dict['action_pred'].squeeze(0)
                    # cprint(obs_dict_input['agent_pos'], "yellow")
                    # cprint(action, "red")
                    # step env
                    obs, reward, terminated, truncated, info = env.step(action, vis=self.vis)
                    # if self.vis:
                    #     env.render_human()
                    # all_goal_achieved.append(info['goal_achieved']


                    done = np.all(terminated) or np.all(truncated)

                    if done:
                        if self.task_name == "shoe":
                            num_goal_achieved += info['left_success'][0]
                            num_goal_achieved += info['right_success'][0]
                        else:
                            num_goal_achieved += info['success'][0]

                    actual_step_count += len(action)

                cprint(f"Eval episode {episode_idx} finished, actual step count: {actual_step_count}, success: {info['success'][-1]}, goal achieved: {num_goal_achieved}", 'yellow')

                self.eval_videos.append(env.env.get_video())
                all_success_rates.append(info['success'][-1])
                all_goal_achieved.append(num_goal_achieved)
                seed += 1

        # log
        log_data = dict()

        log_data['mean_n_goal_achieved'] = np.mean(all_goal_achieved)
        log_data['mean_success_rates'] = np.mean(all_success_rates)

        log_data['test_mean_score'] = np.mean(all_success_rates)

        cprint(f"test_mean_score: {np.mean(all_success_rates)}", 'green')
        cprint(f"test_mean_n_goal_achieved: {np.mean(all_goal_achieved)}", 'green')

        self.logger_util_test.record(np.mean(all_success_rates))
        self.logger_util_test10.record(np.mean(all_success_rates))
        log_data['SR_test_L3'] = self.logger_util_test.average_of_largest_K()
        log_data['SR_test_L5'] = self.logger_util_test10.average_of_largest_K()

        if not self.vis:
            # videos = env.env.get_video()
            for i, videos in enumerate(self.eval_videos):
                
                if len(videos.shape) == 5:
                    videos = videos[:, 0]  # select first frame
            
                if self.log_wandb:
                    videos_wandb = wandb.Video(videos, fps=self.fps, format="mp4")
                    log_data[f'sim_video_eval_{i}'] = videos_wandb

        # clear out video buffer
        self.eval_videos = []
        _, _ = env.reset()
        env.close()
        # clear memory
        videos = None
        del env

        return log_data


    def eval_env_worker(self, policy: BasePolicy, gpu_id, cpu_id, eval_idx_this_worker, seed=0, noise=False):
        device = f"cuda:{gpu_id}"
        policy.to(device)

        env = self.env_fn(gpu_id)
        cprint(f"Start evaluating {len(eval_idx_this_worker)} episodes on gpu_id:{gpu_id}, cpu_id:{cpu_id}", 'blue')

        all_goal_achieved_this_worker = []
        all_success_this_worker = []
        seed = seed

        for episode_idx in tqdm.tqdm(range(len(eval_idx_this_worker)), desc=f"Eval in Maniskill {self.task_name} Pointcloud Env on gpu_id:{gpu_id}, cpu_id:{cpu_id}",
                                     leave=False, mininterval=self.tqdm_interval_sec):
            obs, info = env.reset(
                seed=seed, 
                options=dict(
                    noise=noise,
                )
            )
            policy.reset()

            done = False
            num_goal_achieved = 0
            actual_step_count = 0
            left_goal_achieved = 0
            right_goal_achieved = 0

            while not done:
                # create obs dict
                np_obs_dict = dict(obs)
                # device transfer
                obs_dict = dict_apply(np_obs_dict,
                                      lambda x: torch.from_numpy(x).to(
                                          device=device))

                # run policy
                with torch.no_grad():
                    obs_dict_input = {}  # flush unused keys
                    obs_dict_input['point_cloud'] = obs_dict['point_cloud'].unsqueeze(0)
                    obs_dict_input['agent_pos'] = obs_dict['agent_pos'].unsqueeze(0)
                    action_dict = policy.predict_action(obs_dict_input)

                # device_transfer
                # np_action_dict = dict_apply(action_dict,
                #                             lambda x: x.detach().to('cpu').numpy())

                action = action_dict['action_pred'].squeeze(0)
                # cprint(action[0], "red")
                # step env
                obs, reward, terminated, truncated, info = env.step(action)

                num_goal_achieved += np.sum(info['success'])
                if self.task_name == "shoe":
                    left_goal_achieved += np.sum(info['left_success'])
                    right_goal_achieved += np.sum(info['right_success'])

                done = np.all(terminated) or np.all(truncated)
                actual_step_count += len(action)
            
            # if eval:
            self.eval_videos.append(env.env.get_video())
            all_success_this_worker.append(info['success'][-1])
            all_goal_achieved_this_worker.append(num_goal_achieved)
            seed += 1
        
        env.close()

        return all_success_this_worker, all_goal_achieved_this_worker


    def eval(self, policy: torch.nn.Module, n_gpu=1, n_cpu_per_gpu=2):
        cprint(f"Start evaluating {self.eval_episodes} episodes on {n_gpu} GPUs and {n_gpu * n_cpu_per_gpu} CPUs ...", "light_blue")

        eval_idx_per_worker = {}
        eval_start_seed_per_worker = {}
        for gpu_id, cpu_id in product(range(n_gpu), range(n_cpu_per_gpu)):
            eval_idx_per_worker[(gpu_id, cpu_id)] = []
            eval_start_seed_per_worker[(gpu_id, cpu_id)] = gpu_id * 1000 + cpu_id * 100
        
        for i in range(self.eval_episodes):
            gpu_id = i % n_gpu
            cpu_id = (i // n_gpu) % n_cpu_per_gpu
            eval_idx_per_worker[(gpu_id, cpu_id)].append(i)
        
        mt = mp.get_context('spawn')
        mt.set_executable("py-with-glibc235")
        

        with concurrent.futures.ProcessPoolExecutor(n_gpu * n_cpu_per_gpu, mp_context=mt) as executor:
            futures = [executor.submit(self.eval_env_worker, policy, gpu_id, cpu_id, eval_idx_per_worker[(gpu_id, cpu_id)], eval_start_seed_per_worker[(gpu_id, cpu_id)], False)
                        for gpu_id, cpu_id in product(range(n_gpu), range(n_cpu_per_gpu))]
            mp_results = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        all_successes = []
        all_eval_results = []
        for successes_this_worker, results_this_worker in mp_results:
            all_successes.extend(successes_this_worker)
            all_eval_results.extend(results_this_worker)

        total_mean_success_rate = np.around(np.mean(all_successes), 3)

        log_data = dict()
        log_data['mean_success_rates'] = total_mean_success_rate

        return log_data