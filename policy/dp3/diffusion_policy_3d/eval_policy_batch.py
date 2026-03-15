import os
import json, csv
import hydra
import torch
import dill
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
from termcolor import cprint
import shutil
import time
import threading
import torchvision
from hydra.core.hydra_config import HydraConfig
from diffusion_policy_3d.policy.dp3 import DP3
from diffusion_policy_3d.dataset.base_dataset import BaseDataset
from diffusion_policy_3d.env_runner.base_runner import BaseRunner
from diffusion_policy_3d.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy_3d.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy_3d.model.diffusion.ema_model import EMAModel
from diffusion_policy_3d.model.common.lr_scheduler import get_scheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)

class EvalDP3Workspace:
    include_keys = ['global_step', 'epoch']
    exclude_keys = tuple()

    def __init__(self, cfg):
        self.cfg = cfg
        self._output_dir = None
        self._saving_thread = None
        
        # configure model
        self.model: DP3 = hydra.utils.instantiate(cfg.policy)

        # configure training state
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())
        
        self.ema_model: DP3 = None
        if cfg.training.use_ema:
            try:
                self.ema_model = copy.deepcopy(self.model)
            except: # minkowski engine could not be copied. recreate it
                self.ema_model = hydra.utils.instantiate(cfg.policy)
        # configure training state
        self.global_step = 0
        self.epoch = 0

    def eval(self, seed=0, object_id=0, vis=False, num_episodes=5, local_config=None, result_dir=None, n_gpus=1, n_cpu_per_gpu=1):
        # load the latest checkpoint
        
        cfg = copy.deepcopy(self.cfg)
        OmegaConf.set_struct(cfg, False)
        
        if local_config is not None:
            local_cfg = OmegaConf.load(local_config)
            # cfg = OmegaConf.merge(cfg, local_cfg)
            cfg.task.env_runner = local_cfg.env_runner

        cfg.task.env_runner.log_wandb = False # Do not log eval result to wandb
        cfg.task.env_runner.object_id = object_id # eval on another object
        cfg.task.env_runner.object_test_list = None
        cfg.task.env_runner.vis = vis
        cfg.task.env_runner.eval_episodes=num_episodes
        
        # configure env
        env_runner: BaseRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self._output_dir)
        assert isinstance(env_runner, BaseRunner)
        policy = self.model
        if cfg.training.use_ema:
            policy = self.ema_model
        policy.eval()
        policy.cuda()
        cprint(cfg, 'blue')
        # for name, module in policy.named_modules():
            # cprint(f"Module: {name}", 'blue')

        if n_gpus == 1 and n_cpu_per_gpu == 1:
            runner_log = env_runner.run(policy, seed, noise=False)
        else:
            runner_log = env_runner.eval(policy, n_gpu=n_gpus, n_cpu_per_gpu=n_cpu_per_gpu)
        
      
        cprint(f"---------------- Eval Results --------------", 'magenta')
        for key, value in runner_log.items():
            if isinstance(value, float):
                cprint(f"{key}: {value:.4f}", 'magenta')
        # torchvision.io.write_video("eval.mp4", torch.tensor(runner_log['sim_video_eval'].transpose(0, 2, 3, 1), dtype=torch.uint8), fps=30)
        # for idx, video in enumerate(env_runner.eval_videos):
        #     torchvision.io.write_video(f"eval_{idx}.mp4", torch.tensor(video.transpose(0, 2, 3, 1), dtype=torch.uint8), fps=30)
        # timestamp = time.strftime('%m%d%H%M')
        # os.makedirs(f"test_video/{timestamp}", exist_ok=True)
        # for idx in range(len(runner_log.keys())):
        #     video = runner_log.get(f'sim_video_eval_{idx}', None)
        #     if video is None:
        #         print(f"Video {idx} not found in eval log, skipping...")
        #         continue
        #     torchvision.io.write_video(f"test_video/{timestamp}/eval_{idx}.mp4", torch.tensor(video.transpose(0, 2, 3, 1), dtype=torch.uint8), fps=30)
        # cprint(f"--------------------------------------------", 'magenta')

        if result_dir is not None:
            os.makedirs(result_dir, exist_ok=True)
            csv_path = os.path.join(result_dir, "success_rates.csv")
            json_path = os.path.join(result_dir, "success_rates.jsonl")

            def is_success_rate_key(k: str) -> bool:
                lk = k.lower()
                return (("success" in lk) and ("rate" in lk)) or ("goal_achieved" in lk)

            success_items = {k: v for k, v in runner_log.items()
                             if isinstance(v, (int, float)) and is_success_rate_key(k)}

            meta = {
                "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
                "object_id": int(object_id),
                "num_episodes": int(num_episodes),
                "seed": int(seed),
            }

            new_file = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(["timestamp","object_id","num_episodes","seed","metric","value", "metric","value"])
                writer.writerow([meta["timestamp"], meta["object_id"], meta["num_episodes"], meta["seed"], "mean_success_rates", float(success_items.get("mean_success_rates", -1.0)), "mean_n_goal_achieved", float(success_items.get("mean_n_goal_achieved", -1.0))])

            with open(json_path, "a") as f:
                rec = {"meta": meta, "metrics": success_items}
                f.write(json.dumps(rec) + "\n")

        
    # @property
    # def output_dir(self):
    #     output_dir = self._output_dir
    #     if output_dir is None:
    #         output_dir = HydraConfig.get().runtime.output_dir
    #     return output_dir
    


    # @property
    # def output_dir(self):
    #     output_dir = self._output_dir
    #     if output_dir is None:
    #         output_dir = HydraConfig.get().runtime.output_dir
    #     return output_dir
    

    def save_checkpoint(self, path=None, tag='latest', 
            exclude_keys=None,
            include_keys=None,
            use_thread=False):
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        else:
            path = pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ('_output_dir',)

        path.parent.mkdir(parents=False, exist_ok=True)
        payload = {
            'cfg': self.cfg,
            'state_dicts': dict(),
            'pickles': dict()
        } 

        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict') and hasattr(value, 'load_state_dict'):
                # modules, optimizers and samplers etc
                if key not in exclude_keys:
                    if use_thread:
                        payload['state_dicts'][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload['state_dicts'][key] = value.state_dict()
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)
        if use_thread:
            self._saving_thread = threading.Thread(
                target=lambda : torch.save(payload, path.open('wb'), pickle_module=dill))
            self._saving_thread.start()
        else:
            torch.save(payload, path.open('wb'), pickle_module=dill)
        
        del payload
        torch.cuda.empty_cache()
        return str(path.absolute())
    
    def get_checkpoint_path(self, tag='latest'):
        if tag=='latest':
            return pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        elif tag=='best': 
            # the checkpoints are saved as format: epoch={}-test_mean_score={}.ckpt
            # find the best checkpoint
            checkpoint_dir = pathlib.Path(self.output_dir).joinpath('checkpoints')
            all_checkpoints = os.listdir(checkpoint_dir)
            best_ckpt = None
            best_score = -1e10
            for ckpt in all_checkpoints:
                if 'latest' in ckpt:
                    continue
                score = float(ckpt.split('test_mean_score=')[1].split('.ckpt')[0])
                if score > best_score:
                    best_ckpt = ckpt
                    best_score = score
            return pathlib.Path(self.output_dir).joinpath('checkpoints', best_ckpt)
        else:
            raise NotImplementedError(f"tag {tag} not implemented")
        
    @classmethod
    def get_best_checkpoint_path(cls, checkpoint_dir):
        all_checkpoints = os.listdir(checkpoint_dir)
        best_ckpt = None
        best_score = -1e10
        for ckpt in all_checkpoints:
            if 'latest' in ckpt:
                continue
            score = float(ckpt.split('test_mean_score=')[1].split('.ckpt')[0])
            if score > best_score:
                best_ckpt = ckpt
                best_score = score
        ckpt_path = pathlib.Path(checkpoint_dir).joinpath(best_ckpt)
        print(f"Loading Best Checkpoint: {ckpt_path}, score: {best_score}")
        return ckpt_path

    @classmethod
    def get_latest_checkpoint_dir(cls, path):
        try:
            if not os.path.exists(path):
                print(f"错误：路径 '{path}' 不存在")
                return None
            
            if not os.path.isdir(path):
                print(f"错误：'{path}' 不是一个目录")
                return None
            
            # 获取第一层所有文件夹（排除文件）
            folders = [f for f in os.listdir(path) 
                    if os.path.isdir(os.path.join(path, f))]
            
            if not folders:
                print(f"路径 '{path}' 下没有文件夹")
                return None
            
            # 按字典序排序并获取最后一个文件夹
            folders.sort()
            last_folder = folders[-1]
            first_level_path = os.path.join(path, last_folder)
            
            # 进入该文件夹，继续寻找最后一层的最后一个文件夹
            sub_folders = [f for f in os.listdir(first_level_path) 
                        if os.path.isdir(os.path.join(first_level_path, f))]
            
            if not sub_folders:
                print(f"文件夹 '{first_level_path}' 下没有子文件夹")
                return first_level_path
            
            # 按字典序排序并获取最后一个文件夹
            sub_folders.sort()
            
            # 从最后一个开始反响找，找到最后一个含有checkpoints的文件夹
            for sub_folder in reversed(sub_folders):
                if 'checkpoints' in os.listdir(os.path.join(first_level_path, sub_folder)):
                    last_sub_folder = sub_folder
                    final_path = os.path.join(first_level_path, last_sub_folder)
                    return final_path
            # last_sub_folder = sub_folders[-1]
            # final_path = os.path.join(first_level_path, last_sub_folder)
            
            # return final_path
            
        except PermissionError:
            print(f"错误：没有权限访问路径 '{path}'")
            return None
        except Exception as e:
            print(f"发生未知错误: {e}")
            return None
            

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload['pickles'].keys()

        for key, value in payload['state_dicts'].items():
            if key not in exclude_keys:
                self.__dict__[key].load_state_dict(value, **kwargs)
        for key in include_keys:
            if key in payload['pickles']:
                self.__dict__[key] = dill.loads(payload['pickles'][key])
    
    def load_checkpoint(self, path=None, tag='latest',
            exclude_keys=None, 
            include_keys=None, 
            **kwargs):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        payload = torch.load(path.open('rb'), pickle_module=dill, map_location='cpu')
        self.load_payload(payload, 
            exclude_keys=exclude_keys, 
            include_keys=include_keys)
        return payload
    
    @classmethod
    def create_from_checkpoint(cls, path, 
            exclude_keys=None, 
            include_keys=None,
            **kwargs):
        payload = torch.load(open(path, 'rb'), pickle_module=dill)
        instance = cls(payload['cfg'])
        instance.load_payload(
            payload=payload, 
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs)
        return instance

    def save_snapshot(self, tag='latest'):
        """
        Quick loading and saving for reserach, saves full state of the workspace.

        However, loading a snapshot assumes the code stays exactly the same.
        Use save_checkpoint for long-term storage.
        """
        path = pathlib.Path(self.output_dir).joinpath('snapshots', f'{tag}.pkl')
        path.parent.mkdir(parents=False, exist_ok=True)
        torch.save(self, path.open('wb'), pickle_module=dill)
        return str(path.absolute())
    
    @classmethod
    def create_from_snapshot(cls, path):
        return torch.load(open(path, 'rb'), pickle_module=dill)


def _copy_to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to('cpu')
    elif isinstance(x, dict):
        result = dict()
        for k, v in x.items():
            result[k] = _copy_to_cpu(v)
        return result
    elif isinstance(x, list):
        return [_copy_to_cpu(k) for k in x]
    else:
        return copy.deepcopy(x)   


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--checkpoint", type=str, default=None)
    parser.add_argument("--ckpt_dir", type=str, default="data/outputs")
    parser.add_argument("-o", "--object_id", type=int, default=0)
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("--num_episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--local_env_config", type=str, default=None)
    parser.add_argument("--start_id", type=int, default=None)
    parser.add_argument("--end_id", type=int, default=None)
    parser.add_argument("--object_ids", type=str, default=None, help="逗号分隔，如 0,1,2")
    parser.add_argument("--result_dir", type=str, default=None)
    parser.add_argument("--n_gpus", type=int, default=1)
    parser.add_argument("--n_cpu_per_gpu", type=int, default=1)
    args = parser.parse_args()

    object_id_list = []
    if args.start_id is not None and args.end_id is not None:
        if args.end_id < args.start_id:
            raise SystemExit("--end_id 不能小于 --start_id")
        object_id_list = list(range(args.start_id, args.end_id + 1))
    elif args.object_ids:
        object_id_list = [int(x) for x in args.object_ids.split(",") if x.strip() != ""]
    elif args.object_id is not None:
        object_id_list = [args.object_id]
    else:
        raise SystemExit("请提供 -o/--object_id（单个）或 --start_id/--end_id（范围）或 --object_ids（列表）之一")


    for oid in object_id_list:
        cprint(f"===== EVAL object_id={oid} =====", "cyan")
        if args.checkpoint is None and args.ckpt_dir is None:
            checkpoint_dir = EvalDP3Workspace.get_latest_checkpoint_dir("data/outputs")
            checkpoint_dir = os.path.join(checkpoint_dir, "checkpoints")
            checkpoint_path = EvalDP3Workspace.get_best_checkpoint_path(checkpoint_dir)
        elif args.checkpoint is None and args.ckpt_dir is not None:
            checkpoint_dir = os.path.join(args.ckpt_dir, "checkpoints")
            checkpoint_path = EvalDP3Workspace.get_best_checkpoint_path(checkpoint_dir)
        else:
            checkpoint_path = args.checkpoint
        workspace = EvalDP3Workspace.create_from_checkpoint(checkpoint_path)
        workspace.eval(
            seed=args.seed if args.seed is not None else oid,
            object_id=oid,
            vis=args.vis,
            num_episodes=args.num_episodes,
            local_config=args.local_env_config,
            result_dir=args.result_dir,
            n_gpus=args.n_gpus,
            n_cpu_per_gpu=args.n_cpu_per_gpu
        )

if __name__ == "__main__":
    main()