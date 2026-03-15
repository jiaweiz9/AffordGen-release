# file: train_accelerate.py

import os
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
from torch.utils.tensorboard import SummaryWriter
from hydra.core.hydra_config import HydraConfig

from accelerate import Accelerator
from accelerate.utils import set_seed

from diffusion_policy_3d.policy.dp3 import DP3
from diffusion_policy_3d.dataset.base_dataset import BaseDataset
from diffusion_policy_3d.env_runner.base_runner import BaseRunner
from diffusion_policy_3d.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy_3d.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy_3d.model.diffusion.ema_model import EMAModel
from diffusion_policy_3d.model.common.lr_scheduler import get_scheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainDP3Workspace:
    include_keys = ['global_step', 'epoch']
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None

        self.accelerator = Accelerator(
            gradient_accumulation_steps=cfg.training.gradient_accumulate_every
        )
        
        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        set_seed(seed)

        # configure model
        self.model: DP3 = hydra.utils.instantiate(cfg.policy)

        self.ema_model: DP3 = None
        if cfg.training.use_ema:
            try:
                self.ema_model = copy.deepcopy(self.model)
            except: # minkowski engine could not be copied. recreate it
                self.ema_model = hydra.utils.instantiate(cfg.policy)

        # configure training state
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())

        # configure training state
        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        
        if cfg.training.debug:
            cfg.training.num_epochs = 100
            cfg.training.max_train_steps = 10
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 20
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1
            RUN_ROLLOUT = True
            RUN_CKPT = False
            verbose = True
        else:
            RUN_ROLLOUT = True
            RUN_CKPT = True
            verbose = False
        
        RUN_VALIDATION = True # reduce time cost

        # resume training
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                # MODIFICATION: Use accelerator.print for single-process logging
                self.accelerator.print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # configure dataset
        dataset: BaseDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs
            ) // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step-1
        )

        # configure ema
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                # MODIFICATION: EMA should wrap the original model, not the DDP-wrapped one.
                # We will handle the DDP wrapping later with accelerator.prepare
                model=self.ema_model
            )

        # configure env runner
        env_runner: BaseRunner = None
        # MODIFICATION: Only main process should handle environment and logging
        if self.accelerator.is_main_process:
            if cfg.task.get('env_runner', None) is not None:
                env_runner = hydra.utils.instantiate(
                    cfg.task.env_runner,
                    output_dir=self.output_dir
                )
                assert isinstance(env_runner, BaseRunner)
            
            cfg.logging.name = str(cfg.logging.name)
            cprint("-----------------------------", "yellow")
            cprint(f"[WandB] group: {cfg.logging.group}", "yellow")
            cprint(f"[WandB] name: {cfg.logging.name}", "yellow")
            cprint("-----------------------------", "yellow")
            
            os.makedirs(self.output_dir, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=self.output_dir)

        # configure checkpoint manager
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )
        
        self.model, self.optimizer, train_dataloader, val_dataloader, lr_scheduler = self.accelerator.prepare(
            self.model, self.optimizer, train_dataloader, val_dataloader, lr_scheduler
        )
        if self.ema_model is not None:
            self.ema_model = self.accelerator.prepare(self.ema_model)


        train_sampling_batch = None
        
        # training loop
        for local_epoch_idx in range(cfg.training.num_epochs):
            step_log = dict()
            train_losses = list()
            
            # MODIFICATION: Disable tqdm on non-main processes
            progress_bar = tqdm.tqdm(
                train_dataloader, 
                desc=f"Training epoch {self.epoch}", 
                disable=not self.accelerator.is_main_process,
                mininterval=cfg.training.tqdm_interval_sec
            )
            
            for batch_idx, batch in enumerate(progress_bar):
                # MODIFICATION: batch is automatically moved to the correct device. No need for dict_apply.
                if train_sampling_batch is None:
                    # Keep a copy on CPU for later use
                    train_sampling_batch = dict_apply(batch, lambda x: x.cpu())

                # MODIFICATION: Use accelerator's gradient accumulation context manager
                with self.accelerator.accumulate(self.model):
                    # compute loss
                    raw_loss, loss_dict = self.accelerator.unwrap_model(self.model).compute_loss(batch)
                    
                    # MODIFICATION: Use accelerator.backward()
                    self.accelerator.backward(raw_loss)
                    
                    # step optimizer
                    self.optimizer.step()
                    lr_scheduler.step()
                    self.optimizer.zero_grad()
                
                # update ema
                if cfg.training.use_ema:
                    # MODIFICATION: unwrap the model before EMA step
                    ema.step(self.accelerator.unwrap_model(self.model))
                
                # logging
                if self.accelerator.is_main_process:
                    raw_loss_cpu = raw_loss.item()
                    progress_bar.set_postfix(loss=raw_loss_cpu, refresh=False)
                    train_losses.append(raw_loss_cpu)
                    step_log = {
                        'train_loss': raw_loss_cpu,
                        'global_step': self.global_step,
                        'epoch': self.epoch,
                        'lr': lr_scheduler.get_last_lr()[0]
                    }
                    step_log.update(loss_dict)

                    is_last_batch = (batch_idx == (len(train_dataloader)-1))
                    if not is_last_batch:
                        # wandb_run.log(step_log, step=self.global_step)
                        # tb_writer.add_scalars('train', step_log, self.global_step)
                        for k, v in step_log.items():
                            tb_writer.add_scalar(f'train/{k}', v, self.global_step)

                # MODIFICATION: Wait for all processes to finish the step before moving on
                self.accelerator.wait_for_everyone()
                self.global_step += 1

                if (cfg.training.max_train_steps is not None) and batch_idx >= (cfg.training.max_train_steps - 1):
                    break
            
            # at the end of each epoch
            if self.accelerator.is_main_process:
                train_loss = np.mean(train_losses)
                step_log['train_loss'] = train_loss

                # ========= eval for this epoch (only on main process) ==========
                # MODIFICATION: Unwrap model for evaluation
                policy = self.accelerator.unwrap_model(self.model)
                if cfg.training.use_ema:
                    policy = self.accelerator.unwrap_model(self.ema_model)
                policy.eval()

                if ((self.epoch + 1) % cfg.training.rollout_every) == 0 and env_runner is not None:
                    seed = np.random.randint(0, 2025)
                    runner_log = env_runner.run(policy, seed, noise=False)
                    step_log.update(runner_log)

                # ... (validation logic remains similar, but should also be in is_main_process block) ...
                if ((self.epoch +1)  % cfg.training.val_every) == 0:
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(self.accelerator.device, non_blocking=True))
                                loss, loss_dict = self.accelerator.unwrap_model(policy).compute_loss(batch)
                                val_losses.append(loss)
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        if len(val_losses) > 0:
                            val_loss = torch.mean(torch.tensor(val_losses)).item()
                            # log epoch average validation loss
                            step_log['val_loss'] = val_loss
                
                # run diffusion sampling on a training batch
                if ((self.epoch +1) % cfg.training.sample_every) == 0:
                    with torch.no_grad():
                        # MODIFICATION: move sampling batch to the accelerator's device
                        eval_batch = dict_apply(train_sampling_batch, lambda x: x.to(self.accelerator.device, non_blocking=True))
                        obs_dict = eval_batch['obs']
                        gt_action = eval_batch['action']
                        
                        result = policy.predict_action(obs_dict)
                        pred_action = result['action_pred']
                        mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                        step_log['train_action_mse_error'] = mse.item()
                
                if env_runner is None:
                    step_log['test_mean_score'] = -val_loss

                # checkpointing
                if ((self.epoch + 1) % cfg.training.checkpoint_every) == 0 and cfg.checkpoint.save_ckpt:
                    metric_dict = {k.replace('/', '_'): v for k, v in step_log.items()}
                    
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    
                    topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path)
                
                # log of last step is combined with validation and rollout
                # wandb_run.log(step_log, step=self.global_step)
                # tb_writer.add_scalars('epoch', step_log, self.epoch)
                for k, v in step_log.items():
                    tb_writer.add_scalar(f'epoch/{k}', v, self.epoch)
                
                # Set policy back to train mode
                policy.train()

            # MODIFICATION: Synchronize all processes at epoch end
            self.accelerator.wait_for_everyone()
            self.epoch += 1

    def save_checkpoint(self, path=None, tag='latest', exclude_keys=None, include_keys=None):
        # MODIFICATION: Only the main process should save checkpoints.
        if not self.accelerator.is_main_process:
            return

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
                if key not in (exclude_keys or self.exclude_keys):
                    if isinstance(value, torch.nn.Module):
                        # 只 unwrap 模型
                        unwrapped = self.accelerator.unwrap_model(value)
                        payload['state_dicts'][key] = _copy_to_cpu(unwrapped.state_dict())
                    else:
                        # 优化器、scheduler 等直接保存
                        payload['state_dicts'][key] = _copy_to_cpu(value.state_dict())
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)
        
        torch.save(payload, path.open('wb'), pickle_module=dill)
        del payload
        torch.cuda.empty_cache()
        return str(path.absolute())

    # ... (the rest of the class, like load_checkpoint, can remain largely the same) ...
    # Make sure to keep the other methods: get_checkpoint_path, load_payload, load_checkpoint etc.
    # The provided code snippet has been truncated, so I'll add back the placeholders.
    
    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir

    def get_checkpoint_path(self, tag='latest'):
        # This method is fine as is
        if tag=='latest':
            return pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        # ... (rest of the logic) ...
        # find the best checkpoint
        checkpoint_dir = pathlib.Path(self.output_dir).joinpath('checkpoints')
        if not checkpoint_dir.exists():
            return None
        all_checkpoints = os.listdir(checkpoint_dir)
        best_ckpt = None
        best_score = -1e10
        for ckpt in all_checkpoints:
            if 'latest' in ckpt or not ckpt.endswith('.ckpt'):
                continue
            try:
                score = float(ckpt.split('test_mean_score=')[1].split('.ckpt')[0])
                if score > best_score:
                    best_ckpt = ckpt
                    best_score = score
            except (IndexError, ValueError):
                continue
        if best_ckpt is None:
            return None
        return checkpoint_dir.joinpath(best_ckpt)


    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        # This method is fine as is
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload['pickles'].keys()

        for key, value in payload['state_dicts'].items():
            if key not in exclude_keys:
                # Get the potentially DDP-wrapped module
                module = self.__dict__[key]
                # Unwrap it to load the state dict correctly
                unwrapped_module = self.accelerator.unwrap_model(module)
                unwrapped_module.load_state_dict(value, **kwargs)

        for key in include_keys:
            if key in payload['pickles']:
                self.__dict__[key] = dill.loads(payload['pickles'][key])

    def load_checkpoint(self, path=None, tag='latest',
            exclude_keys=None, 
            include_keys=None, 
            **kwargs):
        # This method is fine as is
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        payload = torch.load(path.open('rb'), pickle_module=dill, map_location='cpu')
        self.load_payload(payload, 
            exclude_keys=exclude_keys, 
            include_keys=include_keys)
        return payload

def _copy_to_cpu(x):
    # This function is fine as is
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

@hydra.main(
    version_base=None,
    config_path='config'
)
def main(cfg):
    workspace = TrainDP3Workspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()