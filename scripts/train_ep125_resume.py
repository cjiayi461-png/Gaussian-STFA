#!/usr/bin/env python3
"""Resume Gaussian-STFA core arms (baseline / gaussian) from Ep40 -> Ep125 under identical protocol
and identical zero-jump Cosine LR decay (1e-4 at Ep41 -> 1e-6 at Ep125), bounded checkpoints, and milestones.
"""
import argparse
import glob
import json
import math
import os
import os.path as osp
import shutil
import sys
from pathlib import Path

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from mmengine.config import Config
from mmengine.evaluator import Evaluator
from mmengine.hooks import Hook
from mmengine.runner import Runner

import datasets  # noqa: F401
import models  # noqa: F401
from datasets.metrics import TrackAccuracy
from datasets.sampler import siammo_collate_fn
from train import GaussianSTFADiagHook, convert_syncbn_to_bn


def cosine_lr_41_to_125(epoch_1based: int, lr_start: float = 1e-4, lr_min: float = 1e-6) -> float:
    """Deterministic zero-jump cosine decay across Ep41..125 (epoch_1based=41 -> 1e-4, 125 -> ~1e-6)."""
    t = max(0, min(85, epoch_1based - 41))
    return lr_min + (lr_start - lr_min) * 0.5 * (1.0 + math.cos(math.pi * t / 85.0))


class Ep125ResumeAndMilestoneHook(Hook):
    priority = 'VERY_HIGH'

    def __init__(self, arm: str, ep40_ckpt: str, work_dir: str, auto_resumed: bool):
        self.arm = arm
        self.ep40_ckpt = ep40_ckpt
        self.work_dir = Path(work_dir)
        self.auto_resumed = auto_resumed

    def before_train(self, runner):
        if not self.auto_resumed:
            assert osp.exists(self.ep40_ckpt), f'Missing Ep40 checkpoint: {self.ep40_ckpt}'
            ck = torch.load(self.ep40_ckpt, map_location='cpu')
            ep_meta = int(ck.get('meta', {}).get('epoch', 40))
            assert ep_meta == 40, f'Expected Ep40 checkpoint, got epoch={ep_meta}'
            runner.model.load_state_dict(ck['state_dict'], strict=True)
            if 'optim_wrapper' in ck:
                runner.optim_wrapper.load_state_dict(ck['optim_wrapper'])
            elif 'optimizer' in ck:
                runner.optim_wrapper.optimizer.load_state_dict(ck['optimizer'])
            else:
                raise KeyError(f'No optimizer state in {self.ep40_ckpt}: {list(ck.keys())}')
            del ck
            runner.train_loop._epoch = 40
            runner.train_loop._iter = 40 * len(runner.train_dataloader)
            print(f'[Ep125Resume] Loaded {self.arm} from {self.ep40_ckpt} at epoch=40, iter={runner.train_loop._iter}', flush=True)

    def before_train_epoch(self, runner):
        ep = runner.epoch + 1  # 1-based epoch (41..125)
        target_lr = cosine_lr_41_to_125(ep)
        for pg in runner.optim_wrapper.optimizer.param_groups:
            pg['lr'] = target_lr
            if 'initial_lr' in pg:
                pg['initial_lr'] = 1e-4

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        ep = runner.epoch + 1
        if ep == 41 and batch_idx == 0:
            lrs = [pg['lr'] for pg in runner.optim_wrapper.optimizer.param_groups]
            print('EP41_STEP1_LR_CHECK', json.dumps({'arm': self.arm, 'epoch': ep, 'lrs': lrs}), flush=True)
            assert all(abs(x - 1e-4) < 1e-10 for x in lrs), f'Unexpected Ep41 Step 1 LR: {lrs}'

    def after_train_epoch(self, runner):
        ep = runner.epoch + 1
        # Save lightweight state_dict-only milestones at Ep80 and Ep100 so max_keep_ckpts=2 doesn't evict them
        if ep in (80, 100):
            ms_path = self.work_dir / f'milestone_epoch_{ep}.pth'
            tmp = ms_path.with_suffix('.pth.part')
            torch.save({'meta': {'epoch': ep, 'arm': self.arm}, 'state_dict': runner.model.state_dict()}, tmp)
            os.replace(tmp, ms_path)
            print(f'[Milestone] Saved lightweight state_dict milestone: {ms_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['baseline', 'gaussian'], required=True)
    ap.add_argument('--kitti-dir', required=True)
    ap.add_argument('--ep40-ckpt', required=True)
    ap.add_argument('--work-dir', required=True)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    cfg_path = osp.join(REPO_ROOT, f'configs/gaussian_stfa/kitti_car_{args.arm}.py')
    cfg = Config.fromfile(cfg_path)

    # Enforce identical 40ep data/batch/seed protocol + max_epochs=125 + bounded CheckpointHook
    for dl_key in ('train_dataloader', 'val_dataloader', 'test_dataloader'):
        dl = cfg.get(dl_key, None)
        if dl is not None and 'dataset' in dl and 'dataset' in dl['dataset']:
            dl['dataset']['dataset']['path'] = args.kitti_dir
    for ds_key in ('train_dataset', 'val_dataset', 'test_dataset'):
        ds = cfg.get(ds_key, None)
        if ds is not None and 'dataset' in ds:
            ds['dataset']['path'] = args.kitti_dir

    cfg.train_dataloader['batch_size'] = args.batch_size
    cfg.train_dataloader.setdefault('collate_fn', siammo_collate_fn)
    cfg.train_cfg = dict(by_epoch=True, max_epochs=125, val_interval=5)
    cfg.default_hooks['checkpoint'] = dict(
        type='CheckpointHook', interval=5, max_keep_ckpts=2,
        save_last=True, save_best='precision', rule='greater',
    )
    # Remove default ParamSchedulerHook interference; ExplicitCosineResumeHook sets exact deterministic LR
    cfg.default_hooks.pop('param_scheduler', None)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_file = work_dir / 'last_checkpoint'
    auto_resumed = last_ckpt_file.exists() and Path(last_ckpt_file.read_text().strip()).exists()

    val_evaluator = Evaluator(TrackAccuracy())
    custom_hooks = [
        Ep125ResumeAndMilestoneHook(args.arm, args.ep40_ckpt, str(work_dir), auto_resumed),
        GaussianSTFADiagHook(interval=50),
    ]

    runner = Runner(
        model=cfg.model,
        work_dir=str(work_dir),
        train_dataloader=cfg.train_dataloader,
        optim_wrapper=cfg.optim_wrapper,
        train_cfg=cfg.train_cfg,
        val_dataloader=cfg.get('val_dataloader', None),
        val_evaluator=val_evaluator,
        val_cfg=cfg.get('val_cfg', None),
        default_hooks=cfg.default_hooks,
        custom_hooks=custom_hooks,
        env_cfg=cfg.env_cfg,
        visualizer=cfg.get('visualizer', None),
        resume=auto_resumed,
        launcher='none',
        randomness=dict(seed=args.seed, deterministic=False),
        cfg=dict(),
    )

    if not torch.distributed.is_initialized():
        convert_syncbn_to_bn(runner.model)

    runner.train()
    assert runner.epoch == 125, f'Expected epoch 125, got {runner.epoch}'
    assert (work_dir / 'epoch_125.pth').exists(), 'epoch_125.pth missing after training!'
    print(f'[Ep125Resume] FINISHED {args.arm} -> Ep125', flush=True)


if __name__ == '__main__':
    main()
