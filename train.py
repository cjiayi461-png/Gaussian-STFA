import argparse
import glob
import json
import os
import os.path as osp
import numpy as np
import torch
import torch.nn as nn
from mmengine.config import Config, DictAction
from mmengine.evaluator import Evaluator
from mmengine.hooks import Hook
from mmengine.registry import DATASETS
from mmengine.runner import Runner

from datasets.metrics import TrackAccuracy
from datasets.sampler import siammo_collate_fn


def convert_syncbn_to_bn(module: nn.Module) -> nn.Module:
    """Replace SyncBatchNorm with standard BatchNorm for single-GPU (non-DDP) runs."""
    mod = module
    if isinstance(module, nn.SyncBatchNorm):
        # Infer dimensionality dynamically at runtime or use 2d/1d/3d generic fallback.
        # In SiamMo: 1D in SimpleHead/wlh_mlp, 2D in STFA/GaussianSTFA/SparseEncoder.out, 3D in DenseEncoder.
        # PyTorch's SyncBatchNorm works on 2D/3D/4D/5D inputs; BatchNorm1d/2d/3d check dims strictly.
        # So we wrap a dim-dispatching BatchNorm or keep SyncBatchNorm if dist is initialized.
        return _SingleGPUBatchNorm(module)
    for name, child in module.named_children():
        mod.add_module(name, convert_syncbn_to_bn(child))
    return mod


class _SingleGPUBatchNorm(nn.BatchNorm1d):
    """Drop-in single-GPU replacement for SyncBatchNorm accepting any (N, C, *spatial) tensor."""

    def __init__(self, sync_bn: nn.SyncBatchNorm):
        super().__init__(
            num_features=sync_bn.num_features,
            eps=sync_bn.eps,
            momentum=sync_bn.momentum,
            affine=sync_bn.affine,
            track_running_stats=sync_bn.track_running_stats,
        )
        if sync_bn.affine:
            with torch.no_grad():
                self.weight.copy_(sync_bn.weight)
                self.bias.copy_(sync_bn.bias)
        if sync_bn.track_running_stats:
            with torch.no_grad():
                self.running_mean.copy_(sync_bn.running_mean)
                self.running_var.copy_(sync_bn.running_var)
                self.num_batches_tracked.copy_(sync_bn.num_batches_tracked)

    def _check_input_dim(self, input):
        if input.dim() < 2:
            raise ValueError(f'expected at least 2D input (got {input.dim()}D input)')


class ConvergedBestCheckpointHook(Hook):
    """Save best validation checkpoint ONLY within the converged low-LR window (`epoch >= min_epoch`).

    Eliminates early high-LR fluke spikes on small/biased validation splits (e.g. KITTI Car 0018 Ep10-20)
    and selects by 3D IoU `success` instead of center-only `precision`. Keeps at most 1 converged-best file.
    """

    priority = 'LOW'

    def __init__(
        self,
        min_epoch: int = 50,
        metric: str = 'success',
        rule: str = 'greater',
        filename_prefix: str = 'best_converged',
    ):
        self.min_epoch = int(min_epoch)
        self.metric = str(metric)
        self.rule = str(rule)
        self.filename_prefix = str(filename_prefix)
        self.best_score = None
        self.best_path = None

    def _is_better(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.rule == 'greater':
            return score > self.best_score
        return score < self.best_score

    def after_val_epoch(self, runner, metrics=None):
        ep = runner.epoch  # In MMEngine ValLoop after train epoch, runner.epoch is 1-based completed epoch
        if ep < self.min_epoch or not metrics:
            return
        # Match metric key (e.g. 'success' or 'val/success')
        val = None
        for k, v in metrics.items():
            if k == self.metric or k.endswith('/' + self.metric):
                val = float(v)
                break
        if val is None or not self._is_better(val):
            return

        self.best_score = val
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        out_path = osp.join(runner.work_dir, f'{self.filename_prefix}_{self.metric}_epoch_{ep}.pth')
        tmp_path = out_path + '.part'
        torch.save(
            {
                'meta': {
                    'epoch': ep,
                    'selection_protocol': 'ours_val_only',
                    'best_metric': self.metric,
                    'best_score': val,
                },
                'state_dict': model.state_dict(),
            },
            tmp_path,
        )
        os.replace(tmp_path, out_path)
        for old in glob.glob(osp.join(runner.work_dir, f'{self.filename_prefix}_{self.metric}_epoch_*.pth')):
            if osp.abspath(old) != osp.abspath(out_path):
                try:
                    os.remove(old)
                except OSError:
                    pass
        self.best_path = out_path
        runner.logger.info(
            f'[{self.filename_prefix}] New OURS-VAL best {self.metric}={val:.3f} at epoch {ep} (>= {self.min_epoch}): {out_path}'
        )


class TestOracleBestCheckpointHook(Hook):
    """Track & save paper-aligned Test-Oracle best checkpoint SEPARATELY from Ours-Val best.

    Official SiamMo (`configs/kitti/*.py` + `default_runtime.py`) sets `val_dataloader = test_dataset`
    and saves the highest Test checkpoint across training. This hook reproduces that exact reference
    ceiling into an explicitly labeled `best_test_oracle_<metric>_epoch_<ep>.pth` file (plus
    `test_oracle_history.json`) without polluting `ValLoop` or our strictly validation-only checkpoint.
    """

    priority = 'LOW'

    def __init__(
        self,
        test_dataset_cfg: dict,
        interval: int = 5,
        min_epoch: int = 1,
        metric: str = 'success',
        filename_prefix: str = 'best_test_oracle',
    ):
        self.test_dataset_cfg = test_dataset_cfg
        self.interval = int(interval)
        self.min_epoch = int(min_epoch)
        self.metric = str(metric)
        self.filename_prefix = str(filename_prefix)
        self.test_sampler = None
        self.best_score = None
        self.best_epoch = None
        self.best_path = None
        self.best_prec_score = None
        self.best_prec_epoch = None
        self.history = []

    @staticmethod
    def _compute_21pt_sp(ious_all, dists_all):
        fn_trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
        ious_arr = np.asarray(ious_all, dtype=np.float64)
        dists_arr = np.asarray(dists_all, dtype=np.float64)
        if ious_arr.size == 0:
            return 0.0, 0.0
        s_ax = np.linspace(0.0, 1.0, 21)
        p_ax = np.linspace(0.0, 2.0, 21)
        succ = np.array([(ious_arr >= t).mean() for t in s_ax])
        prec = np.array([(dists_arr <= t).mean() for t in p_ax])
        return float(fn_trapz(succ, x=s_ax) * 100.0), float(fn_trapz(prec, x=p_ax) * 100.0 / 2.0)

    @torch.no_grad()
    def after_train_epoch(self, runner):
        ep = runner.epoch + 1
        max_ep = getattr(runner, 'max_epochs', ep)
        if ep < self.min_epoch:
            return
        if (ep % self.interval != 0) and (ep != max_ep):
            return

        if self.test_sampler is None:
            self.test_sampler = DATASETS.build(self.test_dataset_cfg)

        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        was_training = model.training
        model.eval()
        ious_all, dists_all = [], []
        for idx in range(len(self.test_sampler)):
            seq = self.test_sampler[idx]
            if len(seq) == 0:
                continue
            ious, dists = model.predict(seq)
            ious_all.extend(ious)
            dists_all.extend(dists)
        if was_training:
            model.train()

        s_val, p_val = self._compute_21pt_sp(ious_all, dists_all)
        if hasattr(runner, 'message_hub'):
            runner.message_hub.update_scalar('test_oracle/success', s_val)
            runner.message_hub.update_scalar('test_oracle/precision', p_val)

        if self.best_prec_score is None or p_val > self.best_prec_score:
            self.best_prec_score = p_val
            self.best_prec_epoch = ep

        score = s_val if self.metric == 'success' else p_val
        is_new_best = (self.best_score is None) or (score > self.best_score)
        if is_new_best:
            self.best_score = score
            self.best_epoch = ep
            out_path = osp.join(runner.work_dir, f'{self.filename_prefix}_{self.metric}_epoch_{ep}.pth')
            tmp_path = out_path + '.part'
            torch.save(
                {
                    'meta': {
                        'epoch': ep,
                        'selection_protocol': 'test_oracle_paper_aligned',
                        'best_metric': self.metric,
                        'best_score': score,
                        'test_success': s_val,
                        'test_precision': p_val,
                    },
                    'state_dict': model.state_dict(),
                },
                tmp_path,
            )
            os.replace(tmp_path, out_path)
            for old in glob.glob(osp.join(runner.work_dir, f'{self.filename_prefix}_{self.metric}_epoch_*.pth')):
                if osp.abspath(old) != osp.abspath(out_path):
                    try:
                        os.remove(old)
                    except OSError:
                        pass
            self.best_path = out_path

        self.history.append({'epoch': ep, 'test_success': round(s_val, 4), 'test_precision': round(p_val, 4)})
        hist_path = osp.join(runner.work_dir, 'test_oracle_history.json')
        try:
            with open(hist_path + '.part', 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'primary_metric': self.metric,
                        'best_epoch': self.best_epoch,
                        'best_score': round(float(self.best_score or 0.0), 4),
                        'best_precision_epoch': self.best_prec_epoch,
                        'best_precision_score': round(float(self.best_prec_score or 0.0), 4),
                        'history': self.history,
                    },
                    f,
                    indent=2,
                )
            os.replace(hist_path + '.part', hist_path)
        except OSError:
            pass

        tag_note = ' [NEW TEST-ORACLE BEST]' if is_new_best else ''
        runner.logger.info(
            f'[TestOracle] Epoch {ep}: Test S={s_val:.2f} P={p_val:.2f} '
            f'(peak {self.metric}={self.best_score:.2f} @ ep{self.best_epoch}){tag_note}'
        )


class MilestoneCheckpointHook(Hook):
    """Save lightweight state_dict-only checkpoints at selected milestone epochs (e.g. 40, 60, 80)."""

    def __init__(self, milestones=(40, 60, 80)):
        self.milestones = tuple(int(m) for m in milestones)

    def after_train_epoch(self, runner):
        ep = runner.epoch + 1
        if ep not in self.milestones:
            return
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        ms_path = osp.join(runner.work_dir, f'milestone_epoch_{ep}.pth')
        tmp_path = ms_path + '.part'
        torch.save({'meta': {'epoch': ep}, 'state_dict': model.state_dict()}, tmp_path)
        os.replace(tmp_path, ms_path)
        runner.logger.info(f'[MilestoneCheckpoint] Saved lightweight state_dict: {ms_path}')


class GaussianSTFADiagHook(Hook):
    """Log Gaussian-STFA saturation, no-match rate, anisotropy, and offset diagnostics."""

    def __init__(self, interval: int = 50):
        self.interval = interval

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if (runner.iter + 1) % self.interval != 0:
            return
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        diag = {}
        if hasattr(model, 'get_diagnostics'):
            diag.update(model.get_diagnostics())
        else:
            backbone = getattr(model, 'backbone', None)
            if backbone is not None and hasattr(backbone, 'get_diagnostics'):
                diag.update(backbone.get_diagnostics())
            fuser = getattr(model, 'fuse', None)
            if fuser is not None and hasattr(fuser, 'get_diagnostics'):
                diag.update(fuser.get_diagnostics())
        if diag:
            for k, v in diag.items():
                runner.message_hub.update_scalar(f'train/diag_{k}', v)


def parse_args():
    parser = argparse.ArgumentParser(description='Train SiamMo / Gaussian-STFA')
    parser.add_argument('config', help='Config file path')
    parser.add_argument('--work-dir', default=None, help='Directory to save logs and checkpoints')
    parser.add_argument('--load-from', default=None, help='Checkpoint path to initialize weights from')
    parser.add_argument('--resume', action='store_true', help='Resume from latest checkpoint in work-dir')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='Job launcher',
    )
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='Override config settings in key=value format',
    )
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # Apply environment overrides cleanly outside mmengine config files
    kitti_dir = os.environ.get('KITTI_DATA_DIR')
    if kitti_dir:
        for dl_key in ('train_dataloader', 'val_dataloader', 'test_dataloader'):
            dl = cfg.get(dl_key, None)
            if dl is not None and 'dataset' in dl and 'dataset' in dl['dataset']:
                dl['dataset']['dataset']['path'] = kitti_dir
        for ds_key in ('train_dataset', 'val_dataset', 'test_dataset'):
            ds = cfg.get(ds_key, None)
            if ds is not None and 'dataset' in ds:
                ds['dataset']['path'] = kitti_dir

    bs_env = os.environ.get('SIAMMO_BATCH_SIZE')
    if bs_env and cfg.get('train_dataloader', None) is not None:
        cfg.train_dataloader['batch_size'] = int(bs_env)

    if cfg.get('train_dataloader', None) is not None:
        cfg.train_dataloader.setdefault('collate_fn', siammo_collate_fn)

    if args.work_dir is not None:
        work_dir = args.work_dir
    else:
        cfg_name = osp.splitext(osp.basename(args.config))[0]
        work_dir = osp.join('./work_dirs', cfg_name)

    val_evaluator = Evaluator(TrackAccuracy())
    test_evaluator = Evaluator(TrackAccuracy())

    custom_hooks = [GaussianSTFADiagHook(interval=50)]
    milestones = cfg.get('milestone_epochs', None)
    if milestones:
        custom_hooks.append(MilestoneCheckpointHook(milestones=milestones))
    conv_best = cfg.get('converged_best', None)
    if isinstance(conv_best, dict):
        custom_hooks.append(
            ConvergedBestCheckpointHook(
                min_epoch=conv_best.get('min_epoch', 50),
                metric=conv_best.get('metric', 'success'),
                rule=conv_best.get('rule', 'greater'),
                filename_prefix=conv_best.get('filename_prefix', 'best_converged'),
            )
        )
    test_oracle_cfg = cfg.get('test_oracle_best', None)
    if isinstance(test_oracle_cfg, dict) and cfg.get('test_dataset', None) is not None:
        custom_hooks.append(
            TestOracleBestCheckpointHook(
                test_dataset_cfg=cfg.test_dataset,
                interval=test_oracle_cfg.get('interval', 5),
                min_epoch=test_oracle_cfg.get('min_epoch', 1),
                metric=test_oracle_cfg.get('metric', 'success'),
                filename_prefix=test_oracle_cfg.get('filename_prefix', 'best_test_oracle'),
            )
        )

    runner = Runner(
        model=cfg.model,
        work_dir=work_dir,
        train_dataloader=cfg.train_dataloader,
        optim_wrapper=cfg.optim_wrapper,
        param_scheduler=cfg.get('param_scheduler', None),
        train_cfg=cfg.train_cfg,
        val_dataloader=cfg.get('val_dataloader', None),
        val_evaluator=val_evaluator if cfg.get('val_dataloader', None) is not None else None,
        val_cfg=cfg.get('val_cfg', None),
        test_dataloader=cfg.get('test_dataloader', None),
        test_evaluator=test_evaluator if cfg.get('test_dataloader', None) is not None else None,
        test_cfg=cfg.get('test_cfg', None),
        default_hooks=cfg.default_hooks,
        custom_hooks=custom_hooks,
        env_cfg=cfg.env_cfg,
        visualizer=cfg.get('visualizer', None),
        load_from=args.load_from,
        resume=args.resume,
        launcher=args.launcher,
        randomness=dict(seed=args.seed, deterministic=False),
        cfg=dict(),
    )

    if args.launcher == 'none' and not torch.distributed.is_initialized():
        convert_syncbn_to_bn(runner.model)

    runner.train()


if __name__ == '__main__':
    main()
