import argparse
import json
import math
import os
import os.path as osp
import time
import numpy as np
import torch
from scipy.stats import spearmanr
from mmengine.config import Config, DictAction
from mmengine.registry import DATASETS, MODELS
from mmengine.runner import load_checkpoint

import datasets  # noqa: F401
import models  # noqa: F401
from datasets import points_utils
from datasets.metrics import estimateAccuracy, estimateOverlap
from eval_ablation import compute_success_precision, count_points_in_box


@torch.no_grad()
def run_rle_uncertainty_probe(model, test_sampler, max_tracklets=None):
    """Stage 0 zero-training probe on baseline SiamMo:
    Measures Spearman correlation between discarded RLE sigma and actual localization error,
    and breaks down errors across sparse (<20 pts), zero-echo (0 pts), and normal frames.
    """
    model.eval()
    device = next(model.parameters()).device
    sigmas_xy, errs_xy = [], []
    all_ious, all_dists = [], []
    sparse_ious, sparse_dists = [], []
    zero_ious, zero_dists = [], []

    n_tracklets = len(test_sampler) if max_tracklets is None else min(len(test_sampler), max_tracklets)
    for idx in range(n_tracklets):
        seq = test_sampler[idx]
        if len(seq) == 0:
            continue
        wlh = (
            model.wlh_mlp(torch.as_tensor(seq[0]['3d_bbox'].wlh, dtype=torch.float32, device=device).unsqueeze(0))
            if model.config.box_aware
            else None
        )
        results_bbs = []
        for f_id in range(len(seq)):
            this_bb = seq[f_id]['3d_bbox']
            n_pts = count_points_in_box(seq[f_id]['pc'], this_bb)
            if f_id == 0:
                results_bbs.append(this_bb)
                iou, dist = 1.0, 0.0
            else:
                data_dict, ref_bb = model.build_input_dict(seq, f_id, results_bbs)
                res = model.get_feats(data_dict, wlh)
                coors = res['coors'][0]
                if 'sigma' in res:
                    sig = res['sigma'][0].sigmoid()
                    sig_xy = float(torch.sqrt(sig[0] ** 2 + sig[1] ** 2).item())
                elif 'R_xytheta' in res:
                    R = res['R_xytheta'][0]
                    sig_xy = float(torch.sqrt((R[0, 0] + R[1, 1]).clamp_min(1e-8)).item())
                else:
                    sig_xy = 0.0

                pred_bb = points_utils.getOffsetBB(
                    ref_bb,
                    [float(coors[0]), float(coors[1]), float(coors[2]), float(coors[3])],
                    degrees=True,
                    use_z=True,
                    limit_box=False,
                )
                results_bbs.append(pred_bb)
                iou = estimateOverlap(this_bb, pred_bb, dim=3, up_axis=[0, 0, 1])
                dist = estimateAccuracy(this_bb, pred_bb, dim=3, up_axis=[0, 0, 1])
                sigmas_xy.append(sig_xy)
                errs_xy.append(dist)

            all_ious.append(iou)
            all_dists.append(dist)
            if f_id > 0:
                if n_pts == 0:
                    zero_ious.append(iou)
                    zero_dists.append(dist)
                if n_pts < 20:
                    sparse_ious.append(iou)
                    sparse_dists.append(dist)

    rho, pval = spearmanr(sigmas_xy, errs_xy) if len(sigmas_xy) > 2 else (0.0, 1.0)
    return {
        'spearman_sigma_vs_err': float(rho) if np.isfinite(rho) else 0.0,
        'spearman_pval': float(pval) if np.isfinite(pval) else 1.0,
        'closed_loop_all': compute_success_precision(all_ious, all_dists),
        'closed_loop_sparse_lt20': compute_success_precision(sparse_ious, sparse_dists),
        'closed_loop_zero_echo': compute_success_precision(zero_ious, zero_dists),
    }


@torch.no_grad()
def evaluate_prob_siammo(model, test_sampler, max_tracklets=None):
    """Evaluate ProbSiamMo closed-loop with sparse/zero-echo breakdown, FPS, and KF diagnostics."""
    model.eval()
    device = next(model.parameters()).device

    all_ious, all_dists = [], []
    sparse_ious, sparse_dists = [], []
    zero_ious, zero_dists = [], []
    sigmas_xy, errs_xy = [], []
    diag_accum = {}
    diag_steps = 0

    total_time = 0.0
    total_frames = 0
    n_tracklets = len(test_sampler) if max_tracklets is None else min(len(test_sampler), max_tracklets)

    for idx in range(n_tracklets):
        seq = test_sampler[idx]
        if len(seq) == 0:
            continue

        wlh_raw = torch.as_tensor(seq[0]['3d_bbox'].wlh, dtype=torch.float32, device=device).unsqueeze(0)
        wlh = model.wlh_mlp(wlh_raw) if model.config.box_aware else None
        v_prev, P_prev = model.kalman.init_state(batch_size=1, device=device)

        results_bbs = []
        for f_id in range(len(seq)):
            this_bb = seq[f_id]['3d_bbox']
            n_pts = count_points_in_box(seq[f_id]['pc'], this_bb)
            if f_id == 0:
                results_bbs.append(this_bb)
                iou, dist = 1.0, 0.0
            else:
                data_dict, ref_bb, is_zero_echo = model.build_input_dict(
                    seq, f_id, results_bbs, return_zero_echo=True
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                d_bar, P_bar = model.kalman.predict_prior(v_prev, P_prev)
                prior_info = {
                    'd_xy': d_bar[:, :2],
                    'P_xy': P_bar[:, :2, :2],
                    'theta': d_bar[:, 2],
                    'wlh': wlh_raw,
                }
                res = model.get_feats(data_dict, wlh=wlh, prior_info=prior_info)
                coors = res['coors'][0]
                R_obs = res['R_xytheta']
                y_obs = torch.stack(
                    [coors[0], coors[1], coors[3] * (math.pi / 180.0)], dim=-1
                ).unsqueeze(0).float()
                zero_t = torch.tensor([is_zero_echo], dtype=torch.bool, device=device)
                d_post, P_post = model.kalman.update(
                    d_bar, P_bar, y_obs, R_obs, is_zero_echo=zero_t
                )

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total_time += time.perf_counter() - t0
                total_frames += 1

                v_prev, P_prev = d_post.detach(), P_post.detach()
                dx = float(d_post[0, 0].item())
                dy = float(d_post[0, 1].item())
                dz = 0.0 if is_zero_echo else float(coors[2].item())
                deg = float(d_post[0, 2].item() * (180.0 / math.pi))

                pred_bb = points_utils.getOffsetBB(
                    ref_bb, [dx, dy, dz, deg], degrees=True, use_z=True, limit_box=False
                )
                results_bbs.append(pred_bb)
                iou = estimateOverlap(this_bb, pred_bb, dim=3, up_axis=[0, 0, 1])
                dist = estimateAccuracy(this_bb, pred_bb, dim=3, up_axis=[0, 0, 1])

                sig_xy = float(torch.sqrt((R_obs[0, 0, 0] + R_obs[0, 1, 1]).clamp_min(1e-8)).item())
                sigmas_xy.append(sig_xy)
                errs_xy.append(dist)

                d = model.get_diagnostics()
                for k, v in d.items():
                    diag_accum[k] = diag_accum.get(k, 0.0) + v
                diag_steps += 1

            all_ious.append(iou)
            all_dists.append(dist)
            if f_id > 0:
                if n_pts == 0:
                    zero_ious.append(iou)
                    zero_dists.append(dist)
                if n_pts < 20:
                    sparse_ious.append(iou)
                    sparse_dists.append(dist)

    rho, _ = spearmanr(sigmas_xy, errs_xy) if len(sigmas_xy) > 2 else (0.0, 1.0)
    return {
        'closed_loop_all': compute_success_precision(all_ious, all_dists),
        'closed_loop_sparse_lt20': compute_success_precision(sparse_ious, sparse_dists),
        'closed_loop_zero_echo': compute_success_precision(zero_ious, zero_dists),
        'spearman_obs_std_vs_err': float(rho) if np.isfinite(rho) else 0.0,
        'fps': total_frames / max(total_time, 1e-9),
        'latency_ms': 1000.0 * total_time / max(total_frames, 1),
        'diagnostics': {k: v / max(diag_steps, 1) for k, v in diag_accum.items()},
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Gaussian-Loop (Prob-SiamMo) or run Stage 0 RLE probe')
    parser.add_argument('config', help='Config file path')
    parser.add_argument('checkpoint', help='Checkpoint path')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--rle-probe', action='store_true', help='Run Stage 0 RLE uncertainty probe on baseline SiamMo')
    parser.add_argument(
        '--filter-modes',
        nargs='+',
        default=['none', 'fixed_kf', 'learned_kf'],
        choices=['none', 'fixed_kf', 'learned_kf'],
        help='Filter modes to sweep on the same ProbSiamMo checkpoint',
    )
    parser.add_argument('--max-tracklets', type=int, default=None)
    parser.add_argument('--out', default=None)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    kitti_dir = os.environ.get('KITTI_DATA_DIR')
    if kitti_dir:
        for ds_key in ('val_dataset', 'test_dataset'):
            ds = cfg.get(ds_key, None)
            if ds is not None and 'dataset' in ds:
                ds['dataset']['path'] = kitti_dir

    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    model = model.cuda()

    ds_cfg = cfg.val_dataset if args.split == 'val' else cfg.test_dataset
    test_sampler = DATASETS.build(ds_cfg)

    report = {'config': args.config, 'checkpoint': args.checkpoint, 'split': args.split}
    if args.rle_probe:
        res = run_rle_uncertainty_probe(model, test_sampler, max_tracklets=args.max_tracklets)
        report['rle_probe'] = res
        cl = res['closed_loop_all']
        print(
            f"[RLE Probe] Success={cl['success']:.2f}, Precision={cl['precision']:.2f}, "
            f"Spearman(sigma, err)={res['spearman_sigma_vs_err']:.3f} (p={res['spearman_pval']:.2e})"
        )
    else:
        report['filter_sweep'] = {}
        for fm in args.filter_modes:
            model.kalman.filter_mode = fm
            res = evaluate_prob_siammo(model, test_sampler, max_tracklets=args.max_tracklets)
            report['filter_sweep'][fm] = res
            cl = res['closed_loop_all']
            sp = res['closed_loop_sparse_lt20']
            print(
                f"[{fm:10s}] All: S={cl['success']:.2f} P={cl['precision']:.2f} | "
                f"Sparse(<20): S={sp['success']:.2f} P={sp['precision']:.2f} | "
                f"FPS={res['fps']:.1f} | tr(K)={res['diagnostics'].get('trace_K', 0):.2f}"
            )

    if args.out is not None:
        os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        print(f'Saved report to {args.out}')


if __name__ == '__main__':
    main()
