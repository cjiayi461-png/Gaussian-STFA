import argparse
import csv
import json
import os
import os.path as osp
import time
import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.registry import DATASETS, MODELS
from mmengine.runner import load_checkpoint

import datasets  # noqa: F401 - register datasets
import models  # noqa: F401 - register models
from datasets import points_utils
from datasets.metrics import estimateAccuracy, estimateOverlap


def compute_success_precision(overlaps, distances, n=21, max_accuracy=2.0, max_overlap=1.0):
    overlaps = np.asarray(overlaps, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    if overlaps.size == 0:
        return dict(success=0.0, precision=0.0, count=0, p90_err=0.0, p95_err=0.0, mean_err=0.0)
    prec_axis = np.linspace(0.0, max_accuracy, num=n)
    succ_axis = np.linspace(0.0, max_overlap, num=n)
    prec = np.array([(distances <= t).mean() for t in prec_axis])
    succ = np.array([(overlaps >= t).mean() for t in succ_axis])
    success = float(np.trapz(succ, x=succ_axis) * 100.0 / max_overlap)
    precision = float(np.trapz(prec, x=prec_axis) * 100.0 / max_accuracy)
    return dict(
        success=success,
        precision=precision,
        count=int(overlaps.size),
        mean_err=float(distances.mean()),
        median_err=float(np.median(distances)),
        p90_err=float(np.percentile(distances, 90)),
        p95_err=float(np.percentile(distances, 95)),
        lost_gt2m_frames=int((distances > 2.0).sum()),
    )


def count_points_in_box(pc, box):
    cropped = points_utils.crop_pc_oriented(pc, box, offset=0.0, scale=1.0)
    return int(cropped.nbr_points())


@torch.no_grad()
def evaluate_model(model, test_sampler, eval_single_step=True, max_tracklets=None, collect_per_frame=False):
    model.eval()
    cl_ious, cl_dists = [], []
    cl_zero_ious, cl_zero_dists = [], []
    cl_nonzero_ious, cl_nonzero_dists = [], []

    ss_ious, ss_dists = [], []
    ss_zero_ious, ss_zero_dists = [], []
    ss_nonzero_ious, ss_nonzero_dists = [], []

    per_frame_rows = []
    diag_accum = {}
    diag_steps = 0
    total_infer_time = 0.0
    total_infer_frames = 0

    n_tracklets = len(test_sampler)
    if max_tracklets is not None:
        n_tracklets = min(n_tracklets, max_tracklets)

    for idx in range(n_tracklets):
        sequence = test_sampler[idx]
        if len(sequence) == 0:
            continue

        if model.config.box_aware:
            wlh = model.wlh_mlp(
                torch.as_tensor(sequence[0]['3d_bbox'].wlh, dtype=torch.float32)
                .cuda()
                .unsqueeze(0)
            )
        else:
            wlh = None

        results_bbs = []
        for frame_id in range(len(sequence)):
            this_bb = sequence[frame_id]['3d_bbox']
            this_pc = sequence[frame_id]['pc']
            n_target_pts = count_points_in_box(this_pc, this_bb)

            if frame_id == 0:
                results_bbs.append(this_bb)
                iou = 1.0
                dist = 0.0
                s_iou, s_dist = 1.0, 0.0
            else:
                # 1. Closed-loop tracking step
                data_dict, ref_bb = model.build_input_dict(sequence, frame_id, results_bbs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                coors = model.inference(data_dict, wlh)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total_infer_time += time.perf_counter() - t0
                total_infer_frames += 1

                if hasattr(model.fuse, 'get_diagnostics'):
                    d = model.fuse.get_diagnostics()
                    for k, v in d.items():
                        diag_accum[k] = diag_accum.get(k, 0.0) + v
                    diag_steps += 1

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

                # 2. Single-step localization on identical GT-cropped input
                s_iou, s_dist = float('nan'), float('nan')
                if eval_single_step:
                    gt_prev_bb = sequence[frame_id - 1]['3d_bbox']
                    ss_dict, ss_ref = model.build_input_dict(sequence, frame_id, [gt_prev_bb])
                    ss_coors = model.inference(ss_dict, wlh)
                    ss_pred_bb = points_utils.getOffsetBB(
                        ss_ref,
                        [
                            float(ss_coors[0]),
                            float(ss_coors[1]),
                            float(ss_coors[2]),
                            float(ss_coors[3]),
                        ],
                        degrees=True,
                        use_z=True,
                        limit_box=False,
                    )
                    s_iou = estimateOverlap(this_bb, ss_pred_bb, dim=3, up_axis=[0, 0, 1])
                    s_dist = estimateAccuracy(this_bb, ss_pred_bb, dim=3, up_axis=[0, 0, 1])
                    ss_ious.append(s_iou)
                    ss_dists.append(s_dist)
                    if n_target_pts == 0:
                        ss_zero_ious.append(s_iou)
                        ss_zero_dists.append(s_dist)
                    else:
                        ss_nonzero_ious.append(s_iou)
                        ss_nonzero_dists.append(s_dist)

            cl_ious.append(iou)
            cl_dists.append(dist)
            if collect_per_frame:
                per_frame_rows.append(
                    {
                        'tracklet_id': idx,
                        'frame_id': frame_id,
                        'n_target_pts': n_target_pts,
                        'cl_iou': round(float(iou), 5),
                        'cl_dist_m': round(float(dist), 5),
                        'ss_iou': '' if np.isnan(s_iou) else round(float(s_iou), 5),
                        'ss_dist_m': '' if np.isnan(s_dist) else round(float(s_dist), 5),
                    }
                )
            if frame_id > 0:
                if n_target_pts == 0:
                    cl_zero_ious.append(iou)
                    cl_zero_dists.append(dist)
                else:
                    cl_nonzero_ious.append(iou)
                    cl_nonzero_dists.append(dist)

    fps = total_infer_frames / max(total_infer_time, 1e-9)
    latency_ms = 1000.0 * total_infer_time / max(total_infer_frames, 1)
    mean_diag = {k: v / max(diag_steps, 1) for k, v in diag_accum.items()}

    report = {
        'closed_loop_all': compute_success_precision(cl_ious, cl_dists),
        'closed_loop_nonzero_echo': compute_success_precision(cl_nonzero_ious, cl_nonzero_dists),
        'closed_loop_zero_echo': compute_success_precision(cl_zero_ious, cl_zero_dists),
        'fps': fps,
        'latency_ms': latency_ms,
        'infer_frames': total_infer_frames,
        'diagnostics': mean_diag,
    }
    if eval_single_step:
        report['single_step_all'] = compute_success_precision(ss_ious, ss_dists)
        report['single_step_nonzero_echo'] = compute_success_precision(
            ss_nonzero_ious, ss_nonzero_dists
        )
        report['single_step_zero_echo'] = compute_success_precision(ss_zero_ious, ss_zero_dists)
    if collect_per_frame:
        report['_per_frame_rows'] = per_frame_rows
    return report


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate SiamMo / Gaussian-STFA with single-step, zero-echo, and causal direction interventions'
    )
    parser.add_argument('config', help='Config file path')
    parser.add_argument('checkpoint', help='Trained checkpoint path')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument(
        '--interventions',
        nargs='+',
        default=['none'],
        choices=['none', 'iso_area', 'rot90', 'shuffle_angle'],
        help='Direction interventions to evaluate on the same checkpoint',
    )
    parser.add_argument('--no-single-step', action='store_true')
    parser.add_argument('--max-tracklets', type=int, default=None)
    parser.add_argument('--out', default=None, help='Output JSON path')
    parser.add_argument(
        '--save-per-frame',
        default=None,
        help='Optional CSV path to save per-frame metrics for intervention="none"',
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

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

    all_results = {
        'config': args.config,
        'checkpoint': args.checkpoint,
        'split': args.split,
        'runs': {},
    }

    for iv in args.interventions:
        torch.manual_seed(args.seed)
        if hasattr(model.fuse, 'set_intervention'):
            model.fuse.set_intervention(iv)
        elif iv != 'none':
            print(f'[WARN] fuser {type(model.fuse).__name__} does not support intervention "{iv}", skipping.')
            continue

        print(f'\n=== Evaluating intervention: {iv} (split={args.split}) ===')
        want_pf = bool(args.save_per_frame) and (iv == 'none')
        res = evaluate_model(
            model,
            test_sampler,
            eval_single_step=not args.no_single_step,
            max_tracklets=args.max_tracklets,
            collect_per_frame=want_pf,
        )
        pf_rows = res.pop('_per_frame_rows', None)
        if want_pf and pf_rows is not None:
            os.makedirs(osp.dirname(osp.abspath(args.save_per_frame)), exist_ok=True)
            with open(args.save_per_frame, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=['tracklet_id', 'frame_id', 'n_target_pts', 'cl_iou', 'cl_dist_m', 'ss_iou', 'ss_dist_m'],
                )
                w.writeheader()
                w.writerows(pf_rows)
            print(f'Saved {len(pf_rows)} per-frame records to {args.save_per_frame}')
        all_results['runs'][iv] = res
        cl = res['closed_loop_all']
        print(
            f"Closed-loop: Success={cl['success']:.2f}, Precision={cl['precision']:.2f}, "
            f"P95_err={cl['p95_err']:.3f}m, FPS={res['fps']:.1f}"
        )
        if 'single_step_all' in res:
            ss = res['single_step_all']
            print(
                f"Single-step: Success={ss['success']:.2f}, Precision={ss['precision']:.2f}, "
                f"P95_err={ss['p95_err']:.3f}m"
            )
        if res['diagnostics']:
            d = res['diagnostics']
            print(
                f"Diagnostics (s0): no_match={d.get('s0_no_match_rate', 0):.3f}, "
                f"sat_hi={d.get('s0_axis_sat_high', 0):.3f}, "
                f"aniso={d.get('s0_anisotropy_ratio', 0):.2f}, "
                f"off_m={d.get('s0_offset_norm_m', 0):.3f}"
            )

    if args.out is not None:
        os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2)
        print(f'\nSaved evaluation report to {args.out}')


if __name__ == '__main__':
    main()
