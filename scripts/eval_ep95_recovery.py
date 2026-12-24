#!/usr/bin/env python3
"""Evaluate original SiamMo Ep95 checkpoint (and 40ep reference arms) under the exact
Gaussian-STFA closed-loop evaluation protocol, focusing on:
  1. Tracklets #4 and #106 tracking behavior
  2. Closed-loop P95 & overall/drop-top2 metrics
  3. Post-zero-echo target re-acquisition ability
  4. Recovery time (frames) after center error exceeds 2.0 m
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import DATASETS, MODELS
from mmengine.runner import load_checkpoint

import datasets  # noqa: F401
import models  # noqa: F401
from datasets import points_utils
from datasets.metrics import estimateAccuracy, estimateOverlap
from eval_ablation import compute_success_precision, count_points_in_box


def load_model(cfg_path: str, ckpt_path: str, kitti_dir: str):
    cfg = Config.fromfile(cfg_path)
    for ds_key in ('val_dataset', 'test_dataset'):
        ds = cfg.get(ds_key, None)
        if ds is not None and 'dataset' in ds:
            ds['dataset']['path'] = kitti_dir
    model = MODELS.build(cfg.model)
    load_checkpoint(model, ckpt_path, map_location='cpu', strict=True)
    model = model.cuda().eval()
    return model, cfg


def precompute_target_point_counts(sampler):
    counts = []
    for idx in range(len(sampler)):
        seq = sampler[idx]
        counts.append([count_points_in_box(f['pc'], f['3d_bbox']) for f in seq])
    return counts


@torch.no_grad()
def run_closed_loop(model, sampler, cached_counts, eval_single_step: bool = True):
    model.eval()
    tracklets = []
    all_ious, all_dists = [], []
    nz_ious, nz_dists = [], []
    z_ious, z_dists = [], []
    ss_ious, ss_dists = [], []

    t0 = time.time()
    n_infer = 0
    for t_idx in range(len(sampler)):
        seq = sampler[t_idx]
        if len(seq) == 0:
            continue
        wlh = (
            model.wlh_mlp(
                torch.as_tensor(seq[0]['3d_bbox'].wlh, dtype=torch.float32).cuda().unsqueeze(0)
            )
            if model.config.box_aware
            else None
        )
        results_bbs = []
        t_ious, t_dists = [], []
        for f_id in range(len(seq)):
            this_bb = seq[f_id]['3d_bbox']
            n_pts = cached_counts[t_idx][f_id]
            if f_id == 0:
                results_bbs.append(this_bb)
                iou, dist = 1.0, 0.0
            else:
                data_dict, ref_bb = model.build_input_dict(seq, f_id, results_bbs)
                coors = model.inference(data_dict, wlh)
                n_infer += 1
                pred_bb = points_utils.getOffsetBB(
                    ref_bb,
                    [float(coors[0]), float(coors[1]), float(coors[2]), float(coors[3])],
                    degrees=True,
                    use_z=True,
                    limit_box=False,
                )
                results_bbs.append(pred_bb)
                iou = float(estimateOverlap(this_bb, pred_bb, dim=3, up_axis=[0, 0, 1]))
                dist = float(estimateAccuracy(this_bb, pred_bb, dim=3, up_axis=[0, 0, 1]))

                if eval_single_step:
                    gt_prev = seq[f_id - 1]['3d_bbox']
                    ss_dict, ss_ref = model.build_input_dict(seq, f_id, [gt_prev])
                    ss_c = model.inference(ss_dict, wlh)
                    ss_bb = points_utils.getOffsetBB(
                        ss_ref,
                        [float(ss_c[0]), float(ss_c[1]), float(ss_c[2]), float(ss_c[3])],
                        degrees=True,
                        use_z=True,
                        limit_box=False,
                    )
                    ss_ious.append(float(estimateOverlap(this_bb, ss_bb, dim=3, up_axis=[0, 0, 1])))
                    ss_dists.append(float(estimateAccuracy(this_bb, ss_bb, dim=3, up_axis=[0, 0, 1])))

            t_ious.append(iou)
            t_dists.append(dist)
            all_ious.append(iou)
            all_dists.append(dist)
            if f_id > 0:
                if n_pts == 0:
                    z_ious.append(iou)
                    z_dists.append(dist)
                else:
                    nz_ious.append(iou)
                    nz_dists.append(dist)

        tm = compute_success_precision(t_ious, t_dists)
        tracklets.append({
            'tracklet_id': t_idx,
            'num_frames': len(seq),
            'success': tm['success'],
            'precision': tm['precision'],
            'mean_err': tm['mean_err'],
            'max_err': float(max(t_dists)) if t_dists else 0.0,
            'p95_err': tm['p95_err'],
            'ious': t_ious,
            'dists': t_dists,
            'pts': cached_counts[t_idx],
        })

    elapsed = max(time.time() - t0, 1e-6)
    res = {
        'closed_loop_all': compute_success_precision(all_ious, all_dists),
        'closed_loop_nonzero_echo': compute_success_precision(nz_ious, nz_dists),
        'closed_loop_zero_echo': compute_success_precision(z_ious, z_dists),
        'fps': n_infer / elapsed,
        'tracklets': tracklets,
    }
    if eval_single_step:
        res['single_step_all'] = compute_success_precision(ss_ious, ss_dists)
    return res


def analyze_recovery_and_zero_echo(tracklets, err_thresh: float = 2.0):
    # 1. Drop #4 and #106
    keep_ious, keep_dists = [], []
    for t in tracklets:
        if t['tracklet_id'] not in (4, 106):
            keep_ious.extend(t['ious'])
            keep_dists.extend(t['dists'])
    drop_4_106 = compute_success_precision(keep_ious, keep_dists)

    # 2. Tracklet #4 and #106 detailed stats
    special = {}
    for tid in (4, 106):
        t = next((x for x in tracklets if x['tracklet_id'] == tid), None)
        if t is None:
            continue
        dists = t['dists']
        pts = t['pts']
        first_gt2 = next((i for i, d in enumerate(dists) if d > err_thresh), None)
        first_gt1 = next((i for i, d in enumerate(dists) if d > 1.0), None)
        special[str(tid)] = {
            'num_frames': t['num_frames'],
            'success': round(t['success'], 2),
            'precision': round(t['precision'], 2),
            'mean_err': round(t['mean_err'], 3),
            'p95_err': round(t['p95_err'], 2),
            'max_err': round(t['max_err'], 2),
            'first_frame_gt1m': first_gt1,
            'first_frame_gt1m_pts': pts[first_gt1] if first_gt1 is not None else None,
            'first_frame_gt2m': first_gt2,
            'first_frame_gt2m_pts': pts[first_gt2] if first_gt2 is not None else None,
            'frames_gt2m': int(sum(1 for d in dists if d > err_thresh)),
            'final_err': round(dists[-1], 3),
        }

    # 3. Post-zero-echo re-acquisition analysis
    # A zero-echo run is a maximal contiguous block [s, e] (s >= 1) where pts[f] == 0
    # and there is at least one subsequent non-zero frame (e + 1 < num_frames).
    ze_runs = []
    for t in tracklets:
        pts = t['pts']
        dists = t['dists']
        ious = t['ious']
        n = len(pts)
        f = 1
        while f < n:
            if pts[f] == 0:
                s = f
                while f < n and pts[f] == 0:
                    f += 1
                e = f - 1  # inclusive end of zero-echo run
                if f < n:
                    # f is the first non-zero-echo frame after the run
                    pre_err = dists[s - 1]
                    exit_err = dists[e]
                    first_nz_err = dists[f]
                    first_nz_iou = ious[f]
                    win5 = dists[f:min(n, f + 5)]
                    win10 = dists[f:min(n, f + 10)]
                    rem = dists[f:]
                    # frames until <= 2.0m starting from f (0 means already <=2m at f)
                    rec_idx_2m = next((k for k, d in enumerate(rem) if d <= err_thresh), None)
                    rec_idx_1m = next((k for k, d in enumerate(rem) if d <= 1.0), None)
                    ze_runs.append({
                        'tracklet_id': t['tracklet_id'],
                        'start': s,
                        'end': e,
                        'run_len': e - s + 1,
                        'pre_err': pre_err,
                        'exit_err': exit_err,
                        'first_nz_err': first_nz_err,
                        'first_nz_iou': first_nz_iou,
                        'ok_at_1st_2m': first_nz_err <= err_thresh,
                        'ok_within_5_2m': min(win5) <= err_thresh,
                        'ok_within_10_2m': min(win10) <= err_thresh,
                        'ok_ever_2m': rec_idx_2m is not None,
                        'ok_at_1st_1m': first_nz_err <= 1.0,
                        'ok_within_5_1m': min(win5) <= 1.0,
                        'ok_ever_1m': rec_idx_1m is not None,
                        'frames_to_reacq_2m': rec_idx_2m,
                        'frames_to_reacq_1m': rec_idx_1m,
                    })
            else:
                f += 1

    def summarize_ze(runs):
        m = len(runs)
        if m == 0:
            return {'count': 0}
        rec2_frames = [r['frames_to_reacq_2m'] for r in runs if r['frames_to_reacq_2m'] is not None]
        return {
            'count': m,
            'mean_run_len': round(float(np.mean([r['run_len'] for r in runs])), 2),
            'mean_exit_err': round(float(np.mean([r['exit_err'] for r in runs])), 3),
            'mean_first_nz_err': round(float(np.mean([r['first_nz_err'] for r in runs])), 3),
            'reacq_1st_frame_2m_pct': round(100.0 * sum(r['ok_at_1st_2m'] for r in runs) / m, 2),
            'reacq_within_5f_2m_pct': round(100.0 * sum(r['ok_within_5_2m'] for r in runs) / m, 2),
            'reacq_within_10f_2m_pct': round(100.0 * sum(r['ok_within_10_2m'] for r in runs) / m, 2),
            'reacq_ever_2m_pct': round(100.0 * sum(r['ok_ever_2m'] for r in runs) / m, 2),
            'reacq_1st_frame_1m_pct': round(100.0 * sum(r['ok_at_1st_1m'] for r in runs) / m, 2),
            'reacq_within_5f_1m_pct': round(100.0 * sum(r['ok_within_5_1m'] for r in runs) / m, 2),
            'mean_frames_to_reacq_2m_if_recovered': round(float(np.mean(rec2_frames)), 2) if rec2_frames else None,
        }

    # Subsets of zero-echo runs:
    # (a) all zero-echo runs followed by non-zero
    # (b) on-target before zero-echo (pre_err <= 2.0m)
    # (c) drifted during zero-echo (pre_err <= 2.0m AND exit_err > 2.0m) -> true re-acquisition test!
    # (d) exited zero-echo with err > 2.0m (regardless of pre_err)
    ze_summary = {
        'all_runs': summarize_ze(ze_runs),
        'pre_on_target_runs': summarize_ze([r for r in ze_runs if r['pre_err'] <= err_thresh]),
        'drifted_during_ze_runs': summarize_ze([r for r in ze_runs if r['pre_err'] <= err_thresh and r['exit_err'] > err_thresh]),
        'exit_gt2m_runs': summarize_ze([r for r in ze_runs if r['exit_err'] > err_thresh]),
    }

    # 4. Excursion recovery analysis: episodes where dist > 2.0m
    # An episode starts at frame s where dist[s] > 2.0m and (s == 0 or dist[s-1] <= 2.0m),
    # and ends at first frame r > s where dist[r] <= 2.0m (duration = r - s frames),
    # or is unrecovered (censored) if it stays > 2.0m until the end of the tracklet.
    episodes = []
    for t in tracklets:
        dists = t['dists']
        n = len(dists)
        f = 0
        while f < n:
            if dists[f] > err_thresh:
                s = f
                while f < n and dists[f] > err_thresh:
                    f += 1
                recovered = (f < n)
                dur = f - s  # number of consecutive frames with err > 2.0m before returning <= 2.0m (or ending)
                episodes.append({
                    'tracklet_id': t['tracklet_id'],
                    'start_frame': s,
                    'end_frame': f - 1,
                    'duration_frames': dur,
                    'recovered': recovered,
                    'max_err': float(max(dists[s:f])),
                    'start_pts': t['pts'][s],
                })
            else:
                f += 1

    rec_eps = [e for e in episodes if e['recovered']]
    unrec_eps = [e for e in episodes if not e['recovered']]
    rec_durs = [e['duration_frames'] for e in rec_eps]
    unrec_durs = [e['duration_frames'] for e in unrec_eps]
    all_durs = [e['duration_frames'] for e in episodes]

    excursion_summary = {
        'threshold_m': err_thresh,
        'total_episodes': len(episodes),
        'recovered_episodes': len(rec_eps),
        'unrecovered_episodes': len(unrec_eps),
        'recovery_rate_pct': round(100.0 * len(rec_eps) / len(episodes), 2) if episodes else 100.0,
        'recovered_mean_frames': round(float(np.mean(rec_durs)), 2) if rec_durs else None,
        'recovered_median_frames': round(float(np.median(rec_durs)), 2) if rec_durs else None,
        'recovered_max_frames': int(max(rec_durs)) if rec_durs else None,
        'unrecovered_mean_remaining_frames': round(float(np.mean(unrec_durs)), 2) if unrec_durs else None,
        'all_episodes_mean_duration_censored': round(float(np.mean(all_durs)), 2) if all_durs else 0.0,
        'total_frames_gt2m': int(sum(all_durs)),
        'tracklets_with_any_gt2m': len(set(e['tracklet_id'] for e in episodes)),
        'tracklets_permanently_lost': len(set(e['tracklet_id'] for e in unrec_eps)),
    }

    macro_s = float(np.mean([t['success'] for t in tracklets]))
    median_s = float(np.median([t['success'] for t in tracklets]))

    return {
        'macro_mean_success': round(macro_s, 2),
        'median_success': round(median_s, 2),
        'drop_4_106': {
            'success': round(drop_4_106['success'], 2),
            'precision': round(drop_4_106['precision'], 2),
            'mean_err': round(drop_4_106['mean_err'], 3),
            'p95_err': round(drop_4_106['p95_err'], 2),
        },
        'special_tracklets': special,
        'zero_echo_reacquisition': ze_summary,
        'excursion_gt2m_recovery': excursion_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ep95-ckpt', required=True, help='Path to original SiamMo Ep95 checkpoint')
    parser.add_argument('--kitti-dir', default='/home/cjiayi461_gmail_com/data/kitti/training')
    parser.add_argument('--out', default='work_dirs/verify_40ep_diagnostics/ep95_recovery_comparison.json')
    args = parser.parse_args()

    repo_root = osp.dirname(osp.dirname(osp.abspath(__file__)))
    s1 = osp.join(repo_root, 'work_dirs', 'prelim_stage1_e40_s42')
    s2 = osp.join(repo_root, 'work_dirs', 'gaussian_stfa_stage2_e40_s42')

    arms = [
        ('siammo_ep95', osp.join(repo_root, 'configs/gaussian_stfa/kitti_car_baseline.py'), args.ep95_ckpt),
        ('baseline_40ep_ep30', osp.join(repo_root, 'configs/gaussian_stfa/kitti_car_baseline.py'),
         osp.join(s1, 'baseline/best_precision_epoch_30.pth')),
        ('iso_gaussian_40ep_ep15', osp.join(repo_root, 'configs/gaussian_stfa/kitti_car_iso_gaussian.py'),
         osp.join(s2, 'iso_gaussian/best_precision_epoch_15.pth')),
        ('gaussian_40ep_ep25', osp.join(repo_root, 'configs/gaussian_stfa/kitti_car_gaussian.py'),
         osp.join(s1, 'gaussian/best_precision_epoch_25.pth')),
    ]

    # Build Test sampler once
    base_cfg = Config.fromfile(arms[0][1])
    base_cfg.test_dataset['dataset']['path'] = args.kitti_dir
    sampler = DATASETS.build(base_cfg.test_dataset)
    print(f'[Info] Precomputing target point counts for {len(sampler)} Test tracklets ...')
    cached_counts = precompute_target_point_counts(sampler)

    summary = {}
    for name, cfg_path, ckpt_path in arms:
        if not osp.exists(ckpt_path):
            print(f'[WARN] Missing checkpoint for {name}: {ckpt_path}, skipping.')
            continue
        print(f'\n[Eval] Running {name} ({ckpt_path}) ...')
        model, _ = load_model(cfg_path, ckpt_path, args.kitti_dir)
        res = run_closed_loop(model, sampler, cached_counts, eval_single_step=True)
        diag = analyze_recovery_and_zero_echo(res['tracklets'], err_thresh=2.0)

        cl = res['closed_loop_all']
        nz = res['closed_loop_nonzero_echo']
        ze = res['closed_loop_zero_echo']
        ss = res['single_step_all']
        summary[name] = {
            'checkpoint': ckpt_path,
            'closed_loop': {
                'success': round(cl['success'], 2),
                'precision': round(cl['precision'], 2),
                'mean_err': round(cl['mean_err'], 3),
                'p90_err': round(cl['p90_err'], 2),
                'p95_err': round(cl['p95_err'], 2),
                'count': cl['count'],
            },
            'nonzero_echo': {
                'success': round(nz['success'], 2),
                'precision': round(nz['precision'], 2),
                'p95_err': round(nz['p95_err'], 2),
                'count': nz['count'],
            },
            'zero_echo': {
                'success': round(ze['success'], 2),
                'precision': round(ze['precision'], 2),
                'mean_err': round(ze['mean_err'], 3),
                'count': ze['count'],
            },
            'single_step': {
                'success': round(ss['success'], 2),
                'precision': round(ss['precision'], 2),
            },
            'fps': round(res['fps'], 1),
            **diag,
        }
        print(f"  CL: {cl['success']:.2f}/{cl['precision']:.2f} | Mean: {cl['mean_err']:.3f}m | P95: {cl['p95_err']:.2f}m | NZ-P95: {nz['p95_err']:.2f}m | SS: {ss['success']:.2f}/{ss['precision']:.2f}")
        print(f"  #4: {diag['special_tracklets']['4']}")
        print(f"  #106: {diag['special_tracklets']['106']}")
        print(f"  Excursion >2m: {diag['excursion_gt2m_recovery']}")
        print(f"  ZE reacq (drifted): {diag['zero_echo_reacquisition']['drifted_during_ze_runs']}")

        del model
        torch.cuda.empty_cache()

    os.makedirs(osp.dirname(osp.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\n[Done] Saved comparison report to {args.out}')


if __name__ == '__main__':
    main()
