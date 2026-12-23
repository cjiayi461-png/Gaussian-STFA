#!/usr/bin/env python3
"""Pure-inference authenticity & stability verification suite for 40-epoch Gaussian-STFA.

Strictly read-only on all existing weights and evaluation files.
Saves all new CSV/JSON outputs into `work_dirs/verify_40ep_diagnostics/`.
"""
import argparse
import csv
import glob
import json
import math
import os
import os.path as osp
import time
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


REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
OUT_DIR = osp.join(REPO_ROOT, 'work_dirs', 'verify_40ep_diagnostics')
STAGE1_ROOT = osp.join(REPO_ROOT, 'work_dirs', 'prelim_stage1_e40_s42')
STAGE2_ROOT = osp.join(REPO_ROOT, 'work_dirs', 'gaussian_stfa_stage2_e40_s42')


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


def build_sampler(cfg, split: str):
    ds_cfg = cfg.val_dataset if split == 'val' else cfg.test_dataset
    return DATASETS.build(ds_cfg)


def precompute_target_point_counts(sampler):
    """Cache ground-truth box point counts once per split to speed up repeated evals."""
    counts = []
    for idx in range(len(sampler)):
        seq = sampler[idx]
        seq_counts = [count_points_in_box(f['pc'], f['3d_bbox']) for f in seq]
        counts.append(seq_counts)
    return counts


@torch.no_grad()
def eval_per_tracklet(model, sampler, cached_counts, eval_single_step: bool = False):
    """Run closed-loop (and optionally single-step) evaluation returning frame-level & tracklet-level records."""
    model.eval()
    tracklet_records = []
    all_ious, all_dists = [], []
    nz_ious, nz_dists = [], []
    z_ious, z_dists = [], []
    ss_ious, ss_dists = [], []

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
        tracklet_records.append({
            'tracklet_id': t_idx,
            'num_frames': len(seq),
            'success': tm['success'],
            'precision': tm['precision'],
            'mean_err': tm['mean_err'],
            'max_err': float(max(t_dists)) if t_dists else 0.0,
            'p95_err': tm['p95_err'],
            'ious': t_ious,
            'dists': t_dists,
        })

    out = {
        'closed_loop_all': compute_success_precision(all_ious, all_dists),
        'closed_loop_nonzero_echo': compute_success_precision(nz_ious, nz_dists),
        'closed_loop_zero_echo': compute_success_precision(z_ious, z_dists),
        'tracklets': tracklet_records,
    }
    if eval_single_step:
        out['single_step_all'] = compute_success_precision(ss_ious, ss_dists)
    return out


def check1_audit_existing_reports():
    """Check 1: Verify protocol consistency & extract missing fields from existing 7 JSON reports."""
    report_map = {
        'baseline': osp.join(STAGE1_ROOT, 'reports', 'baseline_test.json'),
        'local_attn': osp.join(STAGE2_ROOT, 'reports', 'local_attn_test.json'),
        'offset_only': osp.join(STAGE1_ROOT, 'reports', 'offset_only_test.json'),
        'iso_gaussian': osp.join(STAGE2_ROOT, 'reports', 'iso_gaussian_test.json'),
        'laplace': osp.join(STAGE2_ROOT, 'reports', 'laplace_test.json'),
        'wendland': osp.join(STAGE2_ROOT, 'reports', 'wendland_test.json'),
        'gaussian': osp.join(STAGE1_ROOT, 'reports', 'gaussian_test_interventions.json'),
    }
    rows = []
    for arm, path in report_map.items():
        d = json.load(open(path))
        r = d['runs']['none']
        cl = r['closed_loop_all']
        nz = r['closed_loop_nonzero_echo']
        ze = r['closed_loop_zero_echo']
        ss = r['single_step_all']
        rows.append({
            'arm': arm,
            'config': d['config'],
            'checkpoint': osp.basename(d['checkpoint']),
            'checkpoint_full': d['checkpoint'],
            'split': d['split'],
            'cl_frames': cl['count'],
            'cl_success': round(cl['success'], 2),
            'cl_precision': round(cl['precision'], 2),
            'cl_mean_err': round(cl['mean_err'], 3),
            'cl_p95': round(cl['p95_err'], 2),
            'nz_p95': round(nz['p95_err'], 2),
            'ze_success': round(ze['success'], 2),
            'ss_success': round(ss['success'], 2),
            'ss_precision': round(ss['precision'], 2),
            'fps': round(r['fps'], 1),
        })
    out_path = osp.join(OUT_DIR, 'check1_protocol_audit.json')
    with open(out_path, 'w') as f:
        json.dump(rows, f, indent=2)
    print(f'[Check 1] Saved protocol audit to {out_path}')
    return rows


@torch.no_grad()
def check2_intervention_assertion(model, sampler, n_samples: int = 120):
    """Hard forward assertion comparing spatial_bias and single-step (dx, dy) mm diffs across interventions."""
    model.eval()
    sample_inputs = []
    for t_idx in range(len(sampler)):
        seq = sampler[t_idx]
        if len(seq) < 2:
            continue
        wlh = (
            model.wlh_mlp(
                torch.as_tensor(seq[0]['3d_bbox'].wlh, dtype=torch.float32).cuda().unsqueeze(0)
            )
            if model.config.box_aware
            else None
        )
        for f_id in range(1, len(seq)):
            gt_prev = seq[f_id - 1]['3d_bbox']
            data_dict, _ = model.build_input_dict(seq, f_id, [gt_prev])
            sample_inputs.append((data_dict, wlh))
            if len(sample_inputs) >= n_samples:
                break
        if len(sample_inputs) >= n_samples:
            break

    def run_and_capture(iv_name: str):
        torch.manual_seed(42)
        model.fuse.set_intervention(iv_name)
        biases = {0: [], 1: [], 2: []}
        orig_fns = {}
        for s_idx, matcher in enumerate((model.fuse.matcher0, model.fuse.matcher1, model.fuse.matcher2)):
            orig_fn = matcher._compute_spatial_bias
            orig_fns[s_idx] = orig_fn

            def make_wrapper(fn, idx):
                def wrapped(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    biases[idx].append(out.detach().cpu())
                    return out
                return wrapped

            matcher._compute_spatial_bias = make_wrapper(orig_fn, s_idx)

        preds = []
        try:
            for data_dict, wlh in sample_inputs:
                coors = model.inference(data_dict, wlh).detach().cpu().numpy()
                preds.append(coors)
        finally:
            for s_idx, matcher in enumerate((model.fuse.matcher0, model.fuse.matcher1, model.fuse.matcher2)):
                matcher._compute_spatial_bias = orig_fns[s_idx]

        return np.stack(preds, axis=0), {s: torch.cat(biases[s], dim=0) for s in (0, 1, 2)}

    base_preds, base_biases = run_and_capture('none')
    summary = {'n_samples': len(sample_inputs), 'interventions': {}}
    for iv in ('iso_area', 'rot90', 'shuffle_angle'):
        iv_preds, iv_biases = run_and_capture(iv)
        dxy_mm = np.linalg.norm(iv_preds[:, :2] - base_preds[:, :2], axis=1) * 1000.0
        dyaw_deg = np.abs(iv_preds[:, 3] - base_preds[:, 3])
        bias_stats = {}
        for s in (0, 1, 2):
            diff = (iv_biases[s] - base_biases[s]).abs()
            bias_stats[f's{s}_mean_abs'] = float(diff.mean().item())
            bias_stats[f's{s}_max_abs'] = float(diff.max().item())
        summary['interventions'][iv] = {
            'spatial_bias_diff': bias_stats,
            'dxy_mean_mm': float(dxy_mm.mean()),
            'dxy_p95_mm': float(np.percentile(dxy_mm, 95)),
            'dxy_max_mm': float(dxy_mm.max()),
            'dyaw_mean_deg': float(dyaw_deg.mean()),
            'dyaw_max_deg': float(dyaw_deg.max()),
        }
    model.fuse.set_intervention('none')
    out_path = osp.join(OUT_DIR, 'check2_intervention_assertion.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'[Check 2] Saved intervention forward assertion to {out_path}')
    return summary


def summarize_tracklet_anatomy(per_arm_results, cached_counts):
    """Compute macro mean, median, W/T/L, top-3 diverging tracklets, and leave-top-k-out metrics."""
    arms = list(per_arm_results.keys())
    n_t = len(per_arm_results['gaussian_none']['tracklets'])

    # Save full per-tracklet CSV
    csv_path = osp.join(OUT_DIR, 'check2_per_tracklet_test.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['arm', 'tracklet_id', 'num_frames', 'success', 'precision', 'mean_err', 'max_err', 'p95_err'])
        for arm in arms:
            for tr in per_arm_results[arm]['tracklets']:
                w.writerow([
                    arm, tr['tracklet_id'], tr['num_frames'],
                    f"{tr['success']:.2f}", f"{tr['precision']:.2f}",
                    f"{tr['mean_err']:.4f}", f"{tr['max_err']:.4f}", f"{tr['p95_err']:.4f}",
                ])

    macro_summary = {}
    for arm in arms:
        trs = per_arm_results[arm]['tracklets']
        s_arr = np.array([t['success'] for t in trs])
        p_arr = np.array([t['precision'] for t in trs])
        m_arr = np.array([t['mean_err'] for t in trs])
        macro_summary[arm] = {
            'num_tracklets': len(trs),
            'overall_S': round(per_arm_results[arm]['closed_loop_all']['success'], 2),
            'overall_P': round(per_arm_results[arm]['closed_loop_all']['precision'], 2),
            'overall_P95': round(per_arm_results[arm]['closed_loop_all']['p95_err'], 2),
            'macro_mean_S': round(float(s_arr.mean()), 2),
            'median_S': round(float(np.median(s_arr)), 2),
            'macro_mean_P': round(float(p_arr.mean()), 2),
            'median_P': round(float(np.median(p_arr)), 2),
            'median_err': round(float(np.median(m_arr)), 3),
        }

    # Win / Tie / Loss of gaussian_none vs baseline, iso_gaussian, gaussian_rot90, laplace
    wtl = {}
    top3_diverging = {}
    g_trs = per_arm_results['gaussian_none']['tracklets']
    for cmp_arm in ('baseline', 'iso_gaussian', 'gaussian_rot90', 'laplace'):
        c_trs = per_arm_results[cmp_arm]['tracklets']
        win, tie, loss = 0, 0, 0
        diffs = []
        for idx in range(n_t):
            gs, cs = g_trs[idx]['success'], c_trs[idx]['success']
            d = gs - cs
            if abs(d) < 0.5:
                tie += 1
            elif d > 0:
                win += 1
            else:
                loss += 1

            # Find first frame where error diverges significantly (> 0.5m diff)
            g_dists, c_dists = g_trs[idx]['dists'], c_trs[idx]['dists']
            div_frame, div_pts = -1, -1
            for fi in range(1, len(g_dists)):
                if abs(c_dists[fi] - g_dists[fi]) > 0.5:
                    div_frame = fi
                    div_pts = int(cached_counts[idx][fi])
                    break

            # Weight by num_frames so we capture biggest contributors to overall test gap
            frame_impact = abs(d) * g_trs[idx]['num_frames']
            diffs.append({
                'tracklet_id': idx,
                'num_frames': g_trs[idx]['num_frames'],
                'delta_S_gauss_minus_cmp': round(d, 2),
                'frame_weighted_impact': round(frame_impact, 1),
                'gaussian_S': round(gs, 2),
                'gaussian_max_err': round(g_trs[idx]['max_err'], 2),
                'cmp_S': round(cs, 2),
                'cmp_max_err': round(c_trs[idx]['max_err'], 2),
                'first_diverge_frame': div_frame,
                'target_pts_at_diverge': div_pts,
            })
        wtl[f'gaussian_vs_{cmp_arm}'] = {'win': win, 'tie': tie, 'loss': loss}
        diffs.sort(key=lambda x: x['frame_weighted_impact'], reverse=True)
        top3_diverging[f'gaussian_vs_{cmp_arm}'] = diffs[:3]

    # Leave-top-1 and leave-top-2 out (using top diverging tracklets of gaussian vs baseline)
    top_ids_vs_base = [x['tracklet_id'] for x in top3_diverging['gaussian_vs_baseline']]
    leave_out = {}
    for k in (1, 2):
        drop_set = set(top_ids_vs_base[:k])
        lo_res = {}
        for arm in arms:
            ious, dists = [], []
            for tr in per_arm_results[arm]['tracklets']:
                if tr['tracklet_id'] in drop_set:
                    continue
                ious.extend(tr['ious'])
                dists.extend(tr['dists'])
            m = compute_success_precision(ious, dists)
            lo_res[arm] = {
                'success': round(m['success'], 2),
                'precision': round(m['precision'], 2),
                'p95_err': round(m['p95_err'], 2),
                'frames': m['count'],
            }
        leave_out[f'drop_top{k}_ids_{sorted(drop_set)}'] = lo_res

    out = {
        'macro_summary': macro_summary,
        'win_tie_loss': wtl,
        'top3_diverging': top3_diverging,
        'leave_top_out': leave_out,
    }
    out_path = osp.join(OUT_DIR, 'check2_tracklet_anatomy.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'[Check 2] Saved tracklet anatomy to {out_path}')
    return out


def parse_val_scores_from_scalars(arm_dir: str):
    """Map epoch -> (val_success, val_precision) from mmengine scalars.json."""
    val_map = {}
    for jf in sorted(glob.glob(osp.join(arm_dir, '*', 'vis_data', 'scalars.json'))):
        with open(jf) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if 'success' in rec and 'precision' in rec:
                    ep = int(rec.get('step', 0))
                    val_map[ep] = {
                        'val_S': round(float(rec['success']), 2),
                        'val_P': round(float(rec['precision']), 2),
                    }
    return val_map


def check4_cross_epoch_scan(kitti_dir: str, test_sampler, cached_test_counts, stage1_mount: str):
    """Evaluate all available checkpoints among epochs [15, 20, 25, 30, 35, 40] on Test set."""
    target_epochs = [15, 20, 25, 30, 35, 40]
    arm_specs = {
        'baseline': {
            'cfg': osp.join(REPO_ROOT, 'configs/gaussian_stfa/kitti_car_baseline.py'),
            'dirs': [
                osp.join(STAGE1_ROOT, 'baseline'),
                osp.join(stage1_mount, 'home/cjiayi461_gmail_com/Gaussian-STFA/work_dirs/prelim_stage1_e40_s42/baseline'),
            ],
        },
        'iso_gaussian': {
            'cfg': osp.join(REPO_ROOT, 'configs/gaussian_stfa/kitti_car_iso_gaussian.py'),
            'dirs': [
                osp.join(STAGE2_ROOT, 'iso_gaussian'),
            ],
        },
        'gaussian': {
            'cfg': osp.join(REPO_ROOT, 'configs/gaussian_stfa/kitti_car_gaussian.py'),
            'dirs': [
                osp.join(STAGE1_ROOT, 'gaussian'),
                osp.join(stage1_mount, 'home/cjiayi461_gmail_com/Gaussian-STFA/work_dirs/prelim_stage1_e40_s42/gaussian'),
            ],
        },
    }

    scan_results = {}
    for arm, spec in arm_specs.items():
        val_map = parse_val_scores_from_scalars(spec['dirs'][0])
        arm_rows = []
        found_eps = {}
        for d in spec['dirs']:
            if not osp.isdir(d):
                continue
            for ep in target_epochs:
                if ep in found_eps:
                    continue
                cand = osp.join(d, f'epoch_{ep}.pth')
                if osp.isfile(cand):
                    found_eps[ep] = cand
            # Also check best_precision_epoch_*.pth if not already covered
            for bp in sorted(glob.glob(osp.join(d, 'best_precision_epoch_*.pth'))):
                ep = int(osp.basename(bp).split('_')[-1].split('.')[0])
                if ep not in found_eps:
                    found_eps[ep] = bp

        for ep in sorted(found_eps.keys()):
            ckpt = found_eps[ep]
            print(f'[Check 4] Evaluating {arm} epoch={ep} ({osp.basename(ckpt)}) ...')
            model, _ = load_model(spec['cfg'], ckpt, kitti_dir)
            if hasattr(model.fuse, 'set_intervention'):
                model.fuse.set_intervention('none')
            res = eval_per_tracklet(model, test_sampler, cached_test_counts, eval_single_step=False)
            cl = res['closed_loop_all']
            nz = res['closed_loop_nonzero_echo']
            arm_rows.append({
                'epoch': ep,
                'ckpt': osp.basename(ckpt),
                'val_S': val_map.get(ep, {}).get('val_S', None),
                'val_P': val_map.get(ep, {}).get('val_P', None),
                'test_S': round(cl['success'], 2),
                'test_P': round(cl['precision'], 2),
                'test_P95': round(cl['p95_err'], 2),
                'test_nz_P95': round(nz['p95_err'], 2),
            })
            del model
            torch.cuda.empty_cache()

        s_vals = [r['test_S'] for r in arm_rows]
        p_vals = [r['test_P'] for r in arm_rows]
        p95_vals = [r['test_P95'] for r in arm_rows]
        scan_results[arm] = {
            'checkpoints': arm_rows,
            'mean_std': {
                'n': len(arm_rows),
                'test_S_mean': round(float(np.mean(s_vals)), 2) if s_vals else 0.0,
                'test_S_std': round(float(np.std(s_vals)), 2) if s_vals else 0.0,
                'test_P_mean': round(float(np.mean(p_vals)), 2) if p_vals else 0.0,
                'test_P_std': round(float(np.std(p_vals)), 2) if p_vals else 0.0,
                'test_P95_mean': round(float(np.mean(p95_vals)), 2) if p95_vals else 0.0,
                'test_P95_std': round(float(np.std(p95_vals)), 2) if p95_vals else 0.0,
            },
        }

    out_path = osp.join(OUT_DIR, 'check4_cross_epoch_scan.json')
    with open(out_path, 'w') as f:
        json.dump(scan_results, f, indent=2)
    print(f'[Check 4] Saved cross-epoch scan to {out_path}')
    return scan_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kitti-dir', default=os.environ.get('KITTI_DATA_DIR', '/home/cjiayi461_gmail_com/data/kitti/training'))
    parser.add_argument('--stage1-mount', default='/mnt/stage1')
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()

    # Check 1
    audit_rows = check1_audit_existing_reports()
    ckpt_by_arm = {r['arm']: (r['config'], r['checkpoint_full']) for r in audit_rows}

    # Build Test & Valid samplers once
    base_cfg_path = osp.join(REPO_ROOT, 'configs/gaussian_stfa/kitti_car_baseline.py')
    base_cfg = Config.fromfile(base_cfg_path)
    for ds_key in ('val_dataset', 'test_dataset'):
        base_cfg[ds_key]['dataset']['path'] = args.kitti_dir

    test_sampler = build_sampler(base_cfg, 'test')
    val_sampler = build_sampler(base_cfg, 'val')
    cached_test_counts = precompute_target_point_counts(test_sampler)
    cached_val_counts = precompute_target_point_counts(val_sampler)
    print(f'Loaded Test ({len(test_sampler)} tracklets) & Valid ({len(val_sampler)} tracklets).')

    # Check 2A: Per-tracklet Test evaluation for 8 arms/interventions
    eval_specs = [
        ('baseline', 'baseline', None),
        ('offset_only', 'offset_only', 'none'),
        ('iso_gaussian', 'iso_gaussian', 'none'),
        ('gaussian_none', 'gaussian', 'none'),
        ('gaussian_iso_area', 'gaussian', 'iso_area'),
        ('gaussian_rot90', 'gaussian', 'rot90'),
        ('gaussian_shuffle_angle', 'gaussian', 'shuffle_angle'),
        ('laplace', 'laplace', 'none'),
    ]

    per_arm_results = {}
    loaded_gaussian_model = None
    for label, arm_key, iv in eval_specs:
        cfg_rel, ckpt_path = ckpt_by_arm[arm_key]
        cfg_abs = cfg_rel if osp.isabs(cfg_rel) else osp.join(REPO_ROOT, cfg_rel)
        ckpt_abs = ckpt_path if osp.isabs(ckpt_path) else osp.join(REPO_ROOT, ckpt_path)
        print(f'[Check 2] Running per-tracklet Test eval: {label} ...')
        if arm_key == 'gaussian' and loaded_gaussian_model is not None:
            model = loaded_gaussian_model
        else:
            model, _ = load_model(cfg_abs, ckpt_abs, args.kitti_dir)
            if arm_key == 'gaussian':
                loaded_gaussian_model = model
        torch.manual_seed(42)
        if iv is not None and hasattr(model.fuse, 'set_intervention'):
            model.fuse.set_intervention(iv)
        per_arm_results[label] = eval_per_tracklet(model, test_sampler, cached_test_counts, eval_single_step=False)
        if arm_key != 'gaussian':
            del model
            torch.cuda.empty_cache()

    summarize_tracklet_anatomy(per_arm_results, cached_test_counts)

    # Check 2B: Hard forward assertion on gaussian model
    check2_intervention_assertion(loaded_gaussian_model, test_sampler, n_samples=120)

    # Check 3: Valid set direction causal interventions on gaussian epoch 25
    val_interventions = {}
    for iv in ('none', 'iso_area', 'rot90', 'shuffle_angle'):
        print(f'[Check 3] Running Valid intervention: {iv} ...')
        torch.manual_seed(42)
        loaded_gaussian_model.fuse.set_intervention(iv)
        res = eval_per_tracklet(loaded_gaussian_model, val_sampler, cached_val_counts, eval_single_step=True)
        # Drop raw per-frame arrays for compact JSON
        val_interventions[iv] = {
            'closed_loop_all': res['closed_loop_all'],
            'closed_loop_nonzero_echo': res['closed_loop_nonzero_echo'],
            'closed_loop_zero_echo': res['closed_loop_zero_echo'],
            'single_step_all': res['single_step_all'],
        }
    del loaded_gaussian_model
    torch.cuda.empty_cache()

    with open(osp.join(OUT_DIR, 'check3_valid_interventions.json'), 'w') as f:
        json.dump(val_interventions, f, indent=2)
    print('[Check 3] Saved Valid interventions report.')

    # Check 4: Cross-epoch stability scan
    check4_cross_epoch_scan(args.kitti_dir, test_sampler, cached_test_counts, args.stage1_mount)

    elapsed_min = (time.time() - t_start) / 60.0
    print(f'\nALL 4 VERIFICATION CHECKS COMPLETE in {elapsed_min:.1f} min! Outputs in {OUT_DIR}')


if __name__ == '__main__':
    main()
