#!/usr/bin/env python3
"""Full 125-epoch evaluation suite for Gaussian-STFA vs Baseline:
- Valid (17-18) & Test (19-20) on fixed epoch_125.pth, best_precision_*.pth, and milestone_epoch_{80,100}.pth
- 4 causal direction interventions (none, iso_area, rot90, shuffle_angle) on gaussian epoch_125.pth (Valid & Test)
- Per-tracklet & hard-case breakdown on Test: #4, #106, 118-tracklet (drop #4/#106), zero-echo re-acquisition, >2m recovery frames
- Generates Markdown report, CSVs, JSONs, and COMPLETE_EP125.json with SHA-256 manifest.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import os.path as osp
import sys
import time
from pathlib import Path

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
from eval_ablation import evaluate_model
from scripts.eval_ep95_recovery import analyze_recovery_and_zero_echo, precompute_target_point_counts, run_closed_loop


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def build_samplers(kitti_dir: str):
    cfg = Config.fromfile(osp.join(REPO_ROOT, 'configs/gaussian_stfa/kitti_car_baseline.py'))
    cfg.val_dataset['dataset']['path'] = kitti_dir
    cfg.test_dataset['dataset']['path'] = kitti_dir
    val_s = DATASETS.build(cfg.val_dataset)
    test_s = DATASETS.build(cfg.test_dataset)
    return val_s, test_s


def find_best_ckpt(arm_dir: Path) -> Path:
    bests = sorted(arm_dir.glob('best_precision_epoch_*.pth'), key=lambda p: p.stat().st_mtime, reverse=True)
    return bests[0] if bests else (arm_dir / 'epoch_125.pth')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kitti-dir', required=True)
    ap.add_argument('--resume-root', required=True, help='e.g. work_dirs/ep125_resume')
    ap.add_argument('--stage1-40ep-root', default='work_dirs/prelim_stage1_e40_s42')
    args = ap.parse_args()

    root = Path(args.resume_root)
    out_dir = root / 'reports'
    out_dir.mkdir(parents=True, exist_ok=True)

    print('[Ep125Eval] Building Valid (17-18) and Test (19-20) samplers...', flush=True)
    val_sampler, test_sampler = build_samplers(args.kitti_dir)
    test_counts = precompute_target_point_counts(test_sampler)

    # Collect checkpoints to evaluate
    eval_items = []
    core_weights = {}
    for arm in ('baseline', 'gaussian'):
        adir = root / arm
        cfg_path = osp.join(REPO_ROOT, f'configs/gaussian_stfa/kitti_car_{arm}.py')
        ep125 = adir / 'epoch_125.pth'
        best_p = find_best_ckpt(adir)
        assert ep125.exists(), f'Missing {ep125}'
        core_weights[f'{arm}/epoch_125.pth'] = {'path': str(ep125), 'size': ep125.stat().st_size, 'sha256': sha256(ep125)}
        core_weights[f'{arm}/{best_p.name}'] = {'path': str(best_p), 'size': best_p.stat().st_size, 'sha256': sha256(best_p)}

        eval_items.append((f'{arm}_ep125', arm, cfg_path, ep125, True))
        if best_p.name != 'epoch_125.pth':
            eval_items.append((f'{arm}_best ({best_p.stem.split("_")[-1]})', arm, cfg_path, best_p, True))
        for ms in (80, 100):
            mp = adir / f'milestone_epoch_{ms}.pth'
            if mp.exists():
                eval_items.append((f'{arm}_ep{ms}', arm, cfg_path, mp, False))

    # Also include 40ep reference checkpoints if available
    s1 = Path(args.stage1_40ep_root)
    for tag, arm, rel in [
        ('baseline_ep40_ref', 'baseline', 'baseline/epoch_40.pth'),
        ('baseline_40ep_best30', 'baseline', 'baseline/best_precision_epoch_30.pth'),
        ('gaussian_ep40_ref', 'gaussian', 'gaussian/epoch_40.pth'),
        ('gaussian_40ep_best25', 'gaussian', 'gaussian/best_precision_epoch_25.pth'),
    ]:
        p = s1 / rel
        if p.exists():
            cfg_path = osp.join(REPO_ROOT, f'configs/gaussian_stfa/kitti_car_{arm}.py')
            eval_items.append((tag, arm, cfg_path, p, tag.endswith(('best30', 'best25'))))

    full_results = {'checkpoints': {}, 'interventions_ep125': {}, 'hard_cases_test': {}}
    summary_rows = []
    per_tracklet_rows = []

    for label, arm, cfg_path, ckpt_path, do_anatomy in eval_items:
        print(f'\n[Ep125Eval] Evaluating {label} ({ckpt_path})...', flush=True)
        cfg = Config.fromfile(cfg_path)
        model = MODELS.build(cfg.model)
        load_checkpoint(model, str(ckpt_path), map_location='cpu', strict=True)
        model = model.cuda().eval()
        if hasattr(model.fuse, 'set_intervention'):
            model.fuse.set_intervention('none')

        full_results['checkpoints'][label] = {'arm': arm, 'checkpoint': str(ckpt_path), 'splits': {}}
        for split_name, sampler in [('val', val_sampler), ('test', test_sampler)]:
            torch.manual_seed(42)
            np.random.seed(42)
            res = evaluate_model(model, sampler, eval_single_step=True)
            full_results['checkpoints'][label]['splits'][split_name] = res
            cl = res['closed_loop_all']
            nz = res['closed_loop_nonzero_echo']
            ze = res['closed_loop_zero_echo']
            ss = res['single_step_all']
            summary_rows.append({
                'label': label, 'arm': arm, 'split': split_name, 'ckpt': ckpt_path.name,
                'cl_success': round(cl['success'], 2), 'cl_precision': round(cl['precision'], 2),
                'mean_err_m': round(cl['mean_err'], 3), 'cl_p95_m': round(cl['p95_err'], 3),
                'nz_p95_m': round(nz['p95_err'], 3),
                'ze_success': round(ze['success'], 2), 'ze_precision': round(ze['precision'], 2),
                'ss_success': round(ss['success'], 2), 'ss_precision': round(ss['precision'], 2),
                'fps': round(res['fps'], 1),
            })

        # Hard-case & per-tracklet anatomy on Test
        if do_anatomy or label in ('baseline_ep125', 'gaussian_ep125'):
            torch.manual_seed(42)
            np.random.seed(42)
            tr_res = run_closed_loop(model, test_sampler, test_counts, eval_single_step=False)
            anatomy = analyze_recovery_and_zero_echo(tr_res['tracklets'], err_thresh=2.0)
            full_results['hard_cases_test'][label] = anatomy
            for tr in tr_res['tracklets']:
                per_tracklet_rows.append({
                    'label': label, 'tracklet_id': tr['tracklet_id'], 'num_frames': tr['num_frames'],
                    'success': round(tr['success'], 2), 'precision': round(tr['precision'], 2),
                    'mean_err': round(tr['mean_err'], 4), 'p95_err': round(tr['p95_err'], 4),
                    'max_err': round(tr['max_err'], 4),
                })

        # 4 causal direction interventions on gaussian_ep125 (BOTH Valid and Test)
        if label == 'gaussian_ep125':
            for split_name, sampler in [('val', val_sampler), ('test', test_sampler)]:
                full_results['interventions_ep125'][split_name] = {}
                for iv in ('none', 'iso_area', 'rot90', 'shuffle_angle'):
                    torch.manual_seed(42)
                    np.random.seed(42)
                    model.fuse.set_intervention(iv)
                    iv_res = evaluate_model(model, sampler, eval_single_step=True)
                    full_results['interventions_ep125'][split_name][iv] = iv_res
            model.fuse.set_intervention('none')

        del model
        torch.cuda.empty_cache()

    # Write JSON & CSV outputs
    (out_dir / 'ep125_full_results.json').write_text(json.dumps(full_results, indent=2), encoding='utf-8')
    with (out_dir / 'ep125_summary_table.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (out_dir / 'ep125_per_tracklet_test.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(per_tracklet_rows[0].keys()))
        w.writeheader()
        w.writerows(per_tracklet_rows)

    # Generate concise Markdown report
    lines = [
        '# Gaussian-STFA vs Baseline · Ep40 → Ep125 Continuation Report',
        '',
        '## 1. Main Metrics (Valid 17–18 & Test 19–20)',
        '',
        '| Model / Node | Split | CL Success | CL Precision | Mean Err (m) | CL P95 (m) | NZ-Echo P95 (m) | Single-Step S/P | FPS |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['label']}` | {r['split']} | {r['cl_success']:.2f} | {r['cl_precision']:.2f} | "
            f"{r['mean_err_m']:.3f} | {r['cl_p95_m']:.2f} | {r['nz_p95_m']:.2f} | "
            f"{r['ss_success']:.2f} / {r['ss_precision']:.2f} | {r['fps']:.1f} |"
        )

    lines += [
        '',
        '## 2. Causal Direction Interventions on `gaussian_ep125` (Valid & Test)',
        '',
        '| Split | Intervention | CL Success | CL Precision | Mean Err (m) | CL P95 (m) | Single-Step S/P |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for sp in ('val', 'test'):
        for iv in ('none', 'iso_area', 'rot90', 'shuffle_angle'):
            r = full_results['interventions_ep125'][sp][iv]
            cl = r['closed_loop_all']
            ss = r['single_step_all']
            lines.append(
                f"| {sp} | `{iv}` | {cl['success']:.2f} | {cl['precision']:.2f} | "
                f"{cl['mean_err']:.3f} | {cl['p95_err']:.2f} | {ss['success']:.2f} / {ss['precision']:.2f} |"
            )

    lines += [
        '',
        '## 3. Hard-Case Anatomy on Test (#4, #106, 118-Tracklet, Zero-Echo Re-acq, >2m Recovery)',
        '',
        '| Model / Node | 118-Tracklet (drop #4/#106) S/P | #4 S / MaxErr | #106 S / MaxErr | ZE Drifted Re-acq ≤2m (within 5f %) | >2m Episodes (Rec / Total, Med Frames) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for label, hc in full_results['hard_cases_test'].items():
        d118 = hc['drop_4_106']
        t4 = hc['special_tracklets'].get('4', {})
        t106 = hc['special_tracklets'].get('106', {})
        ze = hc['zero_echo_reacquisition']['drifted_during_ze_runs']
        ex = hc['excursion_gt2m_recovery']
        ze_str = f"{ze.get('reacq_within_5f_2m_pct', 'N/A')}% (n={ze.get('count', 0)})"
        ex_str = f"{ex['recovered_episodes']}/{ex['total_episodes']} (med={ex['recovered_median_frames']})"
        lines.append(
            f"| `{label}` | {d118['success']:.2f} / {d118['precision']:.2f} | "
            f"{t4.get('success','N/A')} / {t4.get('max_err','N/A')}m | "
            f"{t106.get('success','N/A')} / {t106.get('max_err','N/A')}m | "
            f"{ze_str} | {ex_str} |"
        )

    (out_dir / 'Gaussian_STFA_Ep125_Report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    # Build COMPLETE_EP125.json manifest
    artifact_hashes = {}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix in ('.json', '.csv', '.md', '.log') and p.name != 'COMPLETE_EP125.json':
            artifact_hashes[p.relative_to(root).as_posix()] = {'size': p.stat().st_size, 'sha256': sha256(p)}

    manifest = {
        'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'files': artifact_hashes,
        'core_weights': core_weights,
    }
    (root / 'COMPLETE_EP125.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('[Ep125Eval] ALL DONE -> COMPLETE_EP125.json written.', flush=True)


if __name__ == '__main__':
    main()
