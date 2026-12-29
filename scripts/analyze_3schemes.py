#!/usr/bin/env python3
"""Comprehensive analysis & publication-grade figure generator for Gaussian-STFA v2 (3 Schemes).

Reads from <work_root>:
  - <work_root>/<arm>/*/vis_data/scalars.json   (MMEngine training & validation logs)
  - <work_root>/eval_json/<arm>_<ckpt>_<split>.json
  - <work_root>/per_frame/<arm>_<ckpt>_<split>_per_frame.csv

Produces under <work_root>/analysis/:
  - train_val_curves.csv
  - summary_main_table.csv
  - causal_interventions_table.csv
  - tracklet_anatomy_table.csv
  - density_stratified_table.csv
  - figures/fig1_train_val_curves.png
  - figures/fig2_mechanism_diagnostics.png
  - figures/fig3_milestone_and_causal.png
  - figures/fig4_error_cdf_and_density.png
  - Three_Schemes_Analysis_Report.md
"""
import argparse
import csv
import glob
import json
import os
import os.path as osp
from collections import defaultdict
from pathlib import Path

import numpy as np


ARM_LABELS = {
    'scheme1_rigid_geo': 'Scheme 1: s0 Rigid-SE(2) + Geo',
    'scheme2_s0_cosine': 'Scheme 2: s0 Cosine Ablation',
    'scheme3_sparse_gmm': 'Scheme 3: Sparse GMM KC',
}
ARM_COLORS = {
    'scheme1_rigid_geo': '#1f77b4',
    'scheme2_s0_cosine': '#ff7f0e',
    'scheme3_sparse_gmm': '#2ca02c',
}
CKPT_ORDER = ('ep40', 'ep60', 'ep80', 'ep100', 'best')

# Historical Ep125 / Ep80 reference anchors on KITTI Car Test 19-20
REF_BASELINE_EP80_S = 74.71
REF_BASELINE_EP80_P = 86.80
REF_V1_GAUSS_EP125_S = 71.91
REF_V1_GAUSS_EP125_P = 82.57


def compute_sp(ious, dists, n=21, max_acc=2.0, max_ov=1.0):
    ious = np.asarray(ious, dtype=np.float64)
    dists = np.asarray(dists, dtype=np.float64)
    if ious.size == 0:
        return dict(success=0.0, precision=0.0, count=0, mean_err=0.0, median_err=0.0, p95_err=0.0, lost_gt2m=0)
    prec_axis = np.linspace(0.0, max_acc, num=n)
    succ_axis = np.linspace(0.0, max_ov, num=n)
    prec = np.array([(dists <= t).mean() for t in prec_axis])
    succ = np.array([(ious >= t).mean() for t in succ_axis])
    trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    return dict(
        success=float(trapz(succ, x=succ_axis) * 100.0 / max_ov),
        precision=float(trapz(prec, x=prec_axis) * 100.0 / max_acc),
        count=int(ious.size),
        mean_err=float(dists.mean()),
        median_err=float(np.median(dists)),
        p95_err=float(np.percentile(dists, 95)),
        lost_gt2m=int((dists > 2.0).sum()),
    )


def write_csv(path: str, rows):
    os.makedirs(osp.dirname(osp.abspath(path)), exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def parse_scalars_logs(work_root: str):
    """Parse MMEngine scalars.json across all arms into per-epoch aggregated rows."""
    rows = []
    for arm in ARM_LABELS:
        arm_dir = osp.join(work_root, arm)
        scalar_files = sorted(glob.glob(osp.join(arm_dir, '**', 'scalars.json'), recursive=True))
        if not scalar_files:
            continue
        ep_train = defaultdict(lambda: defaultdict(list))
        ep_val = {}
        for sf in scalar_files:
            with open(sf, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if 'success' in rec or 'precision' in rec:
                        ep = int(rec.get('step', rec.get('epoch', 0)))
                        ep_val[ep] = {
                            'val_success': float(rec.get('success', 0.0)),
                            'val_precision': float(rec.get('precision', 0.0)),
                        }
                    elif 'epoch' in rec and ('loss' in rec or 'regression_loss' in rec):
                        ep = int(rec['epoch'])
                        for k in (
                            'loss',
                            'regression_loss',
                            'lr',
                            'grad_norm',
                            'train/diag_s0_tau',
                            'train/diag_s0_anisotropy_ratio',
                            'train/diag_s0_offset_norm_m',
                            'train/diag_s0_no_match_rate',
                            'train/diag_s0_fg_cell_frac',
                            'train/diag_rigid_trans_norm_m',
                            'train/diag_rigid_yaw_abs_deg',
                            'train/diag_hyp_entropy',
                        ):
                            if k in rec and rec[k] is not None:
                                ep_train[ep][k].append(float(rec[k]))

        all_eps = sorted(set(ep_train.keys()) | set(ep_val.keys()))
        for ep in all_eps:
            t_d = ep_train.get(ep, {})
            v_d = ep_val.get(ep, {})

            def _mean(k):
                vals = t_d.get(k, [])
                return round(float(np.mean(vals)), 6) if vals else ''

            rows.append(
                {
                    'arm': arm,
                    'epoch': ep,
                    'loss': _mean('loss'),
                    'regression_loss': _mean('regression_loss'),
                    'lr': _mean('lr'),
                    'grad_norm': _mean('grad_norm'),
                    's0_tau': _mean('train/diag_s0_tau'),
                    's0_aniso': _mean('train/diag_s0_anisotropy_ratio'),
                    's0_offset_m': _mean('train/diag_s0_offset_norm_m'),
                    's0_no_match': _mean('train/diag_s0_no_match_rate'),
                    's0_fg_frac': _mean('train/diag_s0_fg_cell_frac'),
                    'rigid_trans_m': _mean('train/diag_rigid_trans_norm_m'),
                    'rigid_yaw_deg': _mean('train/diag_rigid_yaw_abs_deg'),
                    'hyp_entropy': _mean('train/diag_hyp_entropy'),
                    'val_success': round(v_d['val_success'], 2) if 'val_success' in v_d else '',
                    'val_precision': round(v_d['val_precision'], 2) if 'val_precision' in v_d else '',
                }
            )
    return rows


def parse_eval_jsons(eval_dir: str):
    """Parse eval_json/*.json into main summary table and causal intervention table."""
    main_rows = []
    causal_rows = []
    for jp in sorted(glob.glob(osp.join(eval_dir, '*.json'))):
        with open(jp, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tag = osp.splitext(osp.basename(jp))[0]
        split = data.get('split', '')
        ckpt_path = data.get('checkpoint', '')

        arm = next((a for a in ARM_LABELS if tag.startswith(a + '_')), tag)
        rest = tag[len(arm) + 1 :] if tag.startswith(arm + '_') else ''
        ckpt_tag = rest.rsplit('_', 1)[0] if '_' in rest else rest

        runs = data.get('runs', {})
        base_none = runs.get('none', {}).get('closed_loop_all', {})
        base_s = float(base_none.get('success', 0.0))
        base_p = float(base_none.get('precision', 0.0))

        for iv, res in runs.items():
            cl = res.get('closed_loop_all', {})
            nz = res.get('closed_loop_nonzero_echo', {})
            ze = res.get('closed_loop_zero_echo', {})
            ss = res.get('single_step_all', {})
            diag = res.get('diagnostics', {})

            if iv == 'none':
                main_rows.append(
                    {
                        'arm': arm,
                        'ckpt': ckpt_tag,
                        'split': split,
                        'ckpt_file': osp.basename(ckpt_path),
                        'cl_success': round(cl.get('success', 0.0), 2),
                        'cl_precision': round(cl.get('precision', 0.0), 2),
                        'cl_mean_err': round(cl.get('mean_err', 0.0), 4),
                        'cl_median_err': round(cl.get('median_err', 0.0), 4),
                        'cl_p90_err': round(cl.get('p90_err', 0.0), 4),
                        'cl_p95_err': round(cl.get('p95_err', 0.0), 4),
                        'lost_gt2m_frames': int(cl.get('lost_gt2m_frames', 0)),
                        'nonzero_p95_err': round(nz.get('p95_err', 0.0), 4),
                        'zero_echo_success': round(ze.get('success', 0.0), 2),
                        'zero_echo_precision': round(ze.get('precision', 0.0), 2),
                        'ss_success': round(ss.get('success', 0.0), 2),
                        'ss_precision': round(ss.get('precision', 0.0), 2),
                        'fps': round(res.get('fps', 0.0), 1),
                        's0_tau': round(diag.get('s0_tau', 0.0), 3),
                        's0_aniso': round(diag.get('s0_anisotropy_ratio', 0.0), 3),
                        's0_no_match': round(diag.get('s0_no_match_rate', 0.0), 3),
                        's0_offset_m': round(diag.get('s0_offset_norm_m', 0.0), 3),
                    }
                )
            if len(runs) > 1:
                s_val = float(cl.get('success', 0.0))
                p_val = float(cl.get('precision', 0.0))
                causal_rows.append(
                    {
                        'arm': arm,
                        'ckpt': ckpt_tag,
                        'split': split,
                        'intervention': iv,
                        'cl_success': round(s_val, 2),
                        'cl_precision': round(p_val, 2),
                        'delta_success': round(s_val - base_s, 3),
                        'delta_precision': round(p_val - base_p, 3),
                        'cl_p95_err': round(cl.get('p95_err', 0.0), 4),
                    }
                )
    return main_rows, causal_rows


def analyze_per_frame_csvs(pf_dir: str):
    """Compute per-tracklet anatomy (#4, #106, excl #4/#106, >2m recoveries) & density stratification."""
    tracklet_rows = []
    density_rows = []
    per_arm_dists = {}

    for cp in sorted(glob.glob(osp.join(pf_dir, '*_per_frame.csv'))):
        tag = osp.basename(cp).replace('_per_frame.csv', '')
        arm = next((a for a in ARM_LABELS if tag.startswith(a + '_')), tag)
        rest = tag[len(arm) + 1 :] if tag.startswith(arm + '_') else ''
        ckpt_tag, split = (rest.rsplit('_', 1) if '_' in rest else (rest, ''))

        records = []
        with open(cp, 'r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                records.append(
                    {
                        'tid': int(r['tracklet_id']),
                        'fid': int(r['frame_id']),
                        'pts': int(r['n_target_pts']),
                        'cl_iou': float(r['cl_iou']),
                        'cl_dist': float(r['cl_dist_m']),
                    }
                )
        if not records:
            continue

        if split == 'test' and ckpt_tag in ('best', 'ep80'):
            if arm not in per_arm_dists or ckpt_tag == 'best':
                per_arm_dists[arm] = {
                    'ckpt': ckpt_tag,
                    'dists': np.array([r['cl_dist'] for r in records if r['fid'] > 0], dtype=np.float64),
                }

        # Group by tracklet
        by_tid = defaultdict(list)
        for r in records:
            by_tid[r['tid']].append(r)

        def _recovery_events(seq):
            lost = False
            rec = 0
            for item in seq:
                if item['cl_dist'] > 2.0:
                    lost = True
                elif lost and item['cl_dist'] < 1.0:
                    rec += 1
                    lost = False
            return rec

        # Summary subsets: ALL, excl #4/#106, #4, #106
        subsets = [
            ('ALL', records),
            ('EXCL_4_106', [r for r in records if r['tid'] not in (4, 106)]),
        ]
        for special_tid in (4, 106):
            if special_tid in by_tid:
                subsets.append((f'TRACKLET_{special_tid}', by_tid[special_tid]))

        for label, sub in subsets:
            sp = compute_sp([r['cl_iou'] for r in sub], [r['cl_dist'] for r in sub])
            sub_by_t = defaultdict(list)
            for r in sub:
                sub_by_t[r['tid']].append(r)
            recs = sum(_recovery_events(v) for v in sub_by_t.values())
            tracklet_rows.append(
                {
                    'arm': arm,
                    'ckpt': ckpt_tag,
                    'split': split,
                    'subset': label,
                    'frames': sp['count'],
                    'cl_success': round(sp['success'], 2),
                    'cl_precision': round(sp['precision'], 2),
                    'mean_err': round(sp['mean_err'], 4),
                    'median_err': round(sp['median_err'], 4),
                    'p95_err': round(sp['p95_err'], 4),
                    'lost_gt2m_frames': sp['lost_gt2m'],
                    'gt2m_recoveries': recs,
                }
            )

        # Point-density stratification on update frames (frame_id > 0)
        upd = [r for r in records if r['fid'] > 0]
        bins = [
            ('0_pts', [r for r in upd if r['pts'] == 0]),
            ('1_9_pts', [r for r in upd if 1 <= r['pts'] <= 9]),
            ('10_49_pts', [r for r in upd if 10 <= r['pts'] <= 49]),
            ('50plus_pts', [r for r in upd if r['pts'] >= 50]),
        ]
        for bname, sub in bins:
            sp = compute_sp([r['cl_iou'] for r in sub], [r['cl_dist'] for r in sub])
            density_rows.append(
                {
                    'arm': arm,
                    'ckpt': ckpt_tag,
                    'split': split,
                    'density_bin': bname,
                    'frames': sp['count'],
                    'cl_success': round(sp['success'], 2),
                    'cl_precision': round(sp['precision'], 2),
                    'mean_err': round(sp['mean_err'], 4),
                    'median_err': round(sp['median_err'], 4),
                    'p95_err': round(sp['p95_err'], 4),
                }
            )

    return tracklet_rows, density_rows, per_arm_dists


def generate_figures(fig_dir: str, curve_rows, main_rows, causal_rows, density_rows, per_arm_dists):
    try:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[WARN] matplotlib not installed; skipping PNG figure generation.')
        return []

    os.makedirs(fig_dir, exist_ok=True)
    generated = []

    # --- Fig 1: Train Loss, Valid S/P Curves & LR Schedule ---
    if curve_rows:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=200)
        for arm in ARM_LABELS:
            sub = [r for r in curve_rows if r['arm'] == arm]
            if not sub:
                continue
            c = ARM_COLORS[arm]
            lbl = ARM_LABELS[arm]
            ep_l = [r['epoch'] for r in sub if r['loss'] != '']
            loss = [float(r['loss']) for r in sub if r['loss'] != '']
            if ep_l:
                axes[0].plot(ep_l, loss, label=lbl, color=c, lw=1.8)
            ep_v = [r['epoch'] for r in sub if r['val_success'] != '']
            vs = [float(r['val_success']) for r in sub if r['val_success'] != '']
            vp = [float(r['val_precision']) for r in sub if r['val_precision'] != '']
            if ep_v:
                axes[1].plot(ep_v, vs, '-o', ms=3, label=f'{arm} S', color=c, lw=1.6)
                axes[1].plot(ep_v, vp, '--', alpha=0.65, color=c, lw=1.2)
            ep_lr = [r['epoch'] for r in sub if r['lr'] != '']
            lrs = [float(r['lr']) * 1e4 for r in sub if r['lr'] != '']
            if ep_lr:
                axes[2].plot(ep_lr, lrs, label=lbl, color=c, lw=1.6)

        for ep_m in (40, 60, 80):
            axes[0].axvline(ep_m, color='gray', ls=':', lw=0.9)
            axes[1].axvline(ep_m, color='gray', ls=':', lw=0.9)
        axes[0].set(title='Training Loss (Ep 1-100)', xlabel='Epoch', ylabel='Total Loss')
        axes[1].set(title='Valid (17-18) Success (solid) / Precision (dash)', xlabel='Epoch', ylabel='Score (%)')
        axes[2].set(title='Cosine LR Schedule', xlabel='Epoch', ylabel='LR (x 1e-4)')
        for ax in axes:
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=7.5)
        axes[1].legend(fontsize=7.5)
        fig.tight_layout()
        p1 = osp.join(fig_dir, 'fig1_train_val_curves.png')
        fig.savefig(p1)
        plt.close(fig)
        generated.append(p1)

        # --- Fig 2: Internal Mechanism Diagnostics ---
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=200)
        specs = [
            ('s0_tau', 'Bounded Temperature tau in [1, 6]', 'tau'),
            ('s0_aniso', 'Anisotropy Ratio (a / b)', 'Ratio'),
            ('s0_offset_m', 'Predicted Offset Norm (m)', 'Meters'),
            ('s0_no_match', 'No-Match Dustbin Rate', 'Rate'),
        ]
        for ax, (field, title, ylab) in zip(axes.flat, specs):
            for arm in ARM_LABELS:
                sub = [r for r in curve_rows if r['arm'] == arm and r[field] != '']
                if not sub:
                    continue
                ax.plot(
                    [r['epoch'] for r in sub],
                    [float(r[field]) for r in sub],
                    label=ARM_LABELS[arm],
                    color=ARM_COLORS[arm],
                    lw=1.8,
                )
            ax.set(title=title, xlabel='Epoch', ylabel=ylab)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5)
        fig.tight_layout()
        p2 = osp.join(fig_dir, 'fig2_mechanism_diagnostics.png')
        fig.savefig(p2)
        plt.close(fig)
        generated.append(p2)

    # --- Fig 3: Test 19-20 Milestone Trajectory (40->60->80->Best) & Causal Intervention Drop ---
    test_main = [r for r in main_rows if r['split'] == 'test']
    test_causal = [r for r in causal_rows if r['split'] == 'test' and r['intervention'] != 'none']
    if test_main or test_causal:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)
        if test_main:
            xs = list(range(len(CKPT_ORDER)))
            for arm in ARM_LABELS:
                ys = []
                valid_x = []
                for i, ck in enumerate(CKPT_ORDER):
                    match = [r for r in test_main if r['arm'] == arm and r['ckpt'] == ck]
                    if match:
                        valid_x.append(i)
                        ys.append(match[0]['cl_success'])
                if valid_x:
                    axes[0].plot(valid_x, ys, '-o', lw=2.0, ms=6, label=ARM_LABELS[arm], color=ARM_COLORS[arm])
            axes[0].axhline(REF_BASELINE_EP80_S, color='black', ls='--', lw=1.2, label=f'Baseline Ep80 ({REF_BASELINE_EP80_S})')
            axes[0].axhline(REF_V1_GAUSS_EP125_S, color='crimson', ls=':', lw=1.2, label=f'v1 Gauss Ep125 ({REF_V1_GAUSS_EP125_S})')
            axes[0].set_xticks(xs)
            axes[0].set_xticklabels([c.upper() for c in CKPT_ORDER])
            axes[0].set(title='Test (19-20) Closed-Loop Success Across Milestones', ylabel='Success (%)')
            axes[0].grid(alpha=0.25)
            axes[0].legend(fontsize=7.5)

        if test_causal:
            ivs = ('iso_area', 'rot90', 'shuffle_angle')
            arms_present = [a for a in ARM_LABELS if any(r['arm'] == a for r in test_causal)]
            x = np.arange(len(ivs))
            w = 0.25
            for idx, arm in enumerate(arms_present):
                # Prefer 'best', else 'ep80'
                arm_rows = [r for r in test_causal if r['arm'] == arm]
                ck_pick = 'best' if any(r['ckpt'] == 'best' for r in arm_rows) else arm_rows[0]['ckpt']
                vals = []
                for iv in ivs:
                    m = [r for r in arm_rows if r['ckpt'] == ck_pick and r['intervention'] == iv]
                    vals.append(m[0]['delta_success'] if m else 0.0)
                axes[1].bar(x + (idx - 1) * w, vals, width=w, label=f'{arm} ({ck_pick})', color=ARM_COLORS[arm])
            axes[1].axhline(0.0, color='black', lw=0.8)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(ivs)
            axes[1].set(title='Causal Direction Sensitivity (Delta Success vs None)', ylabel='Delta Success (pp)')
            axes[1].grid(axis='y', alpha=0.25)
            axes[1].legend(fontsize=7.5)

        fig.tight_layout()
        p3 = osp.join(fig_dir, 'fig3_milestone_and_causal.png')
        fig.savefig(p3)
        plt.close(fig)
        generated.append(p3)

    # --- Fig 4: Closed-Loop Error CDF & Point-Density Stratified Success ---
    if per_arm_dists or density_rows:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)
        if per_arm_dists:
            grid_m = np.linspace(0.0, 3.0, 300)
            for arm, info in per_arm_dists.items():
                d = info['dists']
                if d.size == 0:
                    continue
                cdf = np.array([(d <= t).mean() * 100.0 for t in grid_m])
                p95 = float(np.percentile(d, 95))
                axes[0].plot(
                    grid_m,
                    cdf,
                    lw=2.0,
                    color=ARM_COLORS.get(arm, 'navy'),
                    label=f"{arm} ({info['ckpt']}, P95={p95:.2f}m)",
                )
            axes[0].axvline(2.0, color='crimson', ls='--', lw=1.0, label='2.0m Lost Threshold')
            axes[0].set(title='Test (19-20) Closed-Loop Center Error CDF', xlabel='3D Center Error (m)', ylabel='Frames <= Error (%)')
            axes[0].grid(alpha=0.25)
            axes[0].legend(fontsize=7.5)

        test_dens = [r for r in density_rows if r['split'] == 'test']
        if test_dens:
            bins = ('0_pts', '1_9_pts', '10_49_pts', '50plus_pts')
            arms_present = [a for a in ARM_LABELS if any(r['arm'] == a for r in test_dens)]
            x = np.arange(len(bins))
            w = 0.25
            for idx, arm in enumerate(arms_present):
                sub = [r for r in test_dens if r['arm'] == arm]
                ck_pick = 'best' if any(r['ckpt'] == 'best' for r in sub) else sub[0]['ckpt']
                vals = []
                for b in bins:
                    m = [r for r in sub if r['ckpt'] == ck_pick and r['density_bin'] == b]
                    vals.append(m[0]['cl_success'] if m else 0.0)
                axes[1].bar(x + (idx - 1) * w, vals, width=w, label=f'{arm} ({ck_pick})', color=ARM_COLORS[arm])
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(['0 pts', '1-9 pts', '10-49 pts', '>=50 pts'])
            axes[1].set(title='Test (19-20) Success by Target Point Density', ylabel='Success (%)')
            axes[1].grid(axis='y', alpha=0.25)
            axes[1].legend(fontsize=7.5)

        fig.tight_layout()
        p4 = osp.join(fig_dir, 'fig4_error_cdf_and_density.png')
        fig.savefig(p4)
        plt.close(fig)
        generated.append(p4)

    return generated


def write_markdown_report(out_md: str, main_rows, causal_rows, tracklet_rows, density_rows, fig_paths):
    lines = [
        '# Gaussian-STFA v2 Three-Scheme 100-Epoch Mechanism & Evaluation Report',
        '',
        f'> Reference anchors on KITTI Car Test (19-20): `Baseline Ep80 = {REF_BASELINE_EP80_S:.2f} / {REF_BASELINE_EP80_P:.2f}`, '
        f'`v1 Gaussian Ep125 = {REF_V1_GAUSS_EP125_S:.2f} / {REF_V1_GAUSS_EP125_P:.2f}`.',
        '',
        '## 1. Main Milestone Comparison (Ep40 / Ep60 / Ep80 / Best)',
        '',
        '| Arm | Ckpt | Split | CL S | CL P | Mean (m) | Med (m) | P95 (m) | >2m Lost | Zero-Echo S/P | Single-Step S/P | FPS | tau | Aniso |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in main_rows:
        lines.append(
            f"| `{r['arm']}` | `{r['ckpt']}` | `{r['split']}` | **{r['cl_success']:.2f}** | **{r['cl_precision']:.2f}** | "
            f"{r['cl_mean_err']:.3f} | {r['cl_median_err']:.3f} | {r['cl_p95_err']:.3f} | {r['lost_gt2m_frames']} | "
            f"{r['zero_echo_success']:.2f}/{r['zero_echo_precision']:.2f} | "
            f"{r['ss_success']:.2f}/{r['ss_precision']:.2f} | {r['fps']:.1f} | {r['s0_tau']:.2f} | {r['s0_aniso']:.2f} |"
        )

    if causal_rows:
        lines += [
            '',
            '## 2. Causal Direction Interventions (none / iso_area / rot90 / shuffle_angle)',
            '',
            '| Arm | Ckpt | Split | Intervention | CL Success | CL Precision | Delta S (pp) | Delta P (pp) | CL P95 (m) |',
            '|---|---|---|---|---:|---:|---:|---:|---:|',
        ]
        for r in causal_rows:
            lines.append(
                f"| `{r['arm']}` | `{r['ckpt']}` | `{r['split']}` | `{r['intervention']}` | "
                f"{r['cl_success']:.2f} | {r['cl_precision']:.2f} | {r['delta_success']:+.3f} | {r['delta_precision']:+.3f} | {r['cl_p95_err']:.3f} |"
            )

    if tracklet_rows:
        lines += [
            '',
            '## 3. Tracklet Anatomy (#4, #106, Excl #4/#106 & >2m Recoveries)',
            '',
            '| Arm | Ckpt | Split | Subset | Frames | CL S | CL P | P95 (m) | >2m Lost | >2m Recoveries |',
            '|---|---|---|---|---:|---:|---:|---:|---:|---:|',
        ]
        for r in tracklet_rows:
            lines.append(
                f"| `{r['arm']}` | `{r['ckpt']}` | `{r['split']}` | `{r['subset']}` | {r['frames']} | "
                f"{r['cl_success']:.2f} | {r['cl_precision']:.2f} | {r['p95_err']:.3f} | {r['lost_gt2m_frames']} | {r['gt2m_recoveries']} |"
            )

    if density_rows:
        lines += [
            '',
            '## 4. Point-Density Stratified Tracking Performance (Update Frames)',
            '',
            '| Arm | Ckpt | Split | Density Bin | Frames | CL S | CL P | Med Err (m) | P95 (m) |',
            '|---|---|---|---|---:|---:|---:|---:|---:|',
        ]
        for r in density_rows:
            lines.append(
                f"| `{r['arm']}` | `{r['ckpt']}` | `{r['split']}` | `{r['density_bin']}` | {r['frames']} | "
                f"{r['cl_success']:.2f} | {r['cl_precision']:.2f} | {r['median_err']:.3f} | {r['p95_err']:.3f} |"
            )

    if fig_paths:
        lines += ['', '## 5. Generated Figures', '']
        for fp in fig_paths:
            rel = osp.relpath(fp, osp.dirname(osp.abspath(out_md))).replace('\\', '/')
            lines.append(f'![{osp.basename(fp)}]({rel})')
            lines.append('')

    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run_analysis(work_root: str):
    analysis_dir = osp.join(work_root, 'analysis')
    fig_dir = osp.join(analysis_dir, 'figures')
    os.makedirs(analysis_dir, exist_ok=True)

    curve_rows = parse_scalars_logs(work_root)
    main_rows, causal_rows = parse_eval_jsons(osp.join(work_root, 'eval_json'))
    tracklet_rows, density_rows, per_arm_dists = analyze_per_frame_csvs(osp.join(work_root, 'per_frame'))

    write_csv(osp.join(analysis_dir, 'train_val_curves.csv'), curve_rows)
    write_csv(osp.join(analysis_dir, 'summary_main_table.csv'), main_rows)
    write_csv(osp.join(analysis_dir, 'causal_interventions_table.csv'), causal_rows)
    write_csv(osp.join(analysis_dir, 'tracklet_anatomy_table.csv'), tracklet_rows)
    write_csv(osp.join(analysis_dir, 'density_stratified_table.csv'), density_rows)

    fig_paths = generate_figures(fig_dir, curve_rows, main_rows, causal_rows, density_rows, per_arm_dists)
    out_md = osp.join(analysis_dir, 'Three_Schemes_Analysis_Report.md')
    write_markdown_report(out_md, main_rows, causal_rows, tracklet_rows, density_rows, fig_paths)
    print(
        f'[Analysis] Done -> {analysis_dir} | '
        f'curves={len(curve_rows)}, main={len(main_rows)}, causal={len(causal_rows)}, '
        f'tracklets={len(tracklet_rows)}, density={len(density_rows)}, figs={len(fig_paths)}'
    )
    return {
        'analysis_dir': analysis_dir,
        'report_md': out_md,
        'fig_paths': fig_paths,
    }


def main():
    ap = argparse.ArgumentParser(description='Generate analysis CSVs, PNG figures, and Markdown report for 3 schemes')
    ap.add_argument('--work-root', required=True, help='Root work directory (e.g. work_dirs/schemes_100ep)')
    args = ap.parse_args()
    run_analysis(args.work_root)


if __name__ == '__main__':
    main()
