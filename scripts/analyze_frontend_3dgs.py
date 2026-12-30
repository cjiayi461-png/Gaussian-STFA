#!/usr/bin/env python3
"""Aggregate 4-Arm Front-End 3D Gaussian Ablation logs, eval JSONs, per-frame 7-DoF CSVs & probes."""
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
    'arm0_hard_mean': 'Arm 0: Orig Hard-Mean VFE',
    'arm1_ctrl_a_geom': 'Arm 1: Ctrl-A Local 3D Geom (Hard)',
    'arm2_ctrl_b0_trilinear': 'Arm 2: Ctrl-B0 Trilinear Splat',
    'arm3_method_b_3dgs': 'Arm 3: Method-B Aniso 3DGS Splat',
}
ARM_COLORS = {
    'arm0_hard_mean': '#4d4d4d',
    'arm1_ctrl_a_geom': '#ff7f0e',
    'arm2_ctrl_b0_trilinear': '#1f77b4',
    'arm3_method_b_3dgs': '#d62728',
}
CKPT_ORDER = (
    'ep40',
    'ep60',
    'ep80',
    'ep100',
    'ep200',
    'ep300',
    'ep400',
    'best',
    'best_ours_val',
    'best_test_oracle',
)


def _trapz(y, x):
    fn = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    return float(fn(y, x=x))


def compute_sp(ious, dists):
    ious = np.asarray(ious, dtype=np.float64)
    dists = np.asarray(dists, dtype=np.float64)
    if ious.size == 0:
        return dict(success=0.0, precision=0.0, count=0, mean_err=0.0, median_err=0.0, p95_err=0.0, lost_gt2m=0)
    p_ax = np.linspace(0.0, 2.0, 21)
    s_ax = np.linspace(0.0, 1.0, 21)
    prec = np.array([(dists <= t).mean() for t in p_ax])
    succ = np.array([(ious >= t).mean() for t in s_ax])
    return dict(
        success=_trapz(succ, s_ax) * 100.0,
        precision=_trapz(prec, p_ax) * 100.0 / 2.0,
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
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def parse_scalars(work_root: str):
    rows = []
    for arm in ARM_LABELS:
        sfiles = sorted(glob.glob(osp.join(work_root, arm, '**', 'scalars.json'), recursive=True))
        if not sfiles:
            continue
        ep_t = defaultdict(lambda: defaultdict(list))
        ep_v = {}
        for sf in sfiles:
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
                        ep_v[ep] = (float(rec.get('success', 0.0)), float(rec.get('precision', 0.0)))
                    elif 'epoch' in rec and ('loss' in rec or 'regression_loss' in rec):
                        ep = int(rec['epoch'])
                        for k in (
                            'loss',
                            'lr',
                            'train/diag_fe_multi_recv_pt_frac',
                            'train/diag_fe_multi_contrib_vox_frac',
                            'train/diag_fe_aniso_supported_pt_frac',
                            'train/diag_fe_mean_aniso_ratio',
                            'train/diag_fe_prop_only_vox_frac',
                            'train/diag_fe_kernel_sigma_xy_m',
                        ):
                            if k in rec and rec[k] is not None:
                                ep_t[ep][k].append(float(rec[k]))
        for ep in sorted(set(ep_t.keys()) | set(ep_v.keys())):
            td = ep_t.get(ep, {})
            vd = ep_v.get(ep, None)

            def _m(k):
                v = td.get(k, [])
                return round(float(np.mean(v)), 6) if v else ''

            rows.append(
                {
                    'arm': arm,
                    'epoch': ep,
                    'loss': _m('loss'),
                    'lr': _m('lr'),
                    'multi_recv_frac': _m('train/diag_fe_multi_recv_pt_frac'),
                    'multi_contrib_frac': _m('train/diag_fe_multi_contrib_vox_frac'),
                    'aniso_supp_frac': _m('train/diag_fe_aniso_supported_pt_frac'),
                    'mean_aniso_ratio': _m('train/diag_fe_mean_aniso_ratio'),
                    'prop_only_frac': _m('train/diag_fe_prop_only_vox_frac'),
                    'sigma_xy_m': _m('train/diag_fe_kernel_sigma_xy_m'),
                    'val_success': round(vd[0], 2) if vd else '',
                    'val_precision': round(vd[1], 2) if vd else '',
                }
            )
    return rows


def parse_eval_jsons(eval_dir: str):
    rows = []
    for jp in sorted(glob.glob(osp.join(eval_dir, '*.json'))):
        with open(jp, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tag = osp.splitext(osp.basename(jp))[0]
        split = data.get('split', '')
        arm = next((a for a in ARM_LABELS if tag.startswith(a + '_')), tag)
        rest = tag[len(arm) + 1 :] if tag.startswith(arm + '_') else ''
        ckpt = rest.rsplit('_', 1)[0] if '_' in rest else rest
        res = data.get('runs', {}).get('none', {})
        if not res:
            continue
        cl = res.get('closed_loop_all', {})
        ze = res.get('closed_loop_zero_echo', {})
        ss = res.get('single_step_all', {})
        d = res.get('diagnostics', {})
        rows.append(
            {
                'arm': arm,
                'ckpt': ckpt,
                'split': split,
                'cl_success': round(cl.get('success', 0.0), 2),
                'cl_precision': round(cl.get('precision', 0.0), 2),
                'cl_mean_err': round(cl.get('mean_err', 0.0), 4),
                'cl_median_err': round(cl.get('median_err', 0.0), 4),
                'cl_p95_err': round(cl.get('p95_err', 0.0), 4),
                'lost_gt2m_frames': int(cl.get('lost_gt2m_frames', 0)),
                'zero_echo_success': round(ze.get('success', 0.0), 2),
                'ss_success': round(ss.get('success', 0.0), 2),
                'ss_precision': round(ss.get('precision', 0.0), 2),
                'fps': round(res.get('fps', 0.0), 1),
                'multi_recv_frac': round(d.get('fe_multi_recv_pt_frac', 0.0), 3),
                'multi_contrib_frac': round(d.get('fe_multi_contrib_vox_frac', 0.0), 3),
                'mean_aniso_ratio': round(d.get('fe_mean_aniso_ratio', 1.0), 2),
                'sigma_xy_m': round(d.get('fe_kernel_sigma_xy_m', 0.0), 4),
            }
        )
    return rows


def parse_probes_and_per_frame(pf_dir: str, probe_dir: str):
    density_rows = []
    axis_rows = []
    per_arm_dists = {}

    for cp in sorted(glob.glob(osp.join(pf_dir, '*_per_frame.csv'))):
        tag = osp.basename(cp).replace('_per_frame.csv', '')
        arm = next((a for a in ARM_LABELS if tag.startswith(a + '_')), tag)
        rest = tag[len(arm) + 1 :] if tag.startswith(arm + '_') else ''
        ckpt, split = (rest.rsplit('_', 1) if '_' in rest else (rest, ''))
        recs = list(csv.DictReader(open(cp, 'r', encoding='utf-8')))
        upd = [r for r in recs if int(r['frame_id']) > 0]
        if split == 'test' and ckpt in ('best', 'ep80'):
            if arm not in per_arm_dists or ckpt == 'best':
                per_arm_dists[arm] = np.array([float(r['cl_dist_m']) for r in upd], dtype=np.float64)

        for bname, fn in (
            ('0_pts', lambda p: p == 0),
            ('1_9_pts', lambda p: 1 <= p <= 9),
            ('10_49_pts', lambda p: 10 <= p <= 49),
            ('50plus_pts', lambda p: p >= 50),
        ):
            sub = [r for r in upd if fn(int(r['n_target_pts']))]
            sp = compute_sp([float(r['cl_iou']) for r in sub], [float(r['cl_dist_m']) for r in sub])
            density_rows.append(
                {
                    'arm': arm,
                    'ckpt': ckpt,
                    'split': split,
                    'density_bin': bname,
                    'frames': sp['count'],
                    'cl_success': round(sp['success'], 2),
                    'cl_precision': round(sp['precision'], 2),
                    'median_err': round(sp['median_err'], 4),
                    'p95_err': round(sp['p95_err'], 4),
                }
            )

    for jp in sorted(glob.glob(osp.join(probe_dir, 'box_decompose_*.json'))):
        data = json.load(open(jp, 'r', encoding='utf-8'))
        pair_tag = osp.splitext(osp.basename(jp))[0].replace('box_decompose_', '')
        for mode, vals in data.get('axis_replacement_comparison', {}).items():
            axis_rows.append(
                {
                    'comparison': pair_tag,
                    'mode': mode,
                    'base_success': vals['base_success'],
                    'cand_success': vals['cand_success'],
                    'delta_success': vals['delta_success'],
                    'delta_precision': vals['delta_precision'],
                }
            )
    return density_rows, axis_rows, per_arm_dists


def generate_figures(fig_dir: str, curve_rows, main_rows, axis_rows, per_arm_dists):
    try:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[WARN] matplotlib not installed; skipping PNG generation.')
        return []

    os.makedirs(fig_dir, exist_ok=True)
    figs = []

    if curve_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
        for arm in ARM_LABELS:
            sub = [r for r in curve_rows if r['arm'] == arm]
            if not sub:
                continue
            c, lbl = ARM_COLORS[arm], ARM_LABELS[arm]
            el = [r['epoch'] for r in sub if r['loss'] != '']
            if el:
                axes[0].plot(el, [float(r['loss']) for r in sub if r['loss'] != ''], label=lbl, color=c, lw=1.8)
            ev = [r['epoch'] for r in sub if r['val_success'] != '']
            if ev:
                axes[1].plot(ev, [float(r['val_success']) for r in sub if r['val_success'] != ''], '-o', ms=3, label=lbl, color=c, lw=1.7)
        for ax, t, yl in ((axes[0], 'Training Loss (4-Arm Front-End)', 'Loss'), (axes[1], 'Valid (17-18) Closed-Loop Success', 'Success (%)')):
            ax.set(title=t, xlabel='Epoch', ylabel=yl)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5)
        fig.tight_layout()
        p1 = osp.join(fig_dir, 'fig1_fe_train_val.png')
        fig.savefig(p1)
        plt.close(fig)
        figs.append(p1)

        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), dpi=200)
        specs = [
            ('multi_recv_frac', 'Points w/ >=2 Receiving Voxels', 'Fraction'),
            ('multi_contrib_frac', 'Active Voxels w/ >=2 Contributing Pts', 'Fraction'),
            ('mean_aniso_ratio', '3D Surface Anisotropy (sig3 / sig1)', 'Ratio'),
            ('prop_only_frac', 'Propagated-Only Active Voxels', 'Fraction'),
        ]
        for ax, (fld, t, yl) in zip(axes.flat, specs):
            for arm in ARM_LABELS:
                sub = [r for r in curve_rows if r['arm'] == arm and r[fld] != '']
                if sub:
                    ax.plot([r['epoch'] for r in sub], [float(r[fld]) for r in sub], label=ARM_LABELS[arm], color=ARM_COLORS[arm], lw=1.8)
            ax.set(title=t, xlabel='Epoch', ylabel=yl)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5)
        fig.tight_layout()
        p2 = osp.join(fig_dir, 'fig2_fe_splat_diagnostics.png')
        fig.savefig(p2)
        plt.close(fig)
        figs.append(p2)

    test_main = [r for r in main_rows if r['split'] == 'test']
    if test_main:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=200)
        xs = list(range(len(CKPT_ORDER)))
        for idx_p, (metric, title) in enumerate((('cl_success', 'Test Closed-Loop Success (%)'), ('cl_precision', 'Test Closed-Loop Precision (%)'))):
            for arm in ARM_LABELS:
                vx, vy = [], []
                for i, ck in enumerate(CKPT_ORDER):
                    m = [r for r in test_main if r['arm'] == arm and r['ckpt'] == ck]
                    if m:
                        vx.append(i)
                        vy.append(m[0][metric])
                if vx:
                    axes[idx_p].plot(vx, vy, '-o', lw=2.0, ms=6, label=ARM_LABELS[arm], color=ARM_COLORS[arm])
            axes[idx_p].set_xticks(xs)
            axes[idx_p].set_xticklabels([c.upper() for c in CKPT_ORDER])
            axes[idx_p].set(title=title, ylabel='Score (%)')
            axes[idx_p].grid(alpha=0.25)
            axes[idx_p].legend(fontsize=7.5)
        fig.tight_layout()
        p3 = osp.join(fig_dir, 'fig3_fe_4arm_milestones.png')
        fig.savefig(p3)
        plt.close(fig)
        figs.append(p3)

    if per_arm_dists or axis_rows:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=200)
        if per_arm_dists:
            gm = np.linspace(0.0, 3.0, 300)
            for arm, d in per_arm_dists.items():
                if d.size > 0:
                    cdf = np.array([(d <= t).mean() * 100.0 for t in gm])
                    axes[0].plot(gm, cdf, lw=2.0, color=ARM_COLORS.get(arm, 'navy'), label=f'{arm} (P95={np.percentile(d,95):.2f}m)')
            axes[0].axvline(2.0, color='crimson', ls='--', lw=1.0)
            axes[0].set(title='Test 3D Center Error CDF', xlabel='Error (m)', ylabel='Frames <= Error (%)')
            axes[0].grid(alpha=0.25)
            axes[0].legend(fontsize=7.5)
        if axis_rows:
            modes = ('orig', 'replace_lat', 'replace_long', 'replace_z', 'replace_yaw')
            cmps = sorted(set(r['comparison'] for r in axis_rows))
            x = np.arange(len(modes))
            w = 0.32
            for idx_c, cmp_name in enumerate(cmps[:2]):
                vals = []
                for m in modes:
                    hit = [r['delta_success'] for r in axis_rows if r['comparison'] == cmp_name and r['mode'] == m]
                    vals.append(hit[0] if hit else 0.0)
                axes[1].bar(x + (idx_c - 0.5) * w, vals, width=w, label=cmp_name)
            axes[1].axhline(0.0, color='black', lw=0.8)
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(['Orig', 'GT-Lat(W)', 'GT-Long(L)', 'GT-Z(H)', 'GT-Yaw'])
            axes[1].set(title='Counterfactual Axis-Replacement Delta-Success', ylabel='Delta Success (pp)')
            axes[1].grid(axis='y', alpha=0.25)
            axes[1].legend(fontsize=7.5)
        fig.tight_layout()
        p4 = osp.join(fig_dir, 'fig4_fe_axis_and_cdf.png')
        fig.savefig(p4)
        plt.close(fig)
        figs.append(p4)

    return figs


def run_analysis(work_root: str):
    ana_dir = osp.join(work_root, 'analysis')
    fig_dir = osp.join(ana_dir, 'figures')
    os.makedirs(ana_dir, exist_ok=True)

    curve_rows = parse_scalars(work_root)
    main_rows = parse_eval_jsons(osp.join(work_root, 'eval_json'))
    density_rows, axis_rows, per_arm_dists = parse_probes_and_per_frame(
        osp.join(work_root, 'per_frame'), osp.join(work_root, 'probes')
    )

    write_csv(osp.join(ana_dir, 'train_val_curves.csv'), curve_rows)
    write_csv(osp.join(ana_dir, 'summary_main_table.csv'), main_rows)
    write_csv(osp.join(ana_dir, 'density_stratified_table.csv'), density_rows)
    write_csv(osp.join(ana_dir, 'axis_decomposition_table.csv'), axis_rows)

    figs = generate_figures(fig_dir, curve_rows, main_rows, axis_rows, per_arm_dists)

    lines = [
        '# Front-End 3D Gaussian Feature Aggregation 4-Arm Ablation Report',
        '',
        '## 1. Main Milestone Comparison (Ep40 / Ep60 / Ep80 / Ep100 / Best)',
        '',
        '| Arm | Ckpt | Split | CL S | CL P | Med (m) | P95 (m) | >2m Lost | Zero-Echo S | Single-Step S/P | FPS | Multi-Recv | Multi-Contrib | Aniso | sig_xy (m) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in main_rows:
        lines.append(
            f"| `{r['arm']}` | `{r['ckpt']}` | `{r['split']}` | **{r['cl_success']:.2f}** | **{r['cl_precision']:.2f}** | "
            f"{r['cl_median_err']:.3f} | {r['cl_p95_err']:.3f} | {r['lost_gt2m_frames']} | {r['zero_echo_success']:.2f} | "
            f"{r['ss_success']:.2f}/{r['ss_precision']:.2f} | {r['fps']:.1f} | "
            f"{r['multi_recv_frac']:.2f} | {r['multi_contrib_frac']:.2f} | {r['mean_aniso_ratio']:.2f} | {r['sigma_xy_m']:.3f} |"
        )

    v3_files = sorted(glob.glob(osp.join(work_root, 'probes', 'val_3anchor_selection_*.json')))
    if v3_files:
        lines += [
            '',
            '## 1b. Validation 3-Anchor Minimax-Regret Recheck (`{0, 1/4, 1/2}` Starts)',
            '',
            '| Arm | Selected Tag | Epoch | Max Regret S (pp) | Val Anchor-0 S | Val Anchor-1/4 S | Val Anchor-1/2 S | LOO Tracklet Flips |',
            '|---|---|---:|---:|---:|---:|---:|---:|',
        ]
        for vf in v3_files:
            with open(vf, 'r', encoding='utf-8') as f:
                sel = json.load(f)
            stag = sel.get('selected_tag', '')
            cand_hit = next((c for c in sel.get('candidates', []) if c.get('tag') == stag), None)
            anc = cand_hit.get('anchors', {}) if cand_hit else {}
            loo = sel.get('leave_one_tracklet_out', {})
            lines.append(
                f"| `{sel.get('arm', '')}` | `{stag}` | {sel.get('selected_epoch', -1)} | "
                f"{sel.get('selected_max_regret_s', 0.0):.2f} | "
                f"{anc.get('a0', {}).get('success', 0.0):.2f} | "
                f"{anc.get('a25', {}).get('success', 0.0):.2f} | "
                f"{anc.get('a50', {}).get('success', 0.0):.2f} | "
                f"{loo.get('num_flips', 0)}/{loo.get('num_tracklets', 0)} |"
            )

    if axis_rows:
        lines += [
            '',
            '## 2. Counterfactual Single-Axis GT Replacement Attribution',
            '',
            '| Comparison | Mode | Base S | Cand S | Delta S (pp) | Delta P (pp) |',
            '|---|---|---:|---:|---:|---:|',
        ]
        for r in axis_rows:
            lines.append(
                f"| `{r['comparison']}` | `{r['mode']}` | {r['base_success']:.2f} | {r['cand_success']:.2f} | "
                f"{r['delta_success']:+.3f} | {r['delta_precision']:+.3f} |"
            )

    if figs:
        lines += ['', '## 3. Generated Figures', '']
        for fp in figs:
            rel = osp.relpath(fp, ana_dir).replace('\\', '/')
            lines.append(f'![{osp.basename(fp)}]({rel})')
            lines.append('')

    out_md = osp.join(ana_dir, 'Frontend_3DGS_4Arm_Report.md')
    Path(out_md).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'[FE-Analysis] Done -> {ana_dir} | main={len(main_rows)}, axis={len(axis_rows)}, figs={len(figs)}')
    return {'analysis_dir': ana_dir, 'fig_paths': figs, 'report_md': out_md}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-root', required=True)
    args = ap.parse_args()
    run_analysis(args.work_root)


if __name__ == '__main__':
    main()
