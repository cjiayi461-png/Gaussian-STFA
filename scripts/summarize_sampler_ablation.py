#!/usr/bin/env python3
"""Aggregate 2x2 Sampler Ablation (A/B/C/D) across Pedestrian & Van for all 4 Front-End Arms.

Experiment matrix:
  - A (`expA_orig`):      Original Gaussian ref-box jitter, no motion aug (reads existing `frontend_3dgs_<cat>_100ep`)
  - B (`expB_unif`):      Paper uniform ref-box jitter U(-0.3,0.3)/U(-6,6), no motion aug
  - C (`expC_maug`):      Original Gaussian ref-box jitter + paper current-frame motion aug N(0,(0.3,0.2,0.1))
  - D (`expD_unif_maug`): Paper uniform ref-box jitter + paper current-frame motion aug (closest to SiamMo paper)
"""
import argparse
import csv
import os
import os.path as osp
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.summarize_4cat_mean import ARMS, ARM_SHORT, _resolve_protocol_entry


EXPS = (
    ('expA_orig', 'A: Gaussian + No MotionAug (Orig)'),
    ('expB_unif', 'B: Uniform + No MotionAug'),
    ('expC_maug', 'C: Gaussian + MotionAug'),
    ('expD_unif_maug', 'D: Uniform + MotionAug (Paper)'),
)

CATS = (
    ('ped', 'Pedestrian (6,088 frames)'),
    ('van', 'Van (1,248 frames)'),
)

PROTOCOLS = (
    ('window_val_s_50_100', 'Ep50-100 Max Val-S Rule'),
    ('val_3anchor_regret', 'Valid 3-Anchor Minimax-Regret Rule'),
    ('fixed_ep60', 'Fixed Epoch 60'),
    ('fixed_ep80', 'Fixed Epoch 80'),
    ('fixed_ep100', 'Fixed Epoch 100'),
)


def _resolve_exp_root(work_base: str, cat: str, exp_key: str) -> str:
    if exp_key == 'expA_orig':
        return osp.join(work_base, f'frontend_3dgs_{cat}_100ep')
    return osp.join(work_base, 'sampler_ablation', f'fe3dgs_{cat}_{exp_key}_100ep')


def summarize_sampler_ablation(work_base: str):
    out_dir = osp.join(work_base, 'sampler_ablation')
    os.makedirs(out_dir, exist_ok=True)

    csv_rows = []
    md_lines = [
        '# Front-End 3DGS Sampler 2x2 Ablation Report (Pedestrian & Van)',
        '',
        '| Exp | Ref-Box Perturbation | Current-Frame Motion Aug | Purpose |',
        '|---|---|---|---|',
        '| **A** | Original Truncated Gaussian | None | Baseline (existing results) |',
        '| **B** | Uniform `U(-0.3,0.3)m / U(-6,6)deg` | None | Isolate ref-box perturbation |',
        '| **C** | Original Truncated Gaussian | `N(0, (0.3, 0.2, 0.1))` | Isolate motion diversity |',
        '| **D** | Uniform `U(-0.3,0.3)m / U(-6,6)deg` | `N(0, (0.3, 0.2, 0.1))` | Combined (closest to SiamMo paper) |',
        '',
    ]

    for cat_key, cat_title in CATS:
        md_lines += [f'## {cat_title}', '']
        for proto_key, proto_title in PROTOCOLS:
            md_lines += [
                f'### {proto_title} (`{proto_key}`)',
                '',
                '| Arm | A (Orig) | B (Uniform) | C (MotionAug) | D (Unif+MotionAug) | Best Gain vs A (S / P) |',
                '|---|---:|---:|---:|---:|---:|',
            ]
            for arm in ARMS:
                exp_res = {}
                for exp_key, _ in EXPS:
                    root = _resolve_exp_root(work_base, cat_key, exp_key)
                    exp_res[exp_key] = _resolve_protocol_entry(root, arm, proto_key)

                a_m = exp_res['expA_orig']
                cells = []
                best_ds, best_dp, best_tag = None, None, ''
                for exp_key, _ in EXPS:
                    m = exp_res[exp_key]
                    if m is None:
                        cells.append('*(pending)*')
                    else:
                        cells.append(f"{m['success']:.2f} / {m['precision']:.2f} (`{m['source']}`)")
                        if exp_key != 'expA_orig' and a_m is not None:
                            ds = m['success'] - a_m['success']
                            dp = m['precision'] - a_m['precision']
                            if best_ds is None or ds > best_ds:
                                best_ds, best_dp, best_tag = ds, dp, exp_key.split('_')[0][-1]
                    csv_rows.append({
                        'category': cat_key,
                        'protocol': proto_key,
                        'arm': arm,
                        'exp': exp_key,
                        'success': round(m['success'], 4) if m else '',
                        'precision': round(m['precision'], 4) if m else '',
                        'p95_err': round(m['p95_err'], 4) if m else '',
                        'lost_gt2m_frames': m['lost_gt2m_frames'] if m else '',
                        'ckpt_source': m['source'] if m else 'PENDING',
                    })

                if best_ds is not None:
                    delta_str = f"**{best_ds:+.2f} / {best_dp:+.2f}** (`{best_tag}`)"
                else:
                    delta_str = '*(pending)*'
                md_lines.append(
                    f"| {ARM_SHORT[arm]} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {delta_str} |"
                )
            md_lines.append('')

    out_csv = osp.join(out_dir, 'Sampler_Ablation_2x2_Report.csv')
    out_md = osp.join(out_dir, 'Sampler_Ablation_2x2_Report.md')
    if csv_rows:
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    Path(out_md).write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'[Sampler-2x2] Saved {out_md} and {out_csv}')
    return {'report_md': out_md, 'report_csv': out_csv, 'rows': csv_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-base', required=True)
    args = ap.parse_args()
    summarize_sampler_ablation(args.work_base)


if __name__ == '__main__':
    main()
