#!/usr/bin/env python3
"""Aggregate 100-epoch evaluation JSONs for Scheme 1, Scheme 2, and Scheme 3 into CSV + Markdown."""
import argparse
import csv
import glob
import json
import os
import os.path as osp
from pathlib import Path


ARMS = [
    ('scheme2_s0_cosine', 'configs/gaussian_stfa_v2/kitti_car_scheme2_s0_cosine_100ep.py', 'Scheme 2: Single-Scale s0 Cosine'),
    ('scheme1_rigid_geo', 'configs/gaussian_stfa_v2/kitti_car_scheme1_rigid_geo_100ep.py', 'Scheme 1: s0 Rigid-SE(2) + Point Geo'),
    ('scheme3_sparse_gmm', 'configs/gaussian_stfa_v2/kitti_car_scheme3_sparse_gmm_100ep.py', 'Scheme 3: Sparse Foreground GMM KC'),
]


def resolve_checkpoints(work_dir: str):
    """Return dict of {'ep100': path, 'best': path} available in work_dir."""
    out = {}
    ep100 = osp.join(work_dir, 'epoch_100.pth')
    last_ck = osp.join(work_dir, 'last_checkpoint')
    if osp.exists(ep100):
        out['ep100'] = ep100
    elif osp.exists(last_ck):
        with open(last_ck, 'r', encoding='utf-8') as f:
            cand = f.read().strip()
        if cand and osp.exists(cand):
            out['ep100'] = cand

    bests = sorted(glob.glob(osp.join(work_dir, 'best_precision_epoch_*.pth')))
    if bests:
        out['best'] = bests[-1]
    return out


def summarize(eval_root: str, out_md: str, out_csv: str):
    rows = []
    for json_path in sorted(glob.glob(osp.join(eval_root, '*.json'))):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tag = osp.splitext(osp.basename(json_path))[0]
        split = data.get('split', '')
        for iv, res in data.get('runs', {}).items():
            cl = res.get('closed_loop_all', {})
            nz = res.get('closed_loop_nonzero_echo', {})
            ze = res.get('closed_loop_zero_echo', {})
            ss = res.get('single_step_all', {})
            diag = res.get('diagnostics', {})
            rows.append(
                {
                    'tag': tag,
                    'split': split,
                    'intervention': iv,
                    'cl_success': round(cl.get('success', 0.0), 2),
                    'cl_precision': round(cl.get('precision', 0.0), 2),
                    'cl_mean_err': round(cl.get('mean_err', 0.0), 4),
                    'cl_p95_err': round(cl.get('p95_err', 0.0), 4),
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

    os.makedirs(osp.dirname(osp.abspath(out_csv)), exist_ok=True)
    if rows:
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    lines = [
        '# Gaussian-STFA v2 Three-Scheme 100-Epoch Evaluation Summary',
        '',
        '| Tag | Split | Intervention | CL Success | CL Precision | CL P95 (m) | Zero-Echo S/P | Single-Step S/P | FPS | tau | Aniso | Off (m) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in rows:
        lines.append(
            f"| `{r['tag']}` | `{r['split']}` | `{r['intervention']}` | "
            f"**{r['cl_success']:.2f}** | **{r['cl_precision']:.2f}** | {r['cl_p95_err']:.3f} | "
            f"{r['zero_echo_success']:.2f}/{r['zero_echo_precision']:.2f} | "
            f"{r['ss_success']:.2f}/{r['ss_precision']:.2f} | {r['fps']:.1f} | "
            f"{r['s0_tau']:.2f} | {r['s0_aniso']:.2f} | {r['s0_offset_m']:.3f} |"
        )
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Wrote {len(rows)} rows -> {out_csv} and {out_md}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['resolve-ckpts', 'summarize'], required=True)
    ap.add_argument('--work-dir', default='')
    ap.add_argument('--eval-root', default='')
    ap.add_argument('--out-md', default='')
    ap.add_argument('--out-csv', default='')
    args = ap.parse_args()

    if args.mode == 'resolve-ckpts':
        cks = resolve_checkpoints(args.work_dir)
        for k, v in cks.items():
            print(f'{k}\t{v}')
    else:
        summarize(args.eval_root, args.out_md, args.out_csv)


if __name__ == '__main__':
    main()
