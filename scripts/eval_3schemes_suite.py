#!/usr/bin/env python3
"""Resolve 40/60/80/100 + converged-best checkpoints for evaluation suites."""
import argparse
import glob
import os.path as osp


def resolve_checkpoints(work_dir: str):
    """Return ordered dict of available checkpoints: ep40, ep60, ep80, ep100, best."""
    out = {}
    for ep in (40, 60, 80):
        p = osp.join(work_dir, f'milestone_epoch_{ep}.pth')
        if osp.exists(p):
            out[f'ep{ep}'] = p

    ep100 = osp.join(work_dir, 'epoch_100.pth')
    if osp.exists(ep100):
        out['ep100'] = ep100

    # Prefer converged-window (ep>=50) best_success, then full-run best_success, then legacy best_precision
    for pat in (
        'best_converged_success_epoch_*.pth',
        'best_success_epoch_*.pth',
        'best_precision_epoch_*.pth',
    ):
        hits = sorted(glob.glob(osp.join(work_dir, pat)))
        if hits:
            out['best'] = hits[-1]
            break

    if 'best' not in out and osp.exists(osp.join(work_dir, 'last_checkpoint')):
        with open(osp.join(work_dir, 'last_checkpoint'), 'r', encoding='utf-8') as f:
            cand = f.read().strip()
        if cand and osp.exists(cand):
            out['best'] = cand
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['resolve-ckpts'], required=True)
    ap.add_argument('--work-dir', required=True)
    args = ap.parse_args()

    cks = resolve_checkpoints(args.work_dir)
    for k, v in cks.items():
        print(f'{k}\t{v}')


if __name__ == '__main__':
    main()
