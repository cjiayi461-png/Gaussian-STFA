#!/usr/bin/env python3
"""Resolve 40/60/80/100 + converged-best checkpoints for evaluation suites."""
import argparse
import glob
import os.path as osp


def resolve_checkpoints(work_dir: str):
    """Return ordered dict of available checkpoints: milestones (40..400) + best / dual-best."""
    out = {}
    for ep in (40, 60, 80, 100, 200, 300, 400):
        p_ms = osp.join(work_dir, f'milestone_epoch_{ep}.pth')
        p_ep = osp.join(work_dir, f'epoch_{ep}.pth')
        if osp.exists(p_ms):
            out[f'ep{ep}'] = p_ms
        elif osp.exists(p_ep):
            out[f'ep{ep}'] = p_ep

    # Dual-best mode (full-power aligned runs): keep Ours-Val and Test-Oracle explicitly separated!
    ours_hits = sorted(glob.glob(osp.join(work_dir, 'best_ours_val_*_epoch_*.pth')))
    oracle_hits = sorted(glob.glob(osp.join(work_dir, 'best_test_oracle_*_epoch_*.pth')))
    if ours_hits or oracle_hits:
        if ours_hits:
            out['best_ours_val'] = ours_hits[-1]
        if oracle_hits:
            out['best_test_oracle'] = oracle_hits[-1]
        return out

    # Legacy single-best mode (100ep runs): prefer converged-window best_success, then best_precision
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
