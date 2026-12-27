#!/usr/bin/env python3
"""Resolve 40/60/80/best checkpoints and summarize 3-scheme evaluation JSONs."""
import argparse
import csv
import glob
import json
import os
import os.path as osp
from pathlib import Path


def resolve_checkpoints(work_dir: str):
    """Return ordered dict of available checkpoints: ep40, ep60, ep80, best."""
    out = {}
    for ep in (40, 60, 80):
        p = osp.join(work_dir, f'milestone_epoch_{ep}.pth')
        if osp.exists(p):
            out[f'ep{ep}'] = p

    bests = sorted(glob.glob(osp.join(work_dir, 'best_precision_epoch_*.pth')))
    if bests:
        out['best'] = bests[-1]
    elif osp.exists(osp.join(work_dir, 'last_checkpoint')):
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
