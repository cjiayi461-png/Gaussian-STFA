#!/usr/bin/env python3
"""Summarize Full-Power Official-Aligned 4-Category Runs (Ped/Van/Cyc 400ep + Car 200ep).

Explicitly separates and labels BOTH selection protocols requested by the user:
  1. `[Ours · Valid Window Best]`       : Selected STRICTLY on `Valid (0017-0018)` (`best_ours_val_success_epoch_<N>.pth`)
  2. `[Ours · Valid 3-Anchor Regret]`   : Selected STRICTLY on `Valid` 3 quantile starts `{0, 1/4, 1/2}` (`val_3anchor_selection_*.json`)
  3. `[Test-Oracle · Paper Protocol]`   : Selected by periodic `Test (0019-0020)` peak (`best_test_oracle_success_epoch_<M>.pth`),
                                          reproducing official SiamMo's `val_dataloader = test_dataset` selection ceiling
  4. `[Fixed Milestones]`               : Fixed `Ep100`, `Ep200`, `Ep300 (Car@Ep200)`, and `Final Ep400 (Car@Ep200)`

Official SiamMo KITTI frame-weighted Mean (`14,068` test frames):
  Mean = (6424 * Car + 6088 * Ped + 1248 * Van + 308 * Cyclist) / 14068
"""
import argparse
import csv
import glob
import json
import os
import os.path as osp
import re
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.summarize_4cat_mean import CAT_LABELS, OFFICIAL_TEST_FRAMES, compute_official_4cat_mean


PAPER_TABLE1 = {
    'car': (76.3, 88.1),
    'ped': (68.6, 93.9),
    'van': (67.9, 80.5),
    'cyc': (78.5, 94.8),
    'mean': (72.3, 90.1),
}

CAT_DIR_EPOCHS = {
    'car': 200,
    'ped': 400,
    'van': 400,
    'cyc': 400,
}

ARMS_FP = (
    ('arm0_hard_mean', 'Arm 0: Orig Hard-Mean (F0)'),
    ('arm3_method_b_3dgs', 'Arm 3: Aniso 3DGS (F3)'),
)

PROTOCOLS_FP = (
    ('ours_val_window', '[Ours · Valid-Only] Converged Val-S Best (`best_ours_val`)'),
    ('ours_val_3anchor', '[Ours · Valid-Only] 3-Anchor Minimax-Regret (`val_3anchor`)'),
    ('test_oracle_best', '[Test-Oracle · Paper Protocol] Periodic Test Peak (`best_test_oracle`)'),
    ('fixed_ep100', '[Fixed Milestone] Epoch 100'),
    ('fixed_ep200', '[Fixed Milestone] Epoch 200'),
    ('fixed_ep300', '[Fixed Milestone] Epoch 300 (Car @ final Ep200)'),
    ('fixed_final', '[Fixed Final] Epoch 400 (Car @ final Ep200)'),
)


def _extract_ckpt_epoch(arm_dir: str, prefix: str) -> int:
    hits = sorted(glob.glob(osp.join(arm_dir, f'{prefix}_*_epoch_*.pth')))
    if not hits:
        return -1
    m = re.search(r'epoch_(\d+)\.pth$', osp.basename(hits[-1]))
    return int(m.group(1)) if m else -1


def _read_eval_tag(work_root: str, arm: str, tag: str, label_override: str = ''):
    p = osp.join(work_root, 'eval_json', f'{arm}_{tag}_test.json')
    if not osp.exists(p):
        return None
    with open(p, 'r', encoding='utf-8') as f:
        data = json.load(f)
    cl = data.get('runs', {}).get('none', {}).get('closed_loop_all')
    if not cl:
        return None
    return {
        'success': float(cl['success']),
        'precision': float(cl['precision']),
        'p95_err': float(cl.get('p95_err', 0.0)),
        'lost_gt2m_frames': int(cl.get('lost_gt2m_frames', 0)),
        'source': label_override or tag,
    }


def _resolve_root_entry(wroot: str, ep_max: int, cat: str, arm: str, proto: str):
    if not osp.isdir(wroot):
        return None
    arm_dir = osp.join(wroot, arm)

    if proto == 'ours_val_window':
        ep = _extract_ckpt_epoch(arm_dir, 'best_ours_val')
        lbl = f'ours_val(ep{ep})' if ep > 0 else 'ours_val'
        return _read_eval_tag(wroot, arm, 'best_ours_val', lbl)

    if proto == 'test_oracle_best':
        ep = _extract_ckpt_epoch(arm_dir, 'best_test_oracle')
        lbl = f'test_oracle(ep{ep})' if ep > 0 else 'test_oracle'
        return _read_eval_tag(wroot, arm, 'best_test_oracle', lbl)

    if proto == 'ours_val_3anchor':
        sel_p = osp.join(wroot, 'probes', f'val_3anchor_selection_{arm}.json')
        if not osp.exists(sel_p):
            return None
        with open(sel_p, 'r', encoding='utf-8') as f:
            sel = json.load(f)
        tag = sel.get('selected_tag', '')
        ep = int(sel.get('selected_epoch', -1))
        return _read_eval_tag(wroot, arm, tag, f'3anchor->{tag}(ep{ep})')

    if proto == 'fixed_ep100':
        return _read_eval_tag(wroot, arm, 'ep100', 'ep100')

    if proto == 'fixed_ep200':
        return _read_eval_tag(wroot, arm, 'ep200', 'ep200')

    if proto == 'fixed_ep300':
        tag = 'ep200' if cat == 'car' else 'ep300'
        return _read_eval_tag(wroot, arm, tag, tag)

    if proto == 'fixed_final':
        tag = f'ep{ep_max}'
        return _read_eval_tag(wroot, arm, tag, tag)

    return None


def _resolve_fp_entry(work_base: str, cat: str, arm: str, proto: str):
    ep_max = CAT_DIR_EPOCHS[cat]
    wroot = osp.join(work_base, 'fullpower_aligned', f'fe3dgs_{cat}_fp{ep_max}ep')
    return _resolve_root_entry(wroot, ep_max, cat, arm, proto)


def _resolve_van_fix_entry(work_base: str, arm: str, proto: str):
    wroot = osp.join(work_base, 'van_fix400', 'fe3dgs_van_fix400ep')
    return _resolve_root_entry(wroot, 400, 'van', arm, proto)


def summarize_fullpower(work_base: str, reference_base=None):
    reference_base = reference_base or work_base
    out_dir = osp.join(work_base, 'fullpower_aligned')
    os.makedirs(out_dir, exist_ok=True)

    csv_rows = []
    md_lines = [
        '# Full-Power Official-Aligned 4-Category KITTI Summary (`Ped/Van/Cyc 400ep + Car 200ep`)',
        '',
        '- **Official Frame-Weighted Mean**: `Mean = (6424 * Car + 6088 * Ped + 1248 * Van + 308 * Cyclist) / 14068`.',
        '- **Selection Protocols Clearly Separated**:',
        '  1. **`[Ours · Valid-Only]`**: Selected purely on `Valid (0017–0018)` (`best_ours_val` window peak & `val_3anchor` minimax-regret) — **zero Test leakage**.',
        '  2. **`[Test-Oracle · Paper Protocol]`**: Selected by periodic `Test (0019–0020)` peak (`best_test_oracle`), matching official SiamMo GitHub `val_dataloader = test_dataset`.',
        '  3. **`[Fixed Milestones]`**: Fixed `Ep100`, `Ep200`, `Ep300`, `Ep400` (`Car` max `Ep200`).',
        f"- **SiamMo Paper Table 1 Reference**: Car `{PAPER_TABLE1['car'][0]:.1f}/{PAPER_TABLE1['car'][1]:.1f}` | "
        f"Ped `{PAPER_TABLE1['ped'][0]:.1f}/{PAPER_TABLE1['ped'][1]:.1f}` | "
        f"Van `{PAPER_TABLE1['van'][0]:.1f}/{PAPER_TABLE1['van'][1]:.1f}` | "
        f"Cyclist `{PAPER_TABLE1['cyc'][0]:.1f}/{PAPER_TABLE1['cyc'][1]:.1f}` | "
        f"**Mean `{PAPER_TABLE1['mean'][0]:.1f}/{PAPER_TABLE1['mean'][1]:.1f}`**",
        '',
    ]

    for proto_key, proto_title in PROTOCOLS_FP:
        md_lines += [
            f'## {proto_title}',
            '',
            f"| Model | {CAT_LABELS['car']} | {CAT_LABELS['ped']} | {CAT_LABELS['van']} | {CAT_LABELS['cyc']} | Official Mean (S / P) | Macro Mean (S / P) |",
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        arm_aggs = {}
        arm_cats = {}
        for arm_key, arm_label in ARMS_FP:
            cat_m = {}
            for cat in ('car', 'ped', 'van', 'cyc'):
                m = _resolve_fp_entry(reference_base, cat, arm_key, proto_key)
                if m is not None:
                    cat_m[cat] = m
            agg = compute_official_4cat_mean(cat_m)
            arm_aggs[arm_key] = agg
            arm_cats[arm_key] = cat_m

            cells = []
            for cat in ('car', 'ped', 'van', 'cyc'):
                m = cat_m.get(cat)
                if m is None:
                    cells.append('*(pending)*')
                else:
                    cells.append(f"{m['success']:.2f} / {m['precision']:.2f} (`{m['source']}`)")

            if agg['weighted_success'] is not None:
                note = '' if agg['is_complete_4cat'] else f" *({agg['num_categories']}/4)*"
                w_str = f"**{agg['weighted_success']:.2f} / {agg['weighted_precision']:.2f}**{note}"
                m_str = f"{agg['macro_success']:.2f} / {agg['macro_precision']:.2f}"
            else:
                w_str, m_str = '*(pending)*', '*(pending)*'

            md_lines.append(f'| {arm_label} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {w_str} | {m_str} |')

            row = {
                'protocol': proto_key,
                'protocol_label': proto_title,
                'arm': arm_key,
                'is_complete_4cat': agg['is_complete_4cat'],
                'covered_frames': agg['covered_frames'],
            }
            for cat in ('car', 'ped', 'van', 'cyc'):
                m = cat_m.get(cat)
                row[f'{cat}_s'] = round(m['success'], 4) if m else ''
                row[f'{cat}_p'] = round(m['precision'], 4) if m else ''
                row[f'{cat}_p95'] = round(m['p95_err'], 4) if m else ''
                row[f'{cat}_lost'] = m['lost_gt2m_frames'] if m else ''
                row[f'{cat}_ckpt'] = m['source'] if m else 'PENDING'
            row['mean_weighted_s'] = round(agg['weighted_success'], 4) if agg['weighted_success'] is not None else ''
            row['mean_weighted_p'] = round(agg['weighted_precision'], 4) if agg['weighted_precision'] is not None else ''
            row['mean_macro_s'] = round(agg['macro_success'], 4) if agg['macro_success'] is not None else ''
            row['mean_macro_p'] = round(agg['macro_precision'], 4) if agg['macro_precision'] is not None else ''
            csv_rows.append(row)

        # Add F3 - F0 delta row if any overlapping category is complete
        a0, a3 = arm_cats['arm0_hard_mean'], arm_cats['arm3_method_b_3dgs']
        d_cells = []
        for cat in ('car', 'ped', 'van', 'cyc'):
            if cat in a0 and cat in a3:
                d_cells.append(f"**{a3[cat]['success']-a0[cat]['success']:+.2f} / {a3[cat]['precision']-a0[cat]['precision']:+.2f}**")
            else:
                d_cells.append('—')
        agg0, agg3 = arm_aggs['arm0_hard_mean'], arm_aggs['arm3_method_b_3dgs']
        if agg0['is_complete_4cat'] and agg3['is_complete_4cat']:
            dw = f"**{agg3['weighted_success']-agg0['weighted_success']:+.2f} / {agg3['weighted_precision']-agg0['weighted_precision']:+.2f}**"
            dm = f"{agg3['macro_success']-agg0['macro_success']:+.2f} / {agg3['macro_precision']-agg0['macro_precision']:+.2f}"
        else:
            dw, dm = '—', '—'
        md_lines.append(f'| **Delta (F3 3DGS - F0 Orig)** | {d_cells[0]} | {d_cells[1]} | {d_cells[2]} | {d_cells[3]} | {dw} | {dm} |')
        md_lines.append('')

    # Optional Appendix: Isolated Van Specialist Fix (`van_fix400`) side-by-side comparison & updated 4-Cat Mean
    vfix_root = osp.join(work_base, 'van_fix400', 'fe3dgs_van_fix400ep')
    vfix_rows = []
    if osp.isdir(vfix_root):
        md_lines += [
            '## Van Specialist Fix Comparison (`van_fix400`: 3D-`getOffsetBB` + Flip/TimeFlip + FP32 BS=256 + YawScale)',
            '',
            '| Protocol | Arm 0 `fp400` -> **`fix400`** | Arm 3 `fp400` -> **`fix400`** | Fix400 Delta (F3 - F0) | 4-Cat Mean w/ `fix400` (F0 -> **F3**) |',
            '|---|---:|---:|---:|---:|',
        ]
        for proto_key, proto_title in PROTOCOLS_FP:
            old0 = _resolve_fp_entry(reference_base, 'van', 'arm0_hard_mean', proto_key)
            old3 = _resolve_fp_entry(reference_base, 'van', 'arm3_method_b_3dgs', proto_key)
            fix0 = _resolve_van_fix_entry(work_base, 'arm0_hard_mean', proto_key)
            fix3 = _resolve_van_fix_entry(work_base, 'arm3_method_b_3dgs', proto_key)
            if fix0 is None and fix3 is None:
                continue

            def _pair_cell(old_m, fix_m):
                o_s = f"{old_m['success']:.2f}/{old_m['precision']:.2f}" if old_m else '*(n/a)*'
                f_s = f"**{fix_m['success']:.2f}/{fix_m['precision']:.2f}** (`{fix_m['source']}`)" if fix_m else '*(pending)*'
                return f'{o_s} -> {f_s}'

            d_fix = (
                f"**{fix3['success'] - fix0['success']:+.2f} / {fix3['precision'] - fix0['precision']:+.2f}**"
                if (fix0 and fix3) else '—'
            )

            mean_parts = []
            agg_pair = {}
            for arm_k, fix_m in (('arm0_hard_mean', fix0), ('arm3_method_b_3dgs', fix3)):
                cm = {}
                for c in ('car', 'ped', 'cyc'):
                    mc = _resolve_fp_entry(reference_base, c, arm_k, proto_key)
                    if mc is not None:
                        cm[c] = mc
                if fix_m is not None:
                    cm['van'] = fix_m
                agg_c = compute_official_4cat_mean(cm)
                agg_pair[arm_k] = agg_c
                if agg_c['weighted_success'] is not None:
                    tag_n = '' if agg_c['is_complete_4cat'] else f"({agg_c['num_categories']}/4)"
                    mean_parts.append(f"{agg_c['weighted_success']:.2f}/{agg_c['weighted_precision']:.2f}{tag_n}")
                else:
                    mean_parts.append('*(pending)*')
            mean_cell = f"{mean_parts[0]} -> **{mean_parts[1]}**"
            md_lines.append(
                f'| {proto_title} | {_pair_cell(old0, fix0)} | {_pair_cell(old3, fix3)} | {d_fix} | {mean_cell} |'
            )
            vfix_rows.append({
                'protocol': proto_key,
                'van_fp400_arm0_s': round(old0['success'], 4) if old0 else '',
                'van_fp400_arm0_p': round(old0['precision'], 4) if old0 else '',
                'van_fix400_arm0_s': round(fix0['success'], 4) if fix0 else '',
                'van_fix400_arm0_p': round(fix0['precision'], 4) if fix0 else '',
                'van_fix400_arm0_ckpt': fix0['source'] if fix0 else 'PENDING',
                'van_fp400_arm3_s': round(old3['success'], 4) if old3 else '',
                'van_fp400_arm3_p': round(old3['precision'], 4) if old3 else '',
                'van_fix400_arm3_s': round(fix3['success'], 4) if fix3 else '',
                'van_fix400_arm3_p': round(fix3['precision'], 4) if fix3 else '',
                'van_fix400_arm3_ckpt': fix3['source'] if fix3 else 'PENDING',
                'mean4cat_with_fix_arm0_s': round(agg_pair['arm0_hard_mean']['weighted_success'], 4) if agg_pair['arm0_hard_mean']['weighted_success'] is not None else '',
                'mean4cat_with_fix_arm3_s': round(agg_pair['arm3_method_b_3dgs']['weighted_success'], 4) if agg_pair['arm3_method_b_3dgs']['weighted_success'] is not None else '',
            })
        md_lines.append('')

    out_csv = osp.join(out_dir, 'FullPower_4Cat_Aligned_Summary.csv')
    out_vfix_csv = osp.join(out_dir, 'Van_Fix400_Comparison.csv')
    out_md = osp.join(out_dir, 'FullPower_4Cat_Aligned_Summary.md')
    if csv_rows:
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    if vfix_rows:
        with open(out_vfix_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(vfix_rows[0].keys()))
            w.writeheader()
            w.writerows(vfix_rows)
    Path(out_md).write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'[FullPower-Summary] Saved {out_md} and {out_csv}')
    return {'summary_md': out_md, 'summary_csv': out_csv, 'van_fix_csv': out_vfix_csv if vfix_rows else None, 'rows': csv_rows, 'van_fix_rows': vfix_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-base', required=True)
    ap.add_argument('--reference-base')
    args = ap.parse_args()
    summarize_fullpower(args.work_base, args.reference_base)


if __name__ == '__main__':
    main()
