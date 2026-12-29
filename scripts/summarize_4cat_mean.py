#!/usr/bin/env python3
"""Aggregate KITTI 4-Category (Car, Pedestrian, Van, Cyclist) Front-End 3DGS Results & Official Mean.

Official SiamMo KITTI frame-weighted Mean formula (`怎样选择SiamMo权重.md`):
  Mean = (6424 * Car + 6088 * Ped + 1248 * Van + 308 * Cyclist) / 14068
Computed in full floating-point precision separately for closed-loop Success and Precision before rounding.

Reports clean, non-cherry-picked protocol rows across all 4 arms:
  1. `window_val_s_50_100`   : Ep50-100 highest validation Success checkpoint (primary single-rule protocol)
  2. `val_3anchor_regret`    : Valid 3-anchor {0, 1/4, 1/2} minimax-regret checkpoint (robustness recheck)
  3. `fixed_ep60`            : Fixed Epoch 60 milestone across all categories
  4. `fixed_ep80`            : Fixed Epoch 80 milestone across all categories
  5. `fixed_ep100`           : Fixed Epoch 100 final checkpoint across all categories
  6. `fixed_ep40`            : Fixed Epoch 40 early milestone across all categories
"""
import argparse
import csv
import glob
import json
import os
import os.path as osp
import re
from pathlib import Path

OFFICIAL_TEST_FRAMES = {
    'car': 6424,
    'ped': 6088,
    'van': 1248,
    'cyc': 308,
}
TOTAL_OFFICIAL_FRAMES = 14068  # 6424 + 6088 + 1248 + 308

CAT_LABELS = {
    'car': 'Car (6,424)',
    'ped': 'Pedestrian (6,088)',
    'van': 'Van (1,248)',
    'cyc': 'Cyclist (308)',
}

ARMS = (
    'arm0_hard_mean',
    'arm1_ctrl_a_geom',
    'arm2_ctrl_b0_trilinear',
    'arm3_method_b_3dgs',
)

ARM_SHORT = {
    'arm0_hard_mean': 'Arm 0 (Orig Hard-Mean)',
    'arm1_ctrl_a_geom': 'Arm 1 (Ctrl-A Local Geom)',
    'arm2_ctrl_b0_trilinear': 'Arm 2 (Ctrl-B0 Trilinear)',
    'arm3_method_b_3dgs': 'Arm 3 (Method-B Aniso 3DGS)',
}

PROTOCOLS = (
    ('window_val_s_50_100', 'Ep50-100 Max Val-S Rule'),
    ('val_3anchor_regret', 'Valid 3-Anchor Minimax-Regret Rule'),
    ('fixed_ep60', 'Fixed Epoch 60'),
    ('fixed_ep80', 'Fixed Epoch 80'),
    ('fixed_ep100', 'Fixed Epoch 100'),
    ('fixed_ep40', 'Fixed Epoch 40'),
)


def compute_official_4cat_mean(cat_metrics: dict):
    """Compute official 14,068-frame weighted Mean (and macro Mean) over available categories.

    Args:
        cat_metrics: mapping `cat -> {'success': float, 'precision': float, ...}` for subset of {'car','ped','van','cyc'}.
    Returns:
        dict with `is_complete_4cat`, `covered_frames`, `weighted_success`, `weighted_precision`,
        `macro_success`, `macro_precision`.
    """
    present = [c for c in ('car', 'ped', 'van', 'cyc') if c in cat_metrics and cat_metrics[c] is not None]
    if not present:
        return {
            'is_complete_4cat': False,
            'num_categories': 0,
            'covered_frames': 0,
            'weighted_success': None,
            'weighted_precision': None,
            'macro_success': None,
            'macro_precision': None,
        }
    frames_sum = sum(OFFICIAL_TEST_FRAMES[c] for c in present)
    w_s = sum(OFFICIAL_TEST_FRAMES[c] * float(cat_metrics[c]['success']) for c in present) / float(frames_sum)
    w_p = sum(OFFICIAL_TEST_FRAMES[c] * float(cat_metrics[c]['precision']) for c in present) / float(frames_sum)
    m_s = sum(float(cat_metrics[c]['success']) for c in present) / float(len(present))
    m_p = sum(float(cat_metrics[c]['precision']) for c in present) / float(len(present))
    return {
        'is_complete_4cat': (len(present) == 4 and frames_sum == TOTAL_OFFICIAL_FRAMES),
        'num_categories': len(present),
        'covered_frames': frames_sum,
        'weighted_success': w_s,
        'weighted_precision': w_p,
        'macro_success': m_s,
        'macro_precision': m_p,
    }


def _read_test_eval(work_root: str, arm: str, tag: str):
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
        'tag': tag,
        'json_path': p,
    }


def _find_best_ckpt_epoch(arm_dir: str):
    for pat in (
        'best_converged_success_epoch_*.pth',
        'best_success_epoch_*.pth',
        'best_precision_epoch_*.pth',
    ):
        hits = sorted(glob.glob(osp.join(arm_dir, pat)))
        if hits:
            fn = osp.basename(hits[-1])
            m = re.search(r'epoch_(\d+)\.pth$', fn)
            return fn, (int(m.group(1)) if m else -1)
    return '', -1


def _find_scalars_window_peak_epoch(arm_dir: str, min_ep: int = 50, max_ep: int = 100):
    sfiles = sorted(glob.glob(osp.join(arm_dir, '**', 'scalars.json'), recursive=True))
    val_by_ep = {}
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
                if 'success' in rec and ('loss' not in rec and 'regression_loss' not in rec):
                    ep = int(rec.get('step', rec.get('epoch', 0)))
                    if min_ep <= ep <= max_ep:
                        val_by_ep[ep] = float(rec['success'])
    if not val_by_ep:
        return -1
    return max(sorted(val_by_ep.keys()), key=lambda e: val_by_ep[e])


def _resolve_protocol_entry(work_root: str, arm: str, protocol: str):
    if not osp.isdir(work_root):
        return None
    arm_dir = osp.join(work_root, arm)

    if protocol.startswith('fixed_ep'):
        tag = protocol.replace('fixed_', '')  # ep40 / ep60 / ep80 / ep100
        m = _read_test_eval(work_root, arm, tag)
        if m is not None:
            m['epoch'] = int(tag[2:])
            m['source'] = tag
        return m

    if protocol == 'val_3anchor_regret':
        sel_p = osp.join(work_root, 'probes', f'val_3anchor_selection_{arm}.json')
        if not osp.exists(sel_p):
            return None
        with open(sel_p, 'r', encoding='utf-8') as f:
            sel = json.load(f)
        tag = sel.get('selected_tag', '')
        m = _read_test_eval(work_root, arm, tag)
        if m is not None:
            m['epoch'] = int(sel.get('selected_epoch', -1))
            m['source'] = f"{tag}(ep{m['epoch']})"
        return m

    if protocol == 'window_val_s_50_100':
        best_fn, best_ep = _find_best_ckpt_epoch(arm_dir)
        # Case 1: Trained with ConvergedBestCheckpointHook -> `best` IS exact Ep50-100 max Val-S!
        if best_fn.startswith('best_converged_success_'):
            m = _read_test_eval(work_root, arm, 'best')
            if m is not None:
                m['epoch'] = best_ep
                m['source'] = f'best(ep{best_ep})'
                return m

        # Case 2: Earlier Car/Ped runs -> check scalars.json for exact Ep50-100 Val-S peak
        peak_ep = _find_scalars_window_peak_epoch(arm_dir, 50, 100)
        if peak_ep in (60, 80, 100):
            m = _read_test_eval(work_root, arm, f'ep{peak_ep}')
            if m is not None:
                m['epoch'] = peak_ep
                m['source'] = f'ep{peak_ep}'
                return m
        if peak_ep > 0 and best_ep == peak_ep:
            m = _read_test_eval(work_root, arm, 'best')
            if m is not None:
                m['epoch'] = best_ep
                m['source'] = f'best(ep{best_ep})'
                return m
        if best_ep >= 50:
            m = _read_test_eval(work_root, arm, 'best')
            if m is not None:
                m['epoch'] = best_ep
                m['source'] = f'best(ep{best_ep})'
                return m
        # Fallback if exact intermediate peak (e.g. ep55 on legacy Car arm0) wasn't saved as .pth:
        # pick nearest saved late milestone without touching test scores!
        if peak_ep >= 50:
            avail_late = []
            for cand_ep in (60, 80, 100):
                mc = _read_test_eval(work_root, arm, f'ep{cand_ep}')
                if mc is not None:
                    avail_late.append((abs(cand_ep - peak_ep), cand_ep, mc))
            if avail_late:
                avail_late.sort(key=lambda x: (x[0], x[1]))
                _, chosen_ep, mc = avail_late[0]
                mc['epoch'] = chosen_ep
                mc['source'] = f'ep{chosen_ep}(nearest->val_ep{peak_ep})'
                return mc
        return None

    return None


def summarize_work_base(work_base: str):
    cat_roots = {
        cat: osp.join(work_base, f'frontend_3dgs_{cat}_100ep')
        for cat in ('car', 'ped', 'van', 'cyc')
    }

    csv_rows = []
    md_lines = [
        '# Front-End 3D Gaussian (`GaussianVoxelNet`) 4-Category KITTI Summary',
        '',
        '- **Official Frame-Weighted Mean Formula**: `Mean = (6424 * Car + 6088 * Ped + 1248 * Van + 308 * Cyclist) / 14068` (computed in full precision before rounding).',
        '- **Zero Test Cherry-Picking**: Every row below applies a single uniform checkpoint rule across all categories.',
        '',
    ]

    for proto_key, proto_title in PROTOCOLS:
        any_found = False
        proto_table = []
        for arm in ARMS:
            cat_m = {}
            for cat in ('car', 'ped', 'van', 'cyc'):
                m = _resolve_protocol_entry(cat_roots[cat], arm, proto_key)
                if m is not None:
                    cat_m[cat] = m
                    any_found = True
            agg = compute_official_4cat_mean(cat_m)
            row = {
                'protocol': proto_key,
                'protocol_title': proto_title,
                'arm': arm,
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
            proto_table.append((arm, cat_m, agg))

        if not any_found:
            continue

        all_complete = all(agg['is_complete_4cat'] for _, _, agg in proto_table)
        mean_col_hdr = '4-Cat Official Mean (S / P)' if all_complete else 'Covered-Cat Weighted Mean (S / P)'
        md_lines += [
            f'## {proto_title} (`{proto_key}`)',
            '',
            f"| Arm | {CAT_LABELS['car']} | {CAT_LABELS['ped']} | {CAT_LABELS['van']} | {CAT_LABELS['cyc']} | {mean_col_hdr} | Macro Mean (S / P) |",
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for arm, cat_m, agg in proto_table:
            cells = []
            for cat in ('car', 'ped', 'van', 'cyc'):
                m = cat_m.get(cat)
                if m is None:
                    cells.append('*(pending)*')
                else:
                    cells.append(f"{m['success']:.2f} / {m['precision']:.2f} (`{m['source']}`)")
            if agg['weighted_success'] is not None:
                tag_note = '' if agg['is_complete_4cat'] else f" *({agg['num_categories']}/4)*"
                w_str = f"**{agg['weighted_success']:.2f} / {agg['weighted_precision']:.2f}**{tag_note}"
                m_str = f"{agg['macro_success']:.2f} / {agg['macro_precision']:.2f}"
            else:
                w_str = '*(pending)*'
                m_str = '*(pending)*'
            md_lines.append(
                f"| {ARM_SHORT[arm]} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {w_str} | {m_str} |"
            )
        md_lines.append('')

    out_csv = osp.join(work_base, 'Frontend_3DGS_4Category_Summary.csv')
    out_md = osp.join(work_base, 'Frontend_3DGS_4Category_Summary.md')
    os.makedirs(osp.abspath(work_base), exist_ok=True)
    if csv_rows:
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    Path(out_md).write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print(f'[4Cat-Summary] Saved {out_md} and {out_csv}')
    return {'summary_md': out_md, 'summary_csv': out_csv, 'rows': csv_rows}


def main():
    ap = argparse.ArgumentParser(description='Summarize 4-Category KITTI Front-End 3DGS Results & Official Mean')
    ap.add_argument('--work-base', required=True, help='Parent work_dirs directory containing frontend_3dgs_<cat>_100ep')
    args = ap.parse_args()
    summarize_work_base(args.work_base)


if __name__ == '__main__':
    main()
