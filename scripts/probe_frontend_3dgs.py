#!/usr/bin/env python3
"""Falsification probes & 7-DoF axis-replacement attribution for Front-End 3D Gaussian SiamMo.

Implements all diagnostics required in `SiamMo点云前端高斯与3DGS补记.md`:
  1. `box-decompose`:
     - Decomposes 3D center error in GT box local frame: longitudinal (e_long / L), lateral short-axis (e_lat / W),
       vertical (e_z / H), yaw error mod 180 deg (geometric overlap) & mod 360 deg (heading).
     - Performs single-axis GT replacement (`orig`, `replace_lat`, `replace_long`, `replace_z`, `replace_yaw`)
       on saved 7-DoF per-frame CSVs without closed-loop feedback, quantifying how much of Delta-Success
       comes from lateral boundary localization vs longitudinal vs vertical vs heading.
  2. `synthetic-probe`:
     - Subsampling stability: keeps 75% / 50% / 25% of target echoes (plus 0-pt empty target check) under
       identical reference box, measuring BEV feature cosine similarity and prediction jitter std (m).
     - Micro-shift sensitivity: shifts foreground points by +-5..20 cm along box width (lateral) & length,
       measuring predicted displacement slope (detecting over-smoothing blur kernels).
  3. `val-3anchor`:
     - Read-only validation checkpoint recheck across <=4 deduplicated late candidates ({ep60, ep80, ep100, best}).
     - Initializes closed-loop tracking on `Valid` from 3 tracklet quantile anchors s in {0, floor((L-1)/4), floor((L-1)/2)},
       scoring update frames (frame_id > s) only, and selects the candidate minimizing worst-anchor Success regret
       (tie-break: anchor-0 Success, then fixed priority ep80 > ep100 > ep60 > best) with LOO tracklet stability diagnostics.
"""
import argparse
import csv
import json
import math
import os
import os.path as osp
import re
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F


def _trapz(y, x):
    fn = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')
    return float(fn(y, x=x))


def compute_sp_21(ious, dists):
    ious = np.asarray(ious, dtype=np.float64)
    dists = np.asarray(dists, dtype=np.float64)
    if ious.size == 0:
        return dict(success=0.0, precision=0.0, count=0)
    p_ax = np.linspace(0.0, 2.0, 21)
    s_ax = np.linspace(0.0, 1.0, 21)
    prec = np.array([(dists <= t).mean() for t in p_ax])
    succ = np.array([(ious >= t).mean() for t in s_ax])
    return dict(
        success=_trapz(succ, s_ax) * 100.0,
        precision=_trapz(prec, p_ax) * 100.0 / 2.0,
        count=int(ious.size),
    )


def _rect_corners_2d(cx: float, cy: float, length: float, width: float, yaw_rad: float):
    """Return 4 CCW 2D corners (4, 2) of an oriented box (local X = length, local Y = width)."""
    hl = 0.5 * length
    hw = 0.5 * width
    local = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], dtype=np.float64)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([cx, cy], dtype=np.float64)


def _polygon_area_2d(poly):
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * abs(area)


def _sutherland_hodgman_clip(subject_poly, clip_poly):
    """Clip CCW convex polygon `subject_poly` against CCW convex `clip_poly`."""
    def _inside(pt, a, b):
        return (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0]) >= -1e-12

    def _intersect(p1, p2, a, b):
        dx_p, dy_p = p2[0] - p1[0], p2[1] - p1[1]
        dx_e, dy_e = b[0] - a[0], b[1] - a[1]
        denom = dx_p * dy_e - dy_p * dx_e
        if abs(denom) < 1e-14:
            return p2
        t = ((a[0] - p1[0]) * dy_e - (a[1] - p1[1]) * dx_e) / denom
        return (p1[0] + t * dx_p, p1[1] + t * dy_p)

    out = [tuple(p) for p in subject_poly]
    m = len(clip_poly)
    for i in range(m):
        a = clip_poly[i]
        b = clip_poly[(i + 1) % m]
        inp = out
        out = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if _inside(e, a, b):
                if not _inside(s, a, b):
                    out.append(_intersect(s, e, a, b))
                out.append(e)
            elif _inside(s, a, b):
                out.append(_intersect(s, e, a, b))
            s = e
    return out


def exact_3d_box_iou(c1, wlh1, yaw1_deg: float, c2, wlh2, yaw2_deg: float) -> float:
    """Exact 3D oriented bounding box IoU (up-axis Z, wlh = [width, length, height])."""
    w1, l1, h1 = float(wlh1[0]), float(wlh1[1]), float(wlh1[2])
    w2, l2, h2 = float(wlh2[0]), float(wlh2[1]), float(wlh2[2])

    z_min = max(float(c1[2]) - 0.5 * h1, float(c2[2]) - 0.5 * h2)
    z_max = min(float(c1[2]) + 0.5 * h1, float(c2[2]) + 0.5 * h2)
    inter_h = max(0.0, z_max - z_min)
    if inter_h <= 0.0:
        return 0.0

    poly1 = _rect_corners_2d(float(c1[0]), float(c1[1]), l1, w1, math.radians(yaw1_deg))
    poly2 = _rect_corners_2d(float(c2[0]), float(c2[1]), l2, w2, math.radians(yaw2_deg))
    inter_poly = _sutherland_hodgman_clip(poly1, poly2)
    inter_area = _polygon_area_2d(inter_poly)
    if inter_area <= 0.0:
        return 0.0

    inter_vol = inter_area * inter_h
    vol1 = w1 * l1 * h1
    vol2 = w2 * l2 * h2
    union_vol = max(vol1 + vol2 - inter_vol, 1e-12)
    return float(inter_vol / union_vol)


def _wrap_deg(d: float, period: float = 360.0) -> float:
    half = 0.5 * period
    return ((d + half) % period) - half


def _eval_single_csv_axis_replacements(csv_path: str):
    """Evaluate local errors & 5 counterfactual GT-axis replacements on a 7-DoF per-frame CSV."""
    with open(csv_path, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows or 'gt_x' not in rows[0]:
        raise ValueError(f'{csv_path} does not contain 7-DoF box columns (gt_x..pred_yaw_deg).')

    modes = ('orig', 'replace_lat', 'replace_long', 'replace_z', 'replace_yaw')
    ious = {m: [] for m in modes}
    dists = {m: [] for m in modes}

    rel_lat_errs, rel_long_errs, rel_z_errs = [], [], []
    yaw180_errs, yaw360_errs = [], []

    for r in rows:
        fid = int(r['frame_id'])
        gt_c = np.array([float(r['gt_x']), float(r['gt_y']), float(r['gt_z'])], dtype=np.float64)
        wlh = np.array([float(r['gt_w']), float(r['gt_l']), float(r['gt_h'])], dtype=np.float64)
        gt_yaw = float(r['gt_yaw_deg'])

        pr_c = np.array([float(r['pred_x']), float(r['pred_y']), float(r['pred_z'])], dtype=np.float64)
        pr_yaw = float(r['pred_yaw_deg'])

        # Decompose (pr_c - gt_c) in GT local frame: X = longitudinal (L), Y = lateral (W), Z = height (H)
        ang = math.radians(gt_yaw)
        ca, sa = math.cos(ang), math.sin(ang)
        rot_gt = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        e_local = rot_gt.T @ (pr_c - gt_c)  # [e_long, e_lat, e_z]

        if fid > 0:
            rel_long_errs.append(abs(e_local[0]) / max(wlh[1], 1e-6))
            rel_lat_errs.append(abs(e_local[1]) / max(wlh[0], 1e-6))
            rel_z_errs.append(abs(e_local[2]) / max(wlh[2], 1e-6))
            yaw360_errs.append(abs(_wrap_deg(pr_yaw - gt_yaw, 360.0)))
            yaw180_errs.append(abs(_wrap_deg(pr_yaw - gt_yaw, 180.0)))

        variants = {
            'orig': (e_local.copy(), pr_yaw),
            'replace_lat': (np.array([e_local[0], 0.0, e_local[2]]), pr_yaw),
            'replace_long': (np.array([0.0, e_local[1], e_local[2]]), pr_yaw),
            'replace_z': (np.array([e_local[0], e_local[1], 0.0]), pr_yaw),
            'replace_yaw': (e_local.copy(), gt_yaw),
        }
        for m, (e_vec, y_deg) in variants.items():
            c_mod = gt_c + rot_gt @ e_vec
            ious[m].append(exact_3d_box_iou(gt_c, wlh, gt_yaw, c_mod, wlh, y_deg))
            dists[m].append(float(np.linalg.norm(c_mod - gt_c)))

    sp_by_mode = {m: compute_sp_21(ious[m], dists[m]) for m in modes}
    local_stats = {
        'median_abs_lat_over_W': float(np.median(rel_lat_errs)) if rel_lat_errs else 0.0,
        'p90_abs_lat_over_W': float(np.percentile(rel_lat_errs, 90)) if rel_lat_errs else 0.0,
        'median_abs_long_over_L': float(np.median(rel_long_errs)) if rel_long_errs else 0.0,
        'median_abs_z_over_H': float(np.median(rel_z_errs)) if rel_z_errs else 0.0,
        'median_yaw_err_mod180_deg': float(np.median(yaw180_errs)) if yaw180_errs else 0.0,
        'median_yaw_err_mod360_deg': float(np.median(yaw360_errs)) if yaw360_errs else 0.0,
    }
    return sp_by_mode, local_stats


def decompose_pair_csvs(base_csv: str, cand_csv: str, out_json: str = None):
    """Compare two 7-DoF per-frame CSVs via local error decomposition & single-axis GT replacement."""
    base_sp, base_loc = _eval_single_csv_axis_replacements(base_csv)
    cand_sp, cand_loc = _eval_single_csv_axis_replacements(cand_csv)

    comparisons = {}
    for m in ('orig', 'replace_lat', 'replace_long', 'replace_z', 'replace_yaw'):
        comparisons[m] = {
            'base_success': round(base_sp[m]['success'], 3),
            'cand_success': round(cand_sp[m]['success'], 3),
            'delta_success': round(cand_sp[m]['success'] - base_sp[m]['success'], 3),
            'base_precision': round(base_sp[m]['precision'], 3),
            'cand_precision': round(cand_sp[m]['precision'], 3),
            'delta_precision': round(cand_sp[m]['precision'] - base_sp[m]['precision'], 3),
        }

    result = {
        'base_csv': base_csv,
        'cand_csv': cand_csv,
        'base_local_errors': base_loc,
        'cand_local_errors': cand_loc,
        'axis_replacement_comparison': comparisons,
    }
    if out_json:
        os.makedirs(osp.dirname(osp.abspath(out_json)), exist_ok=True)
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
    return result


@torch.no_grad()
def run_synthetic_response_probes(
    backbone,
    fuser,
    head,
    wlh_tensor,
    prev_pts: torch.Tensor,
    this_pts: torch.Tensor,
    target_mask: torch.Tensor,
    keep_ratios=(0.75, 0.50, 0.25),
    shifts_m=(-0.20, -0.15, -0.10, -0.05, 0.05, 0.10, 0.15, 0.20),
    mc_trials: int = 8,
    seed: int = 42,
):
    """Run subsampling stability & lateral/longitudinal micro-shift sensitivity probes on a model.

    Args:
        prev_pts: (N0, 3) float32 tensor in reference box frame
        this_pts: (N1, 3) float32 tensor in reference box frame
        target_mask: (N1,) bool tensor marking foreground target points in `this_pts`
    """
    backbone.eval()
    fuser.eval()
    head.eval()
    device = prev_pts.device

    def _forward_pair(p0, p1):
        sf = backbone([p0, p1])
        bev_curr = sf[1].flatten()
        cat = fuser(sf, prev_points=[p0], this_points=[p1]) if getattr(fuser, 'accepts_points', False) else fuser(sf)
        coors = head(cat, wlh_tensor)['coors'][0]  # [dx, dy, dz, dyaw]
        return bev_curr, coors.detach().cpu().numpy()

    bev_full, pred_full = _forward_pair(prev_pts, this_pts)
    fg_idx = torch.nonzero(target_mask, as_tuple=False).squeeze(-1)
    bg_pts = this_pts[~target_mask]

    # 1. Subsampling invariance across target echoes
    rng = torch.Generator(device='cpu')
    rng.manual_seed(seed)
    subsample_report = {}
    for ratio in keep_ratios:
        cos_list = []
        pred_diffs = []
        k_keep = max(1, int(round(fg_idx.numel() * ratio)))
        for _ in range(mc_trials):
            perm = torch.randperm(fg_idx.numel(), generator=rng).to(device)[:k_keep]
            p1_sub = torch.cat([this_pts[fg_idx[perm]], bg_pts], dim=0)
            bev_sub, pred_sub = _forward_pair(prev_pts, p1_sub)
            cos = float(F.cosine_similarity(bev_full.unsqueeze(0), bev_sub.unsqueeze(0)).item())
            cos_list.append(cos)
            pred_diffs.append(float(np.linalg.norm(pred_sub[:2] - pred_full[:2])))
        subsample_report[f'keep_{int(ratio*100)}pct'] = {
            'bev_cosine_mean': round(float(np.mean(cos_list)), 5),
            'xy_jitter_mean_m': round(float(np.mean(pred_diffs)), 5),
            'xy_jitter_std_m': round(float(np.std(pred_diffs)), 5),
        }

    # Explicit zero-target-echo case (only background or dummy [0,0,0])
    p1_zero = bg_pts if bg_pts.shape[0] > 0 else torch.zeros((1, 3), device=device)
    _, pred_zero = _forward_pair(prev_pts, p1_zero)
    subsample_report['zero_target_echo'] = {
        'xy_shift_from_full_m': round(float(np.linalg.norm(pred_zero[:2] - pred_full[:2])), 5),
    }

    # 2. Micro-shift response along lateral (Y, box width) and longitudinal (X, box length)
    shift_report = {}
    for axis_idx, axis_name in ((1, 'lateral_y'), (0, 'longitudinal_x')):
        xs = []
        ys = []
        for delta in shifts_m:
            p1_shift = this_pts.clone()
            p1_shift[target_mask, axis_idx] += float(delta)
            _, pred_s = _forward_pair(prev_pts, p1_shift)
            xs.append(float(delta))
            ys.append(float(pred_s[axis_idx] - pred_full[axis_idx]))
        xs_arr = np.asarray(xs, dtype=np.float64)
        ys_arr = np.asarray(ys, dtype=np.float64)
        slope = float(np.dot(xs_arr, ys_arr) / max(np.dot(xs_arr, xs_arr), 1e-12))
        ss_res = float(np.sum((ys_arr - slope * xs_arr) ** 2))
        ss_tot = float(np.sum((ys_arr - ys_arr.mean()) ** 2))
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-12)) if ss_tot > 1e-12 else 0.0
        shift_report[axis_name] = {
            'response_gain_slope': round(slope, 4),
            'r2_linearity': round(r2, 4),
            'injected_m': xs,
            'predicted_delta_m': [round(v, 5) for v in ys],
        }

    return {
        'subsampling_stability': subsample_report,
        'micro_shift_sensitivity': shift_report,
    }


def _run_checkpoint_synthetic_probe(config_path: str, ckpt_path: str, out_json: str, seed: int = 42):
    from mmengine.config import Config
    from mmengine.registry import MODELS
    from mmengine.runner import load_checkpoint
    import models  # noqa: F401

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = Config.fromfile(config_path)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, ckpt_path, map_location='cpu', strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()

    is_ped = cfg.get('category_name', 'Car') in ('Pedestrian', 'Cyclist')
    if is_ped:
        # Synthetic pedestrian torso cylinder + ground clutter in [-1.92, 1.92]
        ang = torch.linspace(0, math.pi, 64, device=device)
        z = torch.linspace(-0.7, 0.7, 64, device=device)
        fg = torch.stack([0.28 * torch.cos(ang), 0.24 * torch.sin(ang), z], dim=-1)
        bg = torch.stack(
            [
                torch.linspace(-1.5, -0.9, 24, device=device),
                torch.linspace(0.8, 1.4, 24, device=device),
                torch.full((24,), -0.8, device=device),
            ],
            dim=-1,
        )
        wlh = None
    else:
        # Synthetic L-shaped vehicle side+front wall + background curb in [-4.8, 4.8]
        tx = torch.linspace(-1.8, 1.8, 72, device=device)
        side = torch.stack([tx, torch.full_like(tx, -0.82), 0.4 * torch.sin(3 * tx)], dim=-1)
        ty = torch.linspace(-0.8, 0.8, 36, device=device)
        front = torch.stack([torch.full_like(ty, 1.85), ty, 0.3 * torch.cos(3 * ty)], dim=-1)
        fg = torch.cat([side, front], dim=0)
        bg = torch.stack(
            [
                torch.linspace(-3.8, 3.8, 32, device=device),
                torch.full((32,), 2.8, device=device),
                torch.full((32,), -0.6, device=device),
            ],
            dim=-1,
        )
        wlh = model.wlh_mlp(torch.tensor([[1.62, 3.90, 1.52]], device=device)) if model.config.box_aware else None

    prev_pts = torch.cat([fg, bg], dim=0)
    fg_curr = fg.clone()
    fg_curr[:, 0] += 0.18
    fg_curr[:, 1] += 0.06
    this_pts = torch.cat([fg_curr, bg], dim=0)
    t_mask = torch.zeros(this_pts.shape[0], dtype=torch.bool, device=device)
    t_mask[: fg_curr.shape[0]] = True

    rep = run_synthetic_response_probes(
        model.backbone, model.fuse, model.head, wlh, prev_pts, this_pts, t_mask, seed=seed
    )
    rep['config'] = config_path
    rep['checkpoint'] = ckpt_path
    os.makedirs(osp.dirname(osp.abspath(out_json)), exist_ok=True)
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(rep, f, indent=2)
    print(f'Saved synthetic response probe report to {out_json}')


ANCHOR_KEYS = ('a0', 'a25', 'a50')
TAG_PRIORITY = {
    'ep300': 0,
    'ep400': 1,
    'ep200': 2,
    'ep80': 3,
    'ep100': 4,
    'ep60': 5,
    'best_ours_val': 6,
    'best': 7,
    'ep40': 8,
}


def _infer_ckpt_epoch(ckpt_path: str, tag: str = '') -> int:
    m = re.search(r'epoch_(\d+)\.pth$', osp.basename(ckpt_path))
    if m:
        return int(m.group(1))
    m_tag = re.match(r'^ep(\d+)$', tag)
    if m_tag:
        return int(m_tag.group(1))
    try:
        raw = torch.load(ckpt_path, map_location='cpu')
        if isinstance(raw, dict) and isinstance(raw.get('meta'), dict) and 'epoch' in raw['meta']:
            return int(raw['meta']['epoch'])
    except Exception:
        pass
    return -1


def resolve_dedup_late_candidates(work_dir: str, min_epoch: int = 50):
    """Resolve <=5 late validation candidates (NEVER including best_test_oracle!), deduplicated by actual epoch."""
    from scripts.eval_3schemes_suite import resolve_checkpoints

    raw_cks = resolve_checkpoints(work_dir)
    # Inspect fixed milestones first so duplicate `best` / `best_ours_val` maps cleanly onto its milestone tag
    ordered_tags = [
        t
        for t in ('ep60', 'ep80', 'ep100', 'ep200', 'ep300', 'ep400', 'best_ours_val', 'best')
        if t in raw_cks
    ]
    entries = []
    for t in ordered_tags:
        p = raw_cks[t]
        ep = _infer_ckpt_epoch(p, t)
        entries.append({'tag': t, 'ckpt_path': p, 'epoch': ep})

    late = [e for e in entries if e['epoch'] < 0 or e['epoch'] >= min_epoch]
    if not late:
        late = entries

    by_epoch = {}
    deduped = []
    for e in late:
        ep = e['epoch']
        if ep > 0 and ep in by_epoch:
            by_epoch[ep]['also_tags'].append(e['tag'])
            continue
        item = {
            'tag': e['tag'],
            'ckpt_path': e['ckpt_path'],
            'epoch': ep,
            'also_tags': [],
        }
        if ep > 0:
            by_epoch[ep] = item
        deduped.append(item)
    return deduped[:5]


def _pick_minimax_winner(candidates_scores):
    """Core minimax-regret selector over a list of candidate dicts with `anchors[a]['success']`."""
    active_anchors = [
        a for a in ANCHOR_KEYS if any(c['anchors'].get(a, {}).get('count', 0) > 0 for c in candidates_scores)
    ]
    if not active_anchors:
        active_anchors = ['a0']

    best_by_anchor = {
        a: max(float(c['anchors'][a]['success']) for c in candidates_scores)
        for a in active_anchors
    }

    enriched = []
    for c in candidates_scores:
        regrets = {
            a: float(best_by_anchor[a] - float(c['anchors'][a]['success']))
            for a in active_anchors
        }
        worst_anchor = max(active_anchors, key=lambda a: regrets[a])
        max_regret = regrets[worst_anchor]
        item = dict(c)
        item['regrets_s'] = {a: round(regrets[a], 4) for a in active_anchors}
        item['max_regret_s'] = round(max_regret, 4)
        item['worst_anchor'] = worst_anchor
        item['_sort_key'] = (
            round(max_regret, 6),
            -round(float(c['anchors']['a0']['success']), 6),
            TAG_PRIORITY.get(c['tag'], 99),
            -int(c.get('epoch', -1)),
        )
        enriched.append(item)

    winner = min(enriched, key=lambda x: x['_sort_key'])
    for item in enriched:
        item.pop('_sort_key', None)
    return winner, enriched, best_by_anchor


def compute_minimax_regret_selection(candidates_info):
    """Compute 3-anchor minimax-regret winner and optional Leave-One-Tracklet-Out stability check.

    Each element in `candidates_info` must contain:
      - `tag`: str ('ep60', 'ep80', 'ep100', 'best')
      - `epoch`: int
      - `ckpt_path`: str
      - either `anchors`: {a: {'success', 'precision', 'count'}}
        or `tracklet_records`: {a: [(ious_list, dists_list), ...]} (from which both `anchors` and LOO are computed).
    """
    if not candidates_info:
        raise ValueError('candidates_info must be non-empty')

    prepared = []
    has_tracklets = True
    n_tracklets = None
    for c in candidates_info:
        item = {
            'tag': c['tag'],
            'epoch': int(c.get('epoch', -1)),
            'ckpt_path': c.get('ckpt_path', ''),
            'also_tags': list(c.get('also_tags', [])),
        }
        if 'tracklet_records' in c and c['tracklet_records'] is not None:
            tr = c['tracklet_records']
            n_t = len(tr['a0'])
            n_tracklets = n_t if n_tracklets is None else min(n_tracklets, n_t)
            anchors = {}
            for a in ANCHOR_KEYS:
                all_ious = [v for ious_t, _ in tr[a] for v in ious_t]
                all_dists = [v for _, dists_t in tr[a] for v in dists_t]
                sp = compute_sp_21(all_ious, all_dists)
                anchors[a] = {
                    'success': round(sp['success'], 4),
                    'precision': round(sp['precision'], 4),
                    'count': int(sp['count']),
                }
            item['anchors'] = anchors
            item['_tr'] = tr
        else:
            has_tracklets = False
            item['anchors'] = {
                a: {
                    'success': float(c['anchors'][a]['success']),
                    'precision': float(c['anchors'][a].get('precision', 0.0)),
                    'count': int(c['anchors'][a].get('count', 1)),
                }
                for a in ANCHOR_KEYS
            }
        prepared.append(item)

    winner, enriched, best_by_anchor = _pick_minimax_winner(prepared)

    loo_summary = {'num_tracklets': int(n_tracklets or 0), 'num_flips': 0, 'flip_tracklets': []}
    if has_tracklets and n_tracklets is not None and n_tracklets >= 2 and len(prepared) >= 2:
        flips = []
        for drop_idx in range(n_tracklets):
            loo_cands = []
            for item in prepared:
                tr = item['_tr']
                anc_sub = {}
                for a in ANCHOR_KEYS:
                    ious_sub = [v for ti, (ious_t, _) in enumerate(tr[a]) if ti != drop_idx for v in ious_t]
                    dists_sub = [v for ti, (_, dists_t) in enumerate(tr[a]) if ti != drop_idx for v in dists_t]
                    anc_sub[a] = compute_sp_21(ious_sub, dists_sub)
                loo_cands.append({
                    'tag': item['tag'],
                    'epoch': item['epoch'],
                    'anchors': anc_sub,
                })
            loo_win, _, _ = _pick_minimax_winner(loo_cands)
            if loo_win['tag'] != winner['tag']:
                flips.append({'dropped_tracklet_idx': drop_idx, 'new_winner_tag': loo_win['tag']})
        loo_summary = {
            'num_tracklets': int(n_tracklets),
            'num_flips': len(flips),
            'flip_tracklets': flips,
        }

    for item in enriched:
        item.pop('_tr', None)
    winner_clean = dict(winner)
    winner_clean.pop('_tr', None)

    return {
        'selected_tag': winner_clean['tag'],
        'selected_epoch': winner_clean['epoch'],
        'selected_ckpt_path': winner_clean['ckpt_path'],
        'selected_max_regret_s': winner_clean['max_regret_s'],
        'selected_a0_success': winner_clean['anchors']['a0']['success'],
        'best_success_by_anchor': {a: round(v, 4) for a, v in best_by_anchor.items()},
        'candidates': enriched,
        'leave_one_tracklet_out': loo_summary,
    }


@torch.no_grad()
def _eval_model_3anchors_on_sampler(model, val_sampler):
    """Run closed-loop tracking from anchors {0, floor((L-1)/4), floor((L-1)/2)} on val_sampler (update frames only)."""
    from datasets import points_utils
    from datasets.metrics import estimateAccuracy, estimateOverlap

    model.eval()
    device = next(model.parameters()).device
    tracklet_records = {a: [] for a in ANCHOR_KEYS}

    for idx in range(len(val_sampler)):
        sequence = val_sampler[idx]
        L = len(sequence)
        if L == 0:
            for a in ANCHOR_KEYS:
                tracklet_records[a].append(([], []))
            continue

        if model.config.box_aware:
            wlh = model.wlh_mlp(
                torch.as_tensor(sequence[0]['3d_bbox'].wlh, dtype=torch.float32, device=device).unsqueeze(0)
            )
        else:
            wlh = None

        starts = {
            'a0': 0,
            'a25': (L - 1) // 4,
            'a50': (L - 1) // 2,
        }
        # Cache trajectory if two quantile anchors coincide on a very short tracklet (e.g. L <= 4)
        cache_by_start = {}
        for a in ANCHOR_KEYS:
            s = starts[a]
            if s >= L - 1:
                tracklet_records[a].append(([], []))
                continue
            if s in cache_by_start:
                ious_s, dists_s = cache_by_start[s]
                tracklet_records[a].append((list(ious_s), list(dists_s)))
                continue

            results_bbs = [sequence[s]['3d_bbox']]
            ious_s, dists_s = [], []
            for frame_id in range(s + 1, L):
                this_bb = sequence[frame_id]['3d_bbox']
                data_dict, ref_bb = model.build_input_dict(sequence, frame_id, results_bbs)
                coors = model.inference(data_dict, wlh)
                pred_bb = points_utils.getOffsetBB(
                    ref_bb,
                    [float(coors[0]), float(coors[1]), float(coors[2]), float(coors[3])],
                    degrees=True,
                    use_z=True,
                    limit_box=False,
                )
                results_bbs.append(pred_bb)
                ious_s.append(float(estimateOverlap(this_bb, pred_bb, dim=3, up_axis=[0, 0, 1])))
                dists_s.append(float(estimateAccuracy(this_bb, pred_bb, dim=3, up_axis=[0, 0, 1])))
            cache_by_start[s] = (ious_s, dists_s)
            tracklet_records[a].append((ious_s, dists_s))

    return tracklet_records


def _run_val_3anchor_selection(config_path: str, work_dir: str, out_json: str, arm: str = '', seed: int = 42):
    from mmengine.config import Config
    from mmengine.registry import DATASETS, MODELS
    from mmengine.runner import load_checkpoint
    import datasets  # noqa: F401
    import models  # noqa: F401

    cands = resolve_dedup_late_candidates(work_dir, min_epoch=50)
    if not cands:
        raise RuntimeError(f'No checkpoints found in {work_dir} for val-3anchor selection.')

    cfg = Config.fromfile(config_path)
    kitti_dir = os.environ.get('KITTI_DATA_DIR')
    if kitti_dir and cfg.get('val_dataset') and 'dataset' in cfg.val_dataset:
        cfg.val_dataset['dataset']['path'] = kitti_dir

    torch.manual_seed(seed)
    np.random.seed(seed)
    val_sampler = DATASETS.build(cfg.val_dataset)
    model = MODELS.build(cfg.model)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()

    cand_inputs = []
    for c in cands:
        torch.manual_seed(seed)
        np.random.seed(seed)
        load_checkpoint(model, c['ckpt_path'], map_location='cpu', strict=True)
        model.eval()
        tr = _eval_model_3anchors_on_sampler(model, val_sampler)
        cand_inputs.append({
            'tag': c['tag'],
            'epoch': c['epoch'],
            'ckpt_path': c['ckpt_path'],
            'also_tags': c['also_tags'],
            'tracklet_records': tr,
        })

    sel = compute_minimax_regret_selection(cand_inputs)
    sel['arm'] = arm or osp.basename(osp.normpath(work_dir))
    sel['category'] = cfg.get('category_name', '')
    sel['config'] = config_path
    sel['work_dir'] = work_dir
    sel['seed'] = seed

    os.makedirs(osp.dirname(osp.abspath(out_json)), exist_ok=True)
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(sel, f, indent=2)
    print(
        f"[Val-3Anchor] [{sel['category']}/{sel['arm']}] selected={sel['selected_tag']} "
        f"(ep={sel['selected_epoch']}, max_regret={sel['selected_max_regret_s']:.2f} pp, "
        f"LOO_flips={sel['leave_one_tracklet_out']['num_flips']}/{sel['leave_one_tracklet_out']['num_tracklets']}) "
        f"-> saved {out_json}"
    )
    return sel


def main():
    ap = argparse.ArgumentParser(description='Front-End 3DGS Box Decomposition & Synthetic Response Probes')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_dec = sub.add_parser('box-decompose', help='Decompose 7-DoF box errors & run single-axis GT replacements')
    p_dec.add_argument('--base-csv', required=True)
    p_dec.add_argument('--cand-csv', required=True)
    p_dec.add_argument('--out', required=True)

    p_syn = sub.add_parser('synthetic-probe', help='Run subsampling invariance & micro-shift sensitivity probes')
    p_syn.add_argument('--config', required=True)
    p_syn.add_argument('--checkpoint', required=True)
    p_syn.add_argument('--out', required=True)
    p_syn.add_argument('--seed', type=int, default=42)

    p_v3 = sub.add_parser('val-3anchor', help='Run 3-anchor minimax-regret validation selection over late checkpoints')
    p_v3.add_argument('--config', required=True)
    p_v3.add_argument('--work-dir', required=True)
    p_v3.add_argument('--out', required=True)
    p_v3.add_argument('--arm', default='')
    p_v3.add_argument('--seed', type=int, default=42)

    args = ap.parse_args()
    if args.cmd == 'box-decompose':
        res = decompose_pair_csvs(args.base_csv, args.cand_csv, args.out)
        orig = res['axis_replacement_comparison']['orig']
        lat = res['axis_replacement_comparison']['replace_lat']
        print(
            f"[BoxDecompose] orig Delta-S={orig['delta_success']:+.2f} pp | "
            f"after GT-lateral replacement Delta-S={lat['delta_success']:+.2f} pp -> saved {args.out}"
        )
    elif args.cmd == 'val-3anchor':
        _run_val_3anchor_selection(args.config, args.work_dir, args.out, arm=args.arm, seed=args.seed)
    else:
        _run_checkpoint_synthetic_probe(args.config, args.checkpoint, args.out, seed=args.seed)


if __name__ == '__main__':
    main()
