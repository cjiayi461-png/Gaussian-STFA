import ast
import importlib.util
import json
import math
import os
import sys
import tempfile
import types
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import mmengine  # noqa: F401
except ImportError:
    mmengine_mod = types.ModuleType('mmengine')
    reg_mod = types.ModuleType('mmengine.registry')

    class _DummyRegistry:
        def register_module(self, obj=None, **kwargs):
            if obj is not None:
                return obj
            return lambda cls: cls

    reg_mod.MODELS = _DummyRegistry()
    reg_mod.DATASETS = _DummyRegistry()
    sys.modules['mmengine'] = mmengine_mod
    sys.modules['mmengine.registry'] = reg_mod


def _load_mod(mod_name: str, rel_path: str):
    full_path = os.path.join(REPO_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(mod_name, full_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


if 'models' not in sys.modules:
    pkg = types.ModuleType('models')
    pkg.__path__ = [os.path.join(REPO_ROOT, 'models')]
    sys.modules['models'] = pkg

_vox_mod = _load_mod('models.voxelnet', os.path.join('models', 'voxelnet.py'))
_gvox_mod = _load_mod('models.gaussian_voxelnet', os.path.join('models', 'gaussian_voxelnet.py'))
_stfa_mod = _load_mod('models.STFA', os.path.join('models', 'STFA.py'))
_rle_mod = _load_mod('models.rle_loss', os.path.join('models', 'rle_loss.py'))
_head_mod = _load_mod('models.simple_head', os.path.join('models', 'simple_head.py'))
_probe_mod = _load_mod('probe_frontend_3dgs', os.path.join('scripts', 'probe_frontend_3dgs.py'))
_ana_mod = _load_mod('analyze_frontend_3dgs', os.path.join('scripts', 'analyze_frontend_3dgs.py'))
_sum4_mod = _load_mod('summarize_4cat_mean', os.path.join('scripts', 'summarize_4cat_mean.py'))
_sum2x2_mod = _load_mod('summarize_sampler_ablation', os.path.join('scripts', 'summarize_sampler_ablation.py'))
_sumfp_mod = _load_mod('summarize_fullpower_aligned', os.path.join('scripts', 'summarize_fullpower_aligned.py'))

VoxelNet = _vox_mod.VoxelNet
GaussianVoxelNet = _gvox_mod.GaussianVoxelNet
STFA = _stfa_mod.STFA
SimpleHead = _head_mod.SimpleHead


def _replace_syncbn_any(root: torch.nn.Module) -> torch.nn.Module:
    for name, mod in list(root.named_modules()):
        if isinstance(mod, torch.nn.SyncBatchNorm):
            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]
            parent = root.get_submodule(parent_name) if parent_name else root
            if isinstance(root, SimpleHead):
                bn = torch.nn.BatchNorm1d(mod.num_features, eps=mod.eps, momentum=mod.momentum)
            elif isinstance(parent, _vox_mod.ConvReluBN3d):
                bn = torch.nn.BatchNorm3d(mod.num_features, eps=mod.eps, momentum=mod.momentum)
            else:
                bn = torch.nn.BatchNorm2d(mod.num_features, eps=mod.eps, momentum=mod.momentum)
            with torch.no_grad():
                bn.weight.copy_(mod.weight)
                bn.bias.copy_(mod.bias)
            setattr(parent, child_name, bn)
    return root


def _copy_voxelnet_weights(dst: GaussianVoxelNet, src: VoxelNet):
    for k in ('conv1_1', 'conv1_2', 'down1', 'conv2_1', 'conv2_2', 'down2', 'conv3_1', 'conv3_2', 'down3', 'conv4_1', 'conv4_2', 'out'):
        getattr(dst.encoder, k).load_state_dict(getattr(src.encoder, k).state_dict())


def test_exact_parameter_parity_and_zero_init(device: torch.device):
    pc_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]
    vs = [0.075, 0.075, 0.15]
    gs = [21, 128, 128]

    orig = _replace_syncbn_any(VoxelNet(pc_range, vs, gs, use_dense_fallback=True)).to(device).eval()
    arms = {
        m: _replace_syncbn_any(
            GaussianVoxelNet(pc_range, vs, gs, agg_mode=m, use_dense_fallback=True)
        ).to(device).eval()
        for m in GaussianVoxelNet.VALID_AGG_MODES
    }
    for m_mod in arms.values():
        _copy_voxelnet_weights(m_mod, orig)

    p0 = sum(p.numel() for p in orig.parameters())
    pa0 = sum(p.numel() for p in arms['hard_mean'].parameters())
    pa1 = sum(p.numel() for p in arms['ctrl_a_geom'].parameters())
    pa2 = sum(p.numel() for p in arms['ctrl_b0_trilinear'].parameters())
    pa3 = sum(p.numel() for p in arms['method_b_3dgs'].parameters())

    assert pa0 == p0, f'Arm 0 param mismatch vs VoxelNet: {pa0} != {p0}'
    assert pa1 == pa2 == pa3, f'Arms 1/2/3 must have IDENTICAL parameter count! Got {pa1}, {pa2}, {pa3}'
    added = pa3 - p0
    assert added < 5000, f'Expected lightweight (<5K) front-end parameters, got +{added}'
    print(f'[PASS] Parameter parity: Orig/Arm0={p0:,} | Arm1 == Arm2 == Arm3 = {pa3:,} (+{added:,} params)')

    pts = [
        torch.empty(96, 3, device=device).uniform_(-2.0, 2.0) * torch.tensor([1.0, 0.5, 0.4], device=device),
        torch.zeros((1, 3), device=device),  # empty-cloud placeholder
    ]
    with torch.no_grad():
        y_orig = orig(pts)
        for mode, mod in arms.items():
            y = mod(pts)
            diff = (y_orig - y).abs().max().item()
            assert diff < 1e-6, f'Zero-init mismatch for {mode}: max_diff={diff}'
    print('[PASS] All 4 front-end arms match baseline VoxelNet identically at step 0 (max_diff < 1e-6)')


def test_moment_conservation_and_isotropic_single_point(device: torch.device):
    """Verify sum_v (M_v c_v + R_v) == sum_i p_i & <4-neighbor isotropic fallback on Car & Pedestrian grids."""
    for cat, pc_range, vs in (
        ('Car_7.5cm', [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5], [0.075, 0.075, 0.15]),
        ('Ped_3.0cm', [-1.92, -1.92, -1.5, 1.92, 1.92, 1.5], [0.03, 0.03, 0.15]),
    ):
        gs = [21, 128, 128]
        # Case A: Isolated single points spaced far apart -> must stay strictly isotropic (aniso == 1.0)
        iso_pts = [
            torch.tensor([[-1.0, -1.0, 0.0], [1.0, 1.0, 0.2], [-1.0, 1.0, -0.3]], device=device),
            torch.zeros((1, 3), device=device),
        ]
        m3 = _replace_syncbn_any(
            GaussianVoxelNet(pc_range, vs, gs, agg_mode='method_b_3dgs', use_dense_fallback=True)
        ).to(device).eval()
        with torch.no_grad():
            _ = m3(iso_pts)
        d_iso = m3.get_diagnostics()
        assert d_iso['fe_aniso_supported_pt_frac'] == 0.0, f'Isolated points got fake support: {d_iso}'
        assert abs(d_iso['fe_mean_aniso_ratio'] - 1.0) < 1e-5, f'Isolated points not isotropic: {d_iso}'

        # Case B: Planar surface sheet -> moment conservation < 1e-5 m across ALL 3 non-baseline arms
        # and anisotropy > 1.5 on Method B!
        u = torch.linspace(-0.45, 0.45, 24, device=device)
        z = torch.linspace(-0.35, 0.35, 8, device=device)
        gz, gu = torch.meshgrid(z, u, indexing='ij')
        planar = torch.stack([gu.reshape(-1), torch.full_like(gu.reshape(-1), 0.24), gz.reshape(-1)], dim=-1)

        for mode in ('ctrl_a_geom', 'ctrl_b0_trilinear', 'method_b_3dgs'):
            mod = _replace_syncbn_any(
                GaussianVoxelNet(pc_range, vs, gs, agg_mode=mode, use_dense_fallback=True)
            ).to(device).eval()
            with torch.no_grad():
                _ = mod([planar])
            diag = mod.get_diagnostics()
            assert diag['fe_moment_err_m'] < 1e-5, (
                f'[{cat} | {mode}] Moment conservation violated: err={diag["fe_moment_err_m"]}'
            )
            if mode == 'method_b_3dgs':
                assert diag['fe_mean_aniso_ratio'] > 1.5, f'[{cat}] Planar wall should be anisotropic: {diag}'
                assert diag['fe_multi_recv_pt_frac'] > 0.5, f'[{cat}] Expected multi-receiver splatting: {diag}'
        print(
            f'[PASS] {cat:10s} moment identity (<1e-5 m), isolated-pt isotropy (1.00), '
            f'planar aniso={diag["fe_mean_aniso_ratio"]:.2f}, multi_recv={diag["fe_multi_recv_pt_frac"]:.2f}'
        )


def test_e2e_forward_backward_amp_and_probes(device: torch.device):
    pc_range = [-1.92, -1.92, -1.5, 1.92, 1.92, 1.5]
    vs = [0.03, 0.03, 0.15]
    gs = [21, 128, 128]

    for mode in ('ctrl_a_geom', 'ctrl_b0_trilinear', 'method_b_3dgs'):
        backbone = _replace_syncbn_any(
            GaussianVoxelNet(pc_range, vs, gs, agg_mode=mode, use_dense_fallback=True)
        ).to(device).train()
        # Activate zero-init layer to verify upstream point_mlp gradient flow on step 1
        torch.nn.init.normal_(backbone.aggregator.res_proj[-1].weight, std=0.05)
        fuser = _replace_syncbn_any(STFA()).to(device).train()
        head = _replace_syncbn_any(SimpleHead()).to(device).train()

        prev_pts = [torch.empty(80, 3, device=device).uniform_(-0.6, 0.6) for _ in range(4)]
        this_pts = [torch.empty(75, 3, device=device).uniform_(-0.6, 0.6) for _ in range(4)]
        gt = [torch.tensor([0.08, -0.05, 0.0, 2.0], device=device) for _ in range(4)]

        with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
            sf = backbone(prev_pts + this_pts)
            assert sf.shape == (8, 128, 16, 16)
            cat = fuser(sf)
            res = head(cat, None)
            loss = head.loss(res, {'box_label': gt})['regression_loss']

        loss.backward()
        assert torch.isfinite(loss)
        p_grad = backbone.aggregator.point_mlp[0].weight.grad
        assert p_grad is not None and torch.isfinite(p_grad).all() and p_grad.abs().max() > 0

    # Verify synthetic response probes run cleanly on Pedestrian model
    p0 = torch.empty(90, 3, device=device).uniform_(-0.4, 0.4)
    p1 = p0.clone()
    p1[:60, 1] += 0.05
    tmask = torch.zeros(90, dtype=torch.bool, device=device)
    tmask[:60] = True
    rep = _probe_mod.run_synthetic_response_probes(
        backbone, fuser, head, None, p0, p1, tmask, mc_trials=3
    )
    assert 'keep_50pct' in rep['subsampling_stability']
    assert 'lateral_y' in rep['micro_shift_sensitivity']
    print('[PASS] E2E forward+backward+AMP & synthetic subsampling/micro-shift probes verified')


def test_exact_3d_iou_and_axis_decomposition_and_analysis():
    """Verify exact arithmetic example from note (1.8x0.6m box, 16cm shift -> IoU 0.837 vs 0.579) & CSV attribution."""
    # wlh = [width=0.6, length=1.8, height=1.7]
    wlh = [0.6, 1.8, 1.7]
    iou_long = _probe_mod.exact_3d_box_iou([0, 0, 0], wlh, 0.0, [0.16, 0, 0], wlh, 0.0)
    iou_lat = _probe_mod.exact_3d_box_iou([0, 0, 0], wlh, 0.0, [0, 0.16, 0], wlh, 0.0)
    assert abs(iou_long - (1.8 - 0.16) / (1.8 + 0.16)) < 1e-4, f'Bad long IoU: {iou_long}'
    assert abs(iou_lat - (0.6 - 0.16) / (0.6 + 0.16)) < 1e-4, f'Bad lat IoU: {iou_lat}'

    # Also check rotated box invariance (yaw = 37 deg, 16cm shift along rotated lateral axis)
    ang = math.radians(37.0)
    dx_lat, dy_lat = -0.16 * math.sin(ang), 0.16 * math.cos(ang)
    iou_lat_rot = _probe_mod.exact_3d_box_iou([1.5, -2.0, 0.3], wlh, 37.0, [1.5 + dx_lat, -2.0 + dy_lat, 0.3], wlh, 37.0)
    assert abs(iou_lat_rot - iou_lat) < 1e-4, f'Rotated box IoU mismatch: {iou_lat_rot} vs {iou_lat}'

    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, 'eval_json'))
        os.makedirs(os.path.join(tmp, 'per_frame'))
        os.makedirs(os.path.join(tmp, 'probes'))

        # Base has 22cm lateral error; Candidate fixes lateral error to 4cm -> GT-lateral replacement closes gap!
        for idx, (arm, lat_err) in enumerate((
            ('arm0_hard_mean', 0.22),
            ('arm1_ctrl_a_geom', 0.18),
            ('arm2_ctrl_b0_trilinear', 0.12),
            ('arm3_method_b_3dgs', 0.04),
        )):
            vis_dir = os.path.join(tmp, arm, '20261228_000000', 'vis_data')
            os.makedirs(vis_dir)
            with open(os.path.join(vis_dir, 'scalars.json'), 'w', encoding='utf-8') as f:
                for ep in (5, 40, 60, 80, 100):
                    f.write(json.dumps({
                        'epoch': ep,
                        'loss': 2.5 - 0.01 * ep,
                        'lr': 5e-5,
                        'train/diag_fe_multi_recv_pt_frac': 0.72 if idx >= 2 else 0.0,
                        'train/diag_fe_multi_contrib_vox_frac': 0.65,
                        'train/diag_fe_mean_aniso_ratio': 2.1 if idx == 3 else 1.0,
                        'train/diag_fe_prop_only_vox_frac': 0.18 if idx >= 2 else 0.0,
                    }) + '\n')
                    f.write(json.dumps({'step': ep, 'success': 66.0 + idx * 2.0, 'precision': 91.0 + idx * 0.5}) + '\n')

            pf_path = os.path.join(tmp, 'per_frame', f'{arm}_best_test_per_frame.csv')
            with open(pf_path, 'w', encoding='utf-8', newline='') as f:
                w = os.linesep
                cols = [
                    'tracklet_id', 'frame_id', 'n_target_pts', 'cl_iou', 'cl_dist_m', 'ss_iou', 'ss_dist_m',
                    'scene', 'real_track_id', 'real_frame_id',
                    'gt_x', 'gt_y', 'gt_z', 'gt_w', 'gt_l', 'gt_h', 'gt_yaw_deg',
                    'pred_x', 'pred_y', 'pred_z', 'pred_yaw_deg',
                    'ref_x', 'ref_y', 'ref_z', 'ref_yaw_deg',
                ]
                f.write(','.join(cols) + '\n')
                for fid in range(12):
                    le = 0.0 if fid == 0 else lat_err
                    iou = _probe_mod.exact_3d_box_iou([0, 0, 0], [0.6, 0.8, 1.7], 0.0, [0.03, le, 0.0], [0.6, 0.8, 1.7], 0.0)
                    dist = math.hypot(0.03, le) if fid > 0 else 0.0
                    f.write(f'0,{fid},25,{iou:.5f},{dist:.5f},{iou:.5f},{dist:.5f},0019,1,{fid},0,0,0,0.6,0.8,1.7,0.0,0.03,{le},0,0.0,0,0,0,0.0\n')

            for ck in ('ep40', 'ep60', 'ep80', 'best'):
                with open(os.path.join(tmp, 'eval_json', f'{arm}_{ck}_test.json'), 'w', encoding='utf-8') as f:
                    json.dump({
                        'split': 'test',
                        'runs': {
                            'none': {
                                'closed_loop_all': {'success': 65.0 + idx * 3.0, 'precision': 92.0, 'mean_err': lat_err, 'median_err': lat_err, 'p95_err': lat_err * 1.2, 'lost_gt2m_frames': 0},
                                'closed_loop_zero_echo': {'success': 50.0},
                                'single_step_all': {'success': 74.0 + idx * 2.0, 'precision': 95.0},
                                'fps': 76.0,
                                'diagnostics': {'fe_multi_recv_pt_frac': 0.72 if idx >= 2 else 0.0, 'fe_multi_contrib_vox_frac': 0.65, 'fe_mean_aniso_ratio': 2.1 if idx == 3 else 1.0, 'fe_kernel_sigma_xy_m': 0.035},
                            }
                        },
                    }, f)

        dec = _probe_mod.decompose_pair_csvs(
            os.path.join(tmp, 'per_frame', 'arm0_hard_mean_best_test_per_frame.csv'),
            os.path.join(tmp, 'per_frame', 'arm3_method_b_3dgs_best_test_per_frame.csv'),
            os.path.join(tmp, 'probes', 'box_decompose_3dgs_vs_orig.json'),
        )
        assert dec['axis_replacement_comparison']['orig']['delta_success'] > 15.0
        assert abs(dec['axis_replacement_comparison']['replace_lat']['delta_success']) < 1e-4

        ana_res = _ana_mod.run_analysis(tmp)
        assert os.path.exists(ana_res['report_md'])
        print(
            f'[PASS] 3D IoU note identity (0.8367 vs 0.5789), axis replacement attribution '
            f'(orig +{dec["axis_replacement_comparison"]["orig"]["delta_success"]:.1f}pp -> after GT-lat 0.0pp), '
            f'& 4-figure report (figs={len(ana_res["fig_paths"])})'
        )


def test_no_duplicate_param_groups_for_mmengine_optim():
    """Verify aggregator is mounted once only & AdamW paramwise_cfg has zero duplicate parameters."""
    pc_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]
    vs = [0.075, 0.075, 0.15]
    gs = [21, 128, 128]

    for mode in ('ctrl_a_geom', 'ctrl_b0_trilinear', 'method_b_3dgs'):
        m = GaussianVoxelNet(pc_range, vs, gs, agg_mode=mode, use_dense_fallback=True)
        assert not hasattr(m.encoder, 'aggregator'), f'encoder must not duplicate aggregator in {mode}'

        # 1. Exact recursive named_children traversal check (catches duplicate submodules even without mmengine)
        seen_ids = {}

        def _walk(mod, prefix=''):
            for pname, p in mod.named_parameters(recurse=False):
                pid = id(p)
                full = f'{prefix}{pname}'
                assert pid not in seen_ids, f'Duplicate parameter in {mode}: {full} already visited as {seen_ids[pid]}'
                seen_ids[pid] = full
            for cname, child in mod.named_children():
                _walk(child, f'{prefix}{cname}.')

        _walk(m)

        # 2. If real MMEngine is installed (e.g. Linux training env), build AdamW via DefaultOptimWrapperConstructor
        try:
            from mmengine.optim import DefaultOptimWrapperConstructor

            constructor = DefaultOptimWrapperConstructor(
                optim_wrapper_cfg=dict(
                    type='OptimWrapper',
                    optimizer=dict(type='AdamW', lr=1e-4, weight_decay=0.001),
                ),
                paramwise_cfg=dict(bias_decay_mult=0.0, norm_decay_mult=0.0),
            )
            optim_wrapper = constructor(m)
            assert optim_wrapper is not None
        except ImportError:
            # Fallback pure-PyTorch param-group build mimicking bias_decay_mult=0, norm_decay_mult=0
            groups = [{'params': [], 'weight_decay': 0.001}, {'params': [], 'weight_decay': 0.0}]

            def _assign(mod):
                is_norm = isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d, torch.nn.SyncBatchNorm, torch.nn.LayerNorm))
                for pname, p in mod.named_parameters(recurse=False):
                    if not p.requires_grad:
                        continue
                    if is_norm or pname == 'bias':
                        groups[1]['params'].append(p)
                    else:
                        groups[0]['params'].append(p)
                for _, child in mod.named_children():
                    _assign(child)

            _assign(m)
            _ = torch.optim.AdamW(groups, lr=1e-4)
    print('[PASS] No duplicate parameter groups across arm1/2/3 (DefaultOptimWrapperConstructor / AdamW safe)')


def test_converged_best_hook_and_ep100_resolution():
    """Verify ConvergedBestCheckpointHook ignores Ep<50 flukes & resolve_checkpoints includes ep100 + converged best."""
    try:
        import pyquaternion  # noqa: F401
    except ImportError:
        for dmod in ('datasets', 'datasets.metrics', 'datasets.sampler'):
            if dmod not in sys.modules:
                m_stub = types.ModuleType(dmod)
                m_stub.TrackAccuracy = object
                m_stub.siammo_collate_fn = None
                sys.modules[dmod] = m_stub

    train_mod = _load_mod('train_entry', 'train.py')
    res_mod = _load_mod('eval_3schemes_suite', os.path.join('scripts', 'eval_3schemes_suite.py'))

    hook = train_mod.ConvergedBestCheckpointHook(min_epoch=50, metric='success', rule='greater')

    class _DummyLogger:
        def info(self, msg):
            pass

    class _DummyRunner:
        def __init__(self, work_dir):
            self.work_dir = work_dir
            self.epoch = 0
            self.model = torch.nn.Linear(4, 2)
            self.logger = _DummyLogger()

    with tempfile.TemporaryDirectory() as tmp:
        runner = _DummyRunner(tmp)
        # Ep10 fluke high score (99.0) -> MUST be ignored because ep < 50!
        runner.epoch = 10
        hook.after_val_epoch(runner, metrics={'success': 99.0, 'precision': 99.5})
        assert hook.best_path is None

        # Ep55 converged score (75.8) -> saved!
        runner.epoch = 55
        hook.after_val_epoch(runner, metrics={'success': 75.8, 'precision': 88.1})
        assert hook.best_path is not None and 'epoch_55.pth' in hook.best_path

        # Ep60 higher converged score (76.1) -> replaces Ep55 file!
        runner.epoch = 60
        hook.after_val_epoch(runner, metrics={'success': 76.1, 'precision': 88.3})
        assert 'epoch_60.pth' in hook.best_path
        assert not os.path.exists(os.path.join(tmp, 'best_converged_success_epoch_55.pth'))

        # Add legacy early best_precision_epoch_10.pth and epoch_100.pth -> verify resolve_checkpoints priority
        for fn in ('milestone_epoch_40.pth', 'milestone_epoch_80.pth', 'epoch_100.pth', 'best_precision_epoch_10.pth'):
            with open(os.path.join(tmp, fn), 'wb') as f:
                f.write(b'ck')
        cks = res_mod.resolve_checkpoints(tmp)
        assert list(cks.keys()) == ['ep40', 'ep80', 'ep100', 'best'], f'Unexpected resolved keys: {cks}'
        assert os.path.basename(cks['best']) == 'best_converged_success_epoch_60.pth'
    print('[PASS] ConvergedBestCheckpointHook (ep>=50, success) & ep100 checkpoint resolution verified')


def test_val_3anchor_minimax_regret_and_4cat_mean():
    """Verify late-ckpt dedup, 3-anchor minimax-regret + tie-breaks, and official 14,068-frame 4-Category Mean."""
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Deduplication & filtering of <50 fluke best_precision_epoch_20.pth
        arm_dir = os.path.join(tmp, 'car_arm3')
        os.makedirs(arm_dir)
        for fn in ('milestone_epoch_40.pth', 'milestone_epoch_60.pth', 'milestone_epoch_80.pth', 'epoch_100.pth', 'best_precision_epoch_20.pth'):
            with open(os.path.join(arm_dir, fn), 'wb') as f:
                f.write(b'ck')
        dedup_old = _probe_mod.resolve_dedup_late_candidates(arm_dir, min_epoch=50)
        assert [c['tag'] for c in dedup_old] == ['ep60', 'ep80', 'ep100'], f'Failed to filter ep20 fluke: {dedup_old}'

        # When best_converged_success_epoch_60.pth coincides with milestone_epoch_60.pth -> deduplicated into ep60!
        os.remove(os.path.join(arm_dir, 'best_precision_epoch_20.pth'))
        with open(os.path.join(arm_dir, 'best_converged_success_epoch_60.pth'), 'wb') as f:
            f.write(b'ck')
        dedup_60 = _probe_mod.resolve_dedup_late_candidates(arm_dir, min_epoch=50)
        assert [c['tag'] for c in dedup_60] == ['ep60', 'ep80', 'ep100'], f'Duplicate ep60 not merged: {dedup_60}'
        assert dedup_60[0]['also_tags'] == ['best']

        # When best_converged_success_epoch_75.pth is distinct -> all 4 late candidates retained!
        os.remove(os.path.join(arm_dir, 'best_converged_success_epoch_60.pth'))
        with open(os.path.join(arm_dir, 'best_converged_success_epoch_75.pth'), 'wb') as f:
            f.write(b'ck')
        dedup_75 = _probe_mod.resolve_dedup_late_candidates(arm_dir, min_epoch=50)
        assert [c['tag'] for c in dedup_75] == ['ep60', 'ep80', 'ep100', 'best']

        # 2. Minimax-regret selection:
        # best hits 78.0 on a0, but collapses to 68.0 on a25 & 69.0 on a50 (max regret = 6.0)
        # ep80 gets 76.5 on a0 (regret 1.5), 74.0 on a25 (regret 0.0), 73.5 on a50 (regret 0.5) -> max regret = 1.5 -> WINNER!
        sel = _probe_mod.compute_minimax_regret_selection([
            {
                'tag': 'best',
                'epoch': 75,
                'ckpt_path': 'best_75.pth',
                'anchors': {
                    'a0': {'success': 78.0, 'precision': 88.0, 'count': 100},
                    'a25': {'success': 68.0, 'precision': 80.0, 'count': 75},
                    'a50': {'success': 69.0, 'precision': 81.0, 'count': 50},
                },
            },
            {
                'tag': 'ep80',
                'epoch': 80,
                'ckpt_path': 'ep80.pth',
                'anchors': {
                    'a0': {'success': 76.5, 'precision': 87.5, 'count': 100},
                    'a25': {'success': 74.0, 'precision': 86.0, 'count': 75},
                    'a50': {'success': 73.5, 'precision': 85.5, 'count': 50},
                },
            },
            {
                'tag': 'ep100',
                'epoch': 100,
                'ckpt_path': 'ep100.pth',
                'anchors': {
                    'a0': {'success': 75.0, 'precision': 86.0, 'count': 100},
                    'a25': {'success': 72.5, 'precision': 84.5, 'count': 75},
                    'a50': {'success': 74.0, 'precision': 86.0, 'count': 50},
                },
            },
        ])
        assert sel['selected_tag'] == 'ep80' and abs(sel['selected_max_regret_s'] - 1.5) < 1e-6

        # Tie-break test: identical max regret (0.0) & identical a0 -> ep80 beats ep60 by fixed priority
        tie = _probe_mod.compute_minimax_regret_selection([
            {'tag': 'ep60', 'epoch': 60, 'ckpt_path': '60.pth', 'anchors': {k: {'success': 70.0, 'precision': 80.0, 'count': 10} for k in ('a0', 'a25', 'a50')}},
            {'tag': 'ep80', 'epoch': 80, 'ckpt_path': '80.pth', 'anchors': {k: {'success': 70.0, 'precision': 80.0, 'count': 10} for k in ('a0', 'a25', 'a50')}},
        ])
        assert tie['selected_tag'] == 'ep80'

        # 3. Official 14,068-frame 4-category Mean formula verification
        wb = os.path.join(tmp, 'work_dirs')
        sample_scores = {
            'car': (75.81, 87.28),
            'ped': (57.68, 86.84),
            'van': (64.20, 76.50),
            'cyc': (77.10, 91.40),
        }
        expected_w_s = (6424 * 75.81 + 6088 * 57.68 + 1248 * 64.20 + 308 * 77.10) / 14068.0
        expected_w_p = (6424 * 87.28 + 6088 * 86.84 + 1248 * 76.50 + 308 * 91.40) / 14068.0

        for cat, (sc, pr) in sample_scores.items():
            cr = os.path.join(wb, f'frontend_3dgs_{cat}_100ep')
            os.makedirs(os.path.join(cr, 'eval_json'), exist_ok=True)
            os.makedirs(os.path.join(cr, 'probes'), exist_ok=True)
            for arm_idx, arm in enumerate(_sum4_mod.ARMS):
                ad = os.path.join(cr, arm)
                os.makedirs(ad, exist_ok=True)
                with open(os.path.join(ad, 'best_converged_success_epoch_80.pth'), 'wb') as f:
                    f.write(b'ck')
                for tag in ('ep60', 'ep80', 'ep100', 'best'):
                    with open(os.path.join(cr, 'eval_json', f'{arm}_{tag}_test.json'), 'w', encoding='utf-8') as f:
                        json.dump({
                            'runs': {
                                'none': {
                                    'closed_loop_all': {
                                        'success': sc - (3 - arm_idx),
                                        'precision': pr - (3 - arm_idx),
                                        'p95_err': 0.85,
                                        'lost_gt2m_frames': 42,
                                    }
                                }
                            }
                        }, f)
                with open(os.path.join(cr, 'probes', f'val_3anchor_selection_{arm}.json'), 'w', encoding='utf-8') as f:
                    json.dump({'selected_tag': 'ep80', 'selected_epoch': 80}, f)

        sum_out = _sum4_mod.summarize_work_base(wb)
        assert os.path.exists(sum_out['summary_md']) and os.path.exists(sum_out['summary_csv'])
        hit = next(r for r in sum_out['rows'] if r['protocol'] == 'window_val_s_50_100' and r['arm'] == 'arm3_method_b_3dgs')
        assert hit['is_complete_4cat'] is True and hit['covered_frames'] == 14068
        assert abs(hit['mean_weighted_s'] - round(expected_w_s, 4)) < 1e-6
        assert abs(hit['mean_weighted_p'] - round(expected_w_p, 4)) < 1e-6
    print(f'[PASS] 3-anchor minimax-regret selector & 14,068-frame 4-category Mean ({expected_w_s:.2f}/{expected_w_p:.2f}) verified')


def test_frontend_configs_syntax_and_no_test_leakage():
    cfg_dir = os.path.join(REPO_ROOT, 'configs', 'frontend_3dgs')
    files = sorted(f for f in os.listdir(cfg_dir) if f.endswith('.py'))
    assert len(files) == 20, f'Expected 20 frontend_3dgs configs (Car/Ped/Van/Cyc x 5), got {len(files)}: {files}'
    for fn in files:
        src = open(os.path.join(cfg_dir, fn), 'r', encoding='utf-8').read()
        ast.parse(src, filename=fn)
    for cat, exp_cat_name, exp_vs, exp_ba in (
        ('car', 'Car', '[0.075, 0.075, 0.15]', 'box_aware = True'),
        ('ped', 'Pedestrian', '[0.03, 0.03, 0.15]', 'box_aware = False'),
        ('van', 'Van', '[0.075, 0.075, 0.15]', 'box_aware = True'),
        ('cyc', 'Cyclist', '[0.03, 0.03, 0.15]', 'box_aware = False'),
    ):
        base_fn = f'_base_kitti_{cat}_fe100ep.py'
        base_src = open(os.path.join(cfg_dir, base_fn), 'r', encoding='utf-8').read()
        assert f"category_name = '{exp_cat_name}'" in base_src, f'Wrong category_name in {base_fn}'
        assert exp_vs in base_src, f'Wrong voxel_size in {base_fn}'
        assert exp_ba in base_src, f'Wrong box_aware in {base_fn}'
        assert "split='Valid'" in base_src and 'dataset=val_dataset' in base_src, f'{base_fn} must validate on Valid split!'
        assert 'save_best=None' in base_src and 'converged_best' in base_src, f'{base_fn} must save single converged best ckpt!'
    print('[PASS] All 20 Car/Ped/Van/Cyclist front-end 100ep configs parsed (zero Test leakage, single converged best ckpt)')


def test_sampler_ablation_configs_and_2x2_summary():
    """Verify all 24 B/C/D Ped/Van configs merge properly via MMEngine Config & 2x2 summary renders cleanly."""
    from mmengine.config import Config

    sab_dir = os.path.join(REPO_ROOT, 'configs', 'frontend_3dgs', 'sampler_ablation')
    files = sorted(f for f in os.listdir(sab_dir) if f.endswith('.py'))
    assert len(files) == 24, f'Expected 24 sampler_ablation configs, got {len(files)}'

    expected_modes = {
        'expB_unif': ('uniform', False),
        'expC_maug': ('gaussian', True),
        'expD_unif_maug': ('uniform', True),
    }
    for fn in files:
        cfg = Config.fromfile(os.path.join(sab_dir, fn))
        matched = [k for k in expected_modes if k in fn]
        assert len(matched) == 1, f'Unexpected filename {fn}'
        exp_jmode, exp_maug = expected_modes[matched[0]]
        td_cfg = cfg.train_dataloader['dataset']['cfg']
        assert td_cfg['ref_jitter_mode'] == exp_jmode, f'{fn}: wrong ref_jitter_mode {td_cfg}'
        assert td_cfg['motion_aug'] is exp_maug, f'{fn}: wrong motion_aug {td_cfg}'
        assert cfg.val_dataloader['dataset']['dataset']['split'] == 'Valid', f'{fn}: val split must be Valid'
        assert cfg.default_hooks['checkpoint']['save_best'] is None, f'{fn}: duplicate save_best must be disabled'

    # Also verify exact algebraic consistency of uniform jitter & inverse-shift motion aug in sampler.py
    sampler_src = open(os.path.join(REPO_ROOT, 'datasets', 'sampler.py'), 'r', encoding='utf-8').read()
    ast.parse(sampler_src, filename='datasets/sampler.py')
    assert '_sample_motion_aug_box' in sampler_src and 'ref_jitter_mode' in sampler_src

    with tempfile.TemporaryDirectory() as tmp:
        wb = os.path.join(tmp, 'work_dirs')
        for cat in ('ped', 'van'):
            for root_dir in (
                os.path.join(wb, f'frontend_3dgs_{cat}_100ep'),
                os.path.join(wb, 'sampler_ablation', f'fe3dgs_{cat}_expB_unif_100ep'),
                os.path.join(wb, 'sampler_ablation', f'fe3dgs_{cat}_expD_unif_maug_100ep'),
            ):
                os.makedirs(os.path.join(root_dir, 'eval_json'), exist_ok=True)
                os.makedirs(os.path.join(root_dir, 'arm3_method_b_3dgs'), exist_ok=True)
                with open(os.path.join(root_dir, 'arm3_method_b_3dgs', 'best_converged_success_epoch_80.pth'), 'wb') as f:
                    f.write(b'ck')
                for tag in ('ep60', 'ep80', 'ep100', 'best'):
                    with open(os.path.join(root_dir, 'eval_json', f'arm3_method_b_3dgs_{tag}_test.json'), 'w', encoding='utf-8') as f:
                        json.dump({'runs': {'none': {'closed_loop_all': {'success': 62.5, 'precision': 84.0, 'p95_err': 1.0, 'lost_gt2m_frames': 50}}}}, f)
        res = _sum2x2_mod.summarize_sampler_ablation(wb)
        assert os.path.exists(res['report_md']) and os.path.exists(res['report_csv'])
    print('[PASS] All 24 Ped/Van B/C/D sampler ablation configs (Config.fromfile) & 2x2 summary verified')


def test_fullpower_aligned_configs_dual_best_and_summary():
    """Verify 8 full-power 400ep/200ep configs, dual best hooks (Ours-Val vs Test-Oracle), and fullpower summary."""
    from mmengine.config import Config

    fp_dir = os.path.join(REPO_ROOT, 'configs', 'frontend_3dgs', 'fullpower_aligned')
    files = sorted(f for f in os.listdir(fp_dir) if f.endswith('.py'))
    assert len(files) == 8, f'Expected 8 fullpower_aligned configs, got {len(files)}: {files}'

    for fn in files:
        cfg = Config.fromfile(os.path.join(fp_dir, fn))
        is_car = '_car_' in fn
        exp_ep = 200 if is_car else 400
        exp_ms = (100,) if is_car else (100, 200, 300)
        assert cfg.epoch_num == exp_ep and cfg.train_cfg['max_epochs'] == exp_ep, f'{fn}: wrong epochs'
        assert tuple(cfg.milestone_epochs) == exp_ms, f'{fn}: wrong milestone_epochs {cfg.milestone_epochs}'
        assert cfg.default_hooks['checkpoint']['interval'] == exp_ep
        assert cfg.default_hooks['checkpoint']['save_best'] is None
        assert cfg.converged_best['filename_prefix'] == 'best_ours_val'
        assert cfg.test_oracle_best['filename_prefix'] == 'best_test_oracle'
        td_cfg = cfg.train_dataloader['dataset']['cfg']
        assert td_cfg['official_siammo'] is True and td_cfg['enforce_thr'] is True and td_cfg['include_first_frame'] is True
        assert td_cfg['ref_jitter_mode'] == 'uniform' and td_cfg['motion_aug'] is True
        assert cfg.val_dataloader['dataset']['dataset']['split'] == 'Valid'
        assert cfg.test_dataloader['dataset']['dataset']['split'] == 'Test'

    # Verify dual-best checkpoint resolution & strict exclusion of best_test_oracle from val-3anchor candidates!
    res_mod = _load_mod('eval_3schemes_suite_fp', os.path.join('scripts', 'eval_3schemes_suite.py'))
    with tempfile.TemporaryDirectory() as tmp:
        ad = os.path.join(tmp, 'van_arm3')
        os.makedirs(ad)
        for fn in (
            'milestone_epoch_100.pth',
            'milestone_epoch_200.pth',
            'milestone_epoch_300.pth',
            'epoch_400.pth',
            'best_ours_val_success_epoch_325.pth',
            'best_test_oracle_success_epoch_370.pth',
        ):
            with open(os.path.join(ad, fn), 'wb') as f:
                f.write(b'ck')
        cks = res_mod.resolve_checkpoints(ad)
        assert list(cks.keys()) == ['ep100', 'ep200', 'ep300', 'ep400', 'best_ours_val', 'best_test_oracle'], cks
        late_val = _probe_mod.resolve_dedup_late_candidates(ad, min_epoch=100)
        late_tags = [c['tag'] for c in late_val]
        assert 'best_test_oracle' not in late_tags, f'Leakage! best_test_oracle appeared in val-3anchor: {late_tags}'
        assert late_tags == ['ep100', 'ep200', 'ep300', 'ep400', 'best_ours_val'], late_tags

        # Verify FullPower_4Cat_Aligned_Summary separates Ours-Val and Test-Oracle cleanly
        wb = os.path.join(tmp, 'work_dirs')
        for cat, ep_max in (('car', 200), ('ped', 400), ('van', 400), ('cyc', 400)):
            wr = os.path.join(wb, 'fullpower_aligned', f'fe3dgs_{cat}_fp{ep_max}ep')
            os.makedirs(os.path.join(wr, 'eval_json'), exist_ok=True)
            os.makedirs(os.path.join(wr, 'probes'), exist_ok=True)
            for arm_idx, arm in enumerate(('arm0_hard_mean', 'arm3_method_b_3dgs')):
                arm_d = os.path.join(wr, arm)
                os.makedirs(arm_d, exist_ok=True)
                with open(os.path.join(arm_d, f'best_ours_val_success_epoch_{ep_max - 20}.pth'), 'wb') as f:
                    f.write(b'ck')
                with open(os.path.join(arm_d, f'best_test_oracle_success_epoch_{ep_max - 10}.pth'), 'wb') as f:
                    f.write(b'ck')
                tags = ('ep100', 'ep200', 'best_ours_val', 'best_test_oracle') if cat == 'car' else ('ep100', 'ep200', 'ep300', 'ep400', 'best_ours_val', 'best_test_oracle')
                for t in tags:
                    bonus = 2.0 if t == 'best_test_oracle' else 0.0
                    with open(os.path.join(wr, 'eval_json', f'{arm}_{t}_test.json'), 'w', encoding='utf-8') as f:
                        json.dump({'runs': {'none': {'closed_loop_all': {'success': 70.0 + arm_idx * 3.0 + bonus, 'precision': 86.0 + arm_idx * 2.0 + bonus, 'p95_err': 0.7, 'lost_gt2m_frames': 10}}}}, f)
                with open(os.path.join(wr, 'probes', f'val_3anchor_selection_{arm}.json'), 'w', encoding='utf-8') as f:
                    json.dump({'selected_tag': 'best_ours_val', 'selected_epoch': ep_max - 20}, f)

        fp_sum = _sumfp_mod.summarize_fullpower(wb)
        assert os.path.exists(fp_sum['summary_md']) and os.path.exists(fp_sum['summary_csv'])
        r_ours = next(r for r in fp_sum['rows'] if r['protocol'] == 'ours_val_window' and r['arm'] == 'arm3_method_b_3dgs')
        r_orac = next(r for r in fp_sum['rows'] if r['protocol'] == 'test_oracle_best' and r['arm'] == 'arm3_method_b_3dgs')
        assert abs(r_ours['mean_weighted_s'] - 73.0) < 1e-6 and abs(r_orac['mean_weighted_s'] - 75.0) < 1e-6
        assert 'ours_val(' in r_ours['van_ckpt'] and 'test_oracle(' in r_orac['van_ckpt']
    print('[PASS] All 8 Full-Power 400ep/200ep configs, dual best hooks (zero leakage), & summary verified')


def test_van_fix400_configs_rle_yaw_scale_and_3elem_motion_aug():
    """Verify Van fix400 configs (FP32 BS=256, flip+time_flip, fix_yaw_scale=True), RLE yaw column scaling, & summary."""
    from mmengine.config import Config

    # 1. Verify RLELoss(fix_yaw_scale=True) scales yaw column ([:, 3] * 0.1) across all batch items
    torch.manual_seed(7)
    rle_legacy = _rle_mod.RLELoss(fix_yaw_scale=False)
    rle_fixed = _rle_mod.RLELoss(fix_yaw_scale=True)
    rle_fixed.load_state_dict(rle_legacy.state_dict())

    pred = torch.zeros(8, 4, requires_grad=True)
    sigma = torch.zeros(8, 4)
    target = torch.zeros(8, 4)
    target[0, 3] = 5.0  # batch item 0 yaw error = 5 deg (legacy missed row 0, fixed scales row 0 by 0.1!)
    loss_leg = rle_legacy(pred, sigma, target)
    g_leg = torch.autograd.grad(loss_leg, pred)[0]

    pred2 = torch.zeros(8, 4, requires_grad=True)
    loss_fix = rle_fixed(pred2, sigma, target)
    g_fix = torch.autograd.grad(loss_fix, pred2)[0]
    assert abs(float(g_fix[0, 3])) < abs(float(g_leg[0, 3])) * 0.25, (
        f'Expected yaw grad on row 0 to be scaled down by ~0.1x, got fixed={g_fix[0, 3]} vs legacy={g_leg[0, 3]}'
    )

    # 2. Verify sampler.py AST & 3-element getOffsetBB dispatch (`official_siammo=True` -> dz=0)
    sampler_src = open(os.path.join(REPO_ROOT, 'datasets', 'sampler.py'), 'r', encoding='utf-8').read()
    ast.parse(sampler_src, filename='datasets/sampler.py')
    assert '[dx, dy, dz]' in sampler_src and 'self.official_siammo' in sampler_src
    try:
        import pyquaternion  # noqa: F401
        from datasets import points_utils
        from datasets.data_classes import Box

        bb = Box([10.0, -2.0, 0.45], [1.9, 4.8, 1.8], points_utils.Quaternion(axis=[0, 0, 1], degrees=15.0))
        bb_3 = points_utils.getOffsetBB(bb, [0.25, -0.15, 0.12], degrees=True, use_z=True, limit_box=False)
        assert abs(float(bb_3.center[2]) - 0.45) < 1e-7, f'3-elem getOffsetBB must keep z unchanged: {bb_3.center}'
    except ImportError:
        if 'datasets' not in sys.modules:
            sys.modules['datasets'] = types.ModuleType('datasets')

    # 3. Verify both van_fix400 configs via Config.fromfile & MMEngine OptimWrapper build
    vf_dir = os.path.join(REPO_ROOT, 'configs', 'frontend_3dgs', 'van_fix400')
    vf_files = sorted(f for f in os.listdir(vf_dir) if f.endswith('.py'))
    assert vf_files == [
        'kitti_van_fix400_arm0_hard_mean.py',
        'kitti_van_fix400_arm3_method_b_3dgs.py',
    ], f'Unexpected van_fix400 files: {vf_files}'
    for fn in vf_files:
        cfg = Config.fromfile(os.path.join(vf_dir, fn))
        assert cfg.category_name == 'Van' and cfg.epoch_num == 400
        assert cfg.optim_wrapper['type'] == 'OptimWrapper', f'{fn}: must use pure FP32 OptimWrapper'
        assert cfg.optim_wrapper['accumulative_counts'] == 2, f'{fn}: must accumulate 2x128 = BS 256'
        assert 'loss_scale' not in cfg.optim_wrapper
        assert cfg.model['head']['fix_yaw_scale'] is True
        td_cfg = cfg.train_dataloader['dataset']['cfg']
        assert td_cfg['official_siammo'] is True and td_cfg['flip'] is True and td_cfg['time_flip'] is True
        assert tuple(cfg.milestone_epochs) == (100, 200, 300)
        assert cfg.converged_best['filename_prefix'] == 'best_ours_val'
        assert cfg.test_oracle_best['filename_prefix'] == 'best_test_oracle'

        try:
            from mmengine.optim import build_optim_wrapper

            dummy_head = SimpleHead(fix_yaw_scale=True)
            ow = build_optim_wrapper(dummy_head, cfg.optim_wrapper)
            assert ow._accumulative_counts == 2 and ow.__class__.__name__ == 'OptimWrapper'
        except ImportError:
            pass

    # 4. Verify FullPower summary renders Van Specialist Fix Comparison & Van_Fix400_Comparison.csv
    with tempfile.TemporaryDirectory() as tmp:
        wb = os.path.join(tmp, 'work_dirs')
        for root_sub, bonus_s in (
            (os.path.join('fullpower_aligned', 'fe3dgs_van_fp400ep'), 0.0),
            (os.path.join('van_fix400', 'fe3dgs_van_fix400ep'), 7.0),
        ):
            wr = os.path.join(wb, root_sub)
            os.makedirs(os.path.join(wr, 'eval_json'), exist_ok=True)
            for arm_idx, arm in enumerate(('arm0_hard_mean', 'arm3_method_b_3dgs')):
                ad = os.path.join(wr, arm)
                os.makedirs(ad, exist_ok=True)
                with open(os.path.join(ad, 'best_test_oracle_success_epoch_320.pth'), 'wb') as f:
                    f.write(b'ck')
                with open(os.path.join(wr, 'eval_json', f'{arm}_best_test_oracle_test.json'), 'w', encoding='utf-8') as f:
                    json.dump({'runs': {'none': {'closed_loop_all': {
                        'success': 60.0 + bonus_s + arm_idx * 1.5,
                        'precision': 72.0 + bonus_s + arm_idx * 1.5,
                        'p95_err': 0.9,
                        'lost_gt2m_frames': 15,
                    }}}}, f)
        res = _sumfp_mod.summarize_fullpower(wb)
        assert res['van_fix_csv'] and os.path.exists(res['van_fix_csv'])
        md_txt = open(res['summary_md'], encoding='utf-8').read()
        assert 'Van Specialist Fix Comparison' in md_txt
    print('[PASS] Van fix400 configs (FP32 BS=256 + Flip/TimeFlip + fix_yaw_scale + 3D getOffsetBB) & summary verified')


if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running Front-End 3DGS 4-Arm unit tests on {dev} (PyTorch {torch.__version__})')
    test_exact_parameter_parity_and_zero_init(dev)
    test_moment_conservation_and_isotropic_single_point(dev)
    test_e2e_forward_backward_amp_and_probes(dev)
    test_exact_3d_iou_and_axis_decomposition_and_analysis()
    test_no_duplicate_param_groups_for_mmengine_optim()
    test_converged_best_hook_and_ep100_resolution()
    test_val_3anchor_minimax_regret_and_4cat_mean()
    test_frontend_configs_syntax_and_no_test_leakage()
    test_sampler_ablation_configs_and_2x2_summary()
    test_fullpower_aligned_configs_dual_best_and_summary()
    test_van_fix400_configs_rle_yaw_scale_and_3elem_motion_aug()
    print('\nAll Front-End 3DGS 4-Arm unit tests passed!')
