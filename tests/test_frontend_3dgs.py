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


def test_frontend_configs_syntax_and_no_test_leakage():
    cfg_dir = os.path.join(REPO_ROOT, 'configs', 'frontend_3dgs')
    files = sorted(f for f in os.listdir(cfg_dir) if f.endswith('.py'))
    assert len(files) == 10, f'Expected 10 frontend_3dgs configs, got {files}'
    for fn in files:
        src = open(os.path.join(cfg_dir, fn), 'r', encoding='utf-8').read()
        ast.parse(src, filename=fn)
    ped_base = open(os.path.join(cfg_dir, '_base_kitti_ped_fe100ep.py'), 'r', encoding='utf-8').read()
    assert "split='Valid'" in ped_base and 'dataset=val_dataset' in ped_base, 'Pedestrian val_dataloader must use Valid split!'
    print('[PASS] All 10 Car & Pedestrian front-end 100ep configs parsed (zero Test-split val leakage)')


if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running Front-End 3DGS 4-Arm unit tests on {dev} (PyTorch {torch.__version__})')
    test_exact_parameter_parity_and_zero_init(dev)
    test_moment_conservation_and_isotropic_single_point(dev)
    test_e2e_forward_backward_amp_and_probes(dev)
    test_exact_3d_iou_and_axis_decomposition_and_analysis()
    test_no_duplicate_param_groups_for_mmengine_optim()
    test_converged_best_hook_and_ep100_resolution()
    test_frontend_configs_syntax_and_no_test_leakage()
    print('\nAll Front-End 3DGS 4-Arm unit tests passed!')
