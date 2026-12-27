import ast
import importlib.util
import math
import os
import sys
import types
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Lightweight mmengine registry stub for standalone local Windows testing without mmcv/pyquaternion
if 'mmengine' not in sys.modules:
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


def _load_module_direct(mod_name: str, rel_path: str):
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

_stfa_mod = _load_module_direct('models.STFA', os.path.join('models', 'STFA.py'))
_gstfa_v1 = _load_module_direct('models.gaussian_stfa', os.path.join('models', 'gaussian_stfa.py'))
_gstfa_v2 = _load_module_direct('models.gaussian_stfa_v2', os.path.join('models', 'gaussian_stfa_v2.py'))
_sgmm_mod = _load_module_direct('models.sparse_gmm_stfa', os.path.join('models', 'sparse_gmm_stfa.py'))

STFA = _stfa_mod.STFA
GaussianSTFA = _gstfa_v1.GaussianSTFA
SingleScaleCosineSTFA = _gstfa_v2.SingleScaleCosineSTFA
RigidGeoGaussianSTFA = _gstfa_v2.RigidGeoGaussianSTFA
SparseGMMSTFA = _sgmm_mod.SparseGMMSTFA
compute_bev_point_stats = _gstfa_v2.compute_bev_point_stats


def _replace_syncbn(module: torch.nn.Module) -> torch.nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.SyncBatchNorm):
            bn = torch.nn.BatchNorm2d(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            if child.affine:
                with torch.no_grad():
                    bn.weight.copy_(child.weight)
                    bn.bias.copy_(child.bias)
            setattr(module, name, bn)
        else:
            _replace_syncbn(child)
    return module


def _copy_stfa_backbone_weights(dst: torch.nn.Module, src: STFA):
    for key in ('conv1', 'conv2', 'fuse1', 'fuse2', 'fuse3'):
        getattr(dst, key).load_state_dict(getattr(src, key).state_dict())


def _make_car_wall_points(batch_size: int, device: torch.device):
    """Create realistic L-shaped vehicle wall point clouds + edge cases (empty & 1-point)."""
    prev_list, this_list = [], []
    for b in range(batch_size):
        if b == batch_size - 1 and batch_size >= 4:
            # Test SiamMo empty zero-echo placeholder: zeros((1, 3))
            prev_list.append(torch.zeros((1, 3), device=device))
            this_list.append(torch.zeros((1, 3), device=device))
            continue
        # Side wall along X in [-1.8, 1.8], y ~ -0.8 + front bumper along Y in [-0.8, 0.8], x ~ 1.8
        t_side = torch.linspace(-1.8, 1.8, 48, device=device)
        side = torch.stack(
            [t_side, torch.full_like(t_side, -0.82) + 0.03 * torch.sin(5 * t_side), torch.zeros_like(t_side)],
            dim=-1,
        )
        t_front = torch.linspace(-0.8, 0.8, 24, device=device)
        front = torch.stack(
            [torch.full_like(t_front, 1.82) + 0.02 * torch.cos(5 * t_front), t_front, torch.zeros_like(t_front)],
            dim=-1,
        )
        pts_prev = torch.cat([side, front], dim=0)
        # Apply small rigid vehicle motion (+0.45m, +0.15m, +5 deg) for this_points
        ang = math.radians(5.0)
        c, s = math.cos(ang), math.sin(ang)
        px, py, pz = pts_prev[:, 0], pts_prev[:, 1], pts_prev[:, 2]
        pts_this = torch.stack([c * px - s * py + 0.45, s * px + c * py + 0.15, pz], dim=-1)
        prev_list.append(pts_prev)
        this_list.append(pts_this)
    return prev_list, this_list


def test_parameter_budget_reduction():
    base_params = sum(p.numel() for p in STFA().parameters())
    v1_added = sum(p.numel() for p in GaussianSTFA(mode='gaussian').parameters()) - base_params
    s1_added = sum(p.numel() for p in RigidGeoGaussianSTFA().parameters()) - base_params
    s2_added = sum(p.numel() for p in SingleScaleCosineSTFA().parameters()) - base_params
    s3_added = sum(p.numel() for p in SparseGMMSTFA().parameters()) - base_params

    print(
        f'[PARAM BUDGET] STFA={base_params/1e6:.2f}M | '
        f'v1_added=+{v1_added/1e6:.2f}M | '
        f'Scheme1_added=+{s1_added/1e6:.2f}M (-{100*(1-s1_added/v1_added):.1f}%) | '
        f'Scheme2_added=+{s2_added/1e6:.2f}M (-{100*(1-s2_added/v1_added):.1f}%) | '
        f'Scheme3_added=+{s3_added/1e6:.2f}M (-{100*(1-s3_added/v1_added):.1f}%)'
    )
    assert s1_added < 1.15e6, f'Scheme 1 added too many params: {s1_added}'
    assert s2_added < 0.85e6, f'Scheme 2 added too many params: {s2_added}'
    assert s3_added < 0.65e6, f'Scheme 3 added too many params: {s3_added}'


def test_zero_init_equivalence_all_three_schemes(device: torch.device):
    torch.manual_seed(0)
    base = _replace_syncbn(STFA()).to(device).eval()
    s1 = _replace_syncbn(RigidGeoGaussianSTFA()).to(device).eval()
    s2 = _replace_syncbn(SingleScaleCosineSTFA()).to(device).eval()
    s3 = _replace_syncbn(SparseGMMSTFA()).to(device).eval()

    for m in (s1, s2, s3):
        _copy_stfa_backbone_weights(m, base)

    x = torch.randn(8, 128, 16, 16, device=device)  # B=4 pairs
    prev_pts, this_pts = _make_car_wall_points(4, device)

    with torch.no_grad():
        y_base = base(x)
        y_s1 = s1(x, prev_points=prev_pts, this_points=this_pts)
        y_s2 = s2(x)
        y_s3 = s3(x, prev_points=prev_pts, this_points=this_pts)

    for name, y in (('Scheme1_RigidGeo', y_s1), ('Scheme2_S0Cosine', y_s2), ('Scheme3_SparseGMM', y_s3)):
        diff = (y_base - y).abs().max().item()
        assert diff < 1e-6, f'{name} zero-init mismatch vs STFA: max_diff={diff}'
        print(f'[PASS] {name:18s} zero-init matches STFA (max_diff={diff:.2e})')


def test_foreground_masking_and_temperature_bounds(device: torch.device):
    pc_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]
    # Sample 0: empty placeholder; Sample 1: single point in cell (8, 8)
    pts = [
        torch.zeros((1, 3), device=device),
        torch.tensor([[0.10, 0.10, 0.0]], device=device),
    ]
    stats = compute_bev_point_stats(pts, 16, 16, pc_range, device, torch.float32)
    assert stats['fg_mask'][0].sum().item() == 0.0, 'Dummy [0,0,0] cloud must have 0 occupied cells!'
    assert stats['fg_mask'][1].sum().item() == 1.0, 'Single-point cloud must occupy exactly 1 cell!'
    assert torch.isfinite(stats['emp_a']).all() and torch.isfinite(stats['emp_theta']).all()

    # Check temperature bounds under extreme logits
    for cls in (SingleScaleCosineSTFA, RigidGeoGaussianSTFA, SparseGMMSTFA):
        m = cls()
        with torch.no_grad():
            m.raw_tau.fill_(100.0)
            assert abs(m.get_tau().item() - 6.0) < 1e-4
            m.raw_tau.fill_(-100.0)
            assert abs(m.get_tau().item() - 1.0) < 1e-4
    print('[PASS] foreground point stats (empty + 1-pt) & tau in [1.0, 6.0] bounds verified')


def test_forward_backward_amp_and_gradients(device: torch.device):
    prev_pts, this_pts = _make_car_wall_points(4, device)

    for name, m, needs_pts in (
        ('Scheme1_RigidGeo', RigidGeoGaussianSTFA(), True),
        ('Scheme2_S0Cosine', SingleScaleCosineSTFA(), False),
        ('Scheme3_SparseGMM', SparseGMMSTFA(), True),
    ):
        torch.manual_seed(11)
        m = _replace_syncbn(m).to(device).train()
        # Activate final zero-init projection layers so upstream matching/pose heads receive gradients on step 1
        if hasattr(m, 'res_proj'):
            torch.nn.init.normal_(m.res_proj[-1].weight, std=0.05)
        if hasattr(m, 'sparse_res_mlp'):
            torch.nn.init.normal_(m.sparse_res_mlp[-1].weight, std=0.05)
        if hasattr(m, 'pose_embed_mlp'):
            torch.nn.init.normal_(m.pose_embed_mlp[-1].weight, std=0.05)

        x = torch.randn(8, 128, 16, 16, device=device, requires_grad=True)
        use_amp = device.type == 'cuda'
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = m(x, prev_points=prev_pts, this_points=this_pts) if needs_pts else m(x)
            assert out.shape == (4, 512), f'Unexpected output shape for {name}: {out.shape}'
            loss = out.pow(2).mean()
            if hasattr(m, 'aux_loss'):
                for v in m.aux_loss().values():
                    loss = loss + v

        loss.backward()
        assert torch.isfinite(loss), f'Non-finite loss in {name}'
        assert x.grad is not None and torch.isfinite(x.grad).all(), f'Bad input grad in {name}'

        # Verify critical geometric heads received finite non-zero gradients
        if name == 'Scheme1_RigidGeo':
            assert m.rigid_fc.weight.grad is not None and m.rigid_fc.weight.grad.abs().max() > 0
            assert m.param_head.weight.grad is not None and m.param_head.weight.grad.abs().max() > 0
        elif name == 'Scheme2_S0Cosine':
            assert m.param_head.weight.grad is not None and m.param_head.weight.grad.abs().max() > 0
        elif name == 'Scheme3_SparseGMM':
            assert m.pose_proposal[-1].weight.grad is not None and m.pose_proposal[-1].weight.grad.abs().max() > 0
            assert m.prim_mlp[-1].weight.grad is not None and m.prim_mlp[-1].weight.grad.abs().max() > 0

        diag = m.get_diagnostics()
        assert 1.0 <= diag['s0_tau'] <= 6.0
        assert 0.0 <= diag['s0_no_match_rate'] <= 1.0
        print(
            f'[PASS] {name:18s} fwd+bwd+AMP | loss={loss.item():.4f} | '
            f'tau={diag["s0_tau"]:.2f} | aniso={diag["s0_anisotropy_ratio"]:.2f}'
        )


def test_causal_direction_interventions_all_three_schemes(device: torch.device):
    prev_pts, this_pts = _make_car_wall_points(4, device)
    x = torch.randn(8, 128, 16, 16, device=device)

    for name, m, needs_pts in (
        ('Scheme1_RigidGeo', RigidGeoGaussianSTFA(), True),
        ('Scheme2_S0Cosine', SingleScaleCosineSTFA(), False),
        ('Scheme3_SparseGMM', SparseGMMSTFA(), True),
    ):
        torch.manual_seed(23)
        m = _replace_syncbn(m).to(device).eval()
        if hasattr(m, 'param_head'):
            torch.nn.init.normal_(m.param_head.weight, std=0.8)
            torch.nn.init.normal_(m.param_head.bias, std=0.8)
        if hasattr(m, 'res_proj'):
            torch.nn.init.normal_(m.res_proj[-1].weight, std=0.5)
        if hasattr(m, 'prim_mlp'):
            torch.nn.init.normal_(m.prim_mlp[-1].weight, std=0.6)
        if hasattr(m, 'sparse_res_mlp'):
            torch.nn.init.normal_(m.sparse_res_mlp[-1].weight, std=0.2)
        if hasattr(m, 'pose_embed_mlp'):
            torch.nn.init.normal_(m.pose_embed_mlp[-1].weight, std=0.2)

        outs = {}
        for iv in ('none', 'iso_area', 'rot90', 'shuffle_angle'):
            torch.manual_seed(99)
            m.set_intervention(iv)
            with torch.no_grad():
                outs[iv] = m(x, prev_points=prev_pts, this_points=this_pts) if needs_pts else m(x)

        diffs = {iv: (outs['none'] - outs[iv]).abs().max().item() for iv in ('iso_area', 'rot90', 'shuffle_angle')}
        for iv, d in diffs.items():
            assert d > 1e-4, f'{name} intervention {iv} had negligible effect: max_diff={d}'
        print(
            f'[PASS] {name:18s} causal interventions active | '
            f'iso={diffs["iso_area"]:.2e}, rot90={diffs["rot90"]:.2e}, shuf={diffs["shuffle_angle"]:.2e}'
        )


def test_100ep_configs_syntax_and_policy():
    cfg_dir = os.path.join(REPO_ROOT, 'configs', 'gaussian_stfa_v2')
    base_path = os.path.join(cfg_dir, '_base_kitti_car_100ep.py')
    src = open(base_path, 'r', encoding='utf-8').read()
    ast.parse(src, filename=base_path)
    assert 'epoch_num = 100' in src
    assert "type='CosineAnnealingLR'" in src
    assert 'milestone_epochs = (30, 60, 80)' in src
    assert 'max_keep_ckpts=1' in src

    expected = {
        'kitti_car_scheme1_rigid_geo_100ep.py': 'RigidGeoGaussianSTFA',
        'kitti_car_scheme2_s0_cosine_100ep.py': 'SingleScaleCosineSTFA',
        'kitti_car_scheme3_sparse_gmm_100ep.py': 'SparseGMMSTFA',
    }
    for fname, fuser_type in expected.items():
        fpath = os.path.join(cfg_dir, fname)
        csrc = open(fpath, 'r', encoding='utf-8').read()
        ast.parse(csrc, filename=fpath)
        assert fuser_type in csrc, f'{fname} missing {fuser_type}'
    print('[PASS] all 100-epoch configs parsed with CosineAnnealingLR & 30/60/80+best policy')


def test_analysis_pipeline_synthetic():
    """Verify scripts/analyze_3schemes.py builds all 5 CSVs, PNG figures (if matplotlib present), and MD report."""
    import json
    import tempfile

    ana_mod = _load_module_direct('analyze_3schemes', os.path.join('scripts', 'analyze_3schemes.py'))
    with tempfile.TemporaryDirectory() as tmp:
        eval_dir = os.path.join(tmp, 'eval_json')
        pf_dir = os.path.join(tmp, 'per_frame')
        os.makedirs(eval_dir)
        os.makedirs(pf_dir)

        for idx, arm in enumerate(('scheme1_rigid_geo', 'scheme2_s0_cosine', 'scheme3_sparse_gmm')):
            vis_dir = os.path.join(tmp, arm, '20261227_000000', 'vis_data')
            os.makedirs(vis_dir)
            with open(os.path.join(vis_dir, 'scalars.json'), 'w', encoding='utf-8') as f:
                for ep in range(1, 101, 5):
                    f.write(
                        json.dumps(
                            {
                                'epoch': ep,
                                'loss': 3.0 - 0.02 * ep - 0.1 * idx,
                                'regression_loss': 2.8 - 0.018 * ep,
                                'lr': 1e-4 * (0.5 * (1 + math.cos(math.pi * ep / 100.0))),
                                'train/diag_s0_tau': 3.5 + 0.01 * ep,
                                'train/diag_s0_anisotropy_ratio': 2.2 + 0.01 * ep,
                                'train/diag_s0_offset_norm_m': 0.45,
                                'train/diag_s0_no_match_rate': 0.08,
                            }
                        )
                        + '\n'
                    )
                    f.write(json.dumps({'step': ep, 'success': 65.0 + 0.1 * ep + idx, 'precision': 78.0 + 0.1 * ep}) + '\n')

            for ck in ('ep30', 'ep60', 'ep80', 'best'):
                runs = {
                    'none': {
                        'closed_loop_all': {
                            'success': 73.0 + idx + (0.5 if ck == 'best' else 0.0),
                            'precision': 85.0 + idx,
                            'mean_err': 0.42,
                            'median_err': 0.25,
                            'p90_err': 0.72,
                            'p95_err': 0.91,
                            'lost_gt2m_frames': 12,
                        },
                        'closed_loop_nonzero_echo': {'p95_err': 0.85},
                        'closed_loop_zero_echo': {'success': 55.0, 'precision': 68.0},
                        'single_step_all': {'success': 81.0, 'precision': 93.0},
                        'fps': 68.0 + idx * 4.0,
                        'diagnostics': {'s0_tau': 4.1, 's0_anisotropy_ratio': 2.8, 's0_no_match_rate': 0.07, 's0_offset_norm_m': 0.4},
                    }
                }
                if ck in ('ep80', 'best'):
                    for iv, drop in (('iso_area', -1.2), ('rot90', -2.4), ('shuffle_angle', -1.8)):
                        runs[iv] = {
                            'closed_loop_all': {
                                'success': 73.0 + idx + drop,
                                'precision': 85.0 + idx + drop,
                                'p95_err': 1.15,
                            }
                        }
                with open(os.path.join(eval_dir, f'{arm}_{ck}_test.json'), 'w', encoding='utf-8') as f:
                    json.dump({'split': 'test', 'checkpoint': f'{ck}.pth', 'runs': runs}, f)

            with open(os.path.join(pf_dir, f'{arm}_best_test_per_frame.csv'), 'w', encoding='utf-8') as f:
                f.write('tracklet_id,frame_id,n_target_pts,cl_iou,cl_dist_m,ss_iou,ss_dist_m\n')
                for tid in (0, 4, 106):
                    for fid in range(10):
                        pts = 0 if fid == 3 else (5 if fid == 4 else (25 if fid == 5 else 80))
                        dist = 2.3 if (tid == 4 and fid == 5) else 0.22
                        f.write(f'{tid},{fid},{pts},0.78,{dist},0.82,0.18\n')

        res = ana_mod.run_analysis(tmp)
        for fn in (
            'train_val_curves.csv',
            'summary_main_table.csv',
            'causal_interventions_table.csv',
            'tracklet_anatomy_table.csv',
            'density_stratified_table.csv',
            'Three_Schemes_Analysis_Report.md',
        ):
            assert os.path.exists(os.path.join(res['analysis_dir'], fn)), f'Missing {fn}'
        print(f'[PASS] analysis pipeline synthetic test (tables=5, figs={len(res["fig_paths"])}, report=OK)')


if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running Three-Scheme unit tests on {dev} (PyTorch {torch.__version__})')
    test_parameter_budget_reduction()
    test_zero_init_equivalence_all_three_schemes(dev)
    test_foreground_masking_and_temperature_bounds(dev)
    test_forward_backward_amp_and_gradients(dev)
    test_causal_direction_interventions_all_three_schemes(dev)
    test_100ep_configs_syntax_and_policy()
    test_analysis_pipeline_synthetic()
    print('\nAll Three-Scheme Gaussian-STFA v2 unit tests passed!')
