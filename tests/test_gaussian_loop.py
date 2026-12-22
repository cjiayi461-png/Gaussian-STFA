import importlib.util
import math
import os
import sys
import types
import torch

# Minimal registry stub when mmengine is absent locally
try:
    import mmengine  # noqa: F401
except ImportError:
    mmengine = types.ModuleType('mmengine')
    registry_mod = types.ModuleType('mmengine.registry')

    class _DummyRegistry:
        def register_module(self):
            def _dec(cls):
                return cls
            return _dec

    registry_mod.MODELS = _DummyRegistry()
    registry_mod.DATASETS = _DummyRegistry()
    mmengine.registry = registry_mod
    sys.modules['mmengine'] = mmengine
    sys.modules['mmengine.registry'] = registry_mod

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if 'models' not in sys.modules:
    pkg = types.ModuleType('models')
    pkg.__path__ = [os.path.join(REPO_ROOT, 'models')]
    sys.modules['models'] = pkg


def _load(full_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(full_name, os.path.join(REPO_ROOT, rel_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


_stfa = _load('models.STFA', 'models/STFA.py')
_rle = _load('models.rle_loss', 'models/rle_loss.py')
_cov = _load('models.cov_simple_head', 'models/cov_simple_head.py')
_mask = _load('models.gaussian_bev_mask', 'models/gaussian_bev_mask.py')
_kf = _load('models.diff_kalman', 'models/diff_kalman.py')
_vox = _load('models.voxelnet', 'models/voxelnet.py')


def _replace_syncbn(module: torch.nn.Module):
    for name, mod in list(module.named_modules()):
        if isinstance(mod, torch.nn.SyncBatchNorm):
            parent_name = '.'.join(name.split('.')[:-1])
            child_name = name.split('.')[-1]
            parent = module.get_submodule(parent_name) if parent_name else module
            if isinstance(parent, _vox.ConvReluBN3d):
                bn = torch.nn.BatchNorm3d(mod.num_features, eps=mod.eps, momentum=mod.momentum)
            elif any(isinstance(c, torch.nn.Linear) for c in parent.children()):
                bn = torch.nn.BatchNorm1d(mod.num_features, eps=mod.eps, momentum=mod.momentum)
            else:
                bn = torch.nn.BatchNorm2d(mod.num_features, eps=mod.eps, momentum=mod.momentum)
            with torch.no_grad():
                bn.weight.copy_(mod.weight)
                bn.bias.copy_(mod.bias)
                bn.running_mean.copy_(mod.running_mean)
                bn.running_var.copy_(mod.running_var)
            setattr(parent, child_name, bn)
    return module


def test_masked_stfa_zero_init_and_breathing(device):
    torch.manual_seed(0)
    base = _replace_syncbn(_stfa.STFA()).to(device).eval()
    masked = _replace_syncbn(_mask.MaskedSTFA(mask_mode='full')).to(device).eval()
    masked.load_state_dict(base.state_dict(), strict=False)

    x = torch.randn(4, 128, 16, 16, device=device)
    prior_small = {
        'd_xy': torch.zeros(2, 2, device=device),
        'P_xy': 0.05 * torch.eye(2, device=device).unsqueeze(0).expand(2, -1, -1),
        'theta': torch.zeros(2, device=device),
        'wlh': torch.tensor([[1.8, 4.2, 1.5], [1.8, 4.2, 1.5]], device=device),
    }
    prior_large = {
        **prior_small,
        'P_xy': 2.0 * torch.eye(2, device=device).unsqueeze(0).expand(2, -1, -1),
    }

    with torch.no_grad():
        y0 = base(x)
        y1 = masked(x, prior_info=prior_small)
        area_small = masked.get_diagnostics()['s0_mask_area_ratio']
        _ = masked(x, prior_info=prior_large)
        area_large = masked.get_diagnostics()['s0_mask_area_ratio']

    diff = (y0 - y1).abs().max().item()
    assert diff < 1e-6, f'Zero-init mismatch: {diff}'
    assert area_large > area_small + 0.05, f'Mask did not expand with P_bar: {area_small} vs {area_large}'
    print(
        f'[PASS] masked_stfa_zero_init (diff={diff:.2e}) & breathing mask '
        f'(area small={area_small:.3f} -> large={area_large:.3f})'
    )


def test_cov_simple_head_modes_and_angle_wrap(device):
    for cov_mode, loss_mode in (('full', 'whitened_rle'), ('diag', 'whitened_rle'), ('full', 'beta_nll')):
        torch.manual_seed(1)
        head = _replace_syncbn(_cov.CovSimpleHead(cov_mode=cov_mode, loss_mode=loss_mode)).to(device).train()
        feats = torch.randn(8, 512, device=device, requires_grad=True)
        # Include angles near +/-180 deg to verify smooth wrap_angle_rad
        gt = [
            torch.tensor([0.5, -0.3, 0.02, 179.0 if i % 2 == 0 else -179.0], device=device)
            for i in range(8)
        ]
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
            res = head(feats)
            losses = head.loss(res, {'box_label': gt})
            loss = losses['regression_loss']
        loss.backward()

        eigvals = torch.linalg.eigvalsh(res['R_xytheta'])
        assert (eigvals > 0).all(), f'Non-SPD R_xytheta for {cov_mode}'
        assert torch.isfinite(loss) and torch.isfinite(feats.grad).all()
        print(
            f'[PASS] cov_simple_head(cov={cov_mode}, loss={loss_mode}) | loss={loss.item():.4f} | '
            f'nll={head.last_diagnostics["nll_planar"]:.3f} | '
            f'aniso={head.last_diagnostics["obs_aniso_ratio"]:.2f}'
        )


def test_diff_kalman_gate_properties(device):
    kf = _kf.DiffKalmanGate(filter_mode='learned_kf').to(device)
    v_prev = torch.tensor([[1.0, 0.2, 0.05]], device=device)
    P_prev = 0.2 * torch.eye(3, device=device).unsqueeze(0)
    d_bar, P_bar = kf.predict_prior(v_prev, P_prev)

    R_obs = 0.1 * torch.eye(3, device=device).unsqueeze(0)
    y_normal = d_bar + torch.tensor([[0.1, -0.05, 0.01]], device=device)
    y_outlier = d_bar + torch.tensor([[6.0, -5.0, 0.8]], device=device)

    # 1. Normal update vs outlier Mahalanobis gating
    d_norm, P_norm = kf.update(d_bar, P_bar, y_normal, R_obs)
    tr_norm = kf.last_diagnostics['trace_K']
    d_out, P_out = kf.update(d_bar, P_bar, y_outlier, R_obs)
    tr_out = kf.last_diagnostics['trace_K']
    assert tr_out < tr_norm, f'Outlier gating did not reduce Kalman gain: {tr_out} vs {tr_norm}'
    assert (torch.linalg.eigvalsh(P_norm) > 0).all() and (torch.linalg.eigvalsh(P_out) > 0).all()

    # 2. Zero-echo coasting forces exact prior (K = 0)
    d_zero, P_zero = kf.update(
        d_bar, P_bar, y_outlier, R_obs, is_zero_echo=torch.tensor([True], device=device)
    )
    assert (d_zero - d_bar).abs().max().item() < 1e-6, 'Zero-echo did not coast on prior!'

    # 3. Differentiability through (raw_rho, raw_q, raw_alpha)
    loss = (d_out - d_bar).pow(2).sum() + P_out.diagonal(dim1=-2, dim2=-1).sum()
    loss.backward()
    for p_name, p in kf.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad for {p_name}'
    print(
        f'[PASS] diff_kalman_gate | tr(K) normal={tr_norm:.3f} -> outlier={tr_out:.3f} | '
        f'zero_echo=exact_prior | grads=finite'
    )


def test_e2e_voxelnet_masked_stfa_cov_head(device):
    pc_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]
    backbone = _replace_syncbn(
        _vox.VoxelNet(pc_range, [0.075, 0.075, 0.15], [21, 128, 128], use_dense_fallback=True)
    ).to(device).train()
    fuser = _replace_syncbn(_mask.MaskedSTFA(pc_range, mask_mode='full')).to(device).train()
    head = _replace_syncbn(_cov.CovSimpleHead(cov_mode='full')).to(device).train()

    prev_pts = [
        torch.empty(100, 3, device=device).uniform_(-4.0, 4.0) * torch.tensor([1.0, 1.0, 0.3], device=device)
        for _ in range(4)
    ]
    this_pts = [
        torch.empty(90, 3, device=device).uniform_(-4.0, 4.0) * torch.tensor([1.0, 1.0, 0.3], device=device)
        for _ in range(4)
    ]
    prior = {
        'd_xy': torch.randn(4, 2, device=device) * 0.3,
        'P_xy': 0.25 * torch.eye(2, device=device).unsqueeze(0).expand(4, -1, -1),
        'theta': torch.zeros(4, device=device),
        'wlh': torch.tensor([[1.8, 4.2, 1.5]] * 4, device=device),
        'drop_mask': torch.tensor([False, True, False, False], device=device),
    }
    gt = [torch.tensor([0.4, -0.2, 0.01, 2.5], device=device) for _ in range(4)]

    with torch.amp.autocast(device_type=device.type, enabled=(device.type == 'cuda')):
        feats = backbone(prev_pts + this_pts)
        cat = fuser(feats, prior_info=prior)
        res = head(cat)
        loss = head.loss(res, {'box_label': gt})['regression_loss']
    loss.backward()
    assert torch.isfinite(loss), f'Non-finite E2E loss: {loss}'
    print(f'[PASS] e2e_voxelnet_masked_stfa_cov_head (loss={loss.item():.4f})')


if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running Gaussian-Loop (Proposal 3+4) tests on {dev} (PyTorch {torch.__version__})')
    test_masked_stfa_zero_init_and_breathing(dev)
    test_cov_simple_head_modes_and_angle_wrap(dev)
    test_diff_kalman_gate_properties(dev)
    test_e2e_voxelnet_masked_stfa_cov_head(dev)
    print('\nAll Gaussian-Loop tests passed!')
