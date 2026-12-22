import importlib.util
import sys
import os
import types
import math
import numpy as np
import torch

# Allow running tests even in minimal environments without mmengine/nuscenes/mmdet3d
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


def _load_module_direct(full_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(full_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load STFA and GaussianSTFA without triggering VoxelNet/mmdet3d/nuscenes imports
if 'models' not in sys.modules:
    pkg = types.ModuleType('models')
    pkg.__path__ = [os.path.join(REPO_ROOT, 'models')]
    sys.modules['models'] = pkg

_stfa_mod = _load_module_direct('models.STFA', os.path.join(REPO_ROOT, 'models', 'STFA.py'))
_gstfa_mod = _load_module_direct(
    'models.gaussian_stfa', os.path.join(REPO_ROOT, 'models', 'gaussian_stfa.py')
)
STFA = _stfa_mod.STFA
GaussianSTFA = _gstfa_mod.GaussianSTFA
SpatialLocalMatcher = _gstfa_mod.SpatialLocalMatcher


def _replace_syncbn_for_test(module: torch.nn.Module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.SyncBatchNorm):
            bn = torch.nn.BatchNorm2d(
                child.num_features, eps=child.eps, momentum=child.momentum
            )
            with torch.no_grad():
                bn.weight.copy_(child.weight)
                bn.bias.copy_(child.bias)
                bn.running_mean.copy_(child.running_mean)
                bn.running_var.copy_(child.running_var)
            setattr(module, name, bn)
        else:
            _replace_syncbn_for_test(child)
    return module


def test_zero_init_matches_baseline_stfa(device):
    torch.manual_seed(0)
    stfa = _replace_syncbn_for_test(STFA()).to(device).eval()
    gstfa = _replace_syncbn_for_test(
        GaussianSTFA(mode='gaussian', point_cloud_range=[-4.8, -4.8, -1.5, 4.8, 4.8, 1.5])
    ).to(device).eval()

    # Copy shared backbone weights from STFA into GaussianSTFA
    gstfa.load_state_dict(stfa.state_dict(), strict=False)

    x = torch.randn(4, 128, 16, 16, device=device)  # B=2 -> stacked 2*B=4
    with torch.no_grad():
        y_base = stfa(x)
        y_gauss = gstfa(x)

    max_diff = (y_base - y_gauss).abs().max().item()
    assert y_gauss.shape == (2, 512), f'Unexpected output shape: {y_gauss.shape}'
    assert max_diff < 1e-5, f'Zero-init mismatch vs STFA: max_diff={max_diff}'
    print(f'[PASS] zero_init_matches_baseline_stfa (max_diff={max_diff:.2e})')


def test_all_modes_forward_backward_and_amp(device):
    for mode in SpatialLocalMatcher.VALID_MODES:
        torch.manual_seed(1)
        m = _replace_syncbn_for_test(GaussianSTFA(mode=mode)).to(device).train()
        # Perturb final residual conv slightly so gradients flow into matcher params
        for matcher in (m.matcher0, m.matcher1, m.matcher2):
            torch.nn.init.normal_(matcher.res_proj[-1].weight, std=0.05)

        x = torch.randn(4, 128, 16, 16, device=device, requires_grad=True)
        use_amp = device.type == 'cuda'
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            y = m(x)
            loss = y.pow(2).mean()
        loss.backward()

        assert torch.isfinite(loss), f'Non-finite loss for mode={mode}'
        assert x.grad is not None and torch.isfinite(x.grad).all(), f'Bad input grad for {mode}'
        for idx, matcher in enumerate((m.matcher0, m.matcher1, m.matcher2)):
            g_res = matcher.res_proj[-1].weight.grad
            assert g_res is not None and g_res.abs().sum().item() > 0, (
                f'Zero grad in matcher{idx}.res_proj for mode={mode}'
            )
            g_q = matcher.q_proj.weight.grad
            assert g_q is not None and g_q.abs().sum().item() > 0, (
                f'Zero grad in matcher{idx}.q_proj for mode={mode}'
            )

        diag = m.get_diagnostics()
        for s in (0, 1, 2):
            assert f's{s}_no_match_rate' in diag
            assert 0.0 <= diag[f's{s}_no_match_rate'] <= 1.0
            assert 0.0 <= diag[f's{s}_axis_sat_high'] <= 1.0
            assert diag[f's{s}_anisotropy_ratio'] >= 1.0 - 1e-5
        print(
            f'[PASS] mode={mode:12s} | loss={loss.item():.4f} | '
            f's0_no_match={diag["s0_no_match_rate"]:.3f} | '
            f's0_aniso={diag["s0_anisotropy_ratio"]:.2f}'
        )


def test_direction_interventions_have_effect(device):
    torch.manual_seed(2)
    m = _replace_syncbn_for_test(GaussianSTFA(mode='gaussian')).to(device).eval()
    for matcher in (m.matcher0, m.matcher1, m.matcher2):
        torch.nn.init.normal_(matcher.param_head.weight, std=1.0)
        torch.nn.init.normal_(matcher.param_head.bias, std=1.0)
        torch.nn.init.normal_(matcher.res_proj[-1].weight, std=0.2)

    x = torch.randn(4, 128, 16, 16, device=device)
    outputs = {}
    for iv in SpatialLocalMatcher.VALID_INTERVENTIONS:
        torch.manual_seed(42)
        m.set_intervention(iv)
        with torch.no_grad():
            outputs[iv] = m(x)

    for iv in ('iso_area', 'rot90', 'shuffle_angle'):
        diff = (outputs['none'] - outputs[iv]).abs().max().item()
        assert diff > 1e-4, f'Intervention {iv} produced no change (diff={diff})'
        print(f'[PASS] intervention={iv:13s} changed output (max_diff={diff:.4e})')


def test_relative_box_label_inverse():
    try:
        from datasets.data_classes import Box
        from datasets import points_utils
        from datasets.sampler import _relative_box_label
        from pyquaternion import Quaternion
    except ImportError as e:
        print(f'[SKIP] test_relative_box_label_inverse (optional dep missing: {e})')
        return

    rng = np.random.default_rng(7)
    for _ in range(20):
        center = rng.uniform(-10, 10, size=3)
        wlh = rng.uniform(1.5, 4.5, size=3)
        yaw = rng.uniform(-math.pi, math.pi)
        ref_box = Box(center, wlh, Quaternion(axis=[0, 0, 1], radians=yaw))
        offset = [
            float(rng.uniform(-2.0, 2.0)),
            float(rng.uniform(-2.0, 2.0)),
            float(rng.uniform(-0.5, 0.5)),
            float(rng.uniform(-30.0, 30.0)),
        ]
        target_box = points_utils.getOffsetBB(
            ref_box, offset, degrees=True, use_z=True, limit_box=False
        )
        recovered = _relative_box_label(ref_box, target_box)
        err = np.abs(recovered - np.array(offset, dtype=np.float32)).max()
        assert err < 1e-4, f'Offset recovery error: {err}, expected {offset}, got {recovered}'
    print('[PASS] test_relative_box_label_inverse (max_err < 1e-4)')


if __name__ == '__main__':
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running Gaussian-STFA unit tests on {dev} (PyTorch {torch.__version__})')
    test_zero_init_matches_baseline_stfa(dev)
    test_all_modes_forward_backward_and_amp(dev)
    test_direction_interventions_have_effect(dev)
    test_relative_box_label_inverse()
    print('\nAll Gaussian-STFA unit tests passed!')
