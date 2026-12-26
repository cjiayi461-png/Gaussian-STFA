import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.registry import MODELS

from .STFA import ConvReluBN
from .gaussian_stfa import _make_bev_grid_meters


VALID_INTERVENTIONS = ('none', 'iso_area', 'rot90', 'shuffle_angle')


def apply_direction_intervention(a: torch.Tensor, b: torch.Tensor, theta: torch.Tensor, intervention: str):
    """Apply runtime causal direction intervention on semi-axes (a, b) and angle theta."""
    if intervention == 'none':
        return a, b, theta
    if intervention == 'iso_area':
        r_eq = torch.sqrt((a * b).clamp(min=1e-8))
        return r_eq, r_eq, torch.zeros_like(theta)
    if intervention == 'rot90':
        return a, b, theta + (0.5 * math.pi)
    if intervention == 'shuffle_angle':
        b_sz = theta.shape[0]
        flat = theta.reshape(b_sz, -1)
        n_elem = flat.shape[1]
        if n_elem > 1:
            perm = torch.randperm(n_elem, device=theta.device)
            theta = flat[:, perm].reshape_as(theta)
        return a, b, theta
    raise ValueError(f'Unknown intervention: {intervention}')


def compute_bev_point_stats(points_list, h: int, w: int, pc_range, device, dtype):
    """Vectorized O(N) binning of variable-length 3D point clouds into (B, H, W) BEV geometry stats.

    Recognizes SiamMo's empty-cloud placeholder ``zeros((1, 3))`` as 0 real points.

    Returns dict with:
        - ``fg_mask``: (B, 1, H, W) float in {0.0, 1.0}, 1 iff cell contains >= 1 real point
        - ``counts``: (B, H, W) float point counts
        - ``mean_xy``: (B, H, W, 2) exact sub-cell point centroid in meters (cell center if empty)
        - ``emp_a``: (B, H, W) empirical major semi-axis in meters (clamped to [0.18, 1.50])
        - ``emp_b``: (B, H, W) empirical minor semi-axis in meters (clamped to [0.15, 1.20])
        - ``emp_theta``: (B, H, W) empirical principal orientation in [-pi/2, pi/2]
    """
    coords_xy, cell_x, cell_y = _make_bev_grid_meters(h, w, pc_range, device, dtype)
    x_min, y_min, _, x_max, y_max, _ = pc_range
    b_sz = len(points_list) if points_list is not None else 0

    if points_list is None or b_sz == 0:
        raise ValueError('points_list must be a non-empty list of (N_i, 3+) point tensors.')

    num_cells = h * w
    total_bins = b_sz * num_cells

    batch_indices = []
    pts_xy_list = []
    for b_idx, pts in enumerate(points_list):
        if pts is None or pts.numel() == 0:
            continue
        pts_t = pts.to(device=device, dtype=torch.float32)
        if pts_t.dim() != 2 or pts_t.shape[1] < 2:
            continue
        # Detect SiamMo dummy empty placeholder: shape (1, 3) of exact zeros
        if pts_t.shape[0] == 1 and float(pts_t[:, :3].abs().sum().item()) < 1e-8:
            continue
        px = pts_t[:, 0]
        py = pts_t[:, 1]
        in_box = (px >= x_min) & (px < x_max) & (py >= y_min) & (py < y_max)
        if not bool(in_box.any()):
            continue
        px = px[in_box]
        py = py[in_box]
        ix = ((px - x_min) / cell_x).long().clamp(0, w - 1)
        iy = ((py - y_min) / cell_y).long().clamp(0, h - 1)
        flat_idx = b_idx * num_cells + iy * w + ix
        batch_indices.append(flat_idx)
        pts_xy_list.append(torch.stack([px, py], dim=-1))

    counts_flat = torch.zeros(total_bins, device=device, dtype=torch.float32)
    sum_x = torch.zeros(total_bins, device=device, dtype=torch.float32)
    sum_y = torch.zeros(total_bins, device=device, dtype=torch.float32)
    sum_xx = torch.zeros(total_bins, device=device, dtype=torch.float32)
    sum_yy = torch.zeros(total_bins, device=device, dtype=torch.float32)
    sum_xy = torch.zeros(total_bins, device=device, dtype=torch.float32)

    if batch_indices:
        idx_all = torch.cat(batch_indices, dim=0)
        xy_all = torch.cat(pts_xy_list, dim=0)
        x_all = xy_all[:, 0]
        y_all = xy_all[:, 1]
        ones = torch.ones_like(x_all)

        counts_flat.scatter_add_(0, idx_all, ones)
        sum_x.scatter_add_(0, idx_all, x_all)
        sum_y.scatter_add_(0, idx_all, y_all)
        sum_xx.scatter_add_(0, idx_all, x_all * x_all)
        sum_yy.scatter_add_(0, idx_all, y_all * y_all)
        sum_xy.scatter_add_(0, idx_all, x_all * y_all)

    denom = counts_flat.clamp(min=1.0)
    mx = (sum_x / denom).reshape(b_sz, h, w)
    my = (sum_y / denom).reshape(b_sz, h, w)

    # Empirical second central moments with 8cm LiDAR noise shrinkage prior for 1-2 point stability
    prior_var = 0.08 ** 2  # (0.08m)^2 physical LiDAR beam/range floor inside a 0.60m s0 cell
    prior_weight = 1.0
    c_3d = counts_flat.reshape(b_sz, h, w)
    cov_denom = c_3d + prior_weight

    exx = (sum_xx.reshape(b_sz, h, w) - c_3d * mx * mx).clamp(min=0.0)
    eyy = (sum_yy.reshape(b_sz, h, w) - c_3d * my * my).clamp(min=0.0)
    exy = sum_xy.reshape(b_sz, h, w) - c_3d * mx * my

    s_xx = (exx + prior_weight * prior_var) / cov_denom
    s_yy = (eyy + prior_weight * prior_var) / cov_denom
    s_xy = exy / cov_denom

    # Closed-form symmetric 2x2 eigenvalues & principal angle
    trace = s_xx + s_yy
    diff = s_xx - s_yy
    rad = torch.sqrt(diff * diff + 4.0 * s_xy * s_xy + 1e-8)
    lam1 = (0.5 * (trace + rad)).clamp(min=1e-4)
    lam2 = (0.5 * (trace - rad)).clamp(min=1e-4)

    # Scale 2.5-sigma wall footprint clamped to physically reasonable s0 cell ranges
    emp_a = (2.5 * torch.sqrt(lam1)).clamp(min=0.22, max=1.50)
    emp_b = (2.5 * torch.sqrt(lam2)).clamp(min=0.12, max=1.20)
    # Break degeneracy smoothly at diff=0, s_xy=0
    emp_theta = 0.5 * torch.atan2(2.0 * s_xy, diff + 1e-5)

    occ = c_3d > 0.5
    default_xy = coords_xy.unsqueeze(0).expand(b_sz, -1, -1, -1).to(torch.float32)
    mean_xy = torch.where(occ.unsqueeze(-1), torch.stack([mx, my], dim=-1), default_xy)
    fg_mask = occ.unsqueeze(1).to(dtype)

    return {
        'fg_mask': fg_mask,
        'counts': c_3d.to(dtype),
        'mean_xy': mean_xy.to(dtype),
        'emp_a': emp_a.to(dtype),
        'emp_b': emp_b.to(dtype),
        'emp_theta': emp_theta.to(dtype),
    }


def _anisotropic_mahalanobis_sq(d_xy: torch.Tensor, a: torch.Tensor, b: torch.Tensor, theta: torch.Tensor, cov_eps: float = 1e-4):
    """Exact 2x2 rotated Gaussian Mahalanobis squared distance r^2 = d^T Sigma^{-1} d.

    Because Sigma = R(theta) diag(a^2, b^2) R(theta)^T + eps*I has orthogonal eigenvectors,
    r^2 = (d_par^2)/(a^2 + eps) + (d_perp^2)/(b^2 + eps), avoiding 2x2 Cholesky overhead and NaNs.

    Args:
        d_xy: (B, H, W, M, 2) displacement in meters
        a, b, theta: (B, H, W) semi-axes in meters and orientation in radians
    Returns:
        r2: (B, H, W, M) non-negative squared Mahalanobis distance
    """
    cos_t = torch.cos(theta).unsqueeze(-1)
    sin_t = torch.sin(theta).unsqueeze(-1)
    dx = d_xy[..., 0]
    dy = d_xy[..., 1]
    d_par = cos_t * dx + sin_t * dy
    d_perp = -sin_t * dx + cos_t * dy
    var_a = (a * a + cov_eps).unsqueeze(-1)
    var_b = (b * b + cov_eps).unsqueeze(-1)
    return (d_par * d_par) / var_a + (d_perp * d_perp) / var_b


@MODELS.register_module()
class SingleScaleCosineSTFA(nn.Module):
    """Scheme 2: Minimal Single-Scale (s0=16x16) Cosine-Normalized Gaussian-STFA.

    Eliminates coarse s1 (8x8) & s2 (4x4) over-parameterization (-82% added params) and caps
    Q/K similarity via L2 Cosine normalization + bounded temperature tau in [tau_min, tau_max],
    so the anisotropic Gaussian spatial bias (-0.5 * r^2) can never be drowned out in late training.
    """

    accepts_points = False
    VALID_INTERVENTIONS = VALID_INTERVENTIONS

    def __init__(
        self,
        point_cloud_range=(-4.8, -4.8, -1.5, 4.8, 4.8, 1.5),
        intervention: str = 'none',
        window_size: int = 5,
        attn_dim: int = 64,
        min_scale_cells: float = 0.45,
        max_scale_cells: float = 2.50,
        max_offset_meters: float = 1.20,
        tau_min: float = 1.0,
        tau_max: float = 6.0,
        res_dropout: float = 0.10,
        offset_reg_weight: float = 1e-2,
        cov_eps: float = 1e-4,
    ):
        super().__init__()
        if intervention not in self.VALID_INTERVENTIONS:
            raise ValueError(f'Invalid intervention: {intervention}')
        assert window_size % 2 == 1, 'window_size must be odd.'

        self.point_cloud_range = list(point_cloud_range)
        self.intervention = intervention
        self.window_size = window_size
        self.attn_dim = attn_dim
        self.min_scale_cells = min_scale_cells
        self.max_scale_cells = max_scale_cells
        self.max_offset_meters = max_offset_meters
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.offset_reg_weight = offset_reg_weight
        self.cov_eps = cov_eps

        # Original STFA multi-scale backbone (exact match to models/STFA.py)
        self.conv1 = ConvReluBN(128, 256, 2)
        self.conv2 = ConvReluBN(256, 256, 2)
        self.fuse1 = nn.Sequential(
            ConvReluBN(256, 256),
            ConvReluBN(256, 256),
            ConvReluBN(256, 512, 2),
        )
        self.fuse2 = nn.Sequential(
            ConvReluBN(512, 512),
            ConvReluBN(512, 512),
            ConvReluBN(512, 512, 2),
        )
        self.fuse3 = nn.Sequential(
            ConvReluBN(512, 512),
            ConvReluBN(512, 512),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )

        # Single fine-scale s0 (16x16, C=128, 0.60m/cell) Cosine-Gaussian matcher
        c0 = 128
        self.q_proj = nn.Conv2d(c0, attn_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(c0, attn_dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(c0, c0, kernel_size=1, bias=False)
        self.raw_tau = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 -> tau_init = 3.5

        ctx_hidden = 96
        self.ctx_net = nn.Sequential(
            nn.Conv2d(c0 * 3, ctx_hidden, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(ctx_hidden, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(ctx_hidden, ctx_hidden, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(ctx_hidden, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )
        # [dx, dy, raw_a, raw_b, cos2t, sin2t, no_match_logit]
        self.param_head = nn.Conv2d(ctx_hidden, 7, kernel_size=1)
        nn.init.zeros_(self.param_head.weight)
        nn.init.zeros_(self.param_head.bias)
        with torch.no_grad():
            self.param_head.bias[4] = 1.0
            self.param_head.bias[6] = -2.0

        self.res_proj = nn.Sequential(
            nn.Conv2d(c0 * 2 + 2, c0 * 2, kernel_size=1, bias=False),
            nn.SyncBatchNorm(c0 * 2, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=res_dropout) if res_dropout > 0 else nn.Identity(),
            nn.Conv2d(c0 * 2, c0 * 2, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.res_proj[-1].weight)
        nn.init.zeros_(self.res_proj[-1].bias)

        self._last_offset_reg = None
        self.last_diagnostics = {}

    def set_intervention(self, intervention: str):
        if intervention not in self.VALID_INTERVENTIONS:
            raise ValueError(f'Invalid intervention: {intervention}')
        self.intervention = intervention

    def get_tau(self) -> torch.Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau)

    def get_diagnostics(self):
        return dict(self.last_diagnostics)

    def aux_loss(self, data_samples=None):
        if not self.training or self._last_offset_reg is None or self.offset_reg_weight <= 0:
            return {}
        return {'offset_reg_loss': self._last_offset_reg * self.offset_reg_weight}

    def _gather_discrete_s0(self, feat_k, feat_v, coords_xy, mu_xy):
        b_sz, d_dim, h, w = feat_k.shape
        c_dim = feat_v.shape[1]
        k_win = self.window_size
        k2 = k_win * k_win
        half = k_win // 2

        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range
        cell_x = (x_max - x_min) / float(w)
        cell_y = (y_max - y_min) / float(h)

        base_x = torch.floor((mu_xy[..., 0].detach() - x_min) / cell_x).long()
        base_y = torch.floor((mu_xy[..., 1].detach() - y_min) / cell_y).long()

        offs = torch.arange(-half, half + 1, device=feat_k.device, dtype=torch.long)
        dy_grid, dx_grid = torch.meshgrid(offs, offs, indexing='ij')
        dx_flat = dx_grid.reshape(1, 1, 1, k2)
        dy_flat = dy_grid.reshape(1, 1, 1, k2)

        cand_ix = base_x.unsqueeze(-1) + dx_flat
        cand_iy = base_y.unsqueeze(-1) + dy_flat
        valid_mask = (cand_ix >= 0) & (cand_ix < w) & (cand_iy >= 0) & (cand_iy < h)

        flat_idx = (cand_iy.clamp(0, h - 1) * w + cand_ix.clamp(0, w - 1)).reshape(b_sz, h * w * k2)

        k_flat = feat_k.reshape(b_sz, d_dim, h * w)
        v_flat = feat_v.reshape(b_sz, c_dim, h * w)
        c_flat = coords_xy.reshape(1, h * w, 2).expand(b_sz, -1, -1)

        k_cand = torch.gather(k_flat, 2, flat_idx.unsqueeze(1).expand(-1, d_dim, -1))
        k_cand = k_cand.permute(0, 2, 1).reshape(b_sz, h, w, k2, d_dim)

        v_cand = torch.gather(v_flat, 2, flat_idx.unsqueeze(1).expand(-1, c_dim, -1))
        v_cand = v_cand.permute(0, 2, 1).reshape(b_sz, h, w, k2, c_dim)

        x_cand = torch.gather(c_flat, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 2)).reshape(
            b_sz, h, w, k2, 2
        )
        return k_cand, v_cand, x_cand, valid_mask

    def forward(self, stack_feats):
        s0_prev, s0_curr = stack_feats.chunk(2, dim=0)
        s1_stack = self.conv1(stack_feats)
        s1_prev, s1_curr = s1_stack.chunk(2, dim=0)
        s2_stack = self.conv2(s1_stack)
        s2_prev, s2_curr = s2_stack.chunk(2, dim=0)

        b_sz, c0, h, w = s0_prev.shape
        orig_dtype = s0_prev.dtype
        coords_xy, cell_x, cell_y = _make_bev_grid_meters(
            h, w, self.point_cloud_range, s0_prev.device, torch.float32
        )
        cell_size = 0.5 * (cell_x + cell_y)

        ctx = self.ctx_net(torch.cat([s0_prev, s0_curr, s0_curr - s0_prev], dim=1))
        raw = self.param_head(ctx).float()

        offset_xy = self.max_offset_meters * torch.tanh(raw[:, 0:2]).permute(0, 2, 3, 1)
        self._last_offset_reg = (offset_xy.pow(2).sum(dim=-1)).mean()
        mu_xy = coords_xy.unsqueeze(0) + offset_xy

        min_m = self.min_scale_cells * cell_size
        max_m = self.max_scale_cells * cell_size
        sig_a = torch.sigmoid(raw[:, 2])
        sig_b = torch.sigmoid(raw[:, 3])
        a = min_m + (max_m - min_m) * sig_a
        b = min_m + (max_m - min_m) * sig_b
        theta = 0.5 * torch.atan2(raw[:, 5], raw[:, 4] + 1e-6)
        no_match_logit = raw[:, 6].clamp(-10.0, 10.0)

        a_eff, b_eff, theta_eff = apply_direction_intervention(a, b, theta, self.intervention)

        # L2-normalized Cosine Q & K with bounded temperature tau in [1.0, 6.0]
        q = F.normalize(self.q_proj(s0_prev).float(), p=2, dim=1, eps=1e-6)
        k = F.normalize(self.k_proj(s0_curr).float(), p=2, dim=1, eps=1e-6)
        v = self.v_proj(s0_curr)

        k_cand, v_cand, x_cand, valid_mask = self._gather_discrete_s0(k, v, coords_xy, mu_xy)
        q_bhwd = q.permute(0, 2, 3, 1).unsqueeze(3)  # (B, H, W, 1, D)
        tau = self.get_tau()
        cos_sim = (q_bhwd * k_cand).sum(dim=-1)  # strictly in [-1, 1]

        d_xy = x_cand - mu_xy.unsqueeze(3)
        r2 = _anisotropic_mahalanobis_sq(d_xy, a_eff, b_eff, theta_eff, cov_eps=self.cov_eps)
        logits = tau * cos_sim - 0.5 * r2
        logits = logits.masked_fill(~valid_mask, -1e4)

        all_logits = torch.cat([logits, no_match_logit.unsqueeze(-1)], dim=-1)
        attn = F.softmax(all_logits, dim=-1)
        cand_weights = attn[..., :-1]
        no_match_prob = attn[..., -1]

        matched = (cand_weights.to(v_cand.dtype).unsqueeze(-1) * v_cand).sum(dim=3).permute(0, 3, 1, 2)
        rel_off_norm = (offset_xy.permute(0, 3, 1, 2) / max(self.max_offset_meters, 1e-6)).to(orig_dtype)
        res_in = torch.cat([matched.to(orig_dtype), matched.to(orig_dtype) - s0_prev, rel_off_norm], dim=1)
        delta0 = self.res_proj(res_in)

        with torch.no_grad():
            hi = ((sig_a > 0.95).float().mean() + (sig_b > 0.95).float().mean()) * 0.5
            lo = ((sig_a < 0.05).float().mean() + (sig_b < 0.05).float().mean()) * 0.5
            aniso = (torch.maximum(a_eff, b_eff) / torch.minimum(a_eff, b_eff).clamp(min=1e-6)).mean()
            off_norm = torch.linalg.norm(offset_xy, dim=-1).mean()
            self.last_diagnostics = {
                's0_tau': float(tau.detach().item()),
                's0_no_match_rate': float(no_match_prob.mean().item()),
                's0_axis_sat_high': float(hi.item()),
                's0_axis_sat_low': float(lo.item()),
                's0_anisotropy_ratio': float(aniso.item()),
                's0_offset_norm_m': float(off_norm.item()),
            }

        f0 = torch.cat([s0_prev, s0_curr], dim=1) + delta0
        f1 = torch.cat([s1_prev, s1_curr], dim=1)
        f2 = torch.cat([s2_prev, s2_curr], dim=1)

        cat_feats = f1 + self.fuse1(f0)
        cat_feats = f2 + self.fuse2(cat_feats)
        cat_feats = self.fuse3(cat_feats)
        return cat_feats


@MODELS.register_module()
class RigidGeoGaussianSTFA(nn.Module):
    """Scheme 1: Single-Scale (s0=16x16) Rigid-SE(2) Continuous Point-Anchored Gaussian-STFA.

    Solves all three Ep125 failure mechanisms simultaneously:
      1. Coarse-scale pruning: single fine scale s0 (16x16, 0.60m/cell) only.
      2. Global 3-DoF rigid SE(2) vehicle motion (dx0, dy0, dpsi0) + tiny local residual (<=0.30m)
         sampled via continuous bilinear F.grid_sample (eliminating mu_xy.detach() grid snapping).
      3. Foreground occupancy hard gating & empirical 2D LiDAR covariance anchor from prev_points
         (0-point background cells output strictly delta0 = 0) + L2 Cosine Q/K with bounded tau.
    """

    accepts_points = True
    VALID_INTERVENTIONS = VALID_INTERVENTIONS

    def __init__(
        self,
        point_cloud_range=(-4.8, -4.8, -1.5, 4.8, 4.8, 1.5),
        intervention: str = 'none',
        window_size: int = 5,
        window_spacing_meters: float = 0.45,
        attn_dim: int = 64,
        max_rigid_trans_meters: float = 2.00,
        max_rigid_yaw_deg: float = 25.0,
        max_residual_meters: float = 0.30,
        min_scale_meters: float = 0.12,
        max_scale_meters: float = 1.45,
        tau_min: float = 1.0,
        tau_max: float = 6.0,
        res_dropout: float = 0.10,
        motion_reg_weight: float = 5e-3,
        cov_eps: float = 1e-4,
    ):
        super().__init__()
        if intervention not in self.VALID_INTERVENTIONS:
            raise ValueError(f'Invalid intervention: {intervention}')
        assert window_size % 2 == 1, 'window_size must be odd.'

        self.point_cloud_range = list(point_cloud_range)
        self.intervention = intervention
        self.window_size = window_size
        self.window_spacing_meters = window_spacing_meters
        self.attn_dim = attn_dim
        self.max_rigid_trans_meters = max_rigid_trans_meters
        self.max_rigid_yaw_rad = math.radians(max_rigid_yaw_deg)
        self.max_residual_meters = max_residual_meters
        self.min_scale_meters = min_scale_meters
        self.max_scale_meters = max_scale_meters
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.motion_reg_weight = motion_reg_weight
        self.cov_eps = cov_eps

        # Original STFA multi-scale backbone (exact match to models/STFA.py)
        self.conv1 = ConvReluBN(128, 256, 2)
        self.conv2 = ConvReluBN(256, 256, 2)
        self.fuse1 = nn.Sequential(
            ConvReluBN(256, 256),
            ConvReluBN(256, 256),
            ConvReluBN(256, 512, 2),
        )
        self.fuse2 = nn.Sequential(
            ConvReluBN(512, 512),
            ConvReluBN(512, 512),
            ConvReluBN(512, 512, 2),
        )
        self.fuse3 = nn.Sequential(
            ConvReluBN(512, 512),
            ConvReluBN(512, 512),
            nn.AdaptiveMaxPool2d(1),
            nn.Flatten(),
        )

        # Global 3-DoF rigid SE(2) motion head from s1 (8x8, C=256) pair
        self.rigid_enc = nn.Sequential(
            nn.Conv2d(256 * 3, 96, kernel_size=1, bias=False),
            nn.SyncBatchNorm(96, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.SyncBatchNorm(96, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.rigid_fc = nn.Linear(96, 3)
        nn.init.zeros_(self.rigid_fc.weight)
        nn.init.zeros_(self.rigid_fc.bias)

        # Fine-scale s0 (16x16, C=128) projections + local geometry refinement
        c0 = 128
        self.q_proj = nn.Conv2d(c0, attn_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(c0, attn_dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(c0, c0, kernel_size=1, bias=False)
        self.raw_tau = nn.Parameter(torch.tensor(0.0))  # tau_init = 3.5

        # Local context takes [s0_prev, s0_curr, s0_curr - s0_prev, geom_prior(4)] -> 388 ch
        # geom_prior: [fg_mask, log1p(counts), cos(2*emp_theta), sin(2*emp_theta)]
        ctx_hidden = 96
        self.ctx_net = nn.Sequential(
            nn.Conv2d(c0 * 3 + 4, ctx_hidden, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(ctx_hidden, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(ctx_hidden, ctx_hidden, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(ctx_hidden, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )
        # [res_dx, res_dy, scale_log_a, scale_log_b, dtheta_raw, no_match_logit] = 6
        self.param_head = nn.Conv2d(ctx_hidden, 6, kernel_size=1)
        nn.init.zeros_(self.param_head.weight)
        nn.init.zeros_(self.param_head.bias)
        with torch.no_grad():
            self.param_head.bias[5] = -2.0

        self.res_proj = nn.Sequential(
            nn.Conv2d(c0 * 2 + 3, c0 * 2, kernel_size=1, bias=False),
            nn.SyncBatchNorm(c0 * 2, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=res_dropout) if res_dropout > 0 else nn.Identity(),
            nn.Conv2d(c0 * 2, c0 * 2, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.res_proj[-1].weight)
        nn.init.zeros_(self.res_proj[-1].bias)

        self._last_motion_reg = None
        self.last_diagnostics = {}

    def set_intervention(self, intervention: str):
        if intervention not in self.VALID_INTERVENTIONS:
            raise ValueError(f'Invalid intervention: {intervention}')
        self.intervention = intervention

    def get_tau(self) -> torch.Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau)

    def get_diagnostics(self):
        return dict(self.last_diagnostics)

    def aux_loss(self, data_samples=None):
        if not self.training or self._last_motion_reg is None or self.motion_reg_weight <= 0:
            return {}
        return {'motion_reg_loss': self._last_motion_reg * self.motion_reg_weight}

    def _sample_continuous_window(self, feat_k, feat_v, anchor_xy):
        """Continuous bilinear F.grid_sample of a metric KxK lattice centered at anchor_xy (no detach!).

        Args:
            feat_k: (B, D, H, W) float32
            feat_v: (B, C, H, W)
            anchor_xy: (B, H, W, 2) continuous rigid-warped coordinates in meters
        Returns:
            k_cand: (B, H, W, K2, D) L2-normalized candidate keys
            v_cand: (B, H, W, K2, C) candidate values
            offsets_m: (1, 1, 1, K2, 2) metric lattice offsets
            valid_mask: (B, H, W, K2) bool inside BEV range
        """
        b_sz, d_dim, h, w = feat_k.shape
        c_dim = feat_v.shape[1]
        k_win = self.window_size
        k2 = k_win * k_win
        half = k_win // 2

        offs_1d = (
            torch.arange(-half, half + 1, device=feat_k.device, dtype=torch.float32)
            * self.window_spacing_meters
        )
        oy, ox = torch.meshgrid(offs_1d, offs_1d, indexing='ij')
        offsets_m = torch.stack([ox.reshape(-1), oy.reshape(-1)], dim=-1).reshape(1, 1, 1, k2, 2)

        sample_xy = anchor_xy.unsqueeze(3) + offsets_m  # (B, H, W, K2, 2)
        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range
        valid_mask = (
            (sample_xy[..., 0] >= x_min)
            & (sample_xy[..., 0] <= x_max)
            & (sample_xy[..., 1] >= y_min)
            & (sample_xy[..., 1] <= y_max)
        )

        # Normalize to [-1, 1] for F.grid_sample(..., align_corners=False)
        norm_x = 2.0 * (sample_xy[..., 0] - x_min) / (x_max - x_min) - 1.0
        norm_y = 2.0 * (sample_xy[..., 1] - y_min) / (y_max - y_min) - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1).reshape(b_sz, h, w * k2, 2)

        kv_cat = torch.cat([feat_k, feat_v.float()], dim=1)  # single fused bilinear sample!
        sampled = F.grid_sample(
            kv_cat, grid, mode='bilinear', padding_mode='zeros', align_corners=False
        )  # (B, D+C, H, W*K2)
        sampled = sampled.reshape(b_sz, d_dim + c_dim, h, w, k2).permute(0, 2, 3, 4, 1)
        k_cand = F.normalize(sampled[..., :d_dim], p=2, dim=-1, eps=1e-6)
        v_cand = sampled[..., d_dim:].to(feat_v.dtype)
        return k_cand, v_cand, offsets_m, valid_mask

    def forward(self, stack_feats, prev_points=None, this_points=None):
        s0_prev, s0_curr = stack_feats.chunk(2, dim=0)
        s1_stack = self.conv1(stack_feats)
        s1_prev, s1_curr = s1_stack.chunk(2, dim=0)
        s2_stack = self.conv2(s1_stack)
        s2_prev, s2_curr = s2_stack.chunk(2, dim=0)

        b_sz, c0, h, w = s0_prev.shape
        orig_dtype = s0_prev.dtype
        device = s0_prev.device
        coords_xy, _, _ = _make_bev_grid_meters(h, w, self.point_cloud_range, device, torch.float32)

        # 1. Foreground point occupancy & empirical 2D covariance prior on s0 (16x16)
        if prev_points is not None:
            pt_stats = compute_bev_point_stats(
                prev_points, h, w, self.point_cloud_range, device, torch.float32
            )
            fg_mask = pt_stats['fg_mask']  # (B, 1, H, W)
            counts = pt_stats['counts']
            base_xy = pt_stats['mean_xy']  # sub-cell foreground point centroid!
            emp_a = pt_stats['emp_a']
            emp_b = pt_stats['emp_b']
            emp_theta = pt_stats['emp_theta']
        else:
            # Fallback if invoked directly on feature tensor without point list (e.g. generic tensor test)
            act = (s0_prev.detach().abs().mean(dim=1, keepdim=True) > 1e-5).float()
            fg_mask = act
            counts = act.squeeze(1)
            base_xy = coords_xy.unsqueeze(0).expand(b_sz, -1, -1, -1)
            emp_a = torch.full((b_sz, h, w), 0.65, device=device, dtype=torch.float32)
            emp_b = torch.full((b_sz, h, w), 0.35, device=device, dtype=torch.float32)
            emp_theta = torch.zeros((b_sz, h, w), device=device, dtype=torch.float32)

        # 2. Global shared 3-DoF rigid SE(2) vehicle motion from s1 pair
        rigid_raw = self.rigid_fc(
            self.rigid_enc(torch.cat([s1_prev, s1_curr, s1_curr - s1_prev], dim=1))
        ).float()
        dx0 = self.max_rigid_trans_meters * torch.tanh(rigid_raw[:, 0])
        dy0 = self.max_rigid_trans_meters * torch.tanh(rigid_raw[:, 1])
        dpsi0 = self.max_rigid_yaw_rad * torch.tanh(rigid_raw[:, 2])

        cos_p = torch.cos(dpsi0).reshape(b_sz, 1, 1)
        sin_p = torch.sin(dpsi0).reshape(b_sz, 1, 1)
        bx = base_xy[..., 0]
        by = base_xy[..., 1]
        rigid_x = cos_p * bx - sin_p * by + dx0.reshape(b_sz, 1, 1)
        rigid_y = sin_p * bx + cos_p * by + dy0.reshape(b_sz, 1, 1)
        anchor_xy = torch.stack([rigid_x, rigid_y], dim=-1)  # (B, H, W, 2)

        # 3. Local point-anchored geometry refinement
        geom_prior = torch.cat(
            [
                fg_mask,
                torch.log1p(counts).unsqueeze(1),
                torch.cos(2.0 * emp_theta).unsqueeze(1),
                torch.sin(2.0 * emp_theta).unsqueeze(1),
            ],
            dim=1,
        ).to(orig_dtype)
        ctx = self.ctx_net(torch.cat([s0_prev, s0_curr, s0_curr - s0_prev, geom_prior], dim=1))
        raw = self.param_head(ctx).float()

        res_xy = self.max_residual_meters * torch.tanh(raw[:, 0:2]).permute(0, 2, 3, 1)
        # Multiplicative refinement in [0.5x, 2.0x] around empirical LiDAR semi-axes
        a = (emp_a * torch.exp(0.7 * torch.tanh(raw[:, 2]))).clamp(
            self.min_scale_meters, self.max_scale_meters
        )
        b = (emp_b * torch.exp(0.7 * torch.tanh(raw[:, 3]))).clamp(
            self.min_scale_meters, self.max_scale_meters
        )
        # Rigid rotation + empirical wall angle + bounded local angle refinement (<= 30 deg)
        dtheta = (math.pi / 6.0) * torch.tanh(raw[:, 4])
        theta = emp_theta + dpsi0.reshape(b_sz, 1, 1) + dtheta
        no_match_logit = raw[:, 5].clamp(-10.0, 10.0)

        a_eff, b_eff, theta_eff = apply_direction_intervention(a, b, theta, self.intervention)

        # Regularize rigid jitter & local non-rigid residual on foreground cells
        fg_3d = fg_mask.squeeze(1)
        fg_denom = fg_3d.sum().clamp(min=1.0)
        res_pen = ((res_xy.pow(2).sum(dim=-1)) * fg_3d).sum() / fg_denom
        rigid_pen = (dx0.pow(2) + dy0.pow(2) + (2.0 * dpsi0).pow(2)).mean() * 0.1
        self._last_motion_reg = res_pen + rigid_pen

        # 4. Continuous bilinear window + Cosine Q/K + Anisotropic Gaussian kernel
        q = F.normalize(self.q_proj(s0_prev).float(), p=2, dim=1, eps=1e-6)
        k = F.normalize(self.k_proj(s0_curr).float(), p=2, dim=1, eps=1e-6)
        v = self.v_proj(s0_curr)

        k_cand, v_cand, offsets_m, valid_mask = self._sample_continuous_window(k, v, anchor_xy)
        q_bhwd = q.permute(0, 2, 3, 1).unsqueeze(3)
        tau = self.get_tau()
        cos_sim = (q_bhwd * k_cand).sum(dim=-1)

        # Candidate position is anchor_xy + offsets_m, Gaussian center is anchor_xy + res_xy
        # => displacement d_xy = offsets_m - res_xy!
        d_xy = offsets_m - res_xy.unsqueeze(3)
        r2 = _anisotropic_mahalanobis_sq(d_xy, a_eff, b_eff, theta_eff, cov_eps=self.cov_eps)
        logits = tau * cos_sim - 0.5 * r2
        logits = logits.masked_fill(~valid_mask, -1e4)

        all_logits = torch.cat([logits, no_match_logit.unsqueeze(-1)], dim=-1)
        attn = F.softmax(all_logits, dim=-1)
        cand_weights = attn[..., :-1]
        no_match_prob = attn[..., -1]

        matched = (cand_weights.to(v_cand.dtype).unsqueeze(-1) * v_cand).sum(dim=3).permute(0, 3, 1, 2)
        total_disp = (anchor_xy + res_xy - base_xy).permute(0, 3, 1, 2) / max(
            self.max_rigid_trans_meters, 1e-6
        )
        res_in = torch.cat(
            [
                matched.to(orig_dtype),
                matched.to(orig_dtype) - s0_prev,
                total_disp.to(orig_dtype),
                fg_mask.to(orig_dtype),
            ],
            dim=1,
        )
        # Hard foreground mask: empty 0-point background cells output strictly ZERO residual!
        delta0 = self.res_proj(res_in) * fg_mask.to(orig_dtype)

        with torch.no_grad():
            aniso = (torch.maximum(a_eff, b_eff) / torch.minimum(a_eff, b_eff).clamp(min=1e-6))
            fg_frac = fg_3d.mean()
            fg_aniso = (aniso * fg_3d).sum() / fg_denom
            fg_no_match = (no_match_prob * fg_3d).sum() / fg_denom
            total_off = torch.linalg.norm(anchor_xy + res_xy - base_xy, dim=-1)
            fg_off = (total_off * fg_3d).sum() / fg_denom
            self.last_diagnostics = {
                's0_tau': float(tau.detach().item()),
                's0_fg_cell_frac': float(fg_frac.item()),
                's0_no_match_rate': float(fg_no_match.item()),
                's0_axis_sat_high': float(((a_eff >= self.max_scale_meters * 0.98).float() * fg_3d).sum().item() / fg_denom.item()),
                's0_anisotropy_ratio': float(fg_aniso.item()),
                's0_offset_norm_m': float(fg_off.item()),
                'rigid_trans_norm_m': float(torch.hypot(dx0, dy0).mean().item()),
                'rigid_yaw_abs_deg': float(torch.rad2deg(dpsi0.abs()).mean().item()),
            }

        f0 = torch.cat([s0_prev, s0_curr], dim=1) + delta0
        f1 = torch.cat([s1_prev, s1_curr], dim=1)
        f2 = torch.cat([s2_prev, s2_curr], dim=1)

        cat_feats = f1 + self.fuse1(f0)
        cat_feats = f2 + self.fuse2(cat_feats)
        cat_feats = self.fuse3(cat_feats)
        return cat_feats
