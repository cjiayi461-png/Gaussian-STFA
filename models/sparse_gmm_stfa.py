import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.registry import MODELS

from .STFA import ConvReluBN
from .gaussian_stfa import _make_bev_grid_meters
from .gaussian_stfa_v2 import (
    VALID_INTERVENTIONS,
    apply_direction_intervention,
    compute_bev_point_stats,
)


def _build_cov_2x2(a: torch.Tensor, b: torch.Tensor, theta: torch.Tensor, eps: float = 1e-4):
    """Construct symmetric positive-definite 2x2 covariance matrices R(theta) diag(a^2, b^2) R(theta)^T + eps*I.

    Args:
        a, b, theta: (...,) tensors
    Returns:
        c_xx, c_xy, c_yy: (...,) components of 2x2 SPD matrix
    """
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    va = a * a + eps
    vb = b * b + eps
    c_xx = cos_t * cos_t * va + sin_t * sin_t * vb
    c_yy = sin_t * sin_t * va + cos_t * cos_t * vb
    c_xy = cos_t * sin_t * (va - vb)
    return c_xx, c_xy, c_yy


@MODELS.register_module()
class SparseGMMSTFA(nn.Module):
    """Scheme 3: Object-Centric Sparse Foreground 2D GMM Kernel Correlation Fuser.

    Fundamentally departs from dense 16x16 BEV cross-attention:
      - Extracts up to K (default 24) occupied foreground 2D Gaussian primitives (mu_k, Sigma_k, q_k)
        from prev_points & s0_prev and up to K primitives (nu_m, Lambda_m, k_m, v_m) from this_points & s0_curr.
      - Evaluates exact closed-form 2x2 Gaussian-to-Gaussian Kernel Correlation under H=9 rigid SE(2)
        pose hypotheses {T_h}, scoring both geometric wall covariance alignment det(R_h Sigma_k R_h^T + Lambda_m)
        and L2-normalized Cosine appearance similarity.
      - Scatters zero-init aligned residuals EXCLUSIVELY onto occupied prev foreground cells (empty
        background cells stay strictly zero) and injects a zero-init SE(2) correlation embedding into fuse3.
    """

    accepts_points = True
    VALID_INTERVENTIONS = VALID_INTERVENTIONS

    def __init__(
        self,
        point_cloud_range=(-4.8, -4.8, -1.5, 4.8, 4.8, 1.5),
        intervention: str = 'none',
        max_primitives: int = 24,
        attn_dim: int = 64,
        max_rigid_trans_meters: float = 2.00,
        max_rigid_yaw_deg: float = 25.0,
        hyp_trans_delta: float = 0.35,
        hyp_yaw_delta_deg: float = 6.0,
        min_scale_meters: float = 0.12,
        max_scale_meters: float = 1.40,
        center_prior_alpha: float = 0.12,
        tau_min: float = 1.0,
        tau_max: float = 6.0,
        res_dropout: float = 0.10,
        cov_eps: float = 1e-4,
    ):
        super().__init__()
        if intervention not in self.VALID_INTERVENTIONS:
            raise ValueError(f'Invalid intervention: {intervention}')

        self.point_cloud_range = list(point_cloud_range)
        self.intervention = intervention
        self.max_primitives = max_primitives
        self.attn_dim = attn_dim
        self.max_rigid_trans_meters = max_rigid_trans_meters
        self.max_rigid_yaw_rad = math.radians(max_rigid_yaw_deg)
        self.hyp_trans_delta = hyp_trans_delta
        self.hyp_yaw_delta_rad = math.radians(hyp_yaw_delta_deg)
        self.min_scale_meters = min_scale_meters
        self.max_scale_meters = max_scale_meters
        self.center_prior_alpha = center_prior_alpha
        self.tau_min = tau_min
        self.tau_max = tau_max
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

        # Coarse rigid SE(2) proposal head from s1 (8x8, C=256)
        self.pose_proposal = nn.Sequential(
            nn.Conv2d(256 * 3, 96, kernel_size=1, bias=False),
            nn.SyncBatchNorm(96, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.SyncBatchNorm(96, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, 3),
        )
        nn.init.zeros_(self.pose_proposal[-1].weight)
        nn.init.zeros_(self.pose_proposal[-1].bias)

        # 9 local SE(2) perturbation offsets around proposal: [0, +-dx, +-dy, +-dpsi, +-(dx,dy)]
        pert = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
                [0.7, 0.7, 0.5],
                [-0.7, -0.7, -0.5],
            ],
            dtype=torch.float32,
        )
        self.register_buffer('hyp_template', pert, persistent=False)

        # Sparse primitive projections (shared geometry refiner on s0 features + empirical point stats)
        c0 = 128
        self.q_proj = nn.Linear(c0, attn_dim, bias=False)
        self.k_proj = nn.Linear(c0, attn_dim, bias=False)
        self.v_proj = nn.Linear(c0, c0, bias=False)
        self.raw_tau = nn.Parameter(torch.tensor(0.0))  # tau_init = 3.5
        self.raw_no_match = nn.Parameter(torch.tensor(-2.0))

        # Per-primitive refinement MLP: input [feat(128), mean_xy(2), emp_a, emp_b, cos2t, sin2t, log1p_cnt] = 135
        self.prim_mlp = nn.Sequential(
            nn.Linear(c0 + 7, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 5),  # [dmu_x, dmu_y, dlog_a, dlog_b, dtheta]
        )
        nn.init.zeros_(self.prim_mlp[-1].weight)
        nn.init.zeros_(self.prim_mlp[-1].bias)

        # Sparse foreground residual scatter head (zero-init last Linear so step 0 == STFA)
        # Input per primitive: [matched_v(128), matched_v - prev_f(128), disp_xy(2), match_mass(1)] = 259
        self.sparse_res_mlp = nn.Sequential(
            nn.Linear(c0 * 2 + 3, c0 * 2),
            nn.LayerNorm(c0 * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=res_dropout) if res_dropout > 0 else nn.Identity(),
            nn.Linear(c0 * 2, c0 * 2),
        )
        nn.init.zeros_(self.sparse_res_mlp[-1].weight)
        nn.init.zeros_(self.sparse_res_mlp[-1].bias)

        # Global SE(2) GMM alignment summary head -> 512-d residual into fuse3 output (zero-init)
        # Input: [soft_dx, soft_dy, sin_dpsi, cos_dpsi, hyp_scores(9), valid_pair_frac(1)] = 14
        self.pose_embed_mlp = nn.Sequential(
            nn.Linear(14, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 512),
        )
        nn.init.zeros_(self.pose_embed_mlp[-1].weight)
        nn.init.zeros_(self.pose_embed_mlp[-1].bias)

        self.last_diagnostics = {}

    def set_intervention(self, intervention: str):
        if intervention not in self.VALID_INTERVENTIONS:
            raise ValueError(f'Invalid intervention: {intervention}')
        self.intervention = intervention

    def get_tau(self) -> torch.Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.raw_tau)

    def get_diagnostics(self):
        return dict(self.last_diagnostics)

    def _extract_sparse_primitives(self, feat_s0: torch.Tensor, points_list, coords_xy: torch.Tensor):
        """Extract top-K occupied foreground Gaussian primitives from s0 features + point cloud."""
        b_sz, c0, h, w = feat_s0.shape
        device = feat_s0.device
        n_cells = h * w
        k_max = min(self.max_primitives, n_cells)

        if points_list is not None:
            stats = compute_bev_point_stats(
                points_list, h, w, self.point_cloud_range, device, torch.float32
            )
            occ = stats['fg_mask'].squeeze(1) > 0.5  # (B, H, W)
            counts = stats['counts']
            mean_xy = stats['mean_xy']
            emp_a = stats['emp_a']
            emp_b = stats['emp_b']
            emp_theta = stats['emp_theta']
        else:
            act = feat_s0.detach().float().abs().mean(dim=1)
            occ = act > 1e-5
            counts = occ.float() * (1.0 + act)
            mean_xy = coords_xy.unsqueeze(0).expand(b_sz, -1, -1, -1)
            emp_a = torch.full((b_sz, h, w), 0.65, device=device, dtype=torch.float32)
            emp_b = torch.full((b_sz, h, w), 0.35, device=device, dtype=torch.float32)
            emp_theta = torch.zeros((b_sz, h, w), device=device, dtype=torch.float32)

        # Rank occupied cells prioritizing dense echoes near target reference region
        dist2 = (mean_xy[..., 0] ** 2 + mean_xy[..., 1] ** 2)
        priority = torch.where(
            occ,
            torch.log1p(counts) - self.center_prior_alpha * dist2,
            torch.full_like(counts, -1e6),
        )
        flat_priority = priority.reshape(b_sz, n_cells)
        _, top_idx = torch.topk(flat_priority, k=k_max, dim=1)  # (B, K)

        occ_flat = occ.reshape(b_sz, n_cells)
        valid_k = torch.gather(occ_flat, 1, top_idx)  # (B, K) bool

        feat_flat = feat_s0.reshape(b_sz, c0, n_cells).permute(0, 2, 1)  # (B, HW, C)
        f_k = torch.gather(feat_flat, 1, top_idx.unsqueeze(-1).expand(-1, -1, c0))  # (B, K, C)

        mu0_k = torch.gather(
            mean_xy.reshape(b_sz, n_cells, 2), 1, top_idx.unsqueeze(-1).expand(-1, -1, 2)
        )
        a0_k = torch.gather(emp_a.reshape(b_sz, n_cells), 1, top_idx)
        b0_k = torch.gather(emp_b.reshape(b_sz, n_cells), 1, top_idx)
        th0_k = torch.gather(emp_theta.reshape(b_sz, n_cells), 1, top_idx)
        cnt_k = torch.gather(counts.reshape(b_sz, n_cells), 1, top_idx)

        mlp_in = torch.cat(
            [
                f_k.float(),
                mu0_k / 4.8,
                a0_k.unsqueeze(-1),
                b0_k.unsqueeze(-1),
                torch.cos(2.0 * th0_k).unsqueeze(-1),
                torch.sin(2.0 * th0_k).unsqueeze(-1),
                torch.log1p(cnt_k).unsqueeze(-1),
            ],
            dim=-1,
        )
        delta_g = self.prim_mlp(mlp_in)
        mu_k = mu0_k + 0.15 * torch.tanh(delta_g[..., 0:2])
        a_k = (a0_k * torch.exp(0.6 * torch.tanh(delta_g[..., 2]))).clamp(
            self.min_scale_meters, self.max_scale_meters
        )
        b_k = (b0_k * torch.exp(0.6 * torch.tanh(delta_g[..., 3]))).clamp(
            self.min_scale_meters, self.max_scale_meters
        )
        th_k = th0_k + (math.pi / 6.0) * torch.tanh(delta_g[..., 4])

        a_k, b_k, th_k = apply_direction_intervention(a_k, b_k, th_k, self.intervention)

        return {
            'top_idx': top_idx,
            'valid': valid_k,
            'feat': f_k,
            'mu': mu_k,
            'a': a_k,
            'b': b_k,
            'theta': th_k,
            'occ_frac': occ_flat.float().mean(),
        }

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

        # 1. Extract sparse foreground Gaussian mixtures from prev and curr
        g_prev = self._extract_sparse_primitives(s0_prev, prev_points, coords_xy)
        g_curr = self._extract_sparse_primitives(s0_curr, this_points, coords_xy)

        k_num = g_prev['mu'].shape[1]
        q_prev = F.normalize(self.q_proj(g_prev['feat'].float()), p=2, dim=-1, eps=1e-6)  # (B, K, D)
        k_curr = F.normalize(self.k_proj(g_curr['feat'].float()), p=2, dim=-1, eps=1e-6)  # (B, K, D)
        v_curr = self.v_proj(g_curr['feat'])  # (B, K, C)

        # 2. Build H=9 differentiable SE(2) hypotheses around coarse proposal
        prop_raw = self.pose_proposal(
            torch.cat([s1_prev, s1_curr, s1_curr - s1_prev], dim=1)
        ).float()
        dx0 = self.max_rigid_trans_meters * torch.tanh(prop_raw[:, 0:1])  # (B, 1)
        dy0 = self.max_rigid_trans_meters * torch.tanh(prop_raw[:, 1:2])
        dp0 = self.max_rigid_yaw_rad * torch.tanh(prop_raw[:, 2:3])

        h_num = self.hyp_template.shape[0]
        dx_h = dx0 + self.hyp_trans_delta * self.hyp_template[:, 0].unsqueeze(0)  # (B, H)
        dy_h = dy0 + self.hyp_trans_delta * self.hyp_template[:, 1].unsqueeze(0)
        dp_h = dp0 + self.hyp_yaw_delta_rad * self.hyp_template[:, 2].unsqueeze(0)

        # 3. Closed-form 2x2 Gaussian-to-Gaussian Kernel Correlation across (B, H, K_prev, K_curr)
        cos_h = torch.cos(dp_h).unsqueeze(-1)  # (B, H, 1)
        sin_h = torch.sin(dp_h).unsqueeze(-1)
        px = g_prev['mu'][..., 0].unsqueeze(1)  # (B, 1, K)
        py = g_prev['mu'][..., 1].unsqueeze(1)
        tx_prev = cos_h * px - sin_h * py + dx_h.unsqueeze(-1)  # (B, H, K)
        ty_prev = sin_h * px + cos_h * py + dy_h.unsqueeze(-1)
        th_prev_rot = g_prev['theta'].unsqueeze(1) + dp_h.unsqueeze(-1)  # (B, H, K)

        p_cxx, p_cxy, p_cyy = _build_cov_2x2(
            g_prev['a'].unsqueeze(1).expand(-1, h_num, -1),
            g_prev['b'].unsqueeze(1).expand(-1, h_num, -1),
            th_prev_rot,
            eps=self.cov_eps,
        )  # (B, H, K)
        q_cxx, q_cxy, q_cyy = _build_cov_2x2(
            g_curr['a'], g_curr['b'], g_curr['theta'], eps=self.cov_eps
        )  # (B, K)

        # Joint 2x2 covariance Sigma_sum = R_h Sigma_prev R_h^T + Lambda_curr -> (B, H, K, K)
        s_xx = p_cxx.unsqueeze(-1) + q_cxx.unsqueeze(1).unsqueeze(2)
        s_xy = p_cxy.unsqueeze(-1) + q_cxy.unsqueeze(1).unsqueeze(2)
        s_yy = p_cyy.unsqueeze(-1) + q_cyy.unsqueeze(1).unsqueeze(2)

        det = (s_xx * s_yy - s_xy * s_xy).clamp(min=1e-6)
        dx_pair = g_curr['mu'][..., 0].unsqueeze(1).unsqueeze(2) - tx_prev.unsqueeze(-1)
        dy_pair = g_curr['mu'][..., 1].unsqueeze(1).unsqueeze(2) - ty_prev.unsqueeze(-1)
        maha = (s_yy * dx_pair * dx_pair - 2.0 * s_xy * dx_pair * dy_pair + s_xx * dy_pair * dy_pair) / det
        log_gauss = -0.5 * (maha + torch.log(det))  # (B, H, K, K)

        tau = self.get_tau()
        cos_aff = torch.matmul(q_prev, k_curr.transpose(-1, -2)).unsqueeze(1)  # (B, 1, K, K)
        pair_logits = tau * cos_aff + log_gauss  # (B, H, K, K)

        valid_prev = g_prev['valid']  # (B, K)
        valid_curr = g_curr['valid']  # (B, K)
        pair_valid = valid_prev.unsqueeze(-1) & valid_curr.unsqueeze(-2)  # (B, K, K)
        pair_logits = pair_logits.masked_fill(~pair_valid.unsqueeze(1), -1e4)

        # Hypothesis log-evidence via logsumexp over valid curr primitives, averaged over valid prev primitives
        no_match = self.raw_no_match.clamp(-10.0, 10.0).expand(b_sz, h_num, k_num, 1)
        logits_with_dustbin = torch.cat([pair_logits, no_match], dim=-1)  # (B, H, K, K+1)

        prev_f = valid_prev.float().unsqueeze(1)  # (B, 1, K)
        prev_cnt = prev_f.sum(dim=-1).clamp(min=1.0)  # (B, 1)
        hyp_energy = (torch.logsumexp(logits_with_dustbin, dim=-1) * prev_f).sum(dim=-1) / prev_cnt  # (B, H)
        hyp_weights = F.softmax(hyp_energy, dim=-1)  # (B, H)

        # Soft SE(2)-marginalized foreground correspondence
        attn_hk = F.softmax(logits_with_dustbin, dim=-1)  # (B, H, K, K+1)
        cand_attn = (attn_hk[..., :-1] * hyp_weights.reshape(b_sz, h_num, 1, 1)).sum(dim=1)  # (B, K, K)
        no_match_prob = (attn_hk[..., -1] * hyp_weights.unsqueeze(-1)).sum(dim=1)  # (B, K)

        matched_v = torch.matmul(cand_attn.to(v_curr.dtype), v_curr)  # (B, K, C)
        matched_nu = torch.matmul(cand_attn, g_curr['mu'])  # (B, K, 2)
        match_mass = (1.0 - no_match_prob).unsqueeze(-1)  # (B, K, 1)
        disp_xy = (matched_nu - g_prev['mu']) * match_mass / max(self.max_rigid_trans_meters, 1e-6)

        has_both_clouds = (valid_prev.any(dim=-1) & valid_curr.any(dim=-1)).float()  # (B,)
        active_k = (valid_prev.float() * has_both_clouds.unsqueeze(-1)).unsqueeze(-1)  # (B, K, 1)

        res_k_in = torch.cat(
            [
                matched_v.float(),
                matched_v.float() - g_prev['feat'].float(),
                disp_xy,
                match_mass,
            ],
            dim=-1,
        )
        delta_k = (self.sparse_res_mlp(res_k_in) * active_k).to(orig_dtype)  # (B, K, 2C)

        # Scatter sparse foreground residuals EXCLUSIVELY onto the K occupied s0 cells
        delta0_flat = torch.zeros((b_sz, h * w, c0 * 2), device=device, dtype=orig_dtype)
        scatter_idx = g_prev['top_idx'].unsqueeze(-1).expand(-1, -1, c0 * 2)
        delta0_flat.scatter_(1, scatter_idx, delta_k)
        delta0 = delta0_flat.permute(0, 2, 1).reshape(b_sz, c0 * 2, h, w)

        # Soft SE(2) summary vector into global 512-d representation
        soft_dx = (hyp_weights * dx_h).sum(dim=-1, keepdim=True)
        soft_dy = (hyp_weights * dy_h).sum(dim=-1, keepdim=True)
        soft_sin = (hyp_weights * torch.sin(dp_h)).sum(dim=-1, keepdim=True)
        soft_cos = (hyp_weights * torch.cos(dp_h)).sum(dim=-1, keepdim=True)
        valid_pair_frac = pair_valid.float().mean(dim=(1, 2)).unsqueeze(-1)
        pose_feat_in = torch.cat(
            [
                soft_dx / max(self.max_rigid_trans_meters, 1e-6),
                soft_dy / max(self.max_rigid_trans_meters, 1e-6),
                soft_sin,
                soft_cos,
                hyp_weights,
                valid_pair_frac,
            ],
            dim=-1,
        )
        pose_delta_512 = (
            self.pose_embed_mlp(pose_feat_in) * has_both_clouds.unsqueeze(-1)
        ).to(orig_dtype)

        with torch.no_grad():
            v_mask = valid_prev.float()
            v_den = v_mask.sum().clamp(min=1.0)
            aniso = torch.maximum(g_prev['a'], g_prev['b']) / torch.minimum(
                g_prev['a'], g_prev['b']
            ).clamp(min=1e-6)
            self.last_diagnostics = {
                's0_tau': float(tau.detach().item()),
                's0_fg_cell_frac': float(g_prev['occ_frac'].item()),
                's0_active_primitives': float(valid_prev.float().sum(dim=-1).mean().item()),
                's0_no_match_rate': float(((no_match_prob * v_mask).sum() / v_den).item()),
                's0_axis_sat_high': float(
                    (((g_prev['a'] >= self.max_scale_meters * 0.98).float() * v_mask).sum() / v_den).item()
                ),
                's0_anisotropy_ratio': float(((aniso * v_mask).sum() / v_den).item()),
                's0_offset_norm_m': float(torch.hypot(soft_dx, soft_dy).mean().item()),
                'hyp_entropy': float(
                    (-(hyp_weights * (hyp_weights.clamp(min=1e-8)).log()).sum(dim=-1).mean()).item()
                ),
            }

        f0 = torch.cat([s0_prev, s0_curr], dim=1) + delta0
        f1 = torch.cat([s1_prev, s1_curr], dim=1)
        f2 = torch.cat([s2_prev, s2_curr], dim=1)

        cat_feats = f1 + self.fuse1(f0)
        cat_feats = f2 + self.fuse2(cat_feats)
        cat_feats = self.fuse3(cat_feats) + pose_delta_512
        return cat_feats
