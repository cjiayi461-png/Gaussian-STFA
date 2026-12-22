import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.registry import MODELS

from .STFA import ConvReluBN


def _make_bev_grid_meters(h: int, w: int, pc_range, device, dtype):
    """Return BEV cell center coordinates in meters with shape (H, W, 2) as (x, y)."""
    x_min, y_min, _, x_max, y_max, _ = pc_range
    cell_x = (x_max - x_min) / float(w)
    cell_y = (y_max - y_min) / float(h)
    xs = x_min + (torch.arange(w, device=device, dtype=dtype) + 0.5) * cell_x
    ys = y_min + (torch.arange(h, device=device, dtype=dtype) + 0.5) * cell_y
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    coords = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
    return coords, cell_x, cell_y


class SpatialLocalMatcher(nn.Module):
    """Single-scale BEV local correspondence module supporting all Gaussian-STFA arms.

    Supported ``mode`` values:
        - ``'gaussian'``: anisotropic 2D Gaussian spatial bias via Cholesky solve.
        - ``'iso_gaussian'``: isotropic (circular) 2D Gaussian spatial bias.
        - ``'laplace'``: anisotropic 2D Laplace kernel bias (-r).
        - ``'wendland'``: anisotropic 2D Wendland C2 compactly-supported kernel bias.
        - ``'local_attn'``: standard local cross-attention without offset or spatial kernel.
        - ``'offset_only'``: deformable local attention with learned offset, no spatial kernel.

    Supported runtime ``intervention`` values (for causal direction tests on trained models):
        - ``'none'``: use predicted (a, b, theta).
        - ``'iso_area'``: replace (a, b) with equal-area circle radius sqrt(a * b).
        - ``'rot90'``: rotate ellipse orientation by +pi/2.
        - ``'shuffle_angle'``: permute orientation angles across spatial cells.
    """

    VALID_MODES = (
        'gaussian',
        'iso_gaussian',
        'laplace',
        'wendland',
        'local_attn',
        'offset_only',
    )
    VALID_INTERVENTIONS = ('none', 'iso_area', 'rot90', 'shuffle_angle')

    def __init__(
        self,
        channels: int,
        coarse_ctx_channels: int = 0,
        attn_dim: int = 64,
        window_size: int = 5,
        mode: str = 'gaussian',
        intervention: str = 'none',
        min_scale_cells: float = 0.5,
        max_scale_cells: float = 3.0,
        max_offset_meters: float = 3.5,
        cov_eps: float = 1e-4,
        wendland_radius: float = 3.0,
    ):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f'Unsupported mode "{mode}". Choose from {self.VALID_MODES}.')
        if intervention not in self.VALID_INTERVENTIONS:
            raise ValueError(
                f'Unsupported intervention "{intervention}". Choose from {self.VALID_INTERVENTIONS}.'
            )
        assert window_size % 2 == 1, 'window_size must be odd.'

        self.channels = channels
        self.coarse_ctx_channels = coarse_ctx_channels
        self.attn_dim = attn_dim
        self.window_size = window_size
        self.mode = mode
        self.intervention = intervention
        self.min_scale_cells = min_scale_cells
        self.max_scale_cells = max_scale_cells
        self.max_offset_meters = max_offset_meters
        self.cov_eps = cov_eps
        self.wendland_radius = wendland_radius

        # Q, K, V projections
        self.q_proj = nn.Conv2d(channels, attn_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(channels, attn_dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Context encoder for predicting geometric parameters & no-match logit
        ctx_in = channels * 3 + coarse_ctx_channels
        ctx_hidden = min(channels, 128)
        self.ctx_net = nn.Sequential(
            nn.Conv2d(ctx_in, ctx_hidden, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(ctx_hidden, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(ctx_hidden, ctx_hidden, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(ctx_hidden, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )
        self.ctx_out_channels = ctx_hidden

        # Output channels: [dx, dy, raw_a, raw_b, cos2t, sin2t, no_match_logit] = 7
        self.param_head = nn.Conv2d(ctx_hidden, 7, kernel_size=1)
        nn.init.zeros_(self.param_head.weight)
        nn.init.zeros_(self.param_head.bias)
        # Initialize cos(2*theta)=1 (smooth atan2 grad away from 0) and no_match_logit=-2
        with torch.no_grad():
            self.param_head.bias[4] = 1.0
            self.param_head.bias[6] = -2.0

        # Residual fusion into original concatenated STFA channels (2 * channels)
        # Inputs: [matched_feat (C), matched_feat - prev_feat (C), rel_offset_norm (2)]
        self.res_proj = nn.Sequential(
            nn.Conv2d(channels * 2 + 2, channels * 2, kernel_size=1, bias=False),
            nn.SyncBatchNorm(channels * 2, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1, bias=True),
        )
        # Zero-init final residual layer so step 0 matches baseline STFA exactly
        nn.init.zeros_(self.res_proj[-1].weight)
        nn.init.zeros_(self.res_proj[-1].bias)

        self.last_diagnostics = {}

    def _gather_discrete_candidates(self, feat_k, feat_v, coords_xy, mu_xy, pc_range):
        """Gather KxK discrete candidate cells around round(mu_xy) (or x_i for local_attn).

        Args:
            feat_k: (B, D, H, W)
            feat_v: (B, C, H, W)
            coords_xy: (H, W, 2) in meters
            mu_xy: (B, H, W, 2) predicted centers in meters
            pc_range: 6-tuple/list

        Returns:
            k_cand: (B, H, W, K2, D)
            v_cand: (B, H, W, K2, C)
            x_cand: (B, H, W, K2, 2) in meters
            valid_mask: (B, H, W, K2) bool
        """
        B, D, H, W = feat_k.shape
        C = feat_v.shape[1]
        K = self.window_size
        half = K // 2
        device = feat_k.device
        dtype = feat_k.dtype

        x_min, y_min, _, x_max, y_max, _ = pc_range
        cell_x = (x_max - x_min) / float(W)
        cell_y = (y_max - y_min) / float(H)

        if self.mode == 'local_attn':
            # Fixed window around each query cell (ix, iy)
            base_x = torch.arange(W, device=device).view(1, 1, W).expand(B, H, W)
            base_y = torch.arange(H, device=device).view(1, H, 1).expand(B, H, W)
        else:
            # Center discrete window at nearest grid cell to mu_xy (detached for integer indexing)
            mu_det = mu_xy.detach()
            base_x = torch.floor((mu_det[..., 0] - x_min) / cell_x).long().clamp(0, W - 1)
            base_y = torch.floor((mu_det[..., 1] - y_min) / cell_y).long().clamp(0, H - 1)

        offs = torch.arange(-half, half + 1, device=device)
        oy, ox = torch.meshgrid(offs, offs, indexing='ij')
        ox = ox.reshape(1, 1, 1, K * K)
        oy = oy.reshape(1, 1, 1, K * K)

        cand_x = base_x.unsqueeze(-1) + ox  # (B, H, W, K2)
        cand_y = base_y.unsqueeze(-1) + oy  # (B, H, W, K2)

        valid_mask = (cand_x >= 0) & (cand_x < W) & (cand_y >= 0) & (cand_y < H)
        cand_x_clamped = cand_x.clamp(0, W - 1)
        cand_y_clamped = cand_y.clamp(0, H - 1)
        flat_idx = (cand_y_clamped * W + cand_x_clamped).view(B, H * W * K * K)

        # Gather K and V
        k_flat = feat_k.permute(0, 2, 3, 1).reshape(B, H * W, D)
        v_flat = feat_v.permute(0, 2, 3, 1).reshape(B, H * W, C)
        k_cand = torch.gather(k_flat, 1, flat_idx.unsqueeze(-1).expand(-1, -1, D))
        v_cand = torch.gather(v_flat, 1, flat_idx.unsqueeze(-1).expand(-1, -1, C))
        k_cand = k_cand.view(B, H, W, K * K, D)
        v_cand = v_cand.view(B, H, W, K * K, C)

        # Exact metric coordinates of each discrete candidate cell center
        coords_flat = coords_xy.reshape(1, H * W, 2).expand(B, -1, -1)
        x_cand = torch.gather(coords_flat, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 2))
        x_cand = x_cand.view(B, H, W, K * K, 2).to(dtype)

        return k_cand, v_cand, x_cand, valid_mask

    def _gather_deformable_candidates(self, feat_k, feat_v, mu_xy, pc_range):
        """Sample KxK continuous candidates around mu_xy via grid_sample (for offset_only)."""
        B, D, H, W = feat_k.shape
        C = feat_v.shape[1]
        K = self.window_size
        half = K // 2
        device = feat_k.device
        dtype = feat_k.dtype

        x_min, y_min, _, x_max, y_max, _ = pc_range
        cell_x = (x_max - x_min) / float(W)
        cell_y = (y_max - y_min) / float(H)

        offs = torch.arange(-half, half + 1, device=device, dtype=dtype)
        oy, ox = torch.meshgrid(offs, offs, indexing='ij')
        delta_m = torch.stack([ox.reshape(-1) * cell_x, oy.reshape(-1) * cell_y], dim=-1)  # (K2, 2)

        x_cand = mu_xy.unsqueeze(3) + delta_m.view(1, 1, 1, K * K, 2)  # (B, H, W, K2, 2)

        # Normalize to [-1, 1] for align_corners=False (matches cell center convention)
        gx = 2.0 * (x_cand[..., 0] - x_min) / (x_max - x_min) - 1.0
        gy = 2.0 * (x_cand[..., 1] - y_min) / (y_max - y_min) - 1.0
        valid_mask = (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)

        grid = torch.stack([gx, gy], dim=-1).view(B, H * W, K * K, 2)
        k_cand = F.grid_sample(feat_k, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        v_cand = F.grid_sample(feat_v, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

        k_cand = k_cand.permute(0, 2, 3, 1).view(B, H, W, K * K, D)
        v_cand = v_cand.permute(0, 2, 3, 1).view(B, H, W, K * K, C)
        return k_cand, v_cand, x_cand, valid_mask

    def _compute_spatial_bias(self, x_cand, mu_xy, a, b, theta):
        """Compute spatial attention bias using Cholesky triangular solve (no explicit inverse).

        Args:
            x_cand: (B, H, W, K2, 2)
            mu_xy: (B, H, W, 2)
            a, b: (B, H, W) positive semi-axes in meters
            theta: (B, H, W) orientation angle in radians

        Returns:
            bias: (B, H, W, K2)
        """
        # Perform Cholesky & triangular solve in float32 for numerical stability under AMP
        diff = (x_cand - mu_xy.unsqueeze(3)).float()  # (B, H, W, K2, 2)
        a_f = a.float()
        b_f = b.float()
        theta_f = theta.float()

        if self.mode == 'iso_gaussian':
            b_f = a_f

        # Apply causal direction interventions if requested
        if self.intervention == 'iso_area':
            r_eq = torch.sqrt((a_f * b_f).clamp_min(1e-8))
            a_f = r_eq
            b_f = r_eq
        elif self.intervention == 'rot90':
            theta_f = theta_f + (0.5 * math.pi)
        elif self.intervention == 'shuffle_angle':
            B, H, W = theta_f.shape
            flat_t = theta_f.reshape(B, H * W)
            perm = torch.randperm(H * W, device=theta_f.device)
            theta_f = flat_t[:, perm].reshape(B, H, W)

        cos_t = torch.cos(theta_f)
        sin_t = torch.sin(theta_f)
        a2 = a_f * a_f
        b2 = b_f * b_f

        # Sigma = R diag(a^2, b^2) R^T + eps * I
        s00 = cos_t * cos_t * a2 + sin_t * sin_t * b2 + self.cov_eps
        s01 = cos_t * sin_t * (a2 - b2)
        s11 = sin_t * sin_t * a2 + cos_t * cos_t * b2 + self.cov_eps

        sigma = torch.stack(
            [torch.stack([s00, s01], dim=-1), torch.stack([s01, s11], dim=-1)],
            dim=-2,
        )  # (B, H, W, 2, 2)

        L = torch.linalg.cholesky(sigma)  # (B, H, W, 2, 2), lower triangular
        # Solve L z = diff^T -> z has shape (B, H, W, 2, K2)
        rhs = diff.transpose(-1, -2)
        z = torch.linalg.solve_triangular(L, rhs, upper=False)
        r2 = (z * z).sum(dim=-2)  # (B, H, W, K2)

        if self.mode in ('gaussian', 'iso_gaussian'):
            bias = -0.5 * r2
        elif self.mode == 'laplace':
            r = torch.sqrt(r2 + 1e-8)
            bias = -r
        elif self.mode == 'wendland':
            r = torch.sqrt(r2 + 1e-8)
            u = (r / self.wendland_radius).clamp(0.0, 1.0)
            k_val = ((1.0 - u) ** 4) * (4.0 * u + 1.0)
            bias = torch.log(k_val + 1e-6)
        else:
            bias = torch.zeros_like(r2)

        return bias.to(x_cand.dtype)

    def forward(self, f_prev, f_curr, pc_range, coarse_offset=None, coarse_ctx=None):
        """
        Args:
            f_prev: (B, C, H, W)
            f_curr: (B, C, H, W)
            pc_range: [x_min, y_min, z_min, x_max, y_max, z_max]
            coarse_offset: optional (B, 2, H_c, W_c) offset in meters from coarser scale
            coarse_ctx: optional (B, C_c, H_c, W_c) context from coarser scale

        Returns:
            delta_cat: (B, 2*C, H, W) residual to add to cat([f_prev, f_curr], dim=1)
            offset_m: (B, 2, H, W) predicted offset in meters (for finer scale)
            ctx: (B, C_ctx, H, W) local context (for finer scale)
        """
        B, C, H, W = f_prev.shape
        device = f_prev.device
        dtype = f_prev.dtype

        coords_xy, cell_x, cell_y = _make_bev_grid_meters(H, W, pc_range, device, dtype)
        cell_size = 0.5 * (cell_x + cell_y)

        # Build context input
        ctx_inputs = [f_prev, f_curr, f_curr - f_prev]
        if self.coarse_ctx_channels > 0:
            if coarse_ctx is not None:
                up_ctx = F.interpolate(coarse_ctx, size=(H, W), mode='bilinear', align_corners=False)
            else:
                up_ctx = torch.zeros(B, self.coarse_ctx_channels, H, W, device=device, dtype=dtype)
            ctx_inputs.append(up_ctx)

        ctx = self.ctx_net(torch.cat(ctx_inputs, dim=1))
        raw_params = self.param_head(ctx)  # (B, 7, H, W)

        # Predict offset d_i (coarse-to-fine residual refinement)
        if self.mode == 'local_attn':
            offset_m = torch.zeros(B, 2, H, W, device=device, dtype=dtype)
        else:
            delta_d = self.max_offset_meters * torch.tanh(raw_params[:, 0:2])
            if coarse_offset is not None:
                up_offset = F.interpolate(
                    coarse_offset, size=(H, W), mode='bilinear', align_corners=False
                )
                offset_m = (up_offset + delta_d).clamp(
                    -self.max_offset_meters, self.max_offset_meters
                )
            else:
                offset_m = delta_d

        mu_xy = coords_xy.unsqueeze(0) + offset_m.permute(0, 2, 3, 1)  # (B, H, W, 2)

        # Axis lengths bounded by cell resolution
        min_s = self.min_scale_cells * cell_size
        max_s = self.max_scale_cells * cell_size
        a_norm = torch.sigmoid(raw_params[:, 2])
        b_norm = torch.sigmoid(raw_params[:, 3])
        a = min_s + (max_s - min_s) * a_norm
        b = min_s + (max_s - min_s) * b_norm

        # Angle via (cos 2*theta, sin 2*theta) in fp32 -> smooth periodicity over [0, pi)
        cos2t = raw_params[:, 4].float()
        sin2t = raw_params[:, 5].float()
        eps_sign = torch.where(cos2t >= 0, cos2t.new_full((), 1e-4), cos2t.new_full((), -1e-4))
        theta = 0.5 * torch.atan2(sin2t, cos2t + eps_sign)

        no_match_logit = raw_params[:, 6].float()  # (B, H, W)

        # Q, K, V
        q = self.q_proj(f_prev).permute(0, 2, 3, 1)  # (B, H, W, D)
        k = self.k_proj(f_curr)  # (B, D, H, W)
        v = self.v_proj(f_curr)  # (B, C, H, W)

        if self.mode == 'offset_only':
            k_cand, v_cand, x_cand, valid_mask = self._gather_deformable_candidates(
                k, v, mu_xy, pc_range
            )
        else:
            k_cand, v_cand, x_cand, valid_mask = self._gather_discrete_candidates(
                k, v, coords_xy, mu_xy, pc_range
            )

        # Compute attention logits & softmax in fp32 for full AMP (fp16) stability
        sim = (q.float().unsqueeze(3) * k_cand.float()).sum(dim=-1) / math.sqrt(self.attn_dim)

        if self.mode in ('gaussian', 'iso_gaussian', 'laplace', 'wendland'):
            spatial_bias = self._compute_spatial_bias(x_cand, mu_xy, a, b, theta).float()
            logits = sim + spatial_bias
        else:
            logits = sim

        # Mask out-of-bounds candidates before softmax
        logits = logits.masked_fill(~valid_mask, -1e4)

        # Append no-match option (corresponds to zero vector)
        all_logits = torch.cat([logits, no_match_logit.unsqueeze(-1)], dim=-1)  # (B, H, W, K2+1)
        weights = F.softmax(all_logits, dim=-1)
        w_cand = weights[..., :-1]  # (B, H, W, K2)
        w_no_match = weights[..., -1]  # (B, H, W)

        # Weighted sum over real candidates only (no-match contributes zero vector)
        matched = (w_cand.unsqueeze(-1) * v_cand.float()).sum(dim=3).to(dtype)  # (B, H, W, C)
        matched = matched.permute(0, 3, 1, 2).contiguous()  # (B, C, H, W)

        # Expected relative offset from x_i in cell-normalized units
        rel_xy = x_cand.float() - coords_xy.float().view(1, H, W, 1, 2)  # (B, H, W, K2, 2)
        exp_rel_xy = (w_cand.unsqueeze(-1) * rel_xy).sum(dim=3)  # (B, H, W, 2)
        exp_rel_norm = torch.stack(
            [exp_rel_xy[..., 0] / cell_x, exp_rel_xy[..., 1] / cell_y], dim=1
        ).to(dtype)  # (B, 2, H, W)

        # Compress [matched, matched - f_prev, exp_rel_norm] into residual on 2*C
        fusion_in = torch.cat([matched, matched - f_prev, exp_rel_norm], dim=1)
        delta_cat = self.res_proj(fusion_in)

        # Record lightweight diagnostics (detached)
        with torch.no_grad():
            ab_norm = torch.cat([a_norm.reshape(-1), b_norm.reshape(-1)])
            major = torch.maximum(a, b)
            minor = torch.minimum(a, b)
            self.last_diagnostics = {
                'no_match_rate': float(w_no_match.mean().item()),
                'axis_sat_high': float((ab_norm > 0.95).float().mean().item()),
                'axis_sat_low': float((ab_norm < 0.05).float().mean().item()),
                'anisotropy_ratio': float((major / (minor + 1e-6)).mean().item()),
                'offset_norm_m': float(torch.linalg.norm(offset_m, dim=1).mean().item()),
            }

        return delta_cat, offset_m, ctx


@MODELS.register_module()
class GaussianSTFA(nn.Module):
    """Drop-in replacement for SiamMo's STFA with coarse-to-fine 2D Gaussian local matching.

    Preserves the exact original STFA backbone layers (conv1, conv2, fuse1, fuse2, fuse3),
    concatenation, multi-scale residual addition, and global max pooling.
    """

    def __init__(
        self,
        point_cloud_range=(-4.8, -4.8, -1.5, 4.8, 4.8, 1.5),
        mode='gaussian',
        intervention='none',
        window_sizes=(5, 5, 5),
        attn_dim=64,
        min_scale_cells=0.5,
        max_scale_cells=3.0,
        max_offset_meters=3.5,
        cov_eps=1e-4,
        wendland_radius=3.0,
    ):
        super().__init__()
        self.point_cloud_range = list(point_cloud_range)
        self.mode = mode
        self.intervention = intervention

        # Original STFA layers (identical architecture & names for checkpoint compatibility)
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

        # Coarse-to-fine matchers: scale 2 (coarse, 256) -> scale 1 (mid, 256) -> scale 0 (fine, 128)
        w0, w1, w2 = window_sizes
        self.matcher2 = SpatialLocalMatcher(
            channels=256,
            coarse_ctx_channels=0,
            attn_dim=attn_dim,
            window_size=w2,
            mode=mode,
            intervention=intervention,
            min_scale_cells=min_scale_cells,
            max_scale_cells=max_scale_cells,
            max_offset_meters=max_offset_meters,
            cov_eps=cov_eps,
            wendland_radius=wendland_radius,
        )
        self.matcher1 = SpatialLocalMatcher(
            channels=256,
            coarse_ctx_channels=self.matcher2.ctx_out_channels,
            attn_dim=attn_dim,
            window_size=w1,
            mode=mode,
            intervention=intervention,
            min_scale_cells=min_scale_cells,
            max_scale_cells=max_scale_cells,
            max_offset_meters=max_offset_meters,
            cov_eps=cov_eps,
            wendland_radius=wendland_radius,
        )
        self.matcher0 = SpatialLocalMatcher(
            channels=128,
            coarse_ctx_channels=self.matcher1.ctx_out_channels,
            attn_dim=attn_dim,
            window_size=w0,
            mode=mode,
            intervention=intervention,
            min_scale_cells=min_scale_cells,
            max_scale_cells=max_scale_cells,
            max_offset_meters=max_offset_meters,
            cov_eps=cov_eps,
            wendland_radius=wendland_radius,
        )

    def set_intervention(self, intervention: str):
        """Switch direction intervention mode at evaluation time without rebuilding the model."""
        if intervention not in SpatialLocalMatcher.VALID_INTERVENTIONS:
            raise ValueError(f'Invalid intervention: {intervention}')
        self.intervention = intervention
        for m in (self.matcher0, self.matcher1, self.matcher2):
            m.intervention = intervention

    def get_diagnostics(self):
        """Return aggregated per-scale diagnostics from the most recent forward pass."""
        out = {}
        for idx, m in enumerate((self.matcher0, self.matcher1, self.matcher2)):
            for k, v in m.last_diagnostics.items():
                out[f's{idx}_{k}'] = v
        return out

    def forward(self, stack_feats):
        # Extract 3-scale stacked features (identical to STFA)
        s0_prev, s0_curr = stack_feats.chunk(2, dim=0)
        stack_feats = self.conv1(stack_feats)
        s1_prev, s1_curr = stack_feats.chunk(2, dim=0)
        stack_feats = self.conv2(stack_feats)
        s2_prev, s2_curr = stack_feats.chunk(2, dim=0)

        # Coarse-to-fine matching: s2 -> s1 -> s0
        delta2, off2, ctx2 = self.matcher2(s2_prev, s2_curr, self.point_cloud_range)
        delta1, off1, ctx1 = self.matcher1(
            s1_prev, s1_curr, self.point_cloud_range, coarse_offset=off2, coarse_ctx=ctx2
        )
        delta0, _, _ = self.matcher0(
            s0_prev, s0_curr, self.point_cloud_range, coarse_offset=off1, coarse_ctx=ctx1
        )

        # Add zero-init residual back to original STFA concatenation paths
        f0 = torch.cat([s0_prev, s0_curr], dim=1) + delta0
        f1 = torch.cat([s1_prev, s1_curr], dim=1) + delta1
        f2 = torch.cat([s2_prev, s2_curr], dim=1) + delta2

        # Original STFA multi-scale aggregation
        cat_feats = f1 + self.fuse1(f0)
        cat_feats = f2 + self.fuse2(cat_feats)
        cat_feats = self.fuse3(cat_feats)
        return cat_feats
