import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.registry import MODELS

from .STFA import ConvReluBN


def _make_bev_grid_meters(h: int, w: int, pc_range, device):
    """Return BEV cell center coordinates in meters with shape (H, W, 2) as (x, y) in fp32."""
    x_min, y_min, _, x_max, y_max, _ = pc_range
    cell_x = (x_max - x_min) / float(w)
    cell_y = (y_max - y_min) / float(h)
    xs = x_min + (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * cell_x
    ys = y_min + (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * cell_y
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)


class GaussianBEVMask(nn.Module):
    """Uncertainty-driven anisotropic Gaussian BEV soft mask.

    Supports ablation modes:
        - ``'none'``: identity (no modulation).
        - ``'fixed_circle'``: fixed-radius circular Gaussian centered at prior_d_xy.
        - ``'box_only'``: Sigma_mask = Sigma_box + eps * I (oriented target footprint only).
        - ``'full'``: Sigma_mask = Sigma_box + kappa_s * P_bar_xy + eps * I.
    """

    VALID_MODES = ('none', 'fixed_circle', 'box_only', 'full')

    def __init__(
        self,
        channels: int,
        mask_mode: str = 'full',
        c_l: float = 0.5,
        c_w: float = 0.5,
        fixed_radius: float = 1.8,
        init_kappa: float = 1.0,
        cov_eps: float = 1e-3,
    ):
        super().__init__()
        if mask_mode not in self.VALID_MODES:
            raise ValueError(f'Invalid mask_mode "{mask_mode}". Choose from {self.VALID_MODES}.')
        self.channels = channels
        self.mask_mode = mask_mode
        self.c_l = c_l
        self.c_w = c_w
        self.fixed_radius = fixed_radius
        self.cov_eps = cov_eps

        init_raw_k = float(torch.log(torch.expm1(torch.tensor(max(init_kappa, 1e-3)))).item())
        self.raw_kappa = nn.Parameter(torch.tensor(init_raw_k, dtype=torch.float32))

        # Zero-initialized residual scale gamma_s -> step 0 is bit-exact baseline STFA
        self.gamma = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.mod_conv = nn.Conv2d(channels + 1, channels, kernel_size=1, bias=True)

        self.last_diagnostics = {}

    def compute_mask(self, h, w, pc_range, prior_d_xy, prior_P_xy, prior_theta, wlh, drop_mask=None):
        """Compute BEV soft mask M_t^(s) of shape (B, 1, H, W) in fp32."""
        B = prior_d_xy.shape[0]
        device = prior_d_xy.device
        grid = _make_bev_grid_meters(h, w, pc_range, device)  # (H, W, 2)

        d_xy = prior_d_xy.float()
        theta = prior_theta.float()
        eye2 = torch.eye(2, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)

        if self.mask_mode == 'fixed_circle':
            r2 = self.fixed_radius * self.fixed_radius
            sigma = (r2 + self.cov_eps) * eye2
        else:
            w_box = wlh[:, 0].float().clamp_min(0.3)
            l_box = wlh[:, 1].float().clamp_min(0.3)
            a2 = (self.c_l * l_box) ** 2
            b2 = (self.c_w * w_box) ** 2
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            s00 = cos_t * cos_t * a2 + sin_t * sin_t * b2
            s01 = cos_t * sin_t * (a2 - b2)
            s11 = sin_t * sin_t * a2 + cos_t * cos_t * b2
            sigma_box = torch.stack(
                [torch.stack([s00, s01], dim=-1), torch.stack([s01, s11], dim=-1)],
                dim=-2,
            )

            if self.mask_mode == 'full':
                kappa = F.softplus(self.raw_kappa)
                sigma = sigma_box + kappa * prior_P_xy.float() + self.cov_eps * eye2
            else:
                sigma = sigma_box + self.cov_eps * eye2

        sigma = 0.5 * (sigma + sigma.transpose(-1, -2))
        L = torch.linalg.cholesky(sigma)

        diff = grid.unsqueeze(0) - d_xy.view(B, 1, 1, 2)
        rhs = diff.reshape(B, h * w, 2).transpose(1, 2)
        z = torch.linalg.solve_triangular(L, rhs, upper=False)
        maha2 = (z * z).sum(dim=1).view(B, 1, h, w)
        mask = torch.exp(-0.5 * maha2.clamp_max(50.0))

        if drop_mask is not None:
            dm = drop_mask.view(B, 1, 1, 1)
            mask = torch.where(dm, torch.ones_like(mask), mask)

        return mask

    def forward(self, feat, pc_range, prior_info=None):
        """Modulate BEV feature feat: (B, C, H, W)."""
        if self.mask_mode == 'none' or prior_info is None:
            self.last_diagnostics = {
                'mask_area_ratio': 1.0,
                'gamma': float(self.gamma.item()),
                'kappa': float(F.softplus(self.raw_kappa).item()),
            }
            return feat

        _, _, H, W = feat.shape
        mask = self.compute_mask(
            H,
            W,
            pc_range,
            prior_d_xy=prior_info['d_xy'],
            prior_P_xy=prior_info['P_xy'],
            prior_theta=prior_info['theta'],
            wlh=prior_info['wlh'],
            drop_mask=prior_info.get('drop_mask', None),
        )
        mask_cast = mask.to(feat.dtype)
        mod_in = torch.cat([feat * mask_cast, mask_cast], dim=1)
        out = feat + self.gamma.to(feat.dtype) * self.mod_conv(mod_in)

        with torch.no_grad():
            self.last_diagnostics = {
                'mask_area_ratio': float(mask.mean().item()),
                'gamma': float(self.gamma.item()),
                'kappa': float(F.softplus(self.raw_kappa).item()),
            }
        return out


@MODELS.register_module()
class MaskedSTFA(nn.Module):
    """Symmetric BEV Gaussian masking for STFA:
    - `prev` frame (centered at ref_box origin): deterministic target-footprint mask Sigma_box
      around (0, 0) to suppress neighboring cars in prev_pc.
    - `curr` frame: uncertainty-expanded mask Sigma_box + kappa_s * P_bar_xy around d_bar_xy.

    All residual scales gamma_s are zero-initialized so step 0 matches baseline STFA bit-for-bit.
    """

    def __init__(
        self,
        point_cloud_range=(-4.8, -4.8, -1.5, 4.8, 4.8, 1.5),
        mask_mode='full',
        mask_prev=True,
        c_l=0.5,
        c_w=0.5,
        fixed_radius=1.8,
        init_kappa=1.0,
    ):
        super().__init__()
        self.point_cloud_range = list(point_cloud_range)
        self.mask_mode = mask_mode
        self.mask_prev = bool(mask_prev)

        # Identical layers & names to original STFA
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

        # Current-frame uncertainty-adaptive masks
        self.mask0 = GaussianBEVMask(128, mask_mode=mask_mode, c_l=c_l, c_w=c_w,
                                     fixed_radius=fixed_radius, init_kappa=init_kappa)
        self.mask1 = GaussianBEVMask(256, mask_mode=mask_mode, c_l=c_l, c_w=c_w,
                                     fixed_radius=fixed_radius, init_kappa=init_kappa)
        self.mask2 = GaussianBEVMask(256, mask_mode=mask_mode, c_l=c_l, c_w=c_w,
                                     fixed_radius=fixed_radius, init_kappa=init_kappa)

        # Previous-frame centered target-footprint masks (Sigma_box at origin)
        prev_mode = 'none' if mask_mode == 'none' else ('fixed_circle' if mask_mode == 'fixed_circle' else 'box_only')
        self.prev_mask0 = GaussianBEVMask(128, mask_mode=prev_mode, c_l=c_l, c_w=c_w, fixed_radius=fixed_radius)
        self.prev_mask1 = GaussianBEVMask(256, mask_mode=prev_mode, c_l=c_l, c_w=c_w, fixed_radius=fixed_radius)
        self.prev_mask2 = GaussianBEVMask(256, mask_mode=prev_mode, c_l=c_l, c_w=c_w, fixed_radius=fixed_radius)

    def set_mask_mode(self, mask_mode: str):
        if mask_mode not in GaussianBEVMask.VALID_MODES:
            raise ValueError(f'Invalid mask_mode: {mask_mode}')
        self.mask_mode = mask_mode
        prev_mode = 'none' if mask_mode == 'none' else ('fixed_circle' if mask_mode == 'fixed_circle' else 'box_only')
        for m in (self.mask0, self.mask1, self.mask2):
            m.mask_mode = mask_mode
        for pm in (self.prev_mask0, self.prev_mask1, self.prev_mask2):
            pm.mask_mode = prev_mode

    def get_diagnostics(self):
        out = {}
        for idx, m in enumerate((self.mask0, self.mask1, self.mask2)):
            for k, v in m.last_diagnostics.items():
                out[f's{idx}_{k}'] = v
        return out

    @staticmethod
    def _build_prev_prior(prior_info):
        if prior_info is None:
            return None
        d_xy = prior_info['d_xy']
        B = d_xy.shape[0]
        device = d_xy.device
        return {
            'd_xy': torch.zeros(B, 2, device=device, dtype=torch.float32),
            'P_xy': torch.zeros(B, 2, 2, device=device, dtype=torch.float32),
            'theta': torch.zeros(B, device=device, dtype=torch.float32),
            'wlh': prior_info['wlh'],
            'drop_mask': prior_info.get('drop_mask', None),
        }

    def forward(self, stack_feats, prior_info=None):
        prev_prior = self._build_prev_prior(prior_info) if self.mask_prev else None

        s0_prev, s0_curr = stack_feats.chunk(2, dim=0)
        if self.mask_prev:
            s0_prev = self.prev_mask0(s0_prev, self.point_cloud_range, prev_prior)
        s0_curr = self.mask0(s0_curr, self.point_cloud_range, prior_info)
        f0 = torch.cat([s0_prev, s0_curr], dim=1)

        stack_feats = self.conv1(stack_feats)
        s1_prev, s1_curr = stack_feats.chunk(2, dim=0)
        if self.mask_prev:
            s1_prev = self.prev_mask1(s1_prev, self.point_cloud_range, prev_prior)
        s1_curr = self.mask1(s1_curr, self.point_cloud_range, prior_info)
        f1 = torch.cat([s1_prev, s1_curr], dim=1)

        stack_feats = self.conv2(stack_feats)
        s2_prev, s2_curr = stack_feats.chunk(2, dim=0)
        if self.mask_prev:
            s2_prev = self.prev_mask2(s2_prev, self.point_cloud_range, prev_prior)
        s2_curr = self.mask2(s2_curr, self.point_cloud_range, prior_info)
        f2 = torch.cat([s2_prev, s2_curr], dim=1)

        cat_feats = f1 + self.fuse1(f0)
        cat_feats = f2 + self.fuse2(cat_feats)
        cat_feats = self.fuse3(cat_feats)
        return cat_feats
