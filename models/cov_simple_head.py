import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.registry import MODELS


def wrap_angle_rad(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle tensor in radians to [-pi, pi] smoothly."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


@MODELS.register_module()
class CovSimpleHead(nn.Module):
    """Full-covariance (x, y, theta) + independent z motion regression head with beta-NLL.

    Outputs `coors` in SiamMo's native units: [dx (m), dy (m), dz (m), dyaw (degrees)].
    Internally constructs the 3x3 SPD covariance matrix R_t in metric/radian units
    (m, m, rad) via Cholesky factorization L_t L_t^T + eps * I.
    """

    def __init__(
        self,
        cov_mode: str = 'full',
        beta: float = 0.5,
        lambda_z: float = 0.5,
        lambda_anc: float = 0.25,
        sigma_min: float = 0.02,
        sigma_max: float = 3.0,
        c_off: float = 0.5,
        cov_eps: float = 1e-4,
    ):
        super().__init__()
        if cov_mode not in ('full', 'diag'):
            raise ValueError(f'Invalid cov_mode "{cov_mode}". Use "full" or "diag".')
        self.cov_mode = cov_mode
        self.beta = beta
        self.lambda_z = lambda_z
        self.lambda_anc = lambda_anc
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.c_off = c_off
        self.cov_eps = cov_eps

        # 4 mean coors + 3 L_diag + 3 L_off + 1 z_scale = 11 outputs
        self.regression_head = nn.Sequential(
            nn.Linear(512, 256, bias=False),
            nn.SyncBatchNorm(256, eps=1e-3, momentum=0.01),
            nn.ReLU(True),
            nn.Linear(256, 128, bias=False),
            nn.SyncBatchNorm(128, eps=1e-3, momentum=0.01),
            nn.ReLU(True),
            nn.Linear(128, 11),
        )
        # Mild conservative init for covariance params so initial R_t is well-conditioned
        with torch.no_grad():
            self.regression_head[-1].bias[4:7].fill_(0.0)   # softplus(0) ~ 0.69
            self.regression_head[-1].bias[7:10].fill_(0.0)  # off-diag = 0
            self.regression_head[-1].bias[10].fill_(0.0)    # z scale ~ 0.69

        self.last_diagnostics = {}

    def _build_cholesky_and_cov(self, l_diag_raw, l_off_raw, z_raw):
        """Construct lower-triangular L_t (B, 3, 3), SPD R_t (B, 3, 3), and var_z (B,)."""
        B = l_diag_raw.shape[0]
        l_diag = torch.clamp(
            F.softplus(l_diag_raw.float()) + self.sigma_min,
            min=self.sigma_min,
            max=self.sigma_max,
        )  # (B, 3)

        L = torch.zeros(B, 3, 3, device=l_diag.device, dtype=torch.float32)
        L[:, 0, 0] = l_diag[:, 0]
        L[:, 1, 1] = l_diag[:, 1]
        L[:, 2, 2] = l_diag[:, 2]

        if self.cov_mode == 'full':
            l_off = torch.tanh(l_off_raw.float()) * self.c_off  # (B, 3)
            L[:, 1, 0] = l_off[:, 0]
            L[:, 2, 0] = l_off[:, 1]
            L[:, 2, 1] = l_off[:, 2]

        eye3 = torch.eye(3, device=L.device, dtype=torch.float32).unsqueeze(0)
        R = torch.bmm(L, L.transpose(1, 2)) + self.cov_eps * eye3
        # Re-factorize with eps included so triangular solve is exact for R_t
        L_spd = torch.linalg.cholesky(R)

        sigma_z = torch.clamp(
            F.softplus(z_raw.float()) + self.sigma_min,
            min=self.sigma_min,
            max=self.sigma_max,
        )
        var_z = sigma_z * sigma_z + self.cov_eps
        return L_spd, R, var_z

    def forward(self, feats, wlh=None):
        if wlh is not None:
            feats = feats + wlh
        res = self.regression_head(feats)
        coors = res[:, :4]  # [dx (m), dy (m), dz (m), dyaw (deg)]
        L_spd, R, var_z = self._build_cholesky_and_cov(res[:, 4:7], res[:, 7:10], res[:, 10])
        return {
            'coors': coors,
            'L_xytheta': L_spd,
            'R_xytheta': R,
            'var_z': var_z,
        }

    def loss(self, results, data_samples):
        pred_coors = results['coors'].float()
        L_spd = results['L_xytheta'].float()  # (B, 3, 3)
        R = results['R_xytheta'].float()      # (B, 3, 3)
        var_z = results['var_z'].float()      # (B,)
        gt_coors = torch.stack(data_samples['box_label']).float()

        # Planar residual in (m, m, rad) with wrapped yaw difference
        dx = gt_coors[:, 0] - pred_coors[:, 0]
        dy = gt_coors[:, 1] - pred_coors[:, 1]
        dtheta = wrap_angle_rad((gt_coors[:, 3] - pred_coors[:, 3]) * (math.pi / 180.0))
        delta = torch.stack([dx, dy, dtheta], dim=-1)  # (B, 3)

        # Solve L_spd * z = delta without explicit matrix inverse
        z = torch.linalg.solve_triangular(L_spd, delta.unsqueeze(-1), upper=False).squeeze(-1)
        maha2 = (z * z).sum(dim=-1)  # (B,)
        log_det = 2.0 * torch.log(torch.diagonal(L_spd, dim1=-2, dim2=-1).clamp_min(1e-6)).sum(dim=-1)

        nll_planar = 0.5 * (maha2 + log_det)  # (B,)

        # beta-NLL weighting: sg(|R_t|^(beta / 3))
        if self.beta > 0.0:
            beta_weight = torch.exp((self.beta / 3.0) * log_det).detach().clamp(1e-4, 1e4)
            loss_planar = (beta_weight * nll_planar).mean()
        else:
            loss_planar = nll_planar.mean()

        # Independent z beta-NLL
        dz = gt_coors[:, 2] - pred_coors[:, 2]
        nll_z = 0.5 * ((dz * dz) / var_z + torch.log(var_z))
        if self.beta > 0.0:
            beta_w_z = (var_z ** self.beta).detach().clamp(1e-4, 1e4)
            loss_z = (beta_w_z * nll_z).mean()
        else:
            loss_z = nll_z.mean()

        # SmoothL1 anchor on planar + z residuals
        loss_anc = F.smooth_l1_loss(delta, torch.zeros_like(delta)) + 0.5 * F.smooth_l1_loss(
            dz, torch.zeros_like(dz)
        )

        total_loss = loss_planar + self.lambda_z * loss_z + self.lambda_anc * loss_anc

        # Lightweight diagnostics
        with torch.no_grad():
            err_xy = torch.sqrt(dx * dx + dy * dy + 1e-8)
            std_xy = torch.sqrt((R[:, 0, 0] + R[:, 1, 1]).clamp_min(1e-8))
            # Pearson correlation between XY error and predicted XY std
            e_c = err_xy - err_xy.mean()
            s_c = std_xy - std_xy.mean()
            denom = torch.sqrt((e_c * e_c).sum() * (s_c * s_c).sum() + 1e-8)
            corr = float((e_c * s_c).sum().item() / denom.item()) if err_xy.numel() > 1 else 0.0

            # 2x2 XY eigenvalue ratio (anisotropy of learned observation covariance)
            eigvals = torch.linalg.eigvalsh(R[:, :2, :2]).clamp_min(1e-6)
            aniso = torch.sqrt(eigvals[:, 1] / eigvals[:, 0]).mean()

            self.last_diagnostics = {
                'nll_planar': float(nll_planar.mean().item()),
                'err_std_corr': corr,
                'obs_aniso_ratio': float(aniso.item()),
                'obs_std_xy_m': float(std_xy.mean().item()),
            }

        return {
            'regression_loss': total_loss,
            'nll_planar': nll_planar.mean().detach(),
            'loss_anc': loss_anc.detach(),
        }
