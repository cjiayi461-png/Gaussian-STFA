import torch
import torch.nn as nn
import torch.nn.functional as F

from .cov_simple_head import wrap_angle_rad


class DiffKalmanGate(nn.Module):
    """Lightweight differentiable 3-DoF planar Kalman filter with local-frame rotation,
    Mahalanobis outlier gating, zero-echo coasting, and Joseph-form covariance update.

    State is relative frame-to-frame planar displacement v = [dx, dy, dtheta]
    in (meters, meters, radians) expressed in the previous predicted box's local frame.
    """

    VALID_MODES = ('none', 'fixed_kf', 'learned_kf')

    def __init__(
        self,
        filter_mode: str = 'learned_kf',
        init_rho: float = 0.85,
        init_eta: float = 0.5,
        init_q=(0.25, 0.25, 0.08),
        init_alpha: float = 0.5,
        tau: float = 7.81,
        fixed_r_diag=(0.20, 0.20, 0.06),
        init_p_diag=(0.50, 0.50, 0.15),
        eps: float = 1e-5,
    ):
        super().__init__()
        if filter_mode not in self.VALID_MODES:
            raise ValueError(f'Invalid filter_mode "{filter_mode}". Choose from {self.VALID_MODES}.')
        self.filter_mode = filter_mode
        self.tau = float(tau)
        self.eps = float(eps)

        # Velocity damping rho in (0, 1)
        rho_logit = float(torch.logit(torch.tensor(init_rho)).item())
        self.raw_rho = nn.Parameter(torch.tensor(rho_logit, dtype=torch.float32))

        # Frame-rotation blend eta in (0, 1): 0 = world-inertial rotation R(-dtheta),
        # 1 = body-fixed constant turn-rate unicycle; 0.5 = half-angle chord prior.
        eta_logit = float(torch.logit(torch.tensor(init_eta)).item())
        self.raw_eta = nn.Parameter(torch.tensor(eta_logit, dtype=torch.float32))

        # Process noise stds q = (q_x, q_y, q_theta) > 0
        q_init = torch.tensor(init_q, dtype=torch.float32)
        self.raw_q = nn.Parameter(torch.log(torch.expm1(q_init.clamp_min(1e-3))))

        # Mahalanobis outlier inflation alpha > 0
        alpha_init = float(torch.log(torch.expm1(torch.tensor(max(init_alpha, 1e-3)))).item())
        self.raw_alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

        self.register_buffer(
            'fixed_R', torch.diag(torch.tensor(fixed_r_diag, dtype=torch.float32) ** 2)
        )
        self.register_buffer(
            'init_P', torch.diag(torch.tensor(init_p_diag, dtype=torch.float32) ** 2)
        )

        self.last_diagnostics = {}

    def init_state(self, batch_size: int = 1, device=None):
        """Return initial (v_prev, P_prev) for frame 0 of a tracklet."""
        v0 = torch.zeros(batch_size, 3, device=device, dtype=torch.float32)
        P0 = self.init_P.to(device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1, -1).clone()
        return v0, P0

    def predict_prior(self, v_prev: torch.Tensor, P_prev: torch.Tensor):
        """Extrapolate prior into the new ref_box local frame rotated by +v_prev[:, 2]:
        F = rho * diag(R(-(1 - eta) * dtheta_prev), 1)
        d_bar = F @ v_prev,  P_bar = F @ P_prev @ F^T + Q
        """
        B = v_prev.shape[0]
        device = v_prev.device
        rho = torch.sigmoid(self.raw_rho)
        eta = torch.sigmoid(self.raw_eta)
        q = F.softplus(self.raw_q) + 1e-4
        Q = torch.diag(q * q).unsqueeze(0)  # (1, 3, 3)

        rot_angle = -(1.0 - eta) * v_prev[:, 2]  # -(1-eta) * dtheta_{t-1}
        c = torch.cos(rot_angle)
        s = torch.sin(rot_angle)

        # Active rotation by rot_angle: [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        zeros = torch.zeros_like(c)
        ones = torch.ones_like(c)
        F_rot = torch.stack(
            [
                torch.stack([c, -s, zeros], dim=-1),
                torch.stack([s, c, zeros], dim=-1),
                torch.stack([zeros, zeros, ones], dim=-1),
            ],
            dim=-2,
        )  # (B, 3, 3)
        F_mat = rho * F_rot

        d_bar = torch.bmm(F_mat, v_prev.unsqueeze(-1)).squeeze(-1)
        P_bar = torch.bmm(torch.bmm(F_mat, P_prev), F_mat.transpose(-1, -2)) + Q.to(device)
        P_bar = 0.5 * (P_bar + P_bar.transpose(-1, -2))
        return d_bar, P_bar

    def update(
        self,
        d_bar: torch.Tensor,
        P_bar: torch.Tensor,
        y_obs: torch.Tensor,
        R_obs: torch.Tensor,
        is_zero_echo=None,
    ):
        """Closed-form Joseph update with Mahalanobis gating and zero-echo coasting."""
        B = y_obs.shape[0]
        device = y_obs.device
        eye3 = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)

        if self.filter_mode == 'none':
            self.last_diagnostics = {'trace_K': 3.0, 'maha_d2': 0.0, 'zero_echo_coast': 0.0}
            return y_obs, R_obs

        R_use = (
            self.fixed_R.to(device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
            if self.filter_mode == 'fixed_kf'
            else R_obs.float()
        )

        e_xy = y_obs[:, :2] - d_bar[:, :2]
        e_th = wrap_angle_rad(y_obs[:, 2] - d_bar[:, 2])
        e = torch.cat([e_xy, e_th.unsqueeze(-1)], dim=-1)

        S = P_bar + R_use + self.eps * eye3
        S = 0.5 * (S + S.transpose(-1, -2))
        L_S = torch.linalg.cholesky(S)
        z = torch.linalg.solve_triangular(L_S, e.unsqueeze(-1), upper=False).squeeze(-1)
        maha_d2 = (z * z).sum(dim=-1)

        alpha = F.softplus(self.raw_alpha)
        inflate = 1.0 + alpha * F.relu(maha_d2 - self.tau)
        R_tilde = R_use * inflate.view(B, 1, 1)

        S_tilde = P_bar + R_tilde + self.eps * eye3
        S_tilde = 0.5 * (S_tilde + S_tilde.transpose(-1, -2))
        L_St = torch.linalg.cholesky(S_tilde)
        K_T = torch.cholesky_solve(P_bar.transpose(-1, -2), L_St)
        K = K_T.transpose(-1, -2)

        zero_coast_rate = 0.0
        if is_zero_echo is not None:
            mask = is_zero_echo.to(device=device, dtype=torch.bool).view(B, 1, 1)
            K = torch.where(mask, torch.zeros_like(K), K)
            zero_coast_rate = float(is_zero_echo.float().mean().item())

        d_post = d_bar + torch.bmm(K, e.unsqueeze(-1)).squeeze(-1)
        d_post = torch.cat([d_post[:, :2], wrap_angle_rad(d_post[:, 2]).unsqueeze(-1)], dim=-1)

        I_minus_K = eye3 - K
        P_post = (
            torch.bmm(torch.bmm(I_minus_K, P_bar), I_minus_K.transpose(-1, -2))
            + torch.bmm(torch.bmm(K, R_tilde), K.transpose(-1, -2))
        )
        P_post = 0.5 * (P_post + P_post.transpose(-1, -2)) + self.eps * eye3

        with torch.no_grad():
            tr_K = torch.diagonal(K, dim1=-2, dim2=-1).sum(dim=-1).mean()
            self.last_diagnostics = {
                'trace_K': float(tr_K.item()),
                'maha_d2': float(maha_d2.mean().item()),
                'zero_echo_coast': zero_coast_rate,
            }

        return d_post, P_post
