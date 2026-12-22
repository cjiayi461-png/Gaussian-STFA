import math
import numpy as np
import torch
import torch.nn as nn
from mmengine.model import BaseModel
from mmengine.registry import MODELS

from datasets import points_utils
from datasets.metrics import estimateAccuracy, estimateOverlap
from .diff_kalman import DiffKalmanGate


@MODELS.register_module()
class ProbSiamMo(BaseModel):
    """Gaussian-Loop (Prob-SiamMo): Full-covariance observation head + differentiable
    Kalman gate + uncertainty-driven anisotropic Gaussian BEV soft mask.

    Compatible with baseline SiamMo checkpoints for warm-starting (strict=False).
    """

    def __init__(
        self,
        backbone=None,
        fuser=None,
        head=None,
        kalman_cfg=None,
        cfg=None,
    ):
        super().__init__()
        self.config = cfg
        self.backbone = MODELS.build(backbone)
        self.fuse = MODELS.build(fuser)
        self.head = MODELS.build(head)

        k_cfg = dict(kalman_cfg) if kalman_cfg is not None else dict()
        self.kalman = DiffKalmanGate(**k_cfg)

        self.prior_dropout = float(cfg.get('prior_dropout', 0.2)) if cfg is not None else 0.2
        self.sim_prior_std_range = (
            tuple(cfg.get('sim_prior_std_range', (0.15, 0.90)))
            if cfg is not None
            else (0.15, 0.90)
        )
        self.sim_prior_yaw_std = float(cfg.get('sim_prior_yaw_std', 0.12)) if cfg is not None else 0.12

        if cfg.box_aware:
            self.wlh_mlp = nn.Sequential(
                nn.Linear(3, 128),
                nn.SyncBatchNorm(128, eps=1e-3, momentum=0.01),
                nn.ReLU(True),
                nn.Linear(128, 512),
            )

    def forward(self, inputs, data_samples=None, mode: str = 'predict', **kwargs):
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs)
        else:
            raise RuntimeError(
                f'Invalid mode "{mode}". Only supports loss and predict mode.'
            )

    def get_feats(self, inputs, wlh=None, prior_info=None):
        prev_points = inputs['prev_points']
        this_points = inputs['this_points']
        stack_points = prev_points + this_points

        stack_feats = self.backbone(stack_points)
        if prior_info is not None and hasattr(self.fuse, 'mask0'):
            cat_feats = self.fuse(stack_feats, prior_info=prior_info)
        else:
            cat_feats = self.fuse(stack_feats)
        results = self.head(cat_feats, wlh)
        return results

    def _simulate_training_prior(self, gt_boxes: torch.Tensor, wlh_raw: torch.Tensor):
        """Construct leak-free simulated closed-loop prior (d_bar_xy, P_bar_xy, theta_bar)
        during single-step training with Prior Dropout (default 20%)."""
        B = gt_boxes.shape[0]
        device = gt_boxes.device
        std_lo, std_hi = self.sim_prior_std_range

        # Sample anisotropic 2D prior covariance P_bar_xy = R(phi) diag(s1^2, s2^2) R(phi)^T
        s1 = torch.empty(B, device=device).uniform_(std_lo, std_hi)
        s2 = torch.empty(B, device=device).uniform_(std_lo, std_hi)
        phi = torch.empty(B, device=device).uniform_(-math.pi, math.pi)
        c, s = torch.cos(phi), torch.sin(phi)
        s1_2, s2_2 = s1 * s1, s2 * s2
        p00 = c * c * s1_2 + s * s * s2_2
        p01 = c * s * (s1_2 - s2_2)
        p11 = s * s * s1_2 + c * c * s2_2
        P_xy = torch.stack(
            [torch.stack([p00, p01], dim=-1), torch.stack([p01, p11], dim=-1)],
            dim=-2,
        )  # (B, 2, 2)

        # Sample perturbation eps ~ N(0, P_xy)
        L_p = torch.linalg.cholesky(P_xy + 1e-5 * torch.eye(2, device=device).unsqueeze(0))
        noise = torch.bmm(L_p, torch.randn(B, 2, 1, device=device)).squeeze(-1)
        d_xy = gt_boxes[:, :2] + noise

        theta_gt_rad = gt_boxes[:, 3] * (math.pi / 180.0)
        theta_bar = theta_gt_rad + torch.randn(B, device=device) * self.sim_prior_yaw_std
        drop_mask = torch.rand(B, device=device) < self.prior_dropout

        return {
            'd_xy': d_xy,
            'P_xy': P_xy,
            'theta': theta_bar,
            'wlh': wlh_raw,
            'drop_mask': drop_mask,
        }

    def loss(self, inputs, data_samples):
        wlh_raw = torch.stack(inputs['wlh']).float()
        gt_boxes = torch.stack(data_samples['box_label']).float()
        wlh = self.wlh_mlp(wlh_raw) if self.config.box_aware else None
        prior_info = self._simulate_training_prior(gt_boxes, wlh_raw)

        results = self.get_feats(inputs, wlh=wlh, prior_info=prior_info)
        losses = dict()
        losses.update(self.head.loss(results, data_samples))
        return losses

    def get_diagnostics(self):
        out = {}
        if hasattr(self.fuse, 'get_diagnostics'):
            out.update(self.fuse.get_diagnostics())
        if hasattr(self.head, 'last_diagnostics'):
            out.update(self.head.last_diagnostics)
        if hasattr(self.kalman, 'last_diagnostics'):
            out.update(self.kalman.last_diagnostics)
        return out

    def predict(self, inputs):
        ious = []
        distances = []
        results_bbs = []
        device = next(self.parameters()).device

        wlh_raw = torch.as_tensor(inputs[0]['3d_bbox'].wlh, dtype=torch.float32, device=device).unsqueeze(0)
        wlh = self.wlh_mlp(wlh_raw) if self.config.box_aware else None

        v_prev, P_prev = self.kalman.init_state(batch_size=1, device=device)

        for frame_id in range(len(inputs)):
            this_bb = inputs[frame_id]['3d_bbox']
            if frame_id == 0:
                results_bbs.append(this_bb)
            else:
                data_dict, ref_bb, is_zero_echo = self.build_input_dict(
                    inputs, frame_id, results_bbs, return_zero_echo=True
                )
                # 1. Extrapolate closed-loop prior (d_bar, P_bar) in (m, m, rad)
                d_bar, P_bar = self.kalman.predict_prior(v_prev, P_prev)
                prior_info = {
                    'd_xy': d_bar[:, :2],
                    'P_xy': P_bar[:, :2, :2],
                    'theta': d_bar[:, 2],
                    'wlh': wlh_raw,
                }

                # 2. Forward backbone + MaskedSTFA + CovSimpleHead
                results = self.get_feats(data_dict, wlh=wlh, prior_info=prior_info)
                coors = results['coors'][0]  # [dx, dy, dz, dyaw_deg]
                R_obs = results['R_xytheta']  # (1, 3, 3)

                y_obs = torch.stack(
                    [coors[0], coors[1], coors[3] * (math.pi / 180.0)], dim=-1
                ).unsqueeze(0).float()

                # 3. Differentiable Kalman update (coasts on prior if zero echo)
                zero_t = torch.tensor([is_zero_echo], dtype=torch.bool, device=device)
                d_post, P_post = self.kalman.update(
                    d_bar, P_bar, y_obs, R_obs, is_zero_echo=zero_t
                )

                v_prev, P_prev = d_post.detach(), P_post.detach()

                dx = float(d_post[0, 0].item())
                dy = float(d_post[0, 1].item())
                dz = 0.0 if is_zero_echo else float(coors[2].item())
                deg = float(d_post[0, 2].item() * (180.0 / math.pi))

                candidate_box = points_utils.getOffsetBB(
                    ref_bb,
                    [dx, dy, dz, deg],
                    degrees=True,
                    use_z=True,
                    limit_box=False,
                )
                results_bbs.append(candidate_box)

            this_overlap = estimateOverlap(this_bb, results_bbs[-1], dim=3, up_axis=[0, 0, 1])
            this_accuracy = estimateAccuracy(this_bb, results_bbs[-1], dim=3, up_axis=[0, 0, 1])
            ious.append(this_overlap)
            distances.append(this_accuracy)
        return ious, distances

    def build_input_dict(self, sequence, frame_id, results_bbs, return_zero_echo=False):
        assert frame_id > 0, 'no need to construct an input_dict at frame 0'
        device = next(self.parameters()).device

        prev_frame = sequence[frame_id - 1]
        this_frame = sequence[frame_id]

        prev_pc = prev_frame['pc']
        this_pc = this_frame['pc']
        ref_box = results_bbs[-1]

        prev_frame_pc = points_utils.crop_pc_in_range(prev_pc, ref_box, self.config.point_cloud_range)
        this_frame_pc = points_utils.crop_pc_in_range(this_pc, ref_box, self.config.point_cloud_range)

        prev_points = prev_frame_pc.points.T
        this_points = this_frame_pc.points.T

        is_zero_echo = this_points.shape[0] < 1
        if prev_points.shape[0] < 1:
            prev_points = np.zeros((1, 3), dtype='float32')
        if this_points.shape[0] < 1:
            this_points = np.zeros((1, 3), dtype='float32')

        data_dict = {
            'prev_points': [torch.as_tensor(prev_points, dtype=torch.float32, device=device)],
            'this_points': [torch.as_tensor(this_points, dtype=torch.float32, device=device)],
        }
        if return_zero_echo:
            return data_dict, results_bbs[-1], is_zero_echo
        return data_dict, results_bbs[-1]
