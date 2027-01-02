import math
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.registry import MODELS

from .voxelnet import (
    _HAS_SPCONV_BACKEND,
    ConvReluBN3d,
    DynamicSimpleVFE,
    PureDynamicSimpleVFE,
    PureVoxelization,
    _PureConv2dBNReLU,
)

if _HAS_SPCONV_BACKEND:
    from mmcv.cnn import ConvModule
    from mmdet3d.models.data_preprocessors.voxelize import VoxelizationByGridShape
    from mmdet3d.models.layers import make_sparse_convmodule
    from mmdet3d.models.layers.spconv import IS_SPCONV2_AVAILABLE

    if IS_SPCONV2_AVAILABLE:
        from spconv.pytorch import SparseConvTensor
    else:
        from mmcv.ops import SparseConvTensor


VALID_AGG_MODES = (
    'hard_mean',          # Arm 0: Original VoxelNet hard XYZ-mean VFE (0 extra params)
    'ctrl_a_geom',        # Arm 1: Control A - Local 3D neighborhood geometry + hard 1-cell assignment
    'ctrl_b0_trilinear',  # Arm 2: Control B0 - Soft trilinear splatting [M_v, R_v, F_v, real_occ]
    'method_b_3dgs',      # Arm 3: Method B - Neighborhood-adaptive anisotropic 3D Gaussian splatting
)


def _pack_bzyx_keys(coors_bzyx: torch.Tensor) -> torch.Tensor:
    """Pack (N, 4) integer coordinates [b, z, y, x] into unique sorted-searchable int64 keys."""
    b = coors_bzyx[:, 0].to(torch.int64)
    z = coors_bzyx[:, 1].to(torch.int64)
    y = coors_bzyx[:, 2].to(torch.int64)
    x = coors_bzyx[:, 3].to(torch.int64)
    return (b << 42) | (z << 28) | (y << 14) | x


def _lookup_sorted_keys(sorted_keys: torch.Tensor, sorted_order: torch.Tensor, query_keys: torch.Tensor):
    """Vectorized O(Q log M) exact key lookup into sorted_keys.

    Returns:
        matched_idx: same shape as query_keys, index into original (unsorted) table (0 if unmatched)
        found_mask: bool tensor of same shape, True iff query_key exists in sorted_keys
    """
    m_len = sorted_keys.numel()
    if m_len == 0:
        return torch.zeros_like(query_keys, dtype=torch.long), torch.zeros_like(query_keys, dtype=torch.bool)
    q_flat = query_keys.reshape(-1)
    pos = torch.searchsorted(sorted_keys, q_flat).clamp(0, m_len - 1)
    found = sorted_keys[pos] == q_flat
    orig_idx = torch.where(found, sorted_order[pos], torch.zeros_like(pos))
    return orig_idx.reshape_as(query_keys), found.reshape_as(query_keys)


def _replace_spconv_features(sp_tensor, new_feats: torch.Tensor):
    if hasattr(sp_tensor, 'replace_feature'):
        return sp_tensor.replace_feature(new_feats)
    sp_tensor.features = new_feats
    return sp_tensor


class PointToStride2Aggregator(nn.Module):
    """Raw-point bypass into stride-2 sparse voxel block (`down1`, 32 channels).

    Implements the unified algebraic moment conservation framework from the 2026-12-28 note:
        M_v = sum_i w_{iv},
        R_v = sum_i w_{iv} (p_i - c_v),
        F_v = (sum_i w_{iv} f_i) / max(M_v, eps),
    guaranteeing sum_v (M_v c_v + R_v) == sum_i p_i across ALL active points for
    `ctrl_a_geom`, `ctrl_b0_trilinear`, and `method_b_3dgs` with IDENTICAL parameter count!
    """

    def __init__(
        self,
        point_cloud_range,
        voxel_size,
        grid_size,
        agg_mode: str = 'method_b_3dgs',
        pt_feat_dim: int = 16,
        out_channels: int = 32,
        min_support_pts: int = 4,
        sigma_iso_cells: float = 0.55,
        sigma_min_cells: float = 0.40,
        sigma_max_cells: float = 1.15,
        sigma_scale_alpha: float = 1.60,
        mass_eps: float = 1e-5,
    ):
        super().__init__()
        if agg_mode not in ('ctrl_a_geom', 'ctrl_b0_trilinear', 'method_b_3dgs'):
            raise ValueError(f'PointToStride2Aggregator invalid agg_mode: {agg_mode}')

        self.agg_mode = agg_mode
        self.pt_feat_dim = pt_feat_dim
        self.out_channels = out_channels
        self.min_support_pts = int(min_support_pts)
        self.sigma_iso_cells = float(sigma_iso_cells)
        self.sigma_min_cells = float(sigma_min_cells)
        self.sigma_max_cells = float(sigma_max_cells)
        self.sigma_scale_alpha = float(sigma_scale_alpha)
        self.mass_eps = float(mass_eps)

        self.register_buffer('pc_min', torch.tensor(point_cloud_range[:3], dtype=torch.float32), persistent=False)
        self.register_buffer('pc_max', torch.tensor(point_cloud_range[3:], dtype=torch.float32), persistent=False)
        self.register_buffer('voxel_size', torch.tensor(voxel_size, dtype=torch.float32), persistent=False)
        # grid_size is [D, H, W] = [21, 128, 128] -> down1 shape is [11, 64, 64]
        self.grid_dhw = [int(x) for x in grid_size]
        self.s1_dhw = [(d - 1) // 2 + 1 for d in self.grid_dhw]

        # 27 relative integer offsets for 3x3x3 neighborhood in (dz, dy, dx)
        offs = torch.tensor([-1, 0, 1], dtype=torch.long)
        dz, dy, dx = torch.meshgrid(offs, offs, offs, indexing='ij')
        rel_27 = torch.stack([dz.reshape(-1), dy.reshape(-1), dx.reshape(-1)], dim=-1)  # (27, 3)
        self.register_buffer('rel_27_zyx', rel_27, persistent=False)

        # 8 relative corners {0, 1}^3 for exact trilinear interpolation
        c01 = torch.tensor([0, 1], dtype=torch.long)
        cz, cy, cx = torch.meshgrid(c01, c01, c01, indexing='ij')
        rel_8 = torch.stack([cz.reshape(-1), cy.reshape(-1), cx.reshape(-1)], dim=-1)  # (8, 3)
        self.register_buffer('rel_8_zyx', rel_8, persistent=False)

        # Learnable point geometry encoder (strictly outside no_grad voxelize!)
        # Input per valid point:
        #   [sub_fine_offset(3), rel_nbr_offset(3), log1p(nbr_count)(1),
        #    cov_diag(3), cov_offdiag(3), support_gate(1)] = 14 dims
        self.point_mlp = nn.Sequential(
            nn.Linear(14, 32, bias=False),
            nn.LayerNorm(32),
            nn.ReLU(inplace=True),
            nn.Linear(32, pt_feat_dim, bias=True),
        )

        # Residual projection on active down1 voxels:
        #   [log1p(M_v)(1), R_v_norm(3), F_v(pt_feat_dim), real_occ_v(1)] = pt_feat_dim + 5
        in_res = pt_feat_dim + 5
        self.res_proj = nn.Sequential(
            nn.Linear(in_res, out_channels, bias=False),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels, out_channels, bias=True),
        )
        # Zero-init final residual projection so step 0 matches baseline VoxelNet identically
        nn.init.zeros_(self.res_proj[-1].weight)
        nn.init.zeros_(self.res_proj[-1].bias)

        self.last_diagnostics = {}

    def _extract_valid_points(self, points_list, device):
        """Filter out SiamMo's empty-cloud placeholder zeros((1, 3)) and out-of-range points."""
        pc_min = self.pc_min.to(device)
        pc_max = self.pc_max.to(device)
        pts_out = []
        b_out = []
        for b_idx, pts in enumerate(points_list):
            if pts is None or pts.numel() == 0:
                continue
            p = pts[:, :3].to(device=device, dtype=torch.float32)
            # Detect SiamMo dummy empty placeholder: shape (1, 3) of exact zeros
            if p.shape[0] == 1 and float(p.abs().sum().item()) < 1e-8:
                continue
            in_range = (
                (p[:, 0] >= pc_min[0])
                & (p[:, 0] < pc_max[0])
                & (p[:, 1] >= pc_min[1])
                & (p[:, 1] < pc_max[1])
                & (p[:, 2] >= pc_min[2])
                & (p[:, 2] < pc_max[2])
            )
            if bool(in_range.any()):
                p_v = p[in_range]
                pts_out.append(p_v)
                b_out.append(torch.full((p_v.shape[0],), b_idx, device=device, dtype=torch.long))
        if not pts_out:
            return None, None
        return torch.cat(pts_out, dim=0), torch.cat(b_out, dim=0)

    def _compute_local_3d_neighborhood(self, pts_xyz: torch.Tensor, b_idx: torch.Tensor):
        """Vectorized O(N) local 3x3x3 fine-voxel neighborhood moments & 3D surface precision matrices."""
        device = pts_xyz.device
        pc_min = self.pc_min
        dv = self.voxel_size  # (3,) [vx, vy, vz]
        s1_step = 2.0 * dv    # stride-2 cell spacing in meters
        d0, h0, w0 = self.grid_dhw

        # Fine voxel integer coordinates
        fine_xyz = torch.floor((pts_xyz - pc_min) / dv).long()
        fx = fine_xyz[:, 0].clamp(0, w0 - 1)
        fy = fine_xyz[:, 1].clamp(0, h0 - 1)
        fz = fine_xyz[:, 2].clamp(0, d0 - 1)
        fine_bzyx = torch.stack([b_idx, fz, fy, fx], dim=-1)  # (N, 4)

        # Normalized coordinates in stride-2 cell units: p_tilde = (p - (pc_min + 0.5*dv)) / (2*dv)
        c0 = pc_min + 0.5 * dv
        p_tilde = (pts_xyz - c0) / s1_step  # (N, 3) in (x, y, z) stride-2 cell units

        fine_center_xyz = pc_min + (torch.stack([fx, fy, fz], dim=-1).float() + 0.5) * dv
        sub_fine_off = (pts_xyz - fine_center_xyz) / dv  # in [-0.5, 0.5]^3

        # Aggregate moments per occupied fine voxel first (V_fine << N)
        f_keys = _pack_bzyx_keys(fine_bzyx)
        uniq_keys, inv_pt = torch.unique(f_keys, sorted=True, return_inverse=True)
        v_num = uniq_keys.numel()
        id_order = torch.arange(v_num, device=device, dtype=torch.long)

        # Recover unique fine_bzyx
        u_b = (uniq_keys >> 42)
        u_z = (uniq_keys >> 28) & 0x3FFF
        u_y = (uniq_keys >> 14) & 0x3FFF
        u_x = uniq_keys & 0x3FFF

        v_cnt = torch.zeros(v_num, device=device, dtype=torch.float32)
        v_sum = torch.zeros((v_num, 3), device=device, dtype=torch.float32)
        v_outer = torch.zeros((v_num, 3, 3), device=device, dtype=torch.float32)

        v_cnt.index_add_(0, inv_pt, torch.ones_like(b_idx, dtype=torch.float32))
        v_sum.index_add_(0, inv_pt, p_tilde)
        pt_outer = p_tilde.unsqueeze(-1) * p_tilde.unsqueeze(-2)  # (N, 3, 3)
        v_outer.index_add_(0, inv_pt, pt_outer)

        # Sum moments across 3x3x3 fine-voxel neighborhood around each occupied fine voxel
        nz = u_z.unsqueeze(1) + self.rel_27_zyx[:, 0].unsqueeze(0)  # (V, 27)
        ny = u_y.unsqueeze(1) + self.rel_27_zyx[:, 1].unsqueeze(0)
        nx = u_x.unsqueeze(1) + self.rel_27_zyx[:, 2].unsqueeze(0)
        in_grid = (nz >= 0) & (nz < d0) & (ny >= 0) & (ny < h0) & (nx >= 0) & (nx < w0)

        q_b = u_b.unsqueeze(1).expand(-1, 27)
        q_coors = torch.stack(
            [
                q_b.reshape(-1),
                nz.clamp(0, d0 - 1).reshape(-1),
                ny.clamp(0, h0 - 1).reshape(-1),
                nx.clamp(0, w0 - 1).reshape(-1),
            ],
            dim=-1,
        )
        q_keys = _pack_bzyx_keys(q_coors).reshape(v_num, 27)
        nbr_idx, found = _lookup_sorted_keys(uniq_keys, id_order, q_keys)
        valid_nbr = found & in_grid  # (V, 27)
        w_nbr = valid_nbr.float()

        nbr_cnt_v = (v_cnt[nbr_idx] * w_nbr).sum(dim=1)  # (V,)
        nbr_sum_v = (v_sum[nbr_idx] * w_nbr.unsqueeze(-1)).sum(dim=1)  # (V, 3)
        nbr_out_v = (v_outer[nbr_idx] * w_nbr.reshape(v_num, 27, 1, 1)).sum(dim=1)  # (V, 3, 3)

        denom_v = nbr_cnt_v.clamp(min=1.0)
        nbr_mean_v = nbr_sum_v / denom_v.unsqueeze(-1)
        centered_v = nbr_out_v - denom_v.reshape(v_num, 1, 1) * (
            nbr_mean_v.unsqueeze(-1) * nbr_mean_v.unsqueeze(-2)
        )
        # Isotropic floor 1e-3 in normalized cell^2 before eigendecomposition; strictly symmetric
        cov_v = centered_v / denom_v.reshape(v_num, 1, 1)
        cov_v = 0.5 * (cov_v + cov_v.transpose(-1, -2))
        eye3 = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
        cov_reg_v = cov_v + 1e-4 * eye3

        # Smooth neighborhood support gate: 0 when count <= (min_support_pts - 1), -> 1 as count grows
        gate_v = ((nbr_cnt_v - float(self.min_support_pts - 1)) / 5.0).clamp(0.0, 1.0)

        prec_v = None
        aniso_ratio_v = torch.ones_like(nbr_cnt_v)
        mean_sigma_xy_cells = self.sigma_iso_cells

        if self.agg_mode == 'method_b_3dgs':
            # Closed-form batched symmetric 3x3 eigendecomposition on V_fine unique voxels
            # Chunked at <=16384 to stay strictly below cuSOLVER's 32768 batched-syev limit on dense batches
            if v_num <= 16384:
                evals, evecs = torch.linalg.eigh(cov_reg_v)
            else:
                eval_chunks, evec_chunks = [], []
                for c_cov in cov_reg_v.split(16384, dim=0):
                    w_c, v_c = torch.linalg.eigh(c_cov)
                    eval_chunks.append(w_c)
                    evec_chunks.append(v_c)
                evals = torch.cat(eval_chunks, dim=0)
                evecs = torch.cat(evec_chunks, dim=0)
            evals = evals.clamp(min=1e-5)
            raw_sig = (self.sigma_scale_alpha * torch.sqrt(evals)).clamp(
                self.sigma_min_cells, self.sigma_max_cells
            )
            # When neighborhood count < min_support_pts (gate=0), strictly isotropic sigma_iso!
            sig = (1.0 - gate_v.unsqueeze(-1)) * self.sigma_iso_cells + gate_v.unsqueeze(-1) * raw_sig
            inv_var = 1.0 / (sig * sig)  # (V, 3)
            # Precision matrix Sigma^{-1} = E diag(1/sig^2) E^T
            prec_v = torch.matmul(evecs * inv_var.unsqueeze(1), evecs.transpose(-1, -2))
            aniso_ratio_v = sig[:, 2] / sig[:, 0].clamp(min=1e-4)
            # Average horizontal spread in stride-2 cell units for diagnostic tracking
            cov_recon_xy = torch.matmul(
                evecs[:, :2, :] * (sig * sig).unsqueeze(1), evecs[:, :2, :].transpose(-1, -2)
            )
            mean_sigma_xy_cells = float(
                torch.sqrt((0.5 * (cov_recon_xy[:, 0, 0] + cov_recon_xy[:, 1, 1])).mean()).item()
            )

        # Broadcast fine-voxel neighborhood features back to each point i
        nbr_cnt_pt = nbr_cnt_v[inv_pt]
        nbr_mean_pt = nbr_mean_v[inv_pt]
        cov_pt = cov_v[inv_pt]
        gate_pt = gate_v[inv_pt]

        rel_nbr_off = (p_tilde - nbr_mean_pt).clamp(-2.0, 2.0)
        cov_diag = torch.stack([cov_pt[:, 0, 0], cov_pt[:, 1, 1], cov_pt[:, 2, 2]], dim=-1).clamp(0.0, 4.0)
        cov_off = torch.stack([cov_pt[:, 0, 1], cov_pt[:, 0, 2], cov_pt[:, 1, 2]], dim=-1).clamp(-2.0, 2.0)

        pt_geom_in = torch.cat(
            [
                sub_fine_off,
                rel_nbr_off,
                torch.log1p(nbr_cnt_pt).unsqueeze(-1),
                cov_diag,
                cov_off,
                gate_pt.unsqueeze(-1),
            ],
            dim=-1,
        )

        return {
            'p_tilde': p_tilde,
            'inv_pt': inv_pt,
            'pt_geom_in': pt_geom_in,
            'gate_pt': gate_pt,
            'prec_v': prec_v,
            'aniso_ratio_pt': aniso_ratio_v[inv_pt],
            'mean_sigma_xy_cells': mean_sigma_xy_cells,
        }

    def forward(self, points_list, active_coors_bzyx: torch.Tensor, dtype: torch.dtype):
        """Compute stride-2 residual features aligned strictly to active_coors_bzyx (M, 4).

        Returns:
            delta_feats: (M, out_channels) in `dtype`
        """
        m_act = active_coors_bzyx.shape[0]
        device = active_coors_bzyx.device
        if m_act == 0:
            return torch.zeros((0, self.out_channels), device=device, dtype=dtype)

        pts_xyz, b_idx = self._extract_valid_points(points_list, device)
        if pts_xyz is None or pts_xyz.shape[0] == 0:
            self.last_diagnostics = {
                'fe_multi_recv_pt_frac': 0.0,
                'fe_multi_contrib_vox_frac': 0.0,
                'fe_aniso_supported_pt_frac': 0.0,
                'fe_mean_aniso_ratio': 1.0,
                'fe_prop_only_vox_frac': 0.0,
                'fe_kernel_sigma_xy_m': 0.0,
                'fe_moment_err_m': 0.0,
            }
            return torch.zeros((m_act, self.out_channels), device=device, dtype=dtype)

        n_pts = pts_xyz.shape[0]
        pc_min = self.pc_min
        dv = self.voxel_size
        s1_step = 2.0 * dv  # [2*vx, 2*vy, 2*vz]
        c0 = pc_min + 0.5 * dv
        d1, h1, w1 = self.s1_dhw

        # Build sorted key index over active down1 coordinates (b, z1, y1, x1)
        act_long = active_coors_bzyx.long()
        act_keys_raw = _pack_bzyx_keys(act_long)
        sorted_act_keys, sorted_act_order = torch.sort(act_keys_raw)

        # Compute local 3D neighborhood features & learnable point embeddings
        nbr = self._compute_local_3d_neighborhood(pts_xyz, b_idx)
        p_tilde = nbr['p_tilde']  # (N, 3) in (x, y, z) stride-2 cell coords
        f_i = self.point_mlp(nbr['pt_geom_in'])  # (N, pt_feat_dim)

        # Determine candidate stride-2 receiving grid cells for each point i
        if self.agg_mode == 'ctrl_b0_trilinear':
            base_xyz = torch.floor(p_tilde).long()  # (N, 3)
            rel_zyx = self.rel_8_zyx  # (8, 3)
            k_cand = 8
        else:
            base_xyz = torch.round(p_tilde).long()  # (N, 3)
            rel_zyx = self.rel_27_zyx  # (27, 3)
            k_cand = 27

        cand_z = base_xyz[:, 2].unsqueeze(1) + rel_zyx[:, 0].unsqueeze(0)  # (N, K)
        cand_y = base_xyz[:, 1].unsqueeze(1) + rel_zyx[:, 1].unsqueeze(0)
        cand_x = base_xyz[:, 0].unsqueeze(1) + rel_zyx[:, 2].unsqueeze(0)
        in_s1 = (cand_z >= 0) & (cand_z < d1) & (cand_y >= 0) & (cand_y < h1) & (cand_x >= 0) & (cand_x < w1)

        q_coors = torch.stack(
            [
                b_idx.unsqueeze(1).expand(-1, k_cand).reshape(-1),
                cand_z.clamp(0, d1 - 1).reshape(-1),
                cand_y.clamp(0, h1 - 1).reshape(-1),
                cand_x.clamp(0, w1 - 1).reshape(-1),
            ],
            dim=-1,
        )
        q_keys = _pack_bzyx_keys(q_coors).reshape(n_pts, k_cand)
        vox_idx, found_act = _lookup_sorted_keys(sorted_act_keys, sorted_act_order, q_keys)
        valid_cand = found_act & in_s1  # (N, K)

        # Displacement in stride-2 cell coordinates: d_tilde = p_tilde - v_coord
        cand_xyz_f = torch.stack([cand_x.float(), cand_y.float(), cand_z.float()], dim=-1)  # (N, K, 3)
        d_tilde = p_tilde.unsqueeze(1) - cand_xyz_f  # (N, K, 3)

        if self.agg_mode == 'ctrl_a_geom':
            # Hard assignment: pick the SINGLE closest active stride-2 cell per point
            dist2 = (d_tilde * d_tilde).sum(dim=-1)
            dist2 = dist2.masked_fill(~valid_cand, 1e9)
            best_k = dist2.argmin(dim=1, keepdim=True)
            w_raw = torch.zeros_like(dist2).scatter_(1, best_k, 1.0)
            w_raw = w_raw * valid_cand.float()
        elif self.agg_mode == 'ctrl_b0_trilinear':
            wx = (1.0 - d_tilde[..., 0].abs()).clamp(min=0.0)
            wy = (1.0 - d_tilde[..., 1].abs()).clamp(min=0.0)
            wz = (1.0 - d_tilde[..., 2].abs()).clamp(min=0.0)
            w_raw = (wx * wy * wz + 1e-7) * valid_cand.float()
        else:
            # Method B: Anisotropic 3D surface Gaussian kernel exp(-0.5 * d^T Sigma_i^{-1} d)
            prec_pt = nbr['prec_v'][nbr['inv_pt']]  # (N, 3, 3)
            # (N, K, 3) @ (N, 3, 3) -> (N, K, 3)
            pd = torch.matmul(d_tilde, prec_pt)
            maha = (pd * d_tilde).sum(dim=-1).clamp(min=0.0, max=40.0)
            w_raw = torch.exp(-0.5 * maha) * valid_cand.float()

        w_sum = w_raw.sum(dim=1, keepdim=True)
        has_recv = w_sum > 1e-12
        w_iv = torch.where(has_recv, w_raw / w_sum.clamp(min=1e-12), torch.zeros_like(w_raw))  # (N, K)

        # Metric displacement p_i - c_v = d_tilde * s1_step (in meters)
        d_meters = d_tilde * s1_step.reshape(1, 1, 3)  # (N, K, 3)

        # Scatter M_v, R_v, sum(w_iv * f_i), real_occ_v, and contributor counts onto M active voxels
        flat_v = vox_idx.reshape(-1)  # (N*K,)
        flat_w = w_iv.reshape(-1)     # (N*K,)
        # Compact once so every scatter uses exactly the same point/voxel pairs.
        if flat_v.numel() != flat_w.numel():
            raise RuntimeError(f'Candidate/weight size mismatch: {flat_v.shape} vs {flat_w.shape}')
        pair_idx = torch.nonzero(flat_w > 1e-7, as_tuple=False).flatten()
        flat_v_nz = flat_v.index_select(0, pair_idx)
        flat_w_nz = flat_w.index_select(0, pair_idx)

        m_v = torch.zeros(m_act, device=device, dtype=torch.float32)
        r_v = torch.zeros((m_act, 3), device=device, dtype=torch.float32)
        wf_v = torch.zeros((m_act, self.pt_feat_dim), device=device, dtype=torch.float32)
        contrib_cnt = torch.zeros(m_act, device=device, dtype=torch.float32)
        real_occ_v = torch.zeros(m_act, device=device, dtype=torch.float32)

        if flat_v_nz.numel() > 0:
            m_v.index_add_(0, flat_v_nz, flat_w_nz)
            flat_wr = flat_w_nz.unsqueeze(-1) * d_meters.reshape(-1, 3).index_select(0, pair_idx)
            r_v.index_add_(0, flat_v_nz, flat_wr)

            # Expand point features f_i across active pairs only
            pt_rep = torch.div(pair_idx, k_cand, rounding_mode='floor')
            wf_v.index_add_(0, flat_v_nz, flat_w_nz.unsqueeze(-1) * f_i[pt_rep])

            sig_contrib = (flat_w_nz > 1e-3).float()
            contrib_cnt.index_add_(0, flat_v_nz, sig_contrib)

        # Direct real echo occupancy: point falls directly inside stride-2 cell's own [-0.5, 0.5]^3 volume
        direct_in_cell = valid_cand & (d_tilde.abs().amax(dim=-1) <= 0.5001)
        if bool(direct_in_cell.any()):
            real_occ_v.index_fill_(0, vox_idx[direct_in_cell], 1.0)

        f_v = wf_v / m_v.clamp(min=self.mass_eps).unsqueeze(-1)
        r_v_norm = r_v / s1_step.reshape(1, 3)

        res_in = torch.cat(
            [
                torch.log1p(m_v).unsqueeze(-1),
                r_v_norm,
                f_v,
                real_occ_v.unsqueeze(-1),
            ],
            dim=-1,
        )
        # Voxels that received zero mass output strictly 0 residual
        active_mass_gate = (m_v > 1e-7).float().unsqueeze(-1)
        delta_feats = (self.res_proj(res_in) * active_mass_gate).to(dtype)

        # Record physical & falsification diagnostics required by the note
        with torch.no_grad():
            multi_recv = ((w_iv > 1e-3).sum(dim=1) >= 2).float().mean().item()
            multi_contrib = (contrib_cnt >= 2.0).float().mean().item()
            prop_only = ((m_v > 1e-2) & (real_occ_v < 0.5)).float().mean().item()
            supp_mask = nbr['gate_pt'] > 0.01
            supp_frac = supp_mask.float().mean().item()
            aniso_mean = (
                nbr['aniso_ratio_pt'][supp_mask].mean().item()
                if bool(supp_mask.any())
                else 1.0
            )
            # Algebraic moment conservation verification: sum_v (M_v c_v + R_v) vs sum_i p_i
            act_xyz_idx = torch.stack([act_long[:, 3], act_long[:, 2], act_long[:, 1]], dim=-1).float()
            c_v_meters = c0.unsqueeze(0) + act_xyz_idx * s1_step.unsqueeze(0)
            recon_sum = (m_v.unsqueeze(-1) * c_v_meters + r_v).sum(dim=0)
            covered_pts = pts_xyz[has_recv.squeeze(1)]
            true_sum = covered_pts.sum(dim=0) if covered_pts.numel() > 0 else torch.zeros_like(recon_sum)
            moment_err = float(torch.linalg.norm(recon_sum - true_sum).item()) / max(n_pts, 1)

            horiz_s1_m = float(0.5 * (s1_step[0].item() + s1_step[1].item()))
            if self.agg_mode == 'method_b_3dgs':
                sig_xy_m = nbr['mean_sigma_xy_cells'] * horiz_s1_m
            elif self.agg_mode == 'ctrl_b0_trilinear':
                sig_xy_m = 0.408 * horiz_s1_m  # std of triangular tent kernel 1 - |u| is 1/sqrt(6) ~ 0.408
            else:
                sig_xy_m = 0.0

            self.last_diagnostics = {
                'fe_multi_recv_pt_frac': float(multi_recv),
                'fe_multi_contrib_vox_frac': float(multi_contrib),
                'fe_aniso_supported_pt_frac': float(supp_frac),
                'fe_mean_aniso_ratio': float(aniso_mean),
                'fe_prop_only_vox_frac': float(prop_only),
                'fe_kernel_sigma_xy_m': float(sig_xy_m),
                'fe_moment_err_m': float(moment_err),
            }

        return delta_feats


class _GaussianSparseEncoder(nn.Module):
    """spconv SparseEncoder with stride-2 (`down1`) raw-point bypass hook."""

    def __init__(self, sparse_shape):
        super().__init__()
        self.sparse_shape = sparse_shape
        norm_cfg = dict(type='SyncBN', eps=1e-3, momentum=0.01)
        self.conv1_1 = make_sparse_convmodule(
            3, 16, 3, norm_cfg=norm_cfg, padding=1, indice_key='subm1', conv_type='SubMConv3d'
        )
        self.conv1_2 = make_sparse_convmodule(
            16, 16, 3, norm_cfg=norm_cfg, padding=1, indice_key='subm1', conv_type='SubMConv3d'
        )
        self.down1 = make_sparse_convmodule(
            16, 32, 3, norm_cfg=norm_cfg, stride=2, padding=1, indice_key='spconv1', conv_type='SparseConv3d'
        )

        self.conv2_1 = make_sparse_convmodule(
            32, 32, 3, norm_cfg=norm_cfg, padding=1, indice_key='subm2', conv_type='SubMConv3d'
        )
        self.conv2_2 = make_sparse_convmodule(
            32, 32, 3, norm_cfg=norm_cfg, padding=1, indice_key='subm2', conv_type='SubMConv3d'
        )
        self.down2 = make_sparse_convmodule(
            32, 64, 3, norm_cfg=norm_cfg, stride=2, padding=1, indice_key='spconv2', conv_type='SparseConv3d'
        )

        self.conv3_1 = make_sparse_convmodule(
            64, 64, 3, norm_cfg=norm_cfg, padding=1, indice_key='subm3', conv_type='SubMConv3d'
        )
        self.conv3_2 = make_sparse_convmodule(
            64, 64, 3, norm_cfg=norm_cfg, padding=1, indice_key='subm3', conv_type='SubMConv3d'
        )
        self.down3 = make_sparse_convmodule(
            64, 128, 3, norm_cfg=norm_cfg, stride=2, padding=1, indice_key='spconv3', conv_type='SparseConv3d'
        )

        self.conv4_1 = make_sparse_convmodule(
            128, 128, 3, norm_cfg=norm_cfg, padding=1, indice_key='subm4', conv_type='SubMConv3d'
        )
        self.conv4_2 = make_sparse_convmodule(
            128, 128, 3, norm_cfg=norm_cfg, padding=1, indice_key='subm4', conv_type='SubMConv3d'
        )
        self.out = ConvModule(128 * 3, 128, 1, norm_cfg=norm_cfg)

    def forward(self, voxel_features, coors, batch_size, raw_points=None, aggregator=None):
        coors = coors.int()
        input_sp_tensor = SparseConvTensor(voxel_features, coors, self.sparse_shape, batch_size)

        x = self.conv1_1(input_sp_tensor)
        x = self.conv1_2(x)
        x = self.down1(x)

        if aggregator is not None and raw_points is not None:
            delta = aggregator(raw_points, x.indices, x.features.dtype)
            x = _replace_spconv_features(x, x.features + delta)

        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.down2(x)

        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.down3(x)

        x = self.conv4_1(x)
        x = self.conv4_2(x)
        spatial_features = x.dense()
        n_sz, c_dim, d_dim, h_dim, w_dim = spatial_features.shape
        spatial_features = spatial_features.view(n_sz, c_dim * d_dim, h_dim, w_dim)
        return self.out(spatial_features)


class _GaussianDenseEncoder(nn.Module):
    """Pure-PyTorch DenseEncoder matching _GaussianSparseEncoder's exact active-coordinate support."""

    def __init__(self, sparse_shape):
        super().__init__()
        self.sparse_shape = list(sparse_shape)

        self.conv1_1 = ConvReluBN3d(3, 16)
        self.conv1_2 = ConvReluBN3d(16, 16)
        self.down1 = ConvReluBN3d(16, 32, 2)

        self.conv2_1 = ConvReluBN3d(32, 32)
        self.conv2_2 = ConvReluBN3d(32, 32)
        self.down2 = ConvReluBN3d(32, 64, 2)

        self.conv3_1 = ConvReluBN3d(64, 64)
        self.conv3_2 = ConvReluBN3d(64, 64)
        self.down3 = ConvReluBN3d(64, 128, 2)

        self.conv4_1 = ConvReluBN3d(128, 128)
        self.conv4_2 = ConvReluBN3d(128, 128)
        if _HAS_SPCONV_BACKEND:
            norm_cfg = dict(type='SyncBN', eps=1e-3, momentum=0.01)
            self.out = ConvModule(128 * 3, 128, 1, norm_cfg=norm_cfg)
        else:
            self.out = _PureConv2dBNReLU(128 * 3, 128, 1)

    def _scatter_to_dense(self, voxel_features, coors, batch_size):
        d0, h0, w0 = self.sparse_shape
        c_in = voxel_features.shape[1]
        dense = voxel_features.new_zeros((batch_size, c_in, d0, h0, w0))
        occ = voxel_features.new_zeros((batch_size, 1, d0, h0, w0), dtype=torch.float32)
        if coors.numel() > 0:
            b = coors[:, 0].long().clamp(0, batch_size - 1)
            z = coors[:, 1].long().clamp(0, d0 - 1)
            y = coors[:, 2].long().clamp(0, h0 - 1)
            x = coors[:, 3].long().clamp(0, w0 - 1)
            dense[b, :, z, y, x] = voxel_features
            occ[b, 0, z, y, x] = 1.0
        return dense, occ

    def forward(self, voxel_features, coors, batch_size, raw_points=None, aggregator=None):
        dense_input, occ0 = self._scatter_to_dense(voxel_features, coors, batch_size)
        x = self.conv1_1(dense_input)
        x = self.conv1_2(x)
        x = self.down1(x)

        if aggregator is not None and raw_points is not None:
            # Exact active coordinate set of SparseConv3d(kernel=3, stride=2, padding=1)
            occ1 = F.max_pool3d(occ0, kernel_size=3, stride=2, padding=1).squeeze(1) > 0.5
            act_bzyx = torch.nonzero(occ1, as_tuple=False)  # (M, 4) [b, z1, y1, x1]
            if act_bzyx.numel() > 0:
                delta = aggregator(raw_points, act_bzyx, x.dtype)
                x = x.clone()
                x[act_bzyx[:, 0], :, act_bzyx[:, 1], act_bzyx[:, 2], act_bzyx[:, 3]] += delta

        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.down2(x)

        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.down3(x)

        x = self.conv4_1(x)
        spatial_features = self.conv4_2(x)
        n_sz, c_dim, d_dim, h_dim, w_dim = spatial_features.shape
        spatial_features = spatial_features.view(n_sz, c_dim * d_dim, h_dim, w_dim)
        return self.out(spatial_features)


@MODELS.register_module()
class GaussianVoxelNet(nn.Module):
    """Front-End 3D Gaussian Feature Aggregation Backbone for SiamMo (retaining original STFA & Head).

    Supports all 4 strictly controlled ablation arms:
      - `agg_mode='hard_mean'`         : Arm 0 - Exact original VoxelNet baseline (0 extra params)
      - `agg_mode='ctrl_a_geom'`       : Arm 1 - Local 3D covariance/moment encoding + hard 1-cell assignment
      - `agg_mode='ctrl_b0_trilinear'` : Arm 2 - Soft trilinear splatting [M_v, R_v, F_v, real_occ]
      - `agg_mode='method_b_3dgs'`     : Arm 3 - Neighborhood-adaptive anisotropic 3D Gaussian splatting
    """

    VALID_AGG_MODES = VALID_AGG_MODES

    def __init__(
        self,
        point_cloud_range,
        voxel_size,
        grid_size,
        agg_mode: str = 'method_b_3dgs',
        pt_feat_dim: int = 16,
        min_support_pts: int = 4,
        sigma_iso_cells: float = 0.55,
        sigma_min_cells: float = 0.40,
        sigma_max_cells: float = 1.15,
        sigma_scale_alpha: float = 1.60,
        use_dense_fallback=None,
    ):
        super().__init__()
        if agg_mode not in self.VALID_AGG_MODES:
            raise ValueError(f'Invalid agg_mode "{agg_mode}". Choose from {self.VALID_AGG_MODES}.')
        if use_dense_fallback is None:
            use_dense_fallback = not _HAS_SPCONV_BACKEND

        self.agg_mode = agg_mode
        self.use_dense_fallback = use_dense_fallback
        self.point_cloud_range = list(point_cloud_range)
        self.voxel_size = list(voxel_size)
        self.grid_size = list(grid_size)

        if agg_mode == 'hard_mean':
            aggregator = None
        else:
            aggregator = PointToStride2Aggregator(
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size,
                grid_size=grid_size,
                agg_mode=agg_mode,
                pt_feat_dim=pt_feat_dim,
                out_channels=32,
                min_support_pts=min_support_pts,
                sigma_iso_cells=sigma_iso_cells,
                sigma_min_cells=sigma_min_cells,
                sigma_max_cells=sigma_max_cells,
                sigma_scale_alpha=sigma_scale_alpha,
            )
        self.aggregator = aggregator

        if not self.use_dense_fallback:
            self.voxel_layer = VoxelizationByGridShape(
                max_num_points=-1,
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size,
            )
            self.voxel_encoder = DynamicSimpleVFE(
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size,
            )
            self.encoder = _GaussianSparseEncoder(sparse_shape=grid_size)
        else:
            warnings.warn(
                'spconv/mmdet3d/mmcv not available; using pure-PyTorch _GaussianDenseEncoder '
                '(same active coordinates & BEV architecture).',
                UserWarning,
                stacklevel=2,
            )
            self.voxel_layer = PureVoxelization(
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size,
            )
            self.voxel_encoder = PureDynamicSimpleVFE()
            self.encoder = _GaussianDenseEncoder(sparse_shape=grid_size)

    def get_diagnostics(self):
        if self.aggregator is None:
            return {}
        return dict(self.aggregator.last_diagnostics)

    @torch.no_grad()
    def voxelize(self, points):
        coors = []
        for i, res in enumerate(points):
            res_coors = self.voxel_layer(res)
            res_coors = F.pad(res_coors, (1, 0), mode='constant', value=i)
            coors.append(res_coors)
        voxels = torch.cat(points, dim=0)
        coors = torch.cat(coors, dim=0)
        return voxels, coors

    def forward(self, x):
        batch_size = len(x)
        feats, coords = self.voxelize(x)
        voxel_features, coords = self.voxel_encoder(feats, coords)
        return self.encoder(voxel_features, coords, batch_size, raw_points=x, aggregator=self.aggregator)
