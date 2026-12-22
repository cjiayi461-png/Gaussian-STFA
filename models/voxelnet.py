import warnings
import torch
from torch import nn
from torch.nn import functional as F
from mmengine.registry import MODELS

try:
    from mmcv.ops import DynamicScatter
    from mmcv.cnn import ConvModule
    from mmdet3d.models.data_preprocessors.voxelize import VoxelizationByGridShape
    from mmdet3d.models.layers import make_sparse_convmodule
    from mmdet3d.models.layers.spconv import IS_SPCONV2_AVAILABLE

    if IS_SPCONV2_AVAILABLE:
        from spconv.pytorch import SparseConvTensor
    else:
        from mmcv.ops import SparseConvTensor
    _HAS_SPCONV_BACKEND = True
except ImportError:
    _HAS_SPCONV_BACKEND = False


class _PureConv2dBNReLU(nn.Sequential):
    """Pure-PyTorch equivalent of mmcv.cnn.ConvModule(in, out, 1, norm_cfg=SyncBN)."""

    def __init__(self, in_channels, out_channels, kernel_size=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, bias=False),
            nn.SyncBatchNorm(out_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )


class PureVoxelization(nn.Module):
    """Pure-PyTorch dynamic voxel coordinate generator matching VoxelizationByGridShape."""

    def __init__(self, point_cloud_range, voxel_size):
        super().__init__()
        self.register_buffer(
            'pc_min', torch.tensor(point_cloud_range[:3], dtype=torch.float32)
        )
        self.register_buffer(
            'pc_max', torch.tensor(point_cloud_range[3:], dtype=torch.float32)
        )
        self.register_buffer(
            'voxel_size', torch.tensor(voxel_size, dtype=torch.float32)
        )
        grid_xyz = [
            round((point_cloud_range[i + 3] - point_cloud_range[i]) / voxel_size[i])
            for i in range(3)
        ]
        self.grid_xyz = grid_xyz  # (W, H, D)

    @torch.no_grad()
    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (N, 3) -> returns coors (N, 3) as (z, y, x), with -1 for out-of-range
        pc_min = self.pc_min.to(points.device, points.dtype)
        voxel_size = self.voxel_size.to(points.device, points.dtype)
        coors_xyz = torch.floor((points[:, :3] - pc_min) / voxel_size).long()
        valid = (
            (coors_xyz[:, 0] >= 0)
            & (coors_xyz[:, 0] < self.grid_xyz[0])
            & (coors_xyz[:, 1] >= 0)
            & (coors_xyz[:, 1] < self.grid_xyz[1])
            & (coors_xyz[:, 2] >= 0)
            & (coors_xyz[:, 2] < self.grid_xyz[2])
        )
        # Convert (x, y, z) -> (z, y, x) to match mmdet3d/spconv convention
        coors_zyx = coors_xyz[:, [2, 1, 0]]
        coors_zyx = torch.where(
            valid.unsqueeze(-1), coors_zyx, torch.full_like(coors_zyx, -1)
        )
        return coors_zyx


class PureDynamicSimpleVFE(nn.Module):
    """Pure-PyTorch dynamic mean VFE matching DynamicSimpleVFE."""

    @torch.no_grad()
    def forward(self, features: torch.Tensor, coors: torch.Tensor):
        # coors: (N, 4) as (batch_idx, z, y, x)
        valid = (coors[:, 1] >= 0) & (coors[:, 2] >= 0) & (coors[:, 3] >= 0)
        if not valid.any():
            # Fallback single dummy voxel at origin of batch 0..B-1
            max_b = int(coors[:, 0].max().item()) if coors.numel() > 0 else 0
            dummy_c = torch.zeros((max_b + 1, 4), dtype=torch.long, device=features.device)
            dummy_c[:, 0] = torch.arange(max_b + 1, device=features.device)
            dummy_f = torch.zeros((max_b + 1, features.shape[1]), dtype=features.dtype, device=features.device)
            return dummy_f, dummy_c

        feats = features[valid]
        coors_v = coors[valid]
        unique_coors, inv_idx, counts = torch.unique(
            coors_v, dim=0, return_inverse=True, return_counts=True
        )
        summed = torch.zeros(
            (unique_coors.shape[0], feats.shape[1]),
            dtype=feats.dtype,
            device=feats.device,
        )
        summed.index_add_(0, inv_idx, feats)
        mean_feats = summed / counts.to(feats.dtype).unsqueeze(-1)
        return mean_feats, unique_coors


@MODELS.register_module()
class VoxelNet(nn.Module):

    def __init__(self, point_cloud_range, voxel_size, grid_size, use_dense_fallback=None):
        super().__init__()
        if use_dense_fallback is None:
            use_dense_fallback = not _HAS_SPCONV_BACKEND
        self.use_dense_fallback = use_dense_fallback

        if not self.use_dense_fallback:
            self.voxel_layer = VoxelizationByGridShape(
                max_num_points=-1,  # max_points_per_voxel
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size,
            )
            self.voxel_encoder = DynamicSimpleVFE(
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size,
            )
            self.encoder = SparseEncoder(sparse_shape=grid_size)
        else:
            warnings.warn(
                'spconv/mmdet3d/mmcv not available; using pure-PyTorch DenseEncoder VoxelNet '
                '(same BEV output shape & architecture, zero compiled-ext dependencies).',
                UserWarning,
                stacklevel=2,
            )
            self.voxel_layer = PureVoxelization(
                point_cloud_range=point_cloud_range,
                voxel_size=voxel_size,
            )
            self.voxel_encoder = PureDynamicSimpleVFE()
            self.encoder = DenseEncoder(sparse_shape=grid_size)

    @torch.no_grad()
    def voxelize(self, points):
        coors = []
        # dynamic voxelization only provide a coors mapping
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
        encoder_features = self.encoder(voxel_features, coords, batch_size)

        return encoder_features


class DenseEncoder(nn.Module):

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
        D, H, W = self.sparse_shape
        C = voxel_features.shape[1]
        dense = voxel_features.new_zeros((batch_size, C, D, H, W))
        if coors.numel() > 0:
            b = coors[:, 0].long().clamp(0, batch_size - 1)
            z = coors[:, 1].long().clamp(0, D - 1)
            y = coors[:, 2].long().clamp(0, H - 1)
            x = coors[:, 3].long().clamp(0, W - 1)
            dense[b, :, z, y, x] = voxel_features
        return dense

    def forward(self, voxel_features, coors, batch_size):
        dense_input = self._scatter_to_dense(voxel_features, coors, batch_size)
        x = self.conv1_1(dense_input)
        x = self.conv1_2(x)
        x = self.down1(x)

        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.down2(x)

        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.down3(x)

        x = self.conv4_1(x)
        spatial_features = self.conv4_2(x)
        N, C, D, H, W = spatial_features.shape
        spatial_features = spatial_features.view(N, C * D, H, W)
        spatial_features = self.out(spatial_features)
        return spatial_features


class SparseEncoder(nn.Module):

    def __init__(self, sparse_shape):
        super().__init__()
        self.sparse_shape = sparse_shape
        norm_cfg = dict(type='SyncBN', eps=1e-3, momentum=0.01)
        self.conv1_1 = make_sparse_convmodule(
            3, 16, 3, norm_cfg=norm_cfg, padding=1,
            indice_key='subm1', conv_type='SubMConv3d')
        self.conv1_2 = make_sparse_convmodule(
            16, 16, 3, norm_cfg=norm_cfg, padding=1,
            indice_key='subm1', conv_type='SubMConv3d')
        self.down1 = make_sparse_convmodule(
            16, 32, 3, norm_cfg=norm_cfg, stride=2,
            padding=1, indice_key='spconv1', conv_type='SparseConv3d')

        self.conv2_1 = make_sparse_convmodule(
            32, 32, 3, norm_cfg=norm_cfg, padding=1,
            indice_key='subm2', conv_type='SubMConv3d')
        self.conv2_2 = make_sparse_convmodule(
            32, 32, 3, norm_cfg=norm_cfg, padding=1,
            indice_key='subm2', conv_type='SubMConv3d')
        self.down2 = make_sparse_convmodule(
            32, 64, 3, norm_cfg=norm_cfg, stride=2,
            padding=1, indice_key='spconv2', conv_type='SparseConv3d')

        self.conv3_1 = make_sparse_convmodule(
            64, 64, 3, norm_cfg=norm_cfg, padding=1,
            indice_key='subm3', conv_type='SubMConv3d')
        self.conv3_2 = make_sparse_convmodule(
            64, 64, 3, norm_cfg=norm_cfg, padding=1,
            indice_key='subm3', conv_type='SubMConv3d')
        self.down3 = make_sparse_convmodule(
            64, 128, 3, norm_cfg=norm_cfg, stride=2,
            padding=1, indice_key='spconv3', conv_type='SparseConv3d')

        self.conv4_1 = make_sparse_convmodule(
            128, 128, 3, norm_cfg=norm_cfg, padding=1,
            indice_key='subm4', conv_type='SubMConv3d')
        self.conv4_2 = make_sparse_convmodule(
            128, 128, 3, norm_cfg=norm_cfg, padding=1,
            indice_key='subm4', conv_type='SubMConv3d')

        self.out = ConvModule(128 * 3, 128, 1, norm_cfg=norm_cfg)

    def forward(self, voxel_features, coors, batch_size):
        coors = coors.int()
        input_sp_tensor = SparseConvTensor(
            voxel_features, coors, self.sparse_shape, batch_size)

        x = self.conv1_1(input_sp_tensor)
        x = self.conv1_2(x)
        x = self.down1(x)

        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.down2(x)

        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.down3(x)

        x = self.conv4_1(x)
        x = self.conv4_2(x)
        spatial_features = x.dense()
        N, C, D, H, W = spatial_features.shape
        spatial_features = spatial_features.view(N, C * D, H, W)
        spatial_features = self.out(spatial_features)
        return spatial_features


class DynamicSimpleVFE(nn.Module):
    """Simple dynamic voxel feature encoder used in DV-SECOND."""

    def __init__(self,
                 voxel_size=(0.2, 0.2, 4),
                 point_cloud_range=(0, -40, -3, 70.4, 40, 1)):
        super(DynamicSimpleVFE, self).__init__()
        self.scatter = DynamicScatter(voxel_size, point_cloud_range, True)
        self.fp16_enabled = True

    @torch.no_grad()
    def forward(self, features, coors, *args, **kwargs):
        features, features_coors = self.scatter(features, coors)
        return features, features_coors


class ConvReluBN3d(nn.Sequential):

    def __init__(self, in_channels, out_channels, stride=1, groups=1):
        super().__init__(
            nn.Conv3d(in_channels, out_channels, 3, stride, 1, bias=False, groups=groups),
            nn.SyncBatchNorm(out_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(True)
        )

    def forward(self, x):
        return super().forward(x)
