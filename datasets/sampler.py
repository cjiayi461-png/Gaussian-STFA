import copy
import numpy as np
import torch
from pyquaternion import Quaternion
from torch.utils.data import Dataset
from mmengine.registry import DATASETS

from . import points_utils


def _relative_box_label(ref_box, target_box):
    """Compute [dx, dy, dz, dyaw_deg] of target_box in ref_box's local frame.

    Matches points_utils.getOffsetBB(ref_box, offset, degrees=True, use_z=True).
    """
    ref_rot = ref_box.rotation_matrix
    rel_center = ref_rot.T @ (target_box.center - ref_box.center)
    rel_rot = ref_rot.T @ target_box.rotation_matrix
    rel_yaw_deg = float(np.degrees(np.arctan2(rel_rot[1, 0], rel_rot[0, 0])))
    return np.array(
        [rel_center[0], rel_center[1], rel_center[2], rel_yaw_deg],
        dtype=np.float32,
    )


def siammo_collate_fn(batch):
    """Collate variable-length point clouds for SiamMo.loss(inputs, data_samples)."""
    return {
        'inputs': {
            'prev_points': [item['inputs']['prev_points'] for item in batch],
            'this_points': [item['inputs']['this_points'] for item in batch],
            'wlh': [item['inputs']['wlh'] for item in batch],
        },
        'data_samples': {
            'box_label': [item['data_samples']['box_label'] for item in batch],
        },
    }


@DATASETS.register_module()
class TrainSampler(Dataset):
    """Motion-centric consecutive-frame training sampler compatible with SiamMo configs."""

    def __init__(self, dataset, cfg):
        self.dataset = DATASETS.build(dataset)
        self.cfg = cfg
        self.num_candidates = int(cfg.get('num_candidates', 2))
        self.point_cloud_range = cfg['point_cloud_range']
        self.time_flip = bool(cfg.get('time_flip', True))
        self.flip = bool(cfg.get('flip', False))
        self.search_thr = cfg.get('search_thr', 5)
        self.target_thr = cfg.get('target_thr', None)
        self.ref_jitter_mode = str(cfg.get('ref_jitter_mode', 'gaussian')).lower()
        if self.ref_jitter_mode not in ('gaussian', 'uniform'):
            raise ValueError(f'Unsupported ref_jitter_mode: {self.ref_jitter_mode}')
        self.box_jitter = cfg.get('box_jitter', (0.3, 0.3, 0.1, 5.0))
        self.ref_jitter_uniform = cfg.get('ref_jitter_uniform', (0.3, 0.3, 0.1, 6.0))
        self.motion_aug = bool(cfg.get('motion_aug', False))
        self.motion_aug_sigma = cfg.get('motion_aug_sigma', (0.3, 0.2, 0.1))
        self.motion_aug_clip_sigma = float(cfg.get('motion_aug_clip_sigma', 3.0))

        # Index all valid consecutive frame pairs (tracklet_id, frame_id) where frame_id >= 1
        self.pairs = []
        num_tracklets = self.dataset.get_num_tracklets()
        for t_id in range(num_tracklets):
            n_frames = self.dataset.get_num_frames_tracklet(t_id)
            for f_id in range(1, n_frames):
                self.pairs.append((t_id, f_id))

    def __len__(self):
        return len(self.pairs) * self.num_candidates

    def _sample_ref_box(self, prev_box, cand_id):
        if cand_id == 0:
            return copy.deepcopy(prev_box)
        if self.ref_jitter_mode == 'uniform':
            ux, uy, uz, uyaw = self.ref_jitter_uniform
            offset = [
                float(np.random.uniform(-ux, ux)),
                float(np.random.uniform(-uy, uy)),
                float(np.random.uniform(-uz, uz)),
                float(np.random.uniform(-uyaw, uyaw)),
            ]
        else:
            sx, sy, sz, syaw = self.box_jitter
            offset = [
                float(np.clip(np.random.randn() * sx, -2.0 * sx, 2.0 * sx)),
                float(np.clip(np.random.randn() * sy, -2.0 * sy, 2.0 * sy)),
                float(np.clip(np.random.randn() * sz, -2.0 * sz, 2.0 * sz)),
                float(np.clip(np.random.randn() * syaw, -2.0 * syaw, 2.0 * syaw)),
            ]
        return points_utils.getOffsetBB(
            prev_box, offset, degrees=True, use_z=True, limit_box=False
        )

    def _sample_motion_aug_box(self, ref_bb, cand_id):
        """Apply paper current-frame motion aug N(0, (0.3, 0.2, 0.1)) via inverse-shifted crop box.

        Cropping frame t with `ref_bb` shifted by `-delta` shifts both frame-t points and target
        box center by `+delta` in `ref_bb` local coordinates while keeping target points rigidly
        aligned inside the augmented GT box with zero cut-paste seams.
        """
        if not self.motion_aug or cand_id == 0:
            return ref_bb
        mx, my, mz = self.motion_aug_sigma
        c = self.motion_aug_clip_sigma
        dx = float(np.clip(np.random.randn() * mx, -c * mx, c * mx))
        dy = float(np.clip(np.random.randn() * my, -c * my, c * my))
        dz = float(np.clip(np.random.randn() * mz, -c * mz, c * mz))
        return points_utils.getOffsetBB(
            ref_bb, [-dx, -dy, -dz, 0.0], degrees=True, use_z=True, limit_box=False
        )

    def __getitem__(self, index):
        pair_idx = index // self.num_candidates
        cand_id = index % self.num_candidates
        tracklet_id, frame_id = self.pairs[pair_idx]

        frames = self.dataset.get_frames(tracklet_id, [frame_id - 1, frame_id])
        prev_frame, this_frame = frames[0], frames[1]

        if self.time_flip and np.random.rand() < 0.5:
            prev_frame, this_frame = this_frame, prev_frame

        prev_pc = prev_frame['pc']
        this_pc = this_frame['pc']
        prev_bb = prev_frame['3d_bbox']
        this_bb = this_frame['3d_bbox']

        ref_bb = self._sample_ref_box(prev_bb, cand_id)
        this_crop_bb = self._sample_motion_aug_box(ref_bb, cand_id)

        prev_crop = points_utils.crop_pc_in_range(prev_pc, ref_bb, self.point_cloud_range)
        this_crop = points_utils.crop_pc_in_range(this_pc, this_crop_bb, self.point_cloud_range)

        prev_pts = prev_crop.points.T.astype(np.float32)
        this_pts = this_crop.points.T.astype(np.float32)

        label = _relative_box_label(this_crop_bb, this_bb)

        if self.flip and np.random.rand() < 0.5:
            prev_pts[:, 1] = -prev_pts[:, 1]
            this_pts[:, 1] = -this_pts[:, 1]
            label[1] = -label[1]
            label[3] = -label[3]

        if prev_pts.shape[0] < 1:
            prev_pts = np.zeros((1, 3), dtype=np.float32)
        if this_pts.shape[0] < 1:
            this_pts = np.zeros((1, 3), dtype=np.float32)

        wlh = np.asarray(prev_bb.wlh, dtype=np.float32)

        return {
            'inputs': {
                'prev_points': torch.from_numpy(prev_pts),
                'this_points': torch.from_numpy(this_pts),
                'wlh': torch.from_numpy(wlh),
            },
            'data_samples': {
                'box_label': torch.from_numpy(label),
            },
        }


@DATASETS.register_module()
class TestSampler(torch.utils.data.Dataset):

    def __init__(self, dataset):
        self.dataset = DATASETS.build(dataset)

    def __len__(self):
        return self.dataset.get_num_tracklets()

    def __getitem__(self, index):
        tracklet_annos = self.dataset.tracklet_anno_list[index]
        frame_ids = list(range(len(tracklet_annos)))
        return self.dataset.get_frames(index, frame_ids)
