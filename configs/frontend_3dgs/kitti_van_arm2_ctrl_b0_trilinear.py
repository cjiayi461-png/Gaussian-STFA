_base_ = './_base_kitti_van_fe100ep.py'

model = dict(
    backbone=dict(
        agg_mode='ctrl_b0_trilinear',
        pt_feat_dim=16,
        min_support_pts=4,
    ),
)
