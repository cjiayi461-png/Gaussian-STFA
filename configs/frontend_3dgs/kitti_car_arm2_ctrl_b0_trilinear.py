_base_ = './_base_kitti_car_fe100ep.py'

# Arm 2 (Control B0): Soft trilinear splatting [M_v, R_v, F_v, real_occ] (identical params to Arm 1 & Arm 3)
model = dict(
    backbone=dict(
        agg_mode='ctrl_b0_trilinear',
        pt_feat_dim=16,
        min_support_pts=4,
    ),
)
