_base_ = './_base_kitti_car_fe100ep.py'

# Arm 1 (Control A): Local 3D neighborhood geometry encoding + hard 1-cell assignment (no cross-cell splatting)
model = dict(
    backbone=dict(
        agg_mode='ctrl_a_geom',
        pt_feat_dim=16,
        min_support_pts=4,
    ),
)
