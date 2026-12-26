_base_ = './_base_kitti_car_100ep.py'

point_cloud_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]

# Scheme 1: Single-Scale (s0=16x16) Rigid-SE(2) Continuous Point-Anchored Gaussian-STFA
model = dict(
    fuser=dict(
        type='RigidGeoGaussianSTFA',
        point_cloud_range=point_cloud_range,
        intervention='none',
        window_size=5,
        window_spacing_meters=0.45,
        attn_dim=64,
        max_rigid_trans_meters=2.00,
        max_rigid_yaw_deg=25.0,
        max_residual_meters=0.30,
        min_scale_meters=0.12,
        max_scale_meters=1.45,
        tau_min=1.0,
        tau_max=6.0,
        res_dropout=0.10,
        motion_reg_weight=5e-3,
    ),
)
