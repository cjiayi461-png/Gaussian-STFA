_base_ = './_base_kitti_car_100ep.py'

point_cloud_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]

# Scheme 3: Object-Centric Sparse Foreground 2D GMM Kernel Correlation Fuser
model = dict(
    fuser=dict(
        type='SparseGMMSTFA',
        point_cloud_range=point_cloud_range,
        intervention='none',
        max_primitives=24,
        attn_dim=64,
        max_rigid_trans_meters=2.00,
        max_rigid_yaw_deg=25.0,
        hyp_trans_delta=0.35,
        hyp_yaw_delta_deg=6.0,
        min_scale_meters=0.12,
        max_scale_meters=1.40,
        center_prior_alpha=0.12,
        tau_min=1.0,
        tau_max=6.0,
        res_dropout=0.10,
    ),
)
