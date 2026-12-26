_base_ = './_base_kitti_car_100ep.py'

point_cloud_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]

# Scheme 2: Minimal Single-Scale (s0=16x16) Cosine-Normalized Gaussian-STFA
model = dict(
    fuser=dict(
        type='SingleScaleCosineSTFA',
        point_cloud_range=point_cloud_range,
        intervention='none',
        window_size=5,
        attn_dim=64,
        min_scale_cells=0.45,
        max_scale_cells=2.50,
        max_offset_meters=1.20,
        tau_min=1.0,
        tau_max=6.0,
        res_dropout=0.10,
        offset_reg_weight=1e-2,
    ),
)
