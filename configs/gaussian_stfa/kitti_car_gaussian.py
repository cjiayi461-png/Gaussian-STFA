_base_ = './_base_kitti_car.py'

point_cloud_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]

# Full anisotropic 2D Gaussian-STFA
model = dict(
    fuser=dict(
        type='GaussianSTFA',
        point_cloud_range=point_cloud_range,
        mode='gaussian',
        intervention='none',
        window_sizes=(5, 5, 5),
        attn_dim=64,
        min_scale_cells=0.5,
        max_scale_cells=3.0,
        max_offset_meters=3.5,
    ),
)
