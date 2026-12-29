_base_ = './_base_kitti_van_fe100ep.py'

model = dict(
    backbone=dict(
        agg_mode='method_b_3dgs',
        pt_feat_dim=16,
        min_support_pts=4,
        sigma_iso_cells=0.55,
        sigma_min_cells=0.40,
        sigma_max_cells=1.15,
        sigma_scale_alpha=1.60,
    ),
)
