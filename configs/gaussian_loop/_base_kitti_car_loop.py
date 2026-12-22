_base_ = '../gaussian_stfa/_base_kitti_car.py'

point_cloud_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]
box_aware = True

model = dict(
    type='ProbSiamMo',
    backbone=dict(
        type='VoxelNet',
        point_cloud_range=point_cloud_range,
        voxel_size=[0.075, 0.075, 0.15],
        grid_size=[21, 128, 128],
    ),
    fuser=dict(
        type='MaskedSTFA',
        point_cloud_range=point_cloud_range,
        mask_mode='full',
        mask_prev=True,
        c_l=0.5,
        c_w=0.5,
        fixed_radius=1.8,
        init_kappa=1.0,
    ),
    head=dict(
        type='CovSimpleHead',
        cov_mode='full',
        loss_mode='whitened_rle',
        beta=0.5,
        lambda_z=0.5,
        lambda_anc=0.25,
    ),
    kalman_cfg=dict(
        filter_mode='learned_kf',
        init_rho=0.85,
        init_eta=0.5,
        init_q=(0.25, 0.25, 0.08),
        init_alpha=0.5,
        tau=7.81,
    ),
    cfg=dict(
        point_cloud_range=point_cloud_range,
        box_aware=box_aware,
        prior_dropout=0.2,
        sim_prior_std_range=(0.15, 0.90),
        sim_prior_yaw_std=0.12,
    ),
)
