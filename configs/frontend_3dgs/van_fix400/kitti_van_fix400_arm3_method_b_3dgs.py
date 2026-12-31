_base_ = '../../default_runtime.py'

data_dir = './data/kitti'
category_name = 'Van'
batch_size = 128
point_cloud_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]
voxel_size = [0.075, 0.075, 0.15]
grid_size = [21, 128, 128]
box_aware = True

epoch_num = 400
lr = 1e-4

# Pure FP32 + accumulative_counts=2 -> matches author 2-GPU effective Batch Size = 256 (31 steps/ep)
# and eliminates fp16 RLE normalizing-flow gradient spikes on the 38-tracklet Van set.
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    accumulative_counts=2,
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.001),
    clip_grad=dict(max_norm=20, norm_type=2),
    constructor='DefaultOptimWrapperConstructor',
    paramwise_cfg=dict(bias_decay_mult=0.0, norm_decay_mult=0.0),
)

train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=5)

# Official SiamMo constant lr=1e-4 for first 75% epochs, then gentle cosine tail 1e-4 -> 1e-5
param_scheduler = [
    dict(
        type='ConstantLR',
        factor=1.0,
        begin=0,
        end=300,
        by_epoch=True,
    ),
    dict(
        type='CosineAnnealingLR',
        T_max=100,
        eta_min=1e-5,
        begin=300,
        end=epoch_num,
        by_epoch=True,
    ),
]

# Retain ONLY 100/200/300/400 + Dual Best (Ours-Val & Test-Oracle, separately labeled!)
milestone_epochs = (100, 200, 300)
converged_best = dict(
    min_epoch=100,
    metric='success',
    rule='greater',
    filename_prefix='best_ours_val',
)
test_oracle_best = dict(
    interval=5,
    min_epoch=1,
    metric='success',
    filename_prefix='best_test_oracle',
)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=epoch_num,
        max_keep_ckpts=1,
        save_last=True,
        save_best=None,
    )
)

model = dict(
    type='SiamMo',
    backbone=dict(
        type='GaussianVoxelNet',
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        grid_size=grid_size,
        agg_mode='method_b_3dgs',
    ),
    fuser=dict(type='STFA'),
    head=dict(type='SimpleHead', fix_yaw_scale=True),
    cfg=dict(
        point_cloud_range=point_cloud_range,
        box_aware=box_aware,
    ),
)

train_dataset = dict(
    type='TrainSampler',
    dataset=dict(
        type='KittiDataset',
        path=data_dir,
        split='Train',
        category_name=category_name,
        preloading=True,
        preload_offset=10,
    ),
    cfg=dict(
        official_siammo=True,
        enforce_thr=True,
        include_first_frame=True,
        ref_jitter_mode='uniform',
        ref_jitter_uniform=(0.3, 0.3, 0.3, 6.0),
        motion_aug=True,
        motion_aug_sigma=(0.3, 0.2, 0.1),
        motion_aug_clip_sigma=0.0,
        num_candidates=4,
        target_thr=10,
        search_thr=20,
        point_cloud_range=point_cloud_range,
        # Paper Section 2.2 spatial & temporal flip: 4x symmetric diversity on 38 Van tracklets
        time_flip=True,
        flip=True,
    ),
)

val_dataset = dict(
    type='TestSampler',
    dataset=dict(
        type='KittiDataset',
        path=data_dir,
        split='Valid',
        category_name=category_name,
        preloading=True,
        preload_offset=-1,
    ),
)

test_dataset = dict(
    type='TestSampler',
    dataset=dict(
        type='KittiDataset',
        path=data_dir,
        split='Test',
        category_name=category_name,
        preloading=True,
        preload_offset=-1,
    ),
)

train_dataloader = dict(
    dataset=train_dataset,
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
)

val_dataloader = dict(
    dataset=val_dataset,
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    collate_fn=lambda x: x,
)

test_dataloader = dict(
    dataset=test_dataset,
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    collate_fn=lambda x: x,
)
