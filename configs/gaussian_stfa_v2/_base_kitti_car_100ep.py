_base_ = '../default_runtime.py'

data_dir = './data/kitti'
category_name = 'Car'
batch_size = 128
point_cloud_range = [-4.8, -4.8, -1.5, 4.8, 4.8, 1.5]
box_aware = True

epoch_num = 100
lr = 1e-4

train_cfg = dict(by_epoch=True, max_epochs=epoch_num, val_interval=5)

# Smooth Cosine LR decay 1e-4 -> 1e-6 over 100 epochs to prevent late-epoch overfitting
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        T_max=epoch_num,
        eta_min=1e-6,
        begin=0,
        end=epoch_num,
        by_epoch=True,
    )
]

# Save ONLY lightweight milestones at Ep40, Ep60, Ep80 + converged best_success (ep>=50) + epoch_100
milestone_epochs = (40, 60, 80)
converged_best = dict(min_epoch=50, metric='success', rule='greater')

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=100,
        max_keep_ckpts=1,
        save_last=True,
        save_best='success',
        rule='greater',
    )
)

model = dict(
    type='SiamMo',
    backbone=dict(
        type='VoxelNet',
        point_cloud_range=point_cloud_range,
        voxel_size=[0.075, 0.075, 0.15],
        grid_size=[21, 128, 128],
    ),
    fuser=dict(type='STFA'),
    head=dict(type='SimpleHead'),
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
        num_candidates=2,
        target_thr=None,
        search_thr=5,
        point_cloud_range=point_cloud_range,
        time_flip=True,
        flip=False,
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
