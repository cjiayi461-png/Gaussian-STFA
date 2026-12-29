# Experiment C: Original Gaussian ref-box jitter + paper motion aug N(0,(0.3,0.2,0.1))
_base_ = '../kitti_van_arm2_ctrl_b0_trilinear.py'

train_dataset = dict(
    cfg=dict(
        ref_jitter_mode='gaussian',
        ref_jitter_uniform=(0.3, 0.3, 0.1, 6.0),
        motion_aug=True,
        motion_aug_sigma=(0.3, 0.2, 0.1),
        motion_aug_clip_sigma=3.0,
    )
)

train_dataloader = dict(
    dataset=dict(
        cfg=dict(
            ref_jitter_mode='gaussian',
            ref_jitter_uniform=(0.3, 0.3, 0.1, 6.0),
            motion_aug=True,
            motion_aug_sigma=(0.3, 0.2, 0.1),
            motion_aug_clip_sigma=3.0,
        )
    )
)
