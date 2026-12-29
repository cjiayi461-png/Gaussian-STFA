# Experiment B: Uniform ref-box jitter U(-0.3,0.3)/U(-6,6), no motion aug
_base_ = '../kitti_van_arm2_ctrl_b0_trilinear.py'

train_dataset = dict(
    cfg=dict(
        ref_jitter_mode='uniform',
        ref_jitter_uniform=(0.3, 0.3, 0.1, 6.0),
        motion_aug=False,
        motion_aug_sigma=(0.3, 0.2, 0.1),
        motion_aug_clip_sigma=3.0,
    )
)

train_dataloader = dict(
    dataset=dict(
        cfg=dict(
            ref_jitter_mode='uniform',
            ref_jitter_uniform=(0.3, 0.3, 0.1, 6.0),
            motion_aug=False,
            motion_aug_sigma=(0.3, 0.2, 0.1),
            motion_aug_clip_sigma=3.0,
        )
    )
)
