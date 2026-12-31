# Isolated Van Fix400 recipe transfer. Keep Ped geometry, schedule and evaluation.
_base_ = '../fullpower_aligned/kitti_ped_fp400_arm3_method_b_3dgs.py'

model = dict(head=dict(fix_yaw_scale=True))
# MMEngine merges these two dictionaries independently.
train_dataset = dict(cfg=dict(flip=True, time_flip=True))
train_dataloader = dict(dataset=train_dataset, batch_size=128)
optim_wrapper = dict(type='OptimWrapper', accumulative_counts=2)
