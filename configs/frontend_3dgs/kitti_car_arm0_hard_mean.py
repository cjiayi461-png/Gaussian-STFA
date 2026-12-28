_base_ = './_base_kitti_car_fe100ep.py'

# Arm 0: Original VoxelNet hard XYZ-mean VFE + original STFA + SimpleHead
model = dict(
    backbone=dict(agg_mode='hard_mean'),
)
