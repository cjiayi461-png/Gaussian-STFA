_base_ = './_base_kitti_ped_fe100ep.py'

model = dict(
    backbone=dict(agg_mode='hard_mean'),
)
