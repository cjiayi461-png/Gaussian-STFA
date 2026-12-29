_base_ = './_base_kitti_cyc_fe100ep.py'

model = dict(
    backbone=dict(agg_mode='hard_mean'),
)
