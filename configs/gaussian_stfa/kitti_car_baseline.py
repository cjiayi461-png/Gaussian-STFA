_base_ = './_base_kitti_car.py'

# Baseline SiamMo with original STFA
model = dict(
    fuser=dict(type='STFA'),
)
