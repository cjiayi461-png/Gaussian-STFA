_base_ = './_base_kitti_car_loop.py'

# Ablation: Fixed-radius circular BEV mask
model = dict(
    fuser=dict(mask_mode='fixed_circle'),
)
