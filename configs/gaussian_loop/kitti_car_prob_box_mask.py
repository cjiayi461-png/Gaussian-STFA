_base_ = './_base_kitti_car_loop.py'

# Ablation: Target-footprint-only BEV mask (Sigma_box only, no P_bar uncertainty expansion)
model = dict(
    fuser=dict(mask_mode='box_only'),
)
