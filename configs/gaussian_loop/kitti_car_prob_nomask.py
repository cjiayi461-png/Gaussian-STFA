_base_ = './_base_kitti_car_loop.py'

# Ablation: No BEV mask (Proposal 3 only: full-cov head + differentiable Kalman gate)
model = dict(
    fuser=dict(mask_mode='none'),
)
