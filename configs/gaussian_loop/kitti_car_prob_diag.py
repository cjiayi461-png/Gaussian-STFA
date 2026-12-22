_base_ = './_base_kitti_car_loop.py'

# Ablation: Diagonal covariance instead of full 3x3 covariance
model = dict(
    head=dict(cov_mode='diag'),
)
