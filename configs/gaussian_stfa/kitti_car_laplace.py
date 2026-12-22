_base_ = './kitti_car_gaussian.py'

# Ablation arm: anisotropic Laplace kernel (same KxK budget & covariance parameterization)
model = dict(
    fuser=dict(mode='laplace'),
)
