_base_ = './kitti_car_gaussian.py'

# Ablation arm: anisotropic Wendland C2 compactly-supported kernel
model = dict(
    fuser=dict(mode='wendland'),
)
