_base_ = './kitti_car_gaussian.py'

# Ablation arm: isotropic (circular) Gaussian kernel
model = dict(
    fuser=dict(mode='iso_gaussian'),
)
