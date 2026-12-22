_base_ = './kitti_car_gaussian.py'

# Ablation arm: learned offset without Gaussian spatial kernel (same KxK budget)
model = dict(
    fuser=dict(mode='offset_only'),
)
