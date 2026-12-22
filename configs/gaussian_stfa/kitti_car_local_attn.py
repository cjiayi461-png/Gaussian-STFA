_base_ = './kitti_car_gaussian.py'

# Ablation arm: plain local cross-attention (no offset, no Gaussian kernel, same KxK budget)
model = dict(
    fuser=dict(mode='local_attn'),
)
