import torch
from model import UNet3D

model = UNet3D()

x = torch.randn(1, 4, 128, 128, 128)

y = model(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)