#!/usr/bin/env python3
"""
MobileNetV1 Partial Model - PyTorch Implementation
Same architecture across all frameworks for fair comparison.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MobileNetV1Partial(nn.Module):
    """
    MobileNet partial block:
    - Pointwise Conv (1x1): 16 -> 32 channels
    - Depthwise Conv (3x3): 32 channels
    Both with ReLU6 activation
    """
    
    def __init__(self, in_channels=16, out_channels=32):
        super().__init__()
        
        # Pointwise convolution (1x1)
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # Depthwise convolution (3x3)
        self.depthwise = nn.Conv2d(
            out_channels, out_channels, 3, padding=1, 
            groups=out_channels, bias=True
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
    
    def forward(self, x):
        # Pointwise conv + ReLU6
        x = self.conv1x1(x)
        x = self.bn1(x)
        x = F.relu6(x)
        
        # Depthwise conv + ReLU6
        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.relu6(x)
        
        return x


def create_model():
    """Create and return the model in eval mode"""
    model = MobileNetV1Partial(in_channels=16, out_channels=32)
    model.eval()
    return model


def get_sample_input():
    """Return sample input tensor (NCHW format)"""
    return torch.randn(1, 16, 56, 56)


if __name__ == "__main__":
    model = create_model()
    x = get_sample_input()
    y = model(x)
    print(f"PyTorch MobileNetV1 Partial")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {y.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters())}")
