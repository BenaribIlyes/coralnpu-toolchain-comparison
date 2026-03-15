#!/usr/bin/env python3
"""
JAX/Flax MobileNetV1 Partial Model
Matches the PyTorch implementation for comparison.
Architecture: Input(56x56x16) -> Conv1x1 -> ReLU6 -> DepthwiseConv3x3 -> ReLU6 -> Output(56x56x32)
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Any


class MobileNetV1Partial(nn.Module):
    """
    MobileNetV1 partial block.
    Input: (batch, 56, 56, 16) - NHWC format
    Output: (batch, 56, 56, 32)
    """
    dtype: Any = jnp.float32
    
    @nn.compact
    def __call__(self, x, training: bool = False):
        # Pointwise convolution (1x1) - expands 16 -> 32 channels
        x = nn.Conv(
            features=32,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='SAME',
            use_bias=True,
            dtype=self.dtype,
            name='conv1x1'
        )(x)
        x = jnp.clip(x, 0, 6)  # ReLU6
        
        # Depthwise convolution (3x3) using feature_group_count
        # Use flax's built-in Conv with feature_group_count for depthwise conv
        x = nn.Conv(
            features=32,  # Keep same number of channels
            kernel_size=(3, 3),
            strides=(1, 1),
            padding='SAME',
            use_bias=True,
            feature_group_count=32,  # Depthwise: one filter per channel
            dtype=self.dtype,
            name='depthwise'
        )(x)
        x = jnp.clip(x, 0, 6)  # ReLU6
        
        return x


def create_model():
    """Create MobileNetV1 partial model"""
    return MobileNetV1Partial()


def get_sample_input():
    """Generate sample input tensor (NHWC format)"""
    key = jax.random.PRNGKey(42)
    return jax.random.normal(key, (1, 56, 56, 16))


def init_params(model, sample_input):
    """Initialize model parameters"""
    key = jax.random.PRNGKey(0)
    params = model.init(key, sample_input)
    return params


if __name__ == "__main__":
    model = create_model()
    sample_input = get_sample_input()
    params = init_params(model, sample_input)
    
    print("Model parameters:")
    print(jax.tree_util.tree_map(lambda x: x.shape, params))
    
    # Test forward pass
    output = model.apply(params, sample_input)
    print(f"\nInput shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
