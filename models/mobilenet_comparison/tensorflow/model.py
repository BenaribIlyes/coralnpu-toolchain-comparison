#!/usr/bin/env python3
"""
TensorFlow MobileNetV1 Partial Model
Matches the PyTorch implementation for comparison.
Architecture: Input(56x56x16) -> Conv1x1 -> ReLU6 -> DepthwiseConv3x3 -> ReLU6 -> Output(56x56x32)
"""

import tensorflow as tf


def create_model():
    """Create MobileNetV1 partial model matching PyTorch architecture"""
    inputs = tf.keras.Input(shape=(56, 56, 16), name='input')
    
    # Pointwise convolution (1x1) - expands 16 -> 32 channels
    x = tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=1,
        strides=1,
        padding='same',
        use_bias=True,
        name='conv1x1'
    )(inputs)
    x = tf.keras.layers.ReLU(max_value=6.0)(x)  # ReLU6
    
    # Depthwise convolution (3x3)
    x = tf.keras.layers.DepthwiseConv2D(
        kernel_size=3,
        strides=1,
        padding='same',
        use_bias=True,
        name='depthwise'
    )(x)
    x = tf.keras.layers.ReLU(max_value=6.0)(x)  # ReLU6
    
    model = tf.keras.Model(inputs=inputs, outputs=x, name='mobilenet_v1_partial')
    return model


def get_sample_input():
    """Generate sample input tensor"""
    import numpy as np
    np.random.seed(42)
    return np.random.randn(1, 56, 56, 16).astype(np.float32)


def get_representative_dataset():
    """Generator for calibration data (required for INT8 quantization)"""
    import numpy as np
    np.random.seed(42)
    for _ in range(100):
        data = np.random.randn(1, 56, 56, 16).astype(np.float32)
        yield [data]


if __name__ == "__main__":
    model = create_model()
    model.summary()
    
    # Test forward pass
    sample_input = get_sample_input()
    output = model.predict(sample_input)
    print(f"\nInput shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
