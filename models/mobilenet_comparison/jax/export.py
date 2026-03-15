#!/usr/bin/env python3
"""
JAX Model Export to IREE via StableHLO
- Float32: Direct export to StableHLO -> MLIR
- INT8: Fake quantization with int8 simulation -> StableHLO -> MLIR
"""

import jax
import jax.numpy as jnp
from jax import export as jax_export
import os
import sys
import argparse
import subprocess
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import create_model, get_sample_input, init_params


def export_float32(output_dir):
    """Export float32 model to StableHLO MLIR"""
    model = create_model()
    sample_input = get_sample_input()
    params = init_params(model, sample_input)
    
    # Create inference function
    @jax.jit
    def forward(x):
        return model.apply(params, x)
    
    # Lower to StableHLO
    input_shape = (1, 56, 56, 16)
    lowered = jax.jit(forward).lower(jnp.zeros(input_shape, dtype=jnp.float32))
    
    # Export to StableHLO bytecode
    stablehlo_path = os.path.join(output_dir, "mobilenet_jax_float32.mlirbc")
    
    try:
        # Use JAX export API
        exported = jax_export.export(forward)(jax.ShapeDtypeStruct(input_shape, jnp.float32))
        
        # Save as StableHLO bytecode
        with open(stablehlo_path, 'wb') as f:
            f.write(exported.mlir_module_serialized)
        print(f"Exported StableHLO bytecode: {stablehlo_path}")
        
        # Convert to text MLIR for inspection
        mlir_path = os.path.join(output_dir, "mobilenet_jax_float32.mlir")
        stablehlo_text = str(lowered.compiler_ir())
        with open(mlir_path, 'w') as f:
            f.write(stablehlo_text)
        print(f"Exported StableHLO MLIR text: {mlir_path}")
        
        return mlir_path
        
    except Exception as e:
        print(f"JAX export error: {e}")
        # Fallback: export MLIR text directly
        mlir_path = os.path.join(output_dir, "mobilenet_jax_float32.mlir")
        stablehlo_text = str(lowered.compiler_ir())
        with open(mlir_path, 'w') as f:
            f.write(stablehlo_text)
        print(f"Exported StableHLO MLIR text: {mlir_path}")
        return mlir_path


def export_int8(output_dir):
    """Export INT8 quantized model via fake quantization"""
    model = create_model()
    sample_input = get_sample_input()
    params = init_params(model, sample_input)
    
    # Scale factor for int8 simulation
    scale = 1.0 / 127.0
    
    def fake_quantize(x):
        """Simulate int8 quantization"""
        return jnp.clip(jnp.round(x / scale), -128, 127) * scale
    
    # Create quantized inference function  
    @jax.jit
    def quantized_forward(x):
        # Quantize input
        x = fake_quantize(x)
        
        # Apply model with quantization between layers
        # Get parameters
        conv1_kernel = params['params']['conv1x1']['kernel']
        conv1_bias = params['params']['conv1x1']['bias']
        dw_kernel = params['params']['depthwise']['kernel']
        dw_bias = params['params']['depthwise']['bias']
        
        # Pointwise conv (1x1)
        x = jax.lax.conv_general_dilated(
            x, conv1_kernel,
            window_strides=(1, 1),
            padding='SAME',
            dimension_numbers=('NHWC', 'HWIO', 'NHWC')
        )
        x = x + conv1_bias.reshape(1, 1, 1, -1)
        x = fake_quantize(x)
        x = jnp.clip(x, 0, 6)  # ReLU6
        
        # Depthwise conv (3x3)
        x = jax.lax.conv_general_dilated(
            x, dw_kernel,
            window_strides=(1, 1),
            padding='SAME',
            feature_group_count=32,
            dimension_numbers=('NHWC', 'HWIO', 'NHWC')
        )
        x = x + dw_bias.reshape(1, 1, 1, -1)
        x = fake_quantize(x)
        x = jnp.clip(x, 0, 6)  # ReLU6
        
        return x
    
    # Lower to StableHLO
    input_shape = (1, 56, 56, 16)
    lowered = jax.jit(quantized_forward).lower(jnp.zeros(input_shape, dtype=jnp.float32))
    
    mlir_path = os.path.join(output_dir, "mobilenet_jax_int8.mlir")
    stablehlo_text = str(lowered.compiler_ir())
    with open(mlir_path, 'w') as f:
        f.write(stablehlo_text)
    print(f"Exported INT8 StableHLO MLIR: {mlir_path}")
    
    return mlir_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', '-o', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--type', '-t', choices=['float32', 'int8', 'all'], default='all')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.type in ['float32', 'all']:
        export_float32(args.output_dir)
    
    if args.type in ['int8', 'all']:
        export_int8(args.output_dir)
