#!/usr/bin/env python3
"""
ONNX Model Export to IREE
- Float32: ONNX model -> iree-import-onnx
- INT8: ONNX model + onnxruntime.quantization -> iree-import-onnx

Uses PyTorch to create the initial ONNX model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import argparse
import subprocess
import numpy as np


class MobileNetV1Partial(nn.Module):
    """MobileNetV1 partial block for ONNX export"""
    def __init__(self, in_channels=16, out_channels=32):
        super().__init__()
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        self.depthwise = nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels, bias=True)
    
    def forward(self, x):
        x = self.conv1x1(x)
        x = F.relu6(x)
        x = self.depthwise(x)
        x = F.relu6(x)
        return x


def create_onnx_float32(output_dir):
    """Create float32 ONNX model from PyTorch"""
    model = MobileNetV1Partial()
    model.eval()
    
    # Sample input (NCHW for PyTorch -> ONNX)
    sample_input = torch.randn(1, 16, 56, 56)
    
    onnx_path = os.path.join(output_dir, "mobilenet_onnx_float32.onnx")
    torch.onnx.export(
        model,
        sample_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=None  # Fixed shape for better optimization
    )
    print(f"Created ONNX float32 model: {onnx_path}")
    return onnx_path


def export_float32(output_dir):
    """Export float32 ONNX model to IREE MLIR"""
    onnx_path = create_onnx_float32(output_dir)
    
    # Convert to MLIR via iree-import-onnx
    mlir_path = os.path.join(output_dir, "mobilenet_onnx_float32.mlir")
    try:
        result = subprocess.run(
            ['iree-import-onnx', onnx_path, '-o', mlir_path],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print(f"Exported float32 MLIR: {mlir_path}")
            return mlir_path
        else:
            print(f"iree-import-onnx error: {result.stderr}")
            return onnx_path
    except FileNotFoundError:
        print("WARNING: iree-import-onnx not found. ONNX file saved.")
        return onnx_path


def export_int8(output_dir):
    """Export INT8 quantized ONNX model to IREE MLIR"""
    try:
        import onnx
        from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType
    except ImportError:
        print("ERROR: onnxruntime-quantization not installed")
        print("Install with: pip install onnxruntime")
        return None
    
    # First create float32 ONNX model
    float32_path = create_onnx_float32(output_dir)
    int8_onnx_path = os.path.join(output_dir, "mobilenet_onnx_int8.onnx")
    
    # Create calibration data reader
    class RandomCalibrationReader(CalibrationDataReader):
        def __init__(self, num_samples=100):
            np.random.seed(42)
            self.data = [np.random.randn(1, 16, 56, 56).astype(np.float32) for _ in range(num_samples)]
            self.index = 0
        
        def get_next(self):
            if self.index >= len(self.data):
                return None
            data = {'input': self.data[self.index]}
            self.index += 1
            return data
        
        def rewind(self):
            self.index = 0
    
    calibration_reader = RandomCalibrationReader(num_samples=50)
    
    # Quantize to INT8
    quantize_static(
        float32_path,
        int8_onnx_path,
        calibration_reader,
        quant_format=QuantType.QInt8,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
    )
    print(f"Created ONNX INT8 model: {int8_onnx_path}")
    
    # Convert to MLIR via iree-import-onnx
    mlir_path = os.path.join(output_dir, "mobilenet_onnx_int8.mlir")
    try:
        result = subprocess.run(
            ['iree-import-onnx', int8_onnx_path, '-o', mlir_path],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print(f"Exported INT8 MLIR: {mlir_path}")
            return mlir_path
        else:
            print(f"iree-import-onnx error: {result.stderr}")
            return int8_onnx_path
    except FileNotFoundError:
        print("WARNING: iree-import-onnx not found. ONNX file saved.")
        return int8_onnx_path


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
