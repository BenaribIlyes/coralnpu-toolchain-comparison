#!/usr/bin/env python3
"""
ONNX Model Export with REAL INT8 Quantization
Uses onnxruntime.quantization with QDQ format for proper int8 ops
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import argparse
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


def export_float32_onnx(output_dir):
    """Create float32 ONNX model for quantization"""
    model = MobileNetV1Partial()
    model.eval()
    
    sample_input = torch.randn(1, 16, 56, 56)
    
    onnx_path = os.path.join(output_dir, "mobilenet_onnx_float32_base.onnx")
    torch.onnx.export(
        model,
        sample_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        input_names=['input'],
        output_names=['output'],
    )
    print(f"Created base ONNX model: {onnx_path}")
    return onnx_path


def export_int8_qdq(output_dir):
    """Export INT8 quantized model using QDQ format (proper quantization)"""
    try:
        import onnx
        from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError as e:
        print(f"ERROR: Required packages not installed: {e}")
        print("Install with: pip install onnx onnxruntime")
        return None
    
    # First create float32 ONNX model
    float32_path = export_float32_onnx(output_dir)
    
    # Preprocess model for quantization
    preprocessed_path = os.path.join(output_dir, "mobilenet_onnx_preprocessed.onnx")
    quant_pre_process(float32_path, preprocessed_path)
    print(f"Preprocessed model: {preprocessed_path}")
    
    int8_onnx_path = os.path.join(output_dir, "mobilenet_onnx_int8_qdq.onnx")
    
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
    
    calibration_reader = RandomCalibrationReader(num_samples=100)
    
    # Quantize with QDQ format (proper int8 quantization)
    quantize_static(
        preprocessed_path,
        int8_onnx_path,
        calibration_reader,
        quant_format=QuantFormat.QDQ,  # Use QDQ format for proper int8
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
    )
    print(f"Created QDQ INT8 model: {int8_onnx_path}")
    
    # Verify quantization
    model = onnx.load(int8_onnx_path)
    has_qdq = False
    has_int8_conv = False
    for node in model.graph.node:
        if 'QuantizeLinear' in node.op_type or 'DequantizeLinear' in node.op_type:
            has_qdq = True
        if 'QLinearConv' in node.op_type or 'ConvInteger' in node.op_type:
            has_int8_conv = True
    
    print(f"  Has QDQ nodes: {has_qdq}")
    print(f"  Has INT8 convolution: {has_int8_conv}")
    
    return int8_onnx_path


def export_int8_qoperator(output_dir):
    """Export INT8 model using QOperator format (fused int8 ops)"""
    try:
        import onnx
        from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError as e:
        print(f"ERROR: Required packages not installed: {e}")
        return None
    
    # Create float32 model
    float32_path = export_float32_onnx(output_dir)
    
    # Preprocess
    preprocessed_path = os.path.join(output_dir, "mobilenet_onnx_preprocessed.onnx")
    quant_pre_process(float32_path, preprocessed_path)
    
    int8_onnx_path = os.path.join(output_dir, "mobilenet_onnx_int8_qoperator.onnx")
    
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
    
    calibration_reader = RandomCalibrationReader(num_samples=100)
    
    # Quantize with QOperator format (fused int8 ops)
    quantize_static(
        preprocessed_path,
        int8_onnx_path,
        calibration_reader,
        quant_format=QuantFormat.QOperator,  # Use QOperator for fused int8 ops
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    print(f"Created QOperator INT8 model: {int8_onnx_path}")
    
    # Verify
    model = onnx.load(int8_onnx_path)
    int8_ops = []
    for node in model.graph.node:
        if 'Integer' in node.op_type or 'QLinear' in node.op_type:
            int8_ops.append(node.op_type)
    
    print(f"  INT8 operations: {set(int8_ops)}")
    
    return int8_onnx_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', '-o', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--format', '-f', choices=['qdq', 'qoperator', 'all'], default='all')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.format in ['qdq', 'all']:
        export_int8_qdq(args.output_dir)
    
    if args.format in ['qoperator', 'all']:
        export_int8_qoperator(args.output_dir)
