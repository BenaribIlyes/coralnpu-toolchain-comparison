#!/usr/bin/env python3
"""
PyTorch Model Export with REAL INT8 Static Quantization
Uses torch.ao.quantization for actual int8 inference
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import argparse
import copy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MobileNetV1Partial, create_model, get_sample_input


class QuantizableMobileNet(nn.Module):
    """MobileNet with QuantStub/DeQuantStub for static quantization"""
    def __init__(self, in_channels=16, out_channels=32):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.depthwise = nn.Conv2d(out_channels, out_channels, 3, padding=1, groups=out_channels, bias=True)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dequant = torch.ao.quantization.DeQuantStub()
    
    def forward(self, x):
        x = self.quant(x)
        x = self.conv1x1(x)
        x = self.bn1(x)
        x = F.relu6(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = F.relu6(x)
        x = self.dequant(x)
        return x
    
    def fuse_model(self):
        """Fuse Conv+BN+ReLU for better quantization"""
        torch.ao.quantization.fuse_modules(self, ['conv1x1', 'bn1'], inplace=True)
        torch.ao.quantization.fuse_modules(self, ['depthwise', 'bn2'], inplace=True)


def calibrate_model(model, num_batches=100):
    """Run calibration data through the model"""
    model.eval()
    torch.manual_seed(42)
    for _ in range(num_batches):
        x = torch.randn(1, 16, 56, 56)
        model(x)


def export_int8_quantized(output_dir):
    """Export properly quantized INT8 model"""
    
    # Create quantizable model
    model = QuantizableMobileNet()
    model.eval()
    
    # Fuse modules for quantization
    model.fuse_model()
    
    # Configure quantization
    model.qconfig = torch.ao.quantization.get_default_qconfig('x86')
    
    # Prepare for quantization (inserts observers)
    torch.ao.quantization.prepare(model, inplace=True)
    
    # Calibrate with sample data
    print("Calibrating model...")
    calibrate_model(model, num_batches=100)
    
    # Convert to quantized model
    print("Converting to quantized model...")
    torch.ao.quantization.convert(model, inplace=True)
    
    print(f"Model type after quantization: {type(model.conv1x1)}")
    
    # Try to export via TorchScript
    scripted = torch.jit.script(model)
    
    # Save TorchScript model
    ts_path = os.path.join(output_dir, "mobilenet_pytorch_int8_quantized.pt")
    scripted.save(ts_path)
    print(f"Saved TorchScript model: {ts_path}")
    
    return ts_path


def export_to_onnx_int8(output_dir):
    """Export quantized model via ONNX for better IREE compatibility"""
    
    # Create and quantize model
    model = QuantizableMobileNet()
    model.eval()
    model.fuse_model()
    model.qconfig = torch.ao.quantization.get_default_qconfig('x86')
    torch.ao.quantization.prepare(model, inplace=True)
    calibrate_model(model, num_batches=100)
    torch.ao.quantization.convert(model, inplace=True)
    
    # Create sample input
    sample_input = torch.randn(1, 16, 56, 56)
    
    # Export to ONNX
    onnx_path = os.path.join(output_dir, "mobilenet_pytorch_int8_native.onnx")
    
    try:
        torch.onnx.export(
            model,
            sample_input,
            onnx_path,
            export_params=True,
            opset_version=13,
            input_names=['input'],
            output_names=['output'],
        )
        print(f"Exported quantized ONNX model: {onnx_path}")
        return onnx_path
    except Exception as e:
        print(f"ONNX export failed: {e}")
        return None


def export_via_dynamo_int8(output_dir):
    """Export INT8 model via torch.compile + dynamo export"""
    try:
        from iree.turbine import aot
    except ImportError:
        print("ERROR: iree-turbine not installed")
        return None
    
    # Create model with explicit int8 operations using torch.compile
    class ExplicitInt8Model(nn.Module):
        """Model that explicitly uses int8 arithmetic"""
        def __init__(self):
            super().__init__()
            # Use quantized linear layers
            self.conv1x1_weight = nn.Parameter(torch.randn(32, 16, 1, 1))
            self.conv1x1_bias = nn.Parameter(torch.randn(32))
            self.dw_weight = nn.Parameter(torch.randn(32, 1, 3, 3))
            self.dw_bias = nn.Parameter(torch.randn(32))
            
            # Quantization parameters (scale, zero_point)
            self.register_buffer('input_scale', torch.tensor(0.1))
            self.register_buffer('input_zp', torch.tensor(0, dtype=torch.int32))
            self.register_buffer('weight_scale', torch.tensor(0.01))
            self.register_buffer('output_scale', torch.tensor(0.1))
        
        def forward(self, x):
            # Quantize input to int8
            x_q = torch.clamp(torch.round(x / self.input_scale) + self.input_zp, -128, 127).to(torch.int8)
            
            # Dequantize for computation (simulating quantized ops)
            x_f = (x_q.float() - self.input_zp) * self.input_scale
            
            # Pointwise conv
            x_f = F.conv2d(x_f, self.conv1x1_weight, self.conv1x1_bias)
            x_f = F.relu6(x_f)
            
            # Quantize intermediate
            x_q = torch.clamp(torch.round(x_f / self.output_scale), -128, 127).to(torch.int8)
            x_f = x_q.float() * self.output_scale
            
            # Depthwise conv
            x_f = F.conv2d(x_f, self.dw_weight, self.dw_bias, padding=1, groups=32)
            x_f = F.relu6(x_f)
            
            return x_f
    
    model = ExplicitInt8Model()
    model.eval()
    
    sample_input = torch.randn(1, 16, 56, 56)
    
    # Export to MLIR
    exported = aot.export(model, sample_input)
    
    mlir_path = os.path.join(output_dir, "mobilenet_pytorch_int8_explicit.mlir")
    exported.save_mlir(mlir_path)
    print(f"Exported INT8 explicit model to: {mlir_path}")
    
    return mlir_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', '-o', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--method', '-m', choices=['native', 'onnx', 'explicit', 'all'], default='all')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.method in ['native', 'all']:
        export_int8_quantized(args.output_dir)
    
    if args.method in ['onnx', 'all']:
        export_to_onnx_int8(args.output_dir)
    
    if args.method in ['explicit', 'all']:
        export_via_dynamo_int8(args.output_dir)
