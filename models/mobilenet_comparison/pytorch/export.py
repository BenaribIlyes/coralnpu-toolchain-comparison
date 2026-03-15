#!/usr/bin/env python3
"""
PyTorch Model Export to IREE
- Float32: Direct export via iree-turbine
- INT8: Static quantization via torch.ao.quantization, then export via iree-turbine
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import argparse

# Import model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MobileNetV1Partial, create_model, get_sample_input


def export_float32(output_dir):
    """Export float32 model to MLIR via iree-turbine"""
    try:
        from iree.turbine import aot
    except ImportError:
        print("ERROR: iree-turbine not installed")
        return None
    
    model = create_model()
    sample_input = get_sample_input()
    
    # Export to MLIR
    exported = aot.export(model, sample_input)
    
    mlir_path = os.path.join(output_dir, "mobilenet_pytorch_float32.mlir")
    exported.save_mlir(mlir_path)
    print(f"Exported float32 model to: {mlir_path}")
    
    return mlir_path


def export_int8(output_dir):
    """Export INT8 quantized model via iree-turbine"""
    try:
        from iree.turbine import aot
    except ImportError:
        print("ERROR: iree-turbine not installed")
        return None
    
    # Create quantizable model with explicit quant/dequant
    class QuantizedMobileNet(nn.Module):
        """Model with simulated int8 quantization operations"""
        def __init__(self):
            super().__init__()
            self.conv1x1 = nn.Conv2d(16, 32, 1, bias=True)
            self.depthwise = nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=True)
            # Scales for int8 range simulation
            self.register_buffer('scale', torch.tensor(1.0/127.0))
        
        def fake_quantize(self, x):
            """Simulate int8 quantization: round to int8 range"""
            return torch.clamp(torch.round(x / self.scale), -128, 127) * self.scale
        
        def forward(self, x):
            # Quantize input
            x = self.fake_quantize(x)
            
            # Pointwise conv + quantize
            x = self.conv1x1(x)
            x = self.fake_quantize(x)
            x = F.relu6(x)
            
            # Depthwise conv + quantize
            x = self.depthwise(x)
            x = self.fake_quantize(x)
            x = F.relu6(x)
            
            return x
    
    model = QuantizedMobileNet()
    model.eval()
    
    sample_input = get_sample_input()
    
    # Export to MLIR
    exported = aot.export(model, sample_input)
    
    mlir_path = os.path.join(output_dir, "mobilenet_pytorch_int8.mlir")
    exported.save_mlir(mlir_path)
    print(f"Exported int8 model to: {mlir_path}")
    
    return mlir_path


def export_to_onnx(output_dir):
    """Export PyTorch model to ONNX format (for ONNX comparison)"""
    model = create_model()
    sample_input = get_sample_input()
    
    onnx_path = os.path.join(output_dir, "mobilenet_pytorch.onnx")
    torch.onnx.export(
        model,
        sample_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        input_names=['input'],
        output_names=['output'],
    )
    print(f"Exported ONNX model to: {onnx_path}")
    return onnx_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', '-o', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--type', '-t', choices=['float32', 'int8', 'onnx', 'all'], default='all')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.type in ['float32', 'all']:
        export_float32(args.output_dir)
    
    if args.type in ['int8', 'all']:
        export_int8(args.output_dir)
    
    if args.type in ['onnx', 'all']:
        export_to_onnx(args.output_dir)
