# MobileNetV1 Multi-Framework Comparison

This directory contains identical MobileNetV1 partial models implemented in 4 frameworks:
- **PyTorch** - Quantization via torch.ao.quantization, export via iree-turbine
- **JAX** - Quantization via fake quantization, export via StableHLO → IREE
- **TensorFlow** - Quantization via TFLite, export via iree-import-tflite
- **ONNX** - Quantization via onnxruntime, export via iree-import-onnx

## Model Architecture (identical across all frameworks)
- Input: 1×56×56×16 (or 1×16×56×56 for NCHW)
- Pointwise Conv (1×1): 16 → 32 channels
- ReLU6
- Depthwise Conv (3×3): 32 channels  
- ReLU6
- Output: 1×56×56×32

## Comparison Types
1. **Float32** - Unquantized models
2. **INT8** - Quantized using each framework's native tools

## Usage
```bash
# Run full comparison
./run_full_comparison.sh
```
