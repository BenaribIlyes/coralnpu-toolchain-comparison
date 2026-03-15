# MobileNetV1 Compilation Comparison for CoralNPU

**Target Hardware:** CoralNPU (rv32imf_zve32x)

- `zve32x`: Integer-only vector extension (32-bit elements)
- `f`: Scalar floating-point

## Float32 Models (Without Quantization)

| Framework | File Size | Instructions | Vector Ops | Vector % | Memory Ops | Memory % |
|-----------|-----------|--------------|------------|----------|------------|----------|
| pytorch | 49,237 | 7,504 | 0 | 0.0% | 3,914 | 52.2% |
| jax | 47,714 | 7,897 | 0 | 0.0% | 3,386 | 42.9% |
| tensorflow | 18,587 | 1,128 | 0 | 0.0% | 498 | 44.1% |
| onnx | 58,562 | 9,581 | 0 | 0.0% | 4,680 | 48.8% |

## INT8 Quantized Models

| Framework | Quantization Tool | File Size | Instructions | Vector Ops | Vector % | Memory Ops | Memory % |
|-----------|------------------|-----------|--------------|------------|----------|------------|----------|
| pytorch | torch.ao.quantization | 25,021 | 1,853 | 0 | 0.0% | 326 | 17.6% |
| jax | JAX native int8 | 62,147 | 12,000 | 0 | 0.0% | 4,404 | 36.7% |
| tensorflow | TFLite INT8 | 16,607 | 888 | 225 | 25.3% | 297 | 33.4% |
| onnx | onnxruntime QDQ | 34,462 | 4,940 | 0 | 0.0% | 1,295 | 26.2% |

## Key Findings

- **Float32 average vector usage:** 0.0%
- **Float32 average memory ops:** 47.0%
- **INT8 average vector usage:** 6.3%
- **INT8 average memory ops:** 28.5%
- **INT8 enables +6.3% more vector utilization** on zve32x hardware

## Framework-Specific Export Paths

| Framework | Export Tool | Input Format | IREE Input Type |
|-----------|-------------|--------------|----------------|
| PyTorch | iree-turbine | Torch Dialect | `--iree-input-type=torch` |
| JAX | JAX export | StableHLO | `--iree-input-type=stablehlo` |
| TensorFlow | iree-import-tflite | TOSA | `--iree-input-type=tosa` |
| ONNX | iree-import-onnx | ONNX Dialect | `--iree-input-type=onnx` |

## Analysis Notes

### Why Only TensorFlow Achieves Vectorization?

Only TensorFlow's TFLite INT8 quantization produces vector instructions on zve32x hardware because:

1. **TOSA representation**: TFLite uses TOSA (Tensor Operator Set Architecture) which has explicit quantized operations
2. **IREE optimization path**: IREE's TOSA input path has mature support for lowering quantized ops to RVV integer vectors
3. **Other frameworks' limitations**:
   - PyTorch torch dialect quantized ops don't lower well to integer vectors
   - JAX/StableHLO uses float32 internally even with int8 inputs/outputs
   - ONNX QDQ format gets converted to float operations by IREE

### Recommendation

For maximum vector utilization on CoralNPU (rv32imf_zve32x):
- Use TFLite for model conversion with full INT8 quantization
- Or convert models to TFLite format before importing to IREE
