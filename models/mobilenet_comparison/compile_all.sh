#!/bin/bash
# Compile all MLIR files to VMFB for CoralNPU
# Target: rv32imf_zve32x

set -e

BASE_DIR="/home/zebre/projet_long/models/mobilenet_comparison"
OUTPUT_DIR="$BASE_DIR/output"
mkdir -p "$OUTPUT_DIR"

TARGET_FLAGS="--iree-hal-target-backends=llvm-cpu \
    --iree-llvmcpu-target-triple=riscv32-unknown-elf \
    --iree-llvmcpu-target-cpu=generic-rv32 \
    --iree-llvmcpu-target-cpu-features=+m,+f,+zve32x \
    --iree-llvmcpu-target-abi=ilp32f"

echo "=============================================="
echo "Compiling models for CoralNPU (rv32imf_zve32x)"
echo "=============================================="

# PyTorch Float32 (torch dialect)
echo ""
echo ">>> PyTorch Float32..."
iree-compile "$BASE_DIR/pytorch/mobilenet_pytorch_float32.mlir" \
    -o "$OUTPUT_DIR/pytorch_float32.vmfb" \
    --iree-input-type=torch \
    $TARGET_FLAGS 2>&1 || echo "FAILED: pytorch_float32"

# PyTorch INT8 (torch dialect with fake quantization)
echo ""
echo ">>> PyTorch INT8..."
iree-compile "$BASE_DIR/pytorch/mobilenet_pytorch_int8.mlir" \
    -o "$OUTPUT_DIR/pytorch_int8.vmfb" \
    --iree-input-type=torch \
    $TARGET_FLAGS 2>&1 || echo "FAILED: pytorch_int8"

# TensorFlow Float32 (TOSA dialect)
echo ""
echo ">>> TensorFlow Float32..."
iree-compile "$BASE_DIR/tensorflow/mobilenet_tensorflow_float32.mlir" \
    -o "$OUTPUT_DIR/tensorflow_float32.vmfb" \
    --iree-input-type=tosa \
    $TARGET_FLAGS 2>&1 || echo "FAILED: tensorflow_float32"

# TensorFlow INT8 (TOSA dialect)
echo ""
echo ">>> TensorFlow INT8..."
iree-compile "$BASE_DIR/tensorflow/mobilenet_tensorflow_int8.mlir" \
    -o "$OUTPUT_DIR/tensorflow_int8.vmfb" \
    --iree-input-type=tosa \
    $TARGET_FLAGS 2>&1 || echo "FAILED: tensorflow_int8"

# JAX Float32 (StableHLO dialect)
echo ""
echo ">>> JAX Float32..."
iree-compile "$BASE_DIR/jax/mobilenet_jax_float32.mlir" \
    -o "$OUTPUT_DIR/jax_float32.vmfb" \
    --iree-input-type=stablehlo \
    $TARGET_FLAGS 2>&1 || echo "FAILED: jax_float32"

# JAX INT8 (StableHLO dialect)
echo ""
echo ">>> JAX INT8..."
iree-compile "$BASE_DIR/jax/mobilenet_jax_int8.mlir" \
    -o "$OUTPUT_DIR/jax_int8.vmfb" \
    --iree-input-type=stablehlo \
    $TARGET_FLAGS 2>&1 || echo "FAILED: jax_int8"

# ONNX Float32 (torch dialect from iree-import-onnx)
echo ""
echo ">>> ONNX Float32..."
iree-compile "$BASE_DIR/onnx/mobilenet_onnx_float32.mlir" \
    -o "$OUTPUT_DIR/onnx_float32.vmfb" \
    --iree-input-type=torch \
    $TARGET_FLAGS 2>&1 || echo "FAILED: onnx_float32"

# ONNX INT8 (torch dialect from iree-import-onnx)
echo ""
echo ">>> ONNX INT8..."
iree-compile "$BASE_DIR/onnx/mobilenet_onnx_int8.mlir" \
    -o "$OUTPUT_DIR/onnx_int8.vmfb" \
    --iree-input-type=torch \
    $TARGET_FLAGS 2>&1 || echo "FAILED: onnx_int8"

echo ""
echo "=============================================="
echo "Compilation complete. Output files:"
echo "=============================================="
ls -la "$OUTPUT_DIR"/*.vmfb 2>/dev/null || echo "No VMFB files generated"
