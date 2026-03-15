# CoralNPU Neural Network Toolchain Comparison

> Comprehensive analysis of neural network compilation toolchains for Google CoralNPU (RISC-V rv32imf_zve32x with vector extension).

**Author:** Ilyes Benarib  
**Institution:** N7 Toulouse - Long Project  
**Date:** March 2025

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [What You Can Do with This Repository](#what-you-can-do-with-this-repository)
3. [Key Findings](#key-findings)
4. [Target Hardware](#target-hardware)
5. [Repository Structure](#repository-structure)
6. [Quick Start](#quick-start)
7. [Multi-Framework Comparison](#multi-framework-comparison)
8. [Quantization Approaches](#quantization-approaches)
9. [Troubleshooting](#troubleshooting)
10. [References](#references)

---

## Project Overview

This research project evaluates and compares different approaches for compiling neural networks to the **Google CoralNPU** target, a RISC-V based neural processing unit.

### Research Questions Addressed

1. **LiteRT vs IREE**: Which runtime generates more efficient code for CoralNPU?
2. **Multi-Framework Support**: How do PyTorch, JAX, TensorFlow, and ONNX compare when targeting the same hardware?
3. **Quantization Impact**: How does INT8 quantization affect vector instruction utilization?
4. **Native Quantization Tools**: Do framework-native quantization tools produce vectorizable code?

---

## What You Can Do with This Repository

### 1. Compare Neural Network Compilation Toolchains

Run comprehensive comparisons between:
- **TensorFlow Lite Micro (LiteRT)** vs **IREE** compiler
- **PyTorch**, **JAX**, **TensorFlow**, and **ONNX** frameworks through IREE

```bash
# Run full multi-framework comparison
cd models/mobilenet_comparison
./compile_all.sh
python analyze_binaries.py
```

### 2. Analyze Generated Code Quality

Examine compiled binaries for:
- **Vector instruction usage** (RVV integer ops for zve32x)
- **Memory access patterns** (load/store efficiency)
- **Binary size** optimization
- **Instruction count** comparison

### 3. Study IREE Compilation Pipeline and Intermediates Files Generated

Understand how different ML frameworks are lowered through IREE:
- PyTorch → Torch Dialect → Linalg → Vector → LLVM → RISC-V
- JAX → StableHLO → Linalg → Vector → LLVM → RISC-V
- TensorFlow → TFLite → TOSA → Linalg → Vector → LLVM → RISC-V
- ONNX → ONNX Dialect → Linalg → Vector → LLVM → RISC-V

### 4. Experiment with Different Quantization Approaches

Compare native quantization tools per framework:
- **PyTorch**: `torch.ao.quantization` (Post-Training Static Quantization)
- **JAX**: Native `jnp.int8` types with manual scale/zero-point
- **TensorFlow**: TFLite Representative Dataset INT8 Quantization
- **ONNX**: `onnxruntime.quantization` with QDQ format

### 5. Reproduce and Extend Results

All environments are exportable and reproducible:
```bash
# Reproduce exact environment
conda env create -f environments/tf-ml.yml
conda env create -f environments/torch-ml.yml
conda env create -f environments/jax-ml.yml
```

---

## Key Findings

### Primary Result: TFLite INT8 is the Only Path to Vector Utilization

| Framework | Quantization Tool | Vector Ops | Vector % | Memory % |
|-----------|------------------|------------|----------|----------|
| PyTorch | torch.ao.quantization | 0 | 0.0% | 17.6% |
| JAX | JAX native int8 | 0 | 0.0% | 36.7% |
| **TensorFlow** | **TFLite INT8** | **225** | **25.3%** | 33.4% |
| ONNX | onnxruntime QDQ | 0 | 0.0% | 26.2% |

### Why Only TensorFlow Achieves Vectorization?

1. **TOSA Representation**: TFLite uses TOSA (Tensor Operator Set Architecture) with explicit quantized operations
2. **Mature IREE Support**: IREE's TOSA input path has optimized lowering for RVV integer vectors
3. **Framework Limitations**:
   - PyTorch Torch dialect quantized ops don't lower effectively to integer vectors
   - JAX/StableHLO uses float32 internally even with int8 inputs/outputs
   - ONNX QDQ format gets converted to float operations by IREE

### LiteRT vs IREE (TensorFlow Model)

| Metric | LiteRT (TFLite Micro) | IREE |
|--------|----------------------|------|
| Binary Size | ~5.9 MB | ~17 KB (VMFB) |
| Total Instructions | 28,249 | 1,013 |
| Vector Operations | 233 (0.8%) | 281 (27.7%) |
| **Vector Density** | 1× (baseline) | **35× better** |

---

## Target Hardware

### CoralNPU Architecture: `rv32imf_zve32x`

| Extension | Description | Impact |
|-----------|-------------|--------|
| `rv32i` | Base 32-bit integer ISA | Standard operations |
| `m` | Integer multiply/divide | MAC operations |
| `f` | **Scalar** floating-point | FPU (non-vectorized) |
| `zve32x` | **Integer-only** vector extension | 128-bit SIMD (int8/int16/int32) |

### Critical Hardware Constraint

```
┌─────────────────────────────────────────────────────────────┐
│  zve32x = Integer vectors ONLY                              │
│  f = Scalar float ONLY (no zve32f = no float vectors)      │
│                                                             │
│  ➜ Float32 models CANNOT use vector instructions           │
│  ➜ INT8 quantized models CAN use vector instructions       │
└─────────────────────────────────────────────────────────────┘
```

---

## Repository Structure

```
projet_long/
├── README.md                           # This documentation
├── Makefile                            # Build automation
│
├── environments/                       # Conda environments (reproducible)
│   ├── tf-ml.yml                      # TensorFlow + IREE 2023
│   ├── torch-ml.yml                   # PyTorch + IREE Turbine
│   └── jax-ml.yml                     # JAX + Flax
│
├── models/                            
│   ├── mobilenet_comparison/           # Main comparison framework
│   │   ├── pytorch/                   # PyTorch export scripts
│   │   │   ├── mobilenet_v1_partial.py
│   │   │   ├── export_to_iree.py
│   │   │   └── export_real_quant.py   # Real torch.ao quantization
│   │   ├── jax/                       # JAX export scripts
│   │   │   ├── mobilenet_v1_partial.py
│   │   │   ├── export_to_iree.py
│   │   │   └── export_real_quant.py   # Native JAX int8
│   │   ├── tensorflow/                # TensorFlow export scripts
│   │   │   ├── mobilenet_v1_partial.py
│   │   │   └── export_to_iree.py
│   │   ├── onnx/                      # ONNX export scripts
│   │   │   ├── mobilenet_v1_partial.py
│   │   │   ├── export_to_iree.py
│   │   │   └── export_real_quant.py   # onnxruntime.quantization
│   │   ├── output/                    # Compiled VMFB binaries
│   │   ├── analyze_binaries.py        # Binary analysis script
│   │   ├── compile_all.sh             # Compile all frameworks
│   │   └── comparison_report.md       # Generated results
│   │
│   ├── pytorch/                        # Legacy PyTorch models
│   └── jax/                            # Legacy JAX models
│
├── coral_NPU-repo/                     # CoralNPU repository (submodule)
│   └── coralnpu/
│       ├── rules/coralnpu_v2.bzl      # Custom IREE Bazel rules
│       ├── tests/cocotb/tutorial/     # Tutorial models & tests
│       └── toolchain/                 # RISC-V toolchain
│
├── comparison_results/                 # Historical compilation outputs
├── iree_intermediate_files/            # MLIR intermediate stages
│
├── scripts/
│   ├── run_comparison.sh              # Full comparison automation
│   ├── final_comparison.py            # Multi-framework comparison
│   └── compare_toolchains.py          # LiteRT vs IREE comparison
│
└── abstract/                           # Project abstract (LaTeX)
```

## Quick Start

### 1. Environment Setup

Three conda environments are required. **Pre-exported environment files are provided for exact reproducibility:**

```bash
# Create environments from exported files (RECOMMENDED)
conda env create -f environments/tf-ml.yml
conda env create -f environments/torch-ml.yml
conda env create -f environments/jax-ml.yml
```

<details>
<summary><strong>Manual installation (if exports don't work)</strong></summary>

```bash
# TensorFlow + IREE (synchronized 2023 versions for TOSA compatibility)
conda create -n tf-ml python=3.10 -y
conda activate tf-ml
pip install tensorflow==2.13.0
pip install iree-compiler==20231113.707
pip install iree-tools-tflite==20231113.707

# PyTorch + IREE Turbine
conda create -n torch-ml python=3.11 -y
conda activate torch-ml
pip install torch torchvision iree-turbine iree-base-compiler

# JAX + Flax
conda create -n jax-ml python=3.11 -y
conda activate jax-ml
pip install jax jaxlib flax iree-base-compiler
```
</details>

### 2. Run Multi-Framework Comparison

```bash
cd models/mobilenet_comparison

# Export and compile all frameworks (requires switching conda environments)
./compile_all.sh

# Analyze compiled binaries and generate report
python analyze_binaries.py

# View the generated report
cat comparison_report.md
```

### 3. Makefile Targets

```bash
make help              # Show all available targets

# LiteRT vs IREE comparison (TensorFlow)
make build-litert      # Build with TFLite Micro
make build-iree        # Build with IREE
make compare           # Run comparison

# Multi-framework comparison
make models-pytorch    # Export PyTorch model
make models-jax        # Export JAX model
make compare-frameworks    # Compile and compare all
```

---

## Multi-Framework Comparison

### Float32 Models (Baseline - No Quantization)

| Framework | File Size | Instructions | Vector Ops | Vector % | Memory Ops | Memory % |
|-----------|-----------|--------------|------------|----------|------------|----------|
| PyTorch | 49 KB | 7,504 | 0 | 0.0% | 3,914 | 52.2% |
| JAX | 48 KB | 7,897 | 0 | 0.0% | 3,386 | 42.9% |
| TensorFlow | 19 KB | 1,128 | 0 | 0.0% | 498 | 44.1% |
| ONNX | 59 KB | 9,581 | 0 | 0.0% | 4,680 | 48.8% |

> **Note:** All float32 models have 0% vector usage - this is expected on zve32x (integer-only vectors).

### INT8 Quantized Models (Using Native Quantization Tools)

| Framework | Quantization Tool | File Size | Instructions | Vector Ops | Vector % | Memory % |
|-----------|------------------|-----------|--------------|------------|----------|----------|
| PyTorch | `torch.ao.quantization` | 25 KB | 1,853 | 0 | 0.0% | 17.6% |
| JAX | JAX native `jnp.int8` | 62 KB | 12,000 | 0 | 0.0% | 36.7% |
| **TensorFlow** | **TFLite INT8** | **17 KB** | **888** | **225** | **25.3%** | 33.4% |
| ONNX | `onnxruntime` QDQ | 34 KB | 4,940 | 0 | 0.0% | 26.2% |

> **Key Finding:** Only TFLite INT8 achieves vector instruction utilization (25.3%).

---

## Quantization Approaches

### PyTorch: torch.ao.quantization

```python
# Post-Training Static Quantization
model.fuse_model()  # Fuse Conv-BN-ReLU
model.qconfig = torch.ao.quantization.get_default_qconfig('fbgemm')
torch.ao.quantization.prepare(model, inplace=True)
# Calibration with representative data
torch.ao.quantization.convert(model, inplace=True)
```

**Result:** Produces quantized Torch dialect, but IREE doesn't lower it effectively to RVV integer vectors.

### JAX: Native int8 Types

```python
# Manual quantization with scale/zero-point
def quantize_to_int8(x, scale, zero_point):
    return jnp.clip(jnp.round(x / scale) + zero_point, -128, 127).astype(jnp.int8)
```

**Result:** JAX/StableHLO still uses float32 internally for computations.

### TensorFlow: TFLite Representative Dataset

```python
# Full INT8 quantization with representative dataset
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

**Result:** Produces TOSA representation with explicit quantized ops → IREE generates RVV integer vector instructions.

### ONNX: onnxruntime.quantization

```python
# QDQ (Quantize-Dequantize) format
from onnxruntime.quantization import quantize_static, QuantFormat
quantize_static(
    model_input=float_model_path,
    model_output=quantized_model_path,
    calibration_data_reader=calibration_reader,
    quant_format=QuantFormat.QDQ
)
```

**Result:** QDQ format gets converted back to float operations during IREE import.

---

## IREE Compilation Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│  TensorFlow ──► TFLite ──► iree-import-tflite ──► TOSA MLIR        │
│                                                      │              │
│  PyTorch ──► iree-turbine AOT ─────────────────► Torch MLIR        │
│                                                      │              │
│  JAX ──► jax.jit().lower() ────────────────────► StableHLO         │
│                                                      │              │
│  ONNX ──► iree-import-onnx ────────────────────► ONNX MLIR         │
│                                                      │              │
│                                                      ▼              │
│                                            ┌──────────────┐         │
│                                            │    Linalg    │         │
│                                            └──────┬───────┘         │
│                                                   │                 │
│                                                   ▼                 │
│                                            ┌──────────────┐         │
│                                            │    Vector    │         │
│                                            └──────┬───────┘         │
│                                                   │                 │
│                                                   ▼                 │
│                                            ┌──────────────┐         │
│                                            │     LLVM     │         │
│                                            └──────┬───────┘         │
│                                                   │                 │
│                                                   ▼                 │
│                                    RISC-V ELF (rv32imf_zve32x)      │
└─────────────────────────────────────────────────────────────────────┘
```

### Framework Export Paths

| Framework | Export Tool | Input Format | IREE Flag |
|-----------|-------------|--------------|-----------|
| PyTorch | `iree-turbine` | Torch Dialect | `--iree-input-type=torch` |
| JAX | `jax.export` | StableHLO | `--iree-input-type=stablehlo` |
| TensorFlow | `iree-import-tflite` | TOSA | `--iree-input-type=tosa` |
| ONNX | `iree-import-onnx` | ONNX Dialect | `--iree-input-type=onnx` |

---

## Troubleshooting

### TOSA Version Mismatch

**Error:** `'tosa.rescale' op requires attribute 'shift'`

**Solution:** Use synchronized 2023 versions:
```bash
pip install tensorflow==2.13.0
pip install iree-compiler==20231113.707
pip install iree-tools-tflite==20231113.707
```

### Conda Environment Access in Bazel

Ensure `use_default_shell_env = True` in Bazel rules to access conda-installed tools.

### iree-compile: command not found

Always activate the conda environment before running scripts:
```bash
conda activate tf-ml  # or torch-ml, jax-ml depending on framework
```

### ONNX Import Errors

For ONNX quantized models, ensure the onnxruntime-extensions package is installed:
```bash
pip install onnxruntime onnxruntime-extensions
```

---

## Recommendations

### For Maximum Vector Utilization on CoralNPU

1. **Use TFLite for model conversion** with full INT8 quantization
2. **Or convert models to TFLite format** before importing to IREE
3. **Avoid float32 models** - they cannot use zve32x vector extension

### Future Work

- Investigate if future IREE versions improve Torch/StableHLO integer lowering
- Test with other quantization-aware training approaches
- Benchmark actual execution time on CoralNPU hardware

---

## References

- [IREE Documentation](https://iree.dev/)
- [IREE Turbine (PyTorch)](https://github.com/iree-org/iree-turbine)
- [TensorFlow Lite Quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [PyTorch Quantization](https://pytorch.org/docs/stable/quantization.html)
- [ONNX Runtime Quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [CoralNPU Repository](coral_NPU-repo/coralnpu/README.md)
- [RISC-V Vector Extension (RVV)](https://github.com/riscv/riscv-v-spec)
- [AmbiML IREE RV32 Springbok](https://github.com/AmbiML/iree-rv32-springbok)

---

## License

This project is part of the **ENSEEITH Toulouse Long Project (Projet Long)** coursework guided by Lubin Gauthier.

---

## Contact

**Ilyes Benarib**  
Toulouse-INP, ENSEEITH - Enginering Student
