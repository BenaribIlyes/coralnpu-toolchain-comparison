# ==============================================================================
#                    CoralNPU Toolchain Comparison Project
#                         LiteRT vs IREE for RISC-V
# ==============================================================================
#
# Project: Comparative Analysis of Neural Network Compilation Toolchains
#          for Google CoralNPU (RISC-V 32-bit with Vector Extension)
#
# Toolchains Compared:
#   1. LiteRT (TensorFlow Lite Micro) - Embedded inference runtime
#   2. IREE (Intermediate Representation Execution Environment) - MLIR-based compiler
#
# Target Hardware: CoralNPU
#   - Architecture: rv32imf_zve32x (RISC-V 32-bit with Vector Extension)
#   - Vector Length: 32-bit elements (VLEN=32)
#
# Author: Ilyes Benarib
# Date: March 2026
# ==============================================================================

# ============== Configuration ==============
SHELL := /bin/bash
CONDA_ENV := tf-ml
CONDA_ACTIVATE := source $(HOME)/miniforge3/etc/profile.d/conda.sh && conda activate $(CONDA_ENV)

# Paths
PROJECT_ROOT := $(shell pwd)
CORALNPU_DIR := $(PROJECT_ROOT)/coral_NPU-repo/coralnpu
BAZEL_BIN := $(CORALNPU_DIR)/bazel-bin
BAZEL_OUT := $(CORALNPU_DIR)/bazel-out/k8-fastbuild/bin
OUTPUT_DIR := $(PROJECT_ROOT)/iree_intermediate_files
SCRIPTS_DIR := $(PROJECT_ROOT)/scripts

# Bazel targets
LITERT_TARGET := //tests/cocotb/tutorial/tfmicro:run_mobilenet_v1_025_partial_binary
IREE_TARGET := //tests/cocotb/tutorial/tfmicro:mobilenet_v1_iree

# Output files
LITERT_ELF := $(BAZEL_BIN)/tests/cocotb/tutorial/tfmicro/run_mobilenet_v1_025_partial_binary.elf
IREE_ELF := $(BAZEL_OUT)/tests/cocotb/tutorial/tfmicro/mobilenet_v1_iree_iree.elf
TOSA_MLIR := $(BAZEL_OUT)/tests/cocotb/tutorial/tfmicro/mobilenet_v1_iree_stage1_tosa.mlir
TOSA_READABLE := $(OUTPUT_DIR)/mobilenet_tosa_readable.mlir

# ============== Required Package Versions (CRITICAL for TOSA compatibility) ==============
# These specific versions are required to avoid TOSA dialect version mismatches
TENSORFLOW_VERSION := 2.13.0
IREE_COMPILER_VERSION := 20231113.707
IREE_TOOLS_TFLITE_VERSION := 20231113.707

# ============== IREE Compiler Flags ==============
IREE_TARGET_TRIPLE := riscv32-unknown-elf
IREE_TARGET_CPU := generic-rv32
IREE_TARGET_FEATURES := +m,+zve32x

# ==============================================================================
#                              Main Targets
# ==============================================================================

.PHONY: all setup build-litert build-iree compare analyze clean help

## Default target: build both toolchains and run comparison
all: setup build-litert build-iree compare
	@echo "=========================================="
	@echo "✓ Project complete! Results in $(OUTPUT_DIR)"
	@echo "=========================================="

## Display help information
help:
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║        CoralNPU Toolchain Comparison - Available Targets             ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║  LITERT vs IREE (TensorFlow):                                        ║"
	@echo "║  make all          - Build everything and run comparison             ║"
	@echo "║  make setup        - Setup conda environment with dependencies       ║"
	@echo "║  make build-litert - Build MobileNet using LiteRT (TFLite Micro)     ║"
	@echo "║  make build-iree   - Build MobileNet using IREE toolchain            ║"
	@echo "║  make compare      - Run comparison analysis                         ║"
	@echo "║  make analyze      - Generate detailed analysis and readable MLIR    ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║  MULTI-FRAMEWORK (TensorFlow, PyTorch, JAX):                         ║"
	@echo "║  make frameworks-all     - Full multi-framework workflow             ║"
	@echo "║  make setup-frameworks   - Setup PyTorch and JAX environments        ║"
	@echo "║  make models-pytorch     - Export PyTorch model to MLIR              ║"
	@echo "║  make models-jax         - Export JAX model to StableHLO             ║"
	@echo "║  make compare-frameworks - Compile all and compare results           ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║  UTILITIES:                                                          ║"
	@echo "║  make clean        - Clean build artifacts                           ║"
	@echo "║  make clean-all    - Clean everything including conda env            ║"
	@echo "║  make info         - Show project information                        ║"
	@echo "║  make versions     - Show installed package versions                 ║"
	@echo "║  make paths        - Show important paths                            ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"

# ==============================================================================
#                           Environment Setup
# ==============================================================================

## Setup conda environment with all required dependencies
setup: check-conda
	@echo "Setting up conda environment: $(CONDA_ENV)"
	@if ! conda env list | grep -q "^$(CONDA_ENV) "; then \
		echo "Creating new conda environment..."; \
		conda create -n $(CONDA_ENV) python=3.10 -y; \
	fi
	@echo "Installing RISC-V toolchain..."
	$(CONDA_ACTIVATE) && conda install -c conda-forge riscv64-elf-gcc -y
	@echo "Installing Python dependencies (synchronized versions for TOSA compatibility)..."
	$(CONDA_ACTIVATE) && pip install tensorflow==$(TENSORFLOW_VERSION)
	$(CONDA_ACTIVATE) && pip install iree-compiler==$(IREE_COMPILER_VERSION)
	$(CONDA_ACTIVATE) && pip install iree-tools-tflite==$(IREE_TOOLS_TFLITE_VERSION)
	$(CONDA_ACTIVATE) && pip install iree-tools-core
	@echo "✓ Environment setup complete"

check-conda:
	@which conda > /dev/null || (echo "Error: conda not found. Install miniforge first." && exit 1)

# ==============================================================================
#                        LiteRT (TFLite Micro) Build
# ==============================================================================

## Build MobileNet using LiteRT toolchain (TensorFlow Lite Micro)
build-litert: $(LITERT_ELF)
	@echo "✓ LiteRT build complete: $(LITERT_ELF)"

$(LITERT_ELF):
	@echo "Building MobileNet with LiteRT (TFLite Micro)..."
	@echo "Target: $(LITERT_TARGET)"
	cd $(CORALNPU_DIR) && bazel build $(LITERT_TARGET)

# ==============================================================================
#                           IREE Build
# ==============================================================================

## Build MobileNet using IREE toolchain
build-iree: $(IREE_ELF)
	@echo "✓ IREE build complete: $(IREE_ELF)"

$(IREE_ELF):
	@echo "Building MobileNet with IREE toolchain..."
	@echo "Target: $(IREE_TARGET)"
	@echo "IREE compilation flags:"
	@echo "  - Target triple: $(IREE_TARGET_TRIPLE)"
	@echo "  - Target CPU: $(IREE_TARGET_CPU)"
	@echo "  - CPU features: $(IREE_TARGET_FEATURES)"
	$(CONDA_ACTIVATE) && cd $(CORALNPU_DIR) && bazel build $(IREE_TARGET)

# ==============================================================================
#                         Analysis & Comparison
# ==============================================================================

## Run comparison between LiteRT and IREE
compare: build-litert build-iree
	@echo "Running toolchain comparison..."
	$(CONDA_ACTIVATE) && python $(SCRIPTS_DIR)/compare_toolchains.py

## Generate detailed analysis with readable MLIR
analyze: build-iree
	@mkdir -p $(OUTPUT_DIR)
	@echo "Converting TOSA MLIR to readable format..."
	$(CONDA_ACTIVATE) && iree-ir-tool copy $(TOSA_MLIR) -o $(TOSA_READABLE)
	@echo "✓ Readable TOSA MLIR: $(TOSA_READABLE)"
	@echo ""
	@echo "=== TOSA MLIR Content (Neural Network IR) ==="
	@cat $(TOSA_READABLE)
	@echo ""
	@echo "=== Copying IREE artifacts ==="
	cp -f $(IREE_ELF) $(OUTPUT_DIR)/
	cp -f $(TOSA_MLIR) $(OUTPUT_DIR)/
	@echo "✓ All intermediate files in: $(OUTPUT_DIR)"

# ==============================================================================
#                              Cleanup
# ==============================================================================

## Clean Bazel build artifacts
clean:
	@echo "Cleaning Bazel build artifacts..."
	cd $(CORALNPU_DIR) && bazel clean
	rm -rf $(OUTPUT_DIR)/*.elf $(OUTPUT_DIR)/*.mlir

## Clean everything including conda environment
clean-all: clean
	@echo "Removing conda environment..."
	conda env remove -n $(CONDA_ENV) -y || true

# ==============================================================================
#                         Information Targets
# ==============================================================================

.PHONY: info versions paths

## Display project information
info:
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║              CoralNPU Toolchain Comparison Project                   ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║ Objective: Compare LiteRT vs IREE for neural network compilation     ║"
	@echo "║            targeting CoralNPU (RISC-V with Vector Extension)         ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║ LiteRT (TFLite Micro):                                               ║"
	@echo "║   - Embedded C++ inference runtime                                   ║"
	@echo "║   - Interprets TFLite flatbuffer at runtime                          ║"
	@echo "║   - Includes full runtime (~5.9 MB binary)                           ║"
	@echo "║   - Lower vector instruction utilization (~0.8%)                     ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║ IREE:                                                                ║"
	@echo "║   - MLIR-based ahead-of-time compiler                                ║"
	@echo "║   - Pipeline: TFLite → TOSA → Linalg → Vector IR → RISC-V            ║"
	@echo "║   - Generates optimized native code (~17 KB VMFB)                    ║"
	@echo "║   - Higher vector instruction utilization (~27.7%)                   ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"

## Display installed versions
versions:
	@echo "Required package versions for TOSA compatibility:"
	@echo "  tensorflow: $(TENSORFLOW_VERSION)"
	@echo "  iree-compiler: $(IREE_COMPILER_VERSION)"
	@echo "  iree-tools-tflite: $(IREE_TOOLS_TFLITE_VERSION)"
	@echo ""
	@echo "Installed versions:"
	@$(CONDA_ACTIVATE) && pip show tensorflow 2>/dev/null | grep Version || echo "  tensorflow: NOT INSTALLED"
	@$(CONDA_ACTIVATE) && pip show iree-compiler 2>/dev/null | grep Version || echo "  iree-compiler: NOT INSTALLED"
	@$(CONDA_ACTIVATE) && pip show iree-tools-tflite 2>/dev/null | grep Version || echo "  iree-tools-tflite: NOT INSTALLED"

## Display important paths
paths:
	@echo "Project paths:"
	@echo "  Project root:    $(PROJECT_ROOT)"
	@echo "  CoralNPU repo:   $(CORALNPU_DIR)"
	@echo "  Output dir:      $(OUTPUT_DIR)"
	@echo ""
	@echo "Build outputs:"
	@echo "  LiteRT ELF:      $(LITERT_ELF)"
	@echo "  IREE ELF:        $(IREE_ELF)"
	@echo "  TOSA MLIR:       $(TOSA_MLIR)"
	@echo "  Readable MLIR:   $(TOSA_READABLE)"

# ==============================================================================
#                    Multi-Framework Comparison (PyTorch, JAX, TensorFlow)
# ==============================================================================

TORCH_ENV := torch-ml
JAX_ENV := jax-ml
MODELS_DIR := $(PROJECT_ROOT)/models
COMPARISON_DIR := $(PROJECT_ROOT)/comparison_results

.PHONY: setup-frameworks models-pytorch models-jax compare-frameworks

## Setup all framework environments (torch-ml exists, creates jax-ml)
setup-frameworks:
	@echo "Setting up JAX environment..."
	@if ! conda env list | grep -q "^$(JAX_ENV) "; then \
		conda create -n $(JAX_ENV) python=3.10 -y; \
	fi
	source $(HOME)/miniforge3/etc/profile.d/conda.sh && conda activate $(JAX_ENV) && \
		pip install jax jaxlib flax iree-base-compiler iree-base-runtime
	@echo "✓ Framework environments ready"

## Create PyTorch MobileNet model and export to MLIR
models-pytorch:
	@echo "Creating PyTorch MobileNet model..."
	@mkdir -p $(MODELS_DIR)/pytorch
	source $(HOME)/miniforge3/etc/profile.d/conda.sh && conda activate $(TORCH_ENV) && \
		cd $(MODELS_DIR)/pytorch && python mobilenet_v1_partial.py
	source $(HOME)/miniforge3/etc/profile.d/conda.sh && conda activate $(TORCH_ENV) && \
		cd $(MODELS_DIR)/pytorch && python export_to_iree.py
	@echo "✓ PyTorch model exported"

## Create JAX MobileNet model and export to StableHLO
models-jax:
	@echo "Creating JAX MobileNet model..."
	@mkdir -p $(MODELS_DIR)/jax
	source $(HOME)/miniforge3/etc/profile.d/conda.sh && conda activate $(JAX_ENV) && \
		cd $(MODELS_DIR)/jax && python mobilenet_v1_partial.py
	source $(HOME)/miniforge3/etc/profile.d/conda.sh && conda activate $(JAX_ENV) && \
		cd $(MODELS_DIR)/jax && python export_to_iree.py
	@echo "✓ JAX model exported"

## Compile all framework models with IREE and compare
compare-frameworks: models-pytorch models-jax
	@echo "Compiling all models with IREE..."
	@mkdir -p $(COMPARISON_DIR)
	source $(HOME)/miniforge3/etc/profile.d/conda.sh && conda activate $(TORCH_ENV) && \
		python $(SCRIPTS_DIR)/compare_all_frameworks.py
	@echo "✓ Framework comparison complete"
	@echo "Results in: $(COMPARISON_DIR)/final_comparison.json"

## Full multi-framework workflow
frameworks-all: setup-frameworks models-pytorch models-jax compare-frameworks
	@echo "╔══════════════════════════════════════════════════════════════════════╗"
	@echo "║           Multi-Framework Comparison Complete                        ║"
	@echo "╠══════════════════════════════════════════════════════════════════════╣"
	@echo "║  PyTorch MLIR:   $(MODELS_DIR)/pytorch/mobilenet_pytorch.mlir        ║"
	@echo "║  JAX StableHLO:  $(MODELS_DIR)/jax/mobilenet_jax_stablehlo.mlir      ║"
	@echo "║  Comparison:     $(COMPARISON_DIR)/final_comparison.json             ║"
	@echo "╚══════════════════════════════════════════════════════════════════════╝"

# ==============================================================================
#                    Bazel Rule Reference (coralnpu_v2.bzl)
# ==============================================================================
#
# The iree_tflite_binary rule was added to rules/coralnpu_v2.bzl:
#
# iree_tflite_binary(
#     name = "mobilenet_v1_iree",
#     model = "models/mobilenet_v1_025_partial_layers.tflite",
# )
#
# Implementation stages:
#   1. TFLite → TOSA MLIR:  iree-import-tflite
#   2. TOSA → RISC-V ELF:   iree-compile with target flags
#
# Critical: use_default_shell_env = True allows Bazel to access conda tools
#
# ==============================================================================
#                         Comparison Results Summary
# ==============================================================================
#
# ┌─────────────────────────┬────────────────┬────────────────┐
# │ Metric                  │ LiteRT         │ IREE           │
# ├─────────────────────────┼────────────────┼────────────────┤
# │ Binary Size             │ ~5.9 MB        │ ~17 KB (VMFB)  │
# │ Total Instructions      │ ~28,249        │ ~1,013         │
# │ Vector Operations       │ 233 (0.8%)     │ 281 (27.7%)    │
# │ Vector Density Ratio    │ 1x (baseline)  │ 35x better     │
# └─────────────────────────┴────────────────┴────────────────┘
#
# Key Finding: IREE generates significantly more efficient code for CoralNPU
# by better utilizing the RISC-V Vector extension (zve32x).
#
# ==============================================================================
