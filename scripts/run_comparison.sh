#!/bin/bash
# =============================================================================
# Multi-Framework Comparison Wrapper
# =============================================================================
# This script runs the comparison across all frameworks using the correct
# conda environment for each. TensorFlow requires tf-ml (older IREE), while
# PyTorch and JAX work with torch-ml (newer IREE).
#
# Usage: 
#   ./scripts/run_comparison.sh           # All frameworks (float32)
#   ./scripts/run_comparison.sh --int8    # INT8 only comparison
#   ./scripts/run_comparison.sh --all     # Both float32 and int8
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

INT8_ONLY=false
INCLUDE_FLOAT32=true

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --int8)
            INT8_ONLY=true
            INCLUDE_FLOAT32=false
            shift
            ;;
        --all)
            INT8_ONLY=false
            INCLUDE_FLOAT32=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "=============================================================================="
echo "  Multi-Framework IREE Comparison for CoralNPU"
echo "  This script compiles with the correct environment for each framework"
echo "=============================================================================="

# Initialize conda in script
eval "$(conda shell.bash hook)"

if $INCLUDE_FLOAT32; then
    # Step 1: Compile TensorFlow with tf-ml (older IREE for TOSA compatibility)
    echo ""
    echo ">>> Step 1: TensorFlow compilation (tf-ml environment)"
    conda activate tf-ml
    python "$SCRIPT_DIR/final_comparison.py" --framework tensorflow
    
    # Step 2: Compile PyTorch and JAX with torch-ml (float32)
    echo ""
    echo ">>> Step 2: PyTorch + JAX float32 compilation (torch-ml environment)"
    conda activate torch-ml
    python "$SCRIPT_DIR/final_comparison.py" --framework pytorch jax
fi

if $INT8_ONLY || [[ "$INCLUDE_FLOAT32" == "true" ]]; then
    # Step 3: Compile INT8 versions
    echo ""
    echo ">>> Step 3: INT8 Quantized models (torch-ml environment)"
    conda activate torch-ml
    
    # Export INT8 models first
    echo "    Exporting PyTorch INT8 model..."
    python "$PROJECT_DIR/models/pytorch/export_int8_to_iree.py" || true
    
    echo "    Exporting JAX INT8 model..."
    python "$PROJECT_DIR/models/jax/export_int8_to_iree.py" || true
    
    # Compile INT8 models
    echo "    Compiling INT8 models..."
    python "$SCRIPT_DIR/final_comparison.py" --framework pytorch_int8 jax_int8
fi

# Step 4: Combine results and show summary
echo ""
echo ">>> Combining results..."
python "$SCRIPT_DIR/final_comparison.py" --summary-only

echo ""
echo "=============================================================================="
echo "  Comparison complete! Results in: $PROJECT_DIR/comparison_results/"
echo "=============================================================================="
