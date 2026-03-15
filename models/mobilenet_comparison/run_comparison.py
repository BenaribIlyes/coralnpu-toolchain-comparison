#!/usr/bin/env python3
"""
Unified Comparison Script for 4 Frameworks
Compares PyTorch, JAX, TensorFlow, and ONNX compilation for CoralNPU.

Outputs:
1. Float32 comparison (without quantization)
2. INT8 comparison (with quantization)

Both tables show instruction count, vector ops, and vector percentage.
"""

import os
import sys
import subprocess
import argparse
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List


@dataclass
class CompilationResult:
    framework: str
    dtype: str
    mlir_path: Optional[str] = None
    vmfb_path: Optional[str] = None
    total_instructions: int = 0
    vector_ops: int = 0
    vector_percentage: float = 0.0
    error: Optional[str] = None


BASE_DIR = Path(__file__).parent
IREE_COMPILE = "iree-compile"
RISCV_OBJDUMP = "riscv32-unknown-elf-objdump"

# CoralNPU target configuration
TARGET_FLAGS = [
    "--iree-hal-target-backends=llvm-cpu",
    "--iree-llvmcpu-target-triple=riscv32-unknown-elf",
    "--iree-llvmcpu-target-cpu=generic-rv32",
    "--iree-llvmcpu-target-cpu-features=+m,+f,+zve32x",
    "--iree-llvmcpu-target-abi=ilp32f",
]


def run_export_script(framework: str, dtype: str) -> Optional[str]:
    """Run framework-specific export script and return MLIR path"""
    framework_dir = BASE_DIR / framework
    export_script = framework_dir / "export.py"
    
    if not export_script.exists():
        print(f"ERROR: Export script not found: {export_script}")
        return None
    
    print(f"\n{'='*60}")
    print(f"Exporting {framework} ({dtype})...")
    print(f"{'='*60}")
    
    # Run export script
    env = os.environ.copy()
    result = subprocess.run(
        [sys.executable, str(export_script), '-t', dtype, '-o', str(framework_dir)],
        capture_output=True,
        text=True,
        env=env
    )
    
    print(result.stdout)
    if result.stderr:
        print(f"STDERR: {result.stderr}")
    
    if result.returncode != 0:
        print(f"Export failed for {framework} ({dtype})")
        return None
    
    # Find generated MLIR file
    mlir_pattern = f"mobilenet_{framework}_{dtype}.mlir"
    mlir_path = framework_dir / mlir_pattern
    
    if mlir_path.exists():
        return str(mlir_path)
    
    # Try alternative patterns
    for pattern in [f"*{dtype}*.mlir", f"*{framework}*.mlir"]:
        matches = list(framework_dir.glob(pattern))
        if matches:
            return str(matches[0])
    
    print(f"WARNING: MLIR file not found for {framework} ({dtype})")
    return None


def compile_to_vmfb(mlir_path: str, framework: str, dtype: str) -> Optional[str]:
    """Compile MLIR to VMFB for CoralNPU"""
    output_dir = BASE_DIR / "output"
    output_dir.mkdir(exist_ok=True)
    
    vmfb_path = output_dir / f"{framework}_{dtype}.vmfb"
    
    print(f"\nCompiling {framework} ({dtype}) to VMFB...")
    
    # Determine input format
    input_type_flag = []
    if "stablehlo" in open(mlir_path).read()[:500].lower():
        input_type_flag = ["--iree-input-type=stablehlo"]
    elif "tosa" in open(mlir_path).read()[:500].lower():
        input_type_flag = ["--iree-input-type=tosa"]
    elif "torch" in open(mlir_path).read()[:500].lower():
        input_type_flag = ["--iree-input-type=torch"]
    
    cmd = [
        IREE_COMPILE,
        mlir_path,
        "-o", str(vmfb_path),
        *input_type_flag,
        *TARGET_FLAGS,
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Compilation failed: {result.stderr}")
        return None
    
    print(f"  Generated: {vmfb_path}")
    return str(vmfb_path)


def extract_embedded_elf(vmfb_path: str) -> Optional[str]:
    """Extract embedded ELF from VMFB file"""
    elf_path = vmfb_path.replace('.vmfb', '.elf')
    
    with open(vmfb_path, 'rb') as f:
        data = f.read()
    
    # Find ELF magic (0x7F ELF)
    elf_magic = b'\x7fELF'
    elf_start = data.find(elf_magic)
    
    if elf_start == -1:
        print("  No embedded ELF found")
        return None
    
    with open(elf_path, 'wb') as f:
        f.write(data[elf_start:])
    
    return elf_path


def analyze_binary(vmfb_path: str) -> tuple:
    """Analyze binary for vector instructions"""
    elf_path = extract_embedded_elf(vmfb_path)
    if not elf_path:
        return 0, 0
    
    # Disassemble
    result = subprocess.run(
        [RISCV_OBJDUMP, '-d', elf_path],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        print(f"  Disassembly failed: {result.stderr}")
        return 0, 0
    
    disasm = result.stdout
    
    # Count instructions
    instruction_pattern = r'^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(\w+)'
    total_instructions = 0
    vector_ops = 0
    
    # RVV vector instruction mnemonics
    vector_prefixes = [
        'vl', 'vs',   # vector load/store
        'vadd', 'vsub', 'vmul', 'vdiv', 'vrem',  # arithmetic
        'vand', 'vor', 'vxor', 'vnot',  # logical
        'vsll', 'vsrl', 'vsra',  # shift
        'vsetvl', 'vsetivl',  # config
        'vmseq', 'vmsne', 'vmslt', 'vmsle', 'vmsgt', 'vmsge',  # compare
        'vmin', 'vmax',  # min/max
        'vredsum', 'vredmax', 'vredmin',  # reduction
        'vfadd', 'vfsub', 'vfmul', 'vfdiv',  # float vector
        'vmacc', 'vmadd', 'vmsac', 'vmsub',  # multiply-accumulate
        'vwmul', 'vwmacc',  # widening
        'vncvt', 'vnsrl', 'vnsra',  # narrowing
        'vmv', 'vmerge', 'vfmv',  # move/merge
        'vzext', 'vsext',  # extension
        'vid', 'viota',  # index
        'vslide', 'vrgather', 'vcompress',  # permute
    ]
    
    for line in disasm.split('\n'):
        match = re.match(instruction_pattern, line)
        if match:
            total_instructions += 1
            mnemonic = match.group(1).lower()
            
            # Check if it's a vector instruction
            for prefix in vector_prefixes:
                if mnemonic.startswith(prefix):
                    vector_ops += 1
                    break
    
    # Save disassembly
    disasm_path = vmfb_path.replace('.vmfb', '.disasm')
    with open(disasm_path, 'w') as f:
        f.write(disasm)
    
    return total_instructions, vector_ops


def process_framework(framework: str, dtype: str) -> CompilationResult:
    """Process a single framework/dtype combination"""
    result = CompilationResult(framework=framework, dtype=dtype)
    
    # Export to MLIR
    mlir_path = run_export_script(framework, dtype)
    if not mlir_path:
        result.error = "Export failed"
        return result
    result.mlir_path = mlir_path
    
    # Compile to VMFB
    vmfb_path = compile_to_vmfb(mlir_path, framework, dtype)
    if not vmfb_path:
        result.error = "Compilation failed"
        return result
    result.vmfb_path = vmfb_path
    
    # Analyze binary
    total_ops, vector_ops = analyze_binary(vmfb_path)
    result.total_instructions = total_ops
    result.vector_ops = vector_ops
    if total_ops > 0:
        result.vector_percentage = (vector_ops / total_ops) * 100
    
    return result


def print_comparison_table(results: List[CompilationResult], title: str):
    """Print formatted comparison table"""
    print(f"\n{'='*80}")
    print(f"{title:^80}")
    print(f"{'='*80}")
    print(f"{'Framework':<15} {'Status':<12} {'Instructions':>12} {'Vector Ops':>12} {'Vector %':>10}")
    print(f"{'-'*80}")
    
    for r in results:
        if r.error:
            print(f"{r.framework:<15} {'FAILED':<12} {'-':>12} {'-':>12} {'-':>10}")
        else:
            pct = f"{r.vector_percentage:.1f}%"
            print(f"{r.framework:<15} {'OK':<12} {r.total_instructions:>12,} {r.vector_ops:>12,} {pct:>10}")
    
    print(f"{'='*80}")


def generate_markdown_report(float32_results: List[CompilationResult], 
                            int8_results: List[CompilationResult],
                            output_path: str):
    """Generate markdown report"""
    with open(output_path, 'w') as f:
        f.write("# MobileNetV1 Framework Comparison for CoralNPU\n\n")
        f.write("**Target:** CoralNPU (rv32imf_zve32x)\n\n")
        f.write("- `zve32x`: Integer-only vector extension\n")
        f.write("- `f`: Scalar floating-point\n\n")
        
        # Float32 Table
        f.write("## Float32 Models (No Quantization)\n\n")
        f.write("| Framework | Total Instructions | Vector Ops | Vector % |\n")
        f.write("|-----------|-------------------|------------|----------|\n")
        for r in float32_results:
            if r.error:
                f.write(f"| {r.framework} | FAILED | - | - |\n")
            else:
                f.write(f"| {r.framework} | {r.total_instructions:,} | {r.vector_ops:,} | {r.vector_percentage:.1f}% |\n")
        
        f.write("\n")
        
        # INT8 Table
        f.write("## INT8 Quantized Models\n\n")
        f.write("| Framework | Quantization Tool | Total Instructions | Vector Ops | Vector % |\n")
        f.write("|-----------|------------------|-------------------|------------|----------|\n")
        
        quant_tools = {
            'pytorch': 'torch.ao.quantization',
            'jax': 'Fake quantization',
            'tensorflow': 'TFLite (full int8)',
            'onnx': 'onnxruntime.quantization',
        }
        
        for r in int8_results:
            tool = quant_tools.get(r.framework, 'N/A')
            if r.error:
                f.write(f"| {r.framework} | {tool} | FAILED | - | - |\n")
            else:
                f.write(f"| {r.framework} | {tool} | {r.total_instructions:,} | {r.vector_ops:,} | {r.vector_percentage:.1f}% |\n")
        
        f.write("\n## Key Findings\n\n")
        
        # Calculate averages
        float32_avg_vec = sum(r.vector_percentage for r in float32_results if not r.error) / max(1, sum(1 for r in float32_results if not r.error))
        int8_avg_vec = sum(r.vector_percentage for r in int8_results if not r.error) / max(1, sum(1 for r in int8_results if not r.error))
        
        f.write(f"- **Float32 average vector usage:** {float32_avg_vec:.1f}%\n")
        f.write(f"- **INT8 average vector usage:** {int8_avg_vec:.1f}%\n")
        
        if int8_avg_vec > float32_avg_vec:
            improvement = int8_avg_vec - float32_avg_vec
            f.write(f"- **INT8 enables +{improvement:.1f}% more vector utilization** on zve32x hardware\n")
        
        f.write("\n## Framework-Specific Notes\n\n")
        f.write("- **PyTorch:** Uses iree-turbine for direct MLIR export\n")
        f.write("- **JAX:** Uses StableHLO as intermediate format\n")
        f.write("- **TensorFlow:** Uses TFLite → iree-import-tflite path\n")
        f.write("- **ONNX:** Uses onnxruntime quantization → iree-import-onnx path\n")
    
    print(f"\nReport saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare 4 frameworks for CoralNPU")
    parser.add_argument('--frameworks', '-f', nargs='+', 
                       default=['pytorch', 'jax', 'tensorflow', 'onnx'],
                       help='Frameworks to compare')
    parser.add_argument('--output', '-o', default=str(BASE_DIR / "comparison_report.md"),
                       help='Output report path')
    parser.add_argument('--float32-only', action='store_true', 
                       help='Only run float32 comparison')
    parser.add_argument('--int8-only', action='store_true',
                       help='Only run INT8 comparison')
    args = parser.parse_args()
    
    float32_results = []
    int8_results = []
    
    # Process Float32
    if not args.int8_only:
        print("\n" + "#"*80)
        print("# FLOAT32 COMPARISON")
        print("#"*80)
        for framework in args.frameworks:
            result = process_framework(framework, 'float32')
            float32_results.append(result)
        print_comparison_table(float32_results, "FLOAT32 COMPARISON (No Quantization)")
    
    # Process INT8
    if not args.float32_only:
        print("\n" + "#"*80)
        print("# INT8 COMPARISON")
        print("#"*80)
        for framework in args.frameworks:
            result = process_framework(framework, 'int8')
            int8_results.append(result)
        print_comparison_table(int8_results, "INT8 COMPARISON (With Quantization)")
    
    # Generate report
    if float32_results or int8_results:
        generate_markdown_report(float32_results, int8_results, args.output)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
