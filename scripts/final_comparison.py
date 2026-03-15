#!/usr/bin/env python3
"""
Complete Multi-Framework IREE Compilation Comparison
====================================================
Compares MobileNet compilation across TensorFlow, PyTorch, and JAX frameworks
targeting CoralNPU (RISC-V rv32imf_zve32x)

Usage:
    # Run all frameworks (requires correct conda env per framework)
    python final_comparison.py

    # Run specific frameworks
    python final_comparison.py --framework pytorch jax
    python final_comparison.py --framework tensorflow

    # Show combined summary from cached results
    python final_comparison.py --summary-only

Author: Ilyes Benarib
Date: March 2025
"""

import subprocess
import os
import sys
import argparse
from pathlib import Path
import json
import re

# ==============================================================================
# Configuration
# ==============================================================================

PROJECT_ROOT = Path("/home/zebre/projet_long")
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "comparison_results"
CORALNPU_DIR = PROJECT_ROOT / "coral_NPU-repo/coralnpu"

# IREE compiler flags for CoralNPU target
IREE_TARGET_FLAGS = [
    "--iree-hal-target-backends=llvm-cpu",
    "--iree-llvmcpu-target-triple=riscv32-unknown-elf",
    "--iree-llvmcpu-target-cpu=generic-rv32",
    "--iree-llvmcpu-target-cpu-features=+m,+f,+zve32x",
]

# Framework configurations
FRAMEWORKS = {
    "tensorflow": {
        "name": "TensorFlow (TFLite → TOSA)",
        "mlir_path": CORALNPU_DIR / "bazel-out/k8-fastbuild/bin/tests/cocotb/tutorial/tfmicro/mobilenet_v1_iree_stage1_tosa.mlir",
        "input_type": "tosa",
        "description": "TFLite model imported via iree-import-tflite",
        "dialect": "TOSA (Tensor Operator Set Architecture)",
        "required_env": "tf-ml",  # Requires older IREE (2023)
        "data_type": "int8",
    },
    "pytorch": {
        "name": "PyTorch (iree-turbine → Torch)",
        "mlir_path": MODELS_DIR / "pytorch/mobilenet_pytorch.mlir",
        "input_type": "auto",
        "description": "PyTorch model exported via iree-turbine AOT",
        "dialect": "Torch dialect",
        "required_env": "torch-ml",
        "data_type": "float32",
    },
    "jax": {
        "name": "JAX (Flax → StableHLO)",
        "mlir_path": MODELS_DIR / "jax/mobilenet_jax_stablehlo.mlir",
        "input_type": "stablehlo",
        "description": "JAX/Flax model lowered via jax.jit().lower()",
        "dialect": "StableHLO (Stable High-Level Operations)",
        "required_env": "torch-ml",  # Works with newer IREE
        "data_type": "float32",
    },
    # INT8 quantized versions for fair comparison
    "pytorch_int8": {
        "name": "PyTorch INT8 (TOSA quantized)",
        "mlir_path": MODELS_DIR / "pytorch/mobilenet_pytorch_int8_compat.mlir",
        "input_type": "tosa",
        "description": "PyTorch-equiv model via TFLite INT8 quantization",
        "dialect": "TOSA (int8 quantized)",
        "required_env": "tf-ml",
        "data_type": "int8",
        "export_script": None,
    },
    "jax_int8": {
        "name": "JAX INT8 (TOSA quantized)",
        "mlir_path": MODELS_DIR / "jax/mobilenet_jax_int8_compat.mlir",
        "input_type": "tosa",
        "description": "JAX-equiv model via TFLite INT8 quantization",
        "dialect": "TOSA (int8 quantized)",
        "required_env": "tf-ml",
        "data_type": "int8",
        "export_script": None,
    },
}

RESULTS_FILE = OUTPUT_DIR / "framework_comparison_final.json"


def run_cmd(cmd):
    """Run command and return output"""
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def compile_with_iree(mlir_path, output_vmfb, input_type="auto", dump_dir=None):
    """Compile MLIR to VMFB with IREE"""
    flags = IREE_TARGET_FLAGS.copy()
    
    if input_type != "auto":
        flags.append(f"--iree-input-type={input_type}")
    
    if dump_dir:
        flags.append(f"--iree-hal-dump-executable-files-to={dump_dir}")
    
    cmd = f"iree-compile {' '.join(flags)} {mlir_path} -o {output_vmfb}"
    return run_cmd(cmd)


def analyze_mlir(mlir_path):
    """Analyze MLIR file content"""
    if not mlir_path.exists():
        return None
    
    try:
        with open(mlir_path, 'r', errors='ignore') as f:
            content = f.read()
    except:
        return {"file_size": mlir_path.stat().st_size, "format": "bytecode"}
    
    # Count dialect operations
    ops = {}
    dialects = ['tosa', 'linalg', 'vector', 'arith', 'memref', 'func', 'scf',
                'torch', 'stablehlo', 'mhlo', 'tensor', 'hal', 'flow']
    
    for line in content.split('\n'):
        for dialect in dialects:
            matches = re.findall(rf'{dialect}\.\w+', line)
            for match in matches:
                ops[match] = ops.get(match, 0) + 1
    
    return {
        "file_size": mlir_path.stat().st_size,
        "line_count": len(content.split('\n')),
        "format": "text",
        "operations": ops,
        "total_ops": sum(ops.values()),
    }


def disassemble_vmfb(vmfb_path, output_asm):
    """Try to disassemble VMFB embedded code - deprecated, use find_assembly_file instead"""
    cmds = [
        f"llvm-objdump -d --triple=riscv32 {vmfb_path}",
        f"riscv64-unknown-elf-objdump -d {vmfb_path}",
    ]
    
    for cmd in cmds:
        ret, stdout, stderr = run_cmd(cmd)
        if ret == 0 and len(stdout) > 200:
            with open(output_asm, 'w') as f:
                f.write(stdout)
            return True, stdout
    
    return False, ""


def find_assembly_file(stage_dir):
    """Find the .s assembly file in the stage directory"""
    if not stage_dir.exists():
        return None
    
    # Look for the assembly file (*.s)
    for f in stage_dir.iterdir():
        if f.suffix == '.s' and 'embedded_elf_riscv' in f.name:
            return f
    
    return None


def count_instructions_from_asm_file(asm_path):
    """Count instruction types from assembly file (.s format)"""
    counts = {"total": 0, "vector": 0, "float": 0, "memory": 0, "branch": 0, "arith": 0}
    
    if not asm_path or not asm_path.exists():
        return counts
    
    try:
        with open(asm_path, 'r') as f:
            content = f.read()
    except:
        return counts
    
    # RISC-V vector instructions
    vector_instrs = {'vsetivli', 'vsetvli', 'vsetvl', 
                     'vle8', 'vle16', 'vle32', 'vle64', 'vse8', 'vse16', 'vse32', 'vse64',
                     'vlse8', 'vlse16', 'vlse32', 'vlse64', 'vsse8', 'vsse16', 'vsse32', 'vsse64',
                     'vadd', 'vsub', 'vmul', 'vdiv', 'vrem', 'vand', 'vor', 'vxor',
                     'vsll', 'vsrl', 'vsra', 'vmin', 'vmax', 'vminu', 'vmaxu',
                     'vmacc', 'vnmsac', 'vmadd', 'vnmsub', 'vwmacc',
                     'vmv', 'vfmv', 'vsext', 'vzext', 'vnsrl', 'vnsra',
                     'vmerge', 'vmseq', 'vmsne', 'vmslt', 'vmsle', 'vmsgt', 'vmsge',
                     'vredsum', 'vredmax', 'vredmin', 'vredand', 'vredor', 'vredxor',
                     'vfadd', 'vfsub', 'vfmul', 'vfdiv', 'vfmacc', 'vfnmacc',
                     'vfcvt', 'vfwcvt', 'vfncvt', 'vfclass', 'vfsqrt',
                     'vid', 'viota', 'vslideup', 'vslidedown', 'vrgather', 'vcompress'}
    
    # Float instructions (scalar)
    float_instrs = {'fadd', 'fsub', 'fmul', 'fdiv', 'fsqrt', 'fmadd', 'fmsub', 'fnmadd', 'fnmsub',
                    'fmin', 'fmax', 'fcvt', 'fmv', 'feq', 'flt', 'fle', 'fclass', 'fsgnj', 'fsgnjn', 'fsgnjx'}
    
    # Memory instructions
    memory_instrs = {'lw', 'sw', 'lb', 'sb', 'lh', 'sh', 'ld', 'sd', 'lbu', 'lhu', 'lwu',
                     'flw', 'fsw', 'fld', 'fsd', 'la', 'li'}
    
    # Branch instructions
    branch_instrs = {'beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu', 'blez', 'bgez', 'bltz', 'bgtz',
                     'jal', 'jalr', 'j', 'jr', 'call', 'ret', 'tail'}
    
    for line in content.split('\n'):
        # Skip non-instruction lines (labels, directives, empty lines)
        stripped = line.strip()
        if not stripped or stripped.startswith('.') or stripped.startswith('#') or stripped.endswith(':'):
            continue
        
        # Extract the instruction mnemonic (first word)
        parts = stripped.split()
        if not parts:
            continue
        
        instr = parts[0].lower()
        
        # Skip assembler directives and labels
        if instr.startswith('.') or instr.endswith(':'):
            continue
        
        # Check for pseudo-instructions that expand
        base_instr = instr.split('.')[0]  # Handle instructions like vle32.v -> vle32
        
        counts["total"] += 1
        
        # Classify instruction
        if instr.startswith('v') or base_instr in vector_instrs:
            counts["vector"] += 1
        elif instr.startswith('f') and base_instr in float_instrs:
            counts["float"] += 1
        elif base_instr in memory_instrs or instr in memory_instrs:
            counts["memory"] += 1
        elif base_instr in branch_instrs or instr in branch_instrs:
            counts["branch"] += 1
        else:
            counts["arith"] += 1
    
    return counts


def count_instructions(asm_text):
    """Count instruction types from disassembly (objdump format) - legacy"""
    counts = {"total": 0, "vector": 0, "float": 0, "memory": 0, "branch": 0, "arith": 0}
    
    if not asm_text:
        return counts
    
    for line in asm_text.split('\n'):
        if ':' not in line or '\t' not in line:
            continue
        parts = line.split('\t')
        if len(parts) < 2:
            continue
        
        instr = parts[1].strip().split()[0] if parts[1].strip() else ""
        if not instr:
            continue
        
        counts["total"] += 1
        
        if instr.startswith('v'):  # Vector
            counts["vector"] += 1
        elif instr.startswith('f') and instr not in ['fence', 'fmv']:
            counts["float"] += 1
        elif instr in ['lw', 'sw', 'lb', 'sb', 'lh', 'sh', 'ld', 'sd', 'flw', 'fsw', 'fld', 'fsd']:
            counts["memory"] += 1
        elif instr in ['beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu', 'jal', 'jalr', 'j', 'jr']:
            counts["branch"] += 1
        else:
            counts["arith"] += 1
    
    return counts


def analyze_stage_files(stage_dir):
    """Analyze intermediate stage files"""
    if not stage_dir.exists():
        return {}
    
    stages = {}
    for f in stage_dir.iterdir():
        if f.suffix == '.mlir':
            analysis = analyze_mlir(f)
            if analysis:
                stages[f.name] = {
                    "size": analysis.get("file_size", 0),
                    "ops": analysis.get("total_ops", 0),
                }
    
    return stages


def load_existing_results():
    """Load existing results from JSON file"""
    if RESULTS_FILE.exists():
        try:
            with open(RESULTS_FILE, 'r') as f:
                return json.load(f)
        except:
            pass
    return {}


def save_results(results):
    """Save results to JSON"""
    # Convert non-serializable objects
    def convert(obj):
        if isinstance(obj, Path):
            return str(obj)
        return obj
    
    serializable = {}
    for k, v in results.items():
        serializable[k] = {kk: convert(vv) for kk, vv in v.items()}
    
    with open(RESULTS_FILE, 'w') as f:
        json.dump(serializable, f, indent=2)
    
    print(f"\nResults saved to: {RESULTS_FILE}")


def compile_framework(framework, config):
    """Compile a single framework and return results"""
    print(f"\n{'─' * 90}")
    print(f"  {config['name']}")
    print(f"  {config['description']}")
    print(f"  Input Dialect: {config['dialect']}")
    print(f"  Required Environment: {config['required_env']}")
    print(f"{'─' * 90}")
    
    mlir_path = Path(config["mlir_path"])
    
    if not mlir_path.exists():
        print(f"  ✗ Source MLIR not found: {mlir_path}")
        return {"status": "missing", "name": config["name"]}
    
    # Analyze source MLIR
    mlir_analysis = analyze_mlir(mlir_path)
    print(f"  Source MLIR: {mlir_analysis['file_size']:,} bytes")
    
    if mlir_analysis.get('operations'):
        top_ops = sorted(mlir_analysis['operations'].items(), key=lambda x: -x[1])[:5]
        print(f"  Top operations: {', '.join([f'{op}({n})' for op, n in top_ops])}")
    
    # Compile with IREE
    vmfb_path = OUTPUT_DIR / f"mobilenet_{framework}.vmfb"
    stage_dir = OUTPUT_DIR / f"mobilenet_{framework}_stages"
    stage_dir.mkdir(exist_ok=True)
    
    print(f"  Compiling with IREE (input_type={config['input_type']})...")
    ret, stdout, stderr = compile_with_iree(mlir_path, vmfb_path, config["input_type"], stage_dir)
    
    if ret != 0:
        print(f"  ✗ Compilation failed")
        error_msg = stderr[:200] if stderr else "Unknown error"
        print(f"    Error: {error_msg}")
        return {
            "status": "failed",
            "name": config["name"],
            "dialect": config["dialect"],
            "mlir_size": mlir_analysis.get("file_size", 0),
            "error": error_msg,
        }
    
    print(f"  ✓ Compilation successful")
    
    # Analyze output
    vmfb_size = vmfb_path.stat().st_size
    print(f"    VMFB size: {vmfb_size:,} bytes")
    
    # Find and analyze assembly file from stage directory
    asm_file = find_assembly_file(stage_dir)
    instr_counts = {}
    
    if asm_file:
        instr_counts = count_instructions_from_asm_file(asm_file)
        if instr_counts.get('total', 0) > 0:
            total = instr_counts['total']
            vec = instr_counts['vector']
            flt = instr_counts['float']
            vec_pct = 100 * vec / total if total > 0 else 0
            flt_pct = 100 * flt / total if total > 0 else 0
            print(f"    Assembly file: {asm_file.name}")
            print(f"    Instructions: {total:,}")
            print(f"    Vector ops: {vec} ({vec_pct:.1f}%)")
            print(f"    Float ops: {flt} ({flt_pct:.1f}%)")
    else:
        print(f"    ⚠ No assembly file found in stage directory")
    
    # Analyze stage files
    stages = analyze_stage_files(stage_dir)
    if stages:
        print(f"    Intermediate stages: {len(stages)} files")
    
    return {
        "status": "success",
        "name": config["name"],
        "dialect": config["dialect"],
        "mlir_size": mlir_analysis.get("file_size", 0),
        "mlir_ops": mlir_analysis.get("total_ops", 0),
        "vmfb_size": vmfb_size,
        "instructions": instr_counts,
        "stages": stages,
    }


def print_comparison_table(results):
    """Print formatted comparison table"""
    
    print("\n" + "=" * 100)
    print("                           COMPILATION COMPARISON SUMMARY")
    print("=" * 100)
    
    # Order: float32 models first, then int8 models
    framework_order = ['tensorflow', 'pytorch', 'jax', 'pytorch_int8', 'jax_int8']
    
    # Header
    print(f"\n{'Framework':<30} {'Data Type':<10} {'Dialect':<15} {'VMFB':<10} {'Instr':<10} {'Vec %':<8}")
    print("─" * 100)
    
    for framework in framework_order:
        data = results.get(framework, {})
        if not data:
            continue
            
        name = data.get("name", framework)[:28]
        dialect = data.get("dialect", "N/A")[:13]
        data_type = data.get("data_type", FRAMEWORKS.get(framework, {}).get("data_type", "N/A"))
        
        if data.get("status") != "success":
            status_msg = data.get("status", "missing").upper()
            print(f"{name:<30} {data_type:<10} {dialect:<15} {status_msg:<10} {'N/A':<10} {'N/A':<8}")
            continue
        
        vmfb_size = f"{data.get('vmfb_size', 0):,}"[:9]
        
        instr = data.get('instructions', {})
        total = instr.get('total', 0)
        vec = instr.get('vector', 0)
        
        total_str = f"{total:,}" if total > 0 else "N/A"
        vec_pct = f"{100*vec/total:.1f}%" if total > 0 else "N/A"
        
        print(f"{name:<30} {data_type:<10} {dialect:<15} {vmfb_size:<10} {total_str:<10} {vec_pct:<8}")
    
    # Detailed instruction breakdown
    print("\n" + "=" * 100)
    print("                           INSTRUCTION BREAKDOWN")
    print("=" * 100)
    
    print(f"\n{'Framework':<25} {'Total':<10} {'Vector':<10} {'Float':<10} {'Memory':<10} {'Branch':<10}")
    print("─" * 100)
    
    for framework in framework_order:
        data = results.get(framework, {})
        if not data or data.get("status") != "success":
            continue
        
        name = data.get("name", framework)[:23]
        instr = data.get('instructions', {})
        
        total = instr.get('total', 0)
        vector = instr.get('vector', 0)
        flt = instr.get('float', 0)
        mem = instr.get('memory', 0)
        branch = instr.get('branch', 0)
        
        print(f"{name:<25} {total:<10} {vector:<10} {flt:<10} {mem:<10} {branch:<10}")
    
    # Key findings
    print("\n" + "=" * 90)
    print("                              KEY FINDINGS")
    print("=" * 90)
    
    print("""
    IREE COMPILATION PIPELINE:
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                                                                         │
    │  TensorFlow ──► TFLite ──► iree-import-tflite ──► TOSA MLIR            │
    │                                                       │                 │
    │  PyTorch ──► iree-turbine AOT ──────────────────► Torch MLIR           │
    │                                                       │                 │
    │  JAX ──► jax.jit().lower() ─────────────────────► StableHLO MLIR       │
    │                                                       │                 │
    │                                                       ▼                 │
    │                                                  ┌─────────┐            │
    │                                                  │ Linalg  │            │
    │                                                  └────┬────┘            │
    │                                                       │                 │
    │                                                       ▼                 │
    │                                                  ┌─────────┐            │
    │                                                  │ Vector  │            │
    │                                                  └────┬────┘            │
    │                                                       │                 │
    │                                                       ▼                 │
    │                                                  ┌─────────┐            │
    │                                                  │  LLVM   │            │
    │                                                  └────┬────┘            │
    │                                                       │                 │
    │                                                       ▼                 │
    │                                            RISC-V ELF (rv32imf_zve32x)  │
    │                                                                         │
    └─────────────────────────────────────────────────────────────────────────┘
    
    All frameworks converge through Linalg → Vector → LLVM lowering path.
    The input dialect (TOSA/Torch/StableHLO) primarily affects the initial
    import and high-level optimization passes.

    NOTE: TensorFlow requires tf-ml environment (IREE 2023) due to TOSA dialect
    version compatibility. PyTorch and JAX work with torch-ml (newer IREE).

    ⚠️  CRITICAL FINDING - Hardware Limitation Explanation:
    
    CoralNPU uses rv32imf_zve32x architecture:
    • zve32x = INTEGER-only vector extension (32-bit elements)
    • f = SCALAR floating-point only (no float vectors)
    
    DATA TYPE IMPACT:
    ┌──────────────┬───────────┬─────────────────────────────────────┐
    │ Framework    │ Data Type │ Can Use Vector Core?                │
    ├──────────────┼───────────┼─────────────────────────────────────┤
    │ TensorFlow   │ int8      │ ✓ YES - zve32x supports int vectors │
    │ PyTorch      │ float32   │ ✗ NO - no zve32f in hardware        │
    │ JAX          │ float32   │ ✗ NO - must use scalar FPU          │
    └──────────────┴───────────┴─────────────────────────────────────┘
    
    CONCLUSION: To leverage CoralNPU's 128-bit SIMD, models MUST be int8 quantized.
    The TensorFlow model's vectorization (15.9%) comes from int8 quantization.
    """)


def main():
    parser = argparse.ArgumentParser(description='Multi-Framework IREE Compilation Comparison')
    parser.add_argument('--framework', '-f', nargs='+', 
                        choices=['tensorflow', 'pytorch', 'jax', 'pytorch_int8', 'jax_int8', 'all_int8'],
                        help='Specific frameworks to compile (default: all). Use all_int8 for int8-only comparison.')
    parser.add_argument('--summary-only', '-s', action='store_true',
                        help='Only show summary from cached results')
    parser.add_argument('--export-first', '-e', action='store_true',
                        help='Re-export models before compiling (for int8 models)')
    args = parser.parse_args()
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Load existing results
    results = load_existing_results()
    
    if args.summary_only:
        if not results:
            print("No cached results found. Run compilation first.")
            sys.exit(1)
        print_comparison_table(results)
        return results
    
    # Determine which frameworks to compile
    if args.framework:
        if 'all_int8' in args.framework:
            frameworks_to_compile = ['tensorflow', 'pytorch_int8', 'jax_int8']
        else:
            frameworks_to_compile = args.framework
    else:
        frameworks_to_compile = list(FRAMEWORKS.keys())
    
    print("=" * 100)
    print("         MULTI-FRAMEWORK IREE COMPILATION COMPARISON FOR CoralNPU")
    print("         Target: rv32imf_zve32x (RISC-V 32-bit with Float + Vector)")
    print("=" * 100)
    
    if args.framework:
        print(f"         Compiling: {', '.join(frameworks_to_compile)}")
    
    # Export models if requested or if MLIR doesn't exist
    for framework in frameworks_to_compile:
        config = FRAMEWORKS[framework]
        mlir_path = Path(config["mlir_path"])
        export_script = config.get("export_script")
        
        if export_script and (args.export_first or not mlir_path.exists()):
            print(f"\n  Exporting {framework} model...")
            ret, stdout, stderr = run_cmd(f"python {export_script}")
            if ret != 0:
                print(f"  ⚠ Export warning: {stderr[:200] if stderr else 'Unknown'}")
    
    for framework in frameworks_to_compile:
        config = FRAMEWORKS[framework]
        result = compile_framework(framework, config)
        result["data_type"] = config.get("data_type", "unknown")
        results[framework] = result
    
    # Print comparison table
    print_comparison_table(results)
    
    # Save results
    save_results(results)
    
    return results


if __name__ == "__main__":
    main()
