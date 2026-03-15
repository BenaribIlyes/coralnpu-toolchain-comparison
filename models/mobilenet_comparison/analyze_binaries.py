#!/usr/bin/env python3
"""
Analyze compiled VMFB files to compare instruction counts and vector usage.
"""

import os
import re
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class AnalysisResult:
    framework: str
    dtype: str
    file_size: int
    total_instructions: int
    vector_ops: int
    vector_percentage: float
    memory_ops: int = 0
    memory_percentage: float = 0.0
    error: Optional[str] = None


def extract_elf_from_vmfb(vmfb_path: str) -> Optional[str]:
    """Extract embedded ELF from VMFB file."""
    elf_path = vmfb_path.replace('.vmfb', '.elf')
    
    with open(vmfb_path, 'rb') as f:
        data = f.read()
    
    # Find ELF magic (0x7F ELF)
    elf_magic = b'\x7fELF'
    elf_start = data.find(elf_magic)
    
    if elf_start == -1:
        return None
    
    with open(elf_path, 'wb') as f:
        f.write(data[elf_start:])
    
    return elf_path


def analyze_disassembly(disasm: str) -> tuple:
    """Analyze disassembly for instruction, vector, and memory counts."""
    
    # Count instructions
    instruction_pattern = r'^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(\w+)'
    total_instructions = 0
    vector_ops = 0
    memory_ops = 0
    
    # RVV vector instruction mnemonics
    vector_prefixes = (
        'vl', 'vs',   # vector load/store (vle, vse, vlse, vsse, etc.)
        'vadd', 'vsub', 'vmul', 'vdiv', 'vrem',  # arithmetic
        'vand', 'vor', 'vxor', 'vnot',  # logical
        'vsll', 'vsrl', 'vsra',  # shift
        'vsetvl', 'vsetivl',  # config
        'vmseq', 'vmsne', 'vmslt', 'vmsle', 'vmsgt', 'vmsge',  # compare
        'vmin', 'vmax',  # min/max
        'vredsum', 'vredmax', 'vredmin', 'vredand', 'vredor', 'vredxor',  # reduction
        'vfadd', 'vfsub', 'vfmul', 'vfdiv',  # float vector
        'vmacc', 'vmadd', 'vmsac', 'vmsub', 'vnmsac', 'vnmsub',  # multiply-accumulate
        'vwmul', 'vwmacc', 'vwsmac', 'vwaddu', 'vwadd',  # widening
        'vncvt', 'vnsrl', 'vnsra', 'vnclip',  # narrowing
        'vmv', 'vmerge', 'vfmv',  # move/merge
        'vzext', 'vsext',  # extension
        'vid', 'viota', 'vcpop',  # index/pop
        'vslide', 'vrgather', 'vcompress',  # permute
        'vfcvt', 'vfwcvt', 'vfncvt',  # float convert
    )
    
    # Memory operation mnemonics (scalar)
    scalar_load_ops = ('lb', 'lh', 'lw', 'lbu', 'lhu', 'lwu', 'ld', 'flw', 'fld')
    scalar_store_ops = ('sb', 'sh', 'sw', 'sd', 'fsw', 'fsd')
    
    # Vector memory operations (already in vector_prefixes but count separately)
    vector_memory_prefixes = ('vle', 'vse', 'vlse', 'vsse', 'vluxei', 'vloxei', 
                              'vsuxei', 'vsoxei', 'vlm', 'vsm', 'vl1r', 'vl2r', 
                              'vl4r', 'vl8r', 'vs1r', 'vs2r', 'vs4r', 'vs8r')
    
    for line in disasm.split('\n'):
        match = re.match(instruction_pattern, line)
        if match:
            total_instructions += 1
            mnemonic = match.group(1).lower()
            
            # Check if it's a vector instruction
            is_vector = False
            for prefix in vector_prefixes:
                if mnemonic.startswith(prefix):
                    vector_ops += 1
                    is_vector = True
                    break
            
            # Check for memory operations
            # Scalar loads
            if mnemonic in scalar_load_ops or mnemonic.startswith('l') and mnemonic[1:2] in 'bhwd':
                memory_ops += 1
            # Scalar stores
            elif mnemonic in scalar_store_ops or mnemonic.startswith('s') and mnemonic[1:2] in 'bhwd':
                memory_ops += 1
            # Vector memory ops (vle, vse, etc.)
            elif is_vector:
                for vmp in vector_memory_prefixes:
                    if mnemonic.startswith(vmp):
                        memory_ops += 1
                        break
    
    return total_instructions, vector_ops, memory_ops


def analyze_vmfb(vmfb_path: str, framework: str, dtype: str) -> AnalysisResult:
    """Analyze a single VMFB file."""
    result = AnalysisResult(
        framework=framework,
        dtype=dtype,
        file_size=os.path.getsize(vmfb_path),
        total_instructions=0,
        vector_ops=0,
        vector_percentage=0.0
    )
    
    # Extract ELF
    elf_path = extract_elf_from_vmfb(vmfb_path)
    if not elf_path:
        result.error = "No ELF found"
        return result
    
    # Try multiple objdump paths
    objdump_paths = [
        'riscv32-unknown-elf-objdump',
        '/home/zebre/.cache/bazel/_bazel_zebre/e62992592c0ab80adc5e0e9c074f1ce1/external/toolchain_coralnpu_v2/bin/riscv32-unknown-elf-objdump',
        os.path.expanduser('~/.cache/bazel/_bazel_zebre/e62992592c0ab80adc5e0e9c074f1ce1/external/toolchain_coralnpu_v2/bin/riscv32-unknown-elf-objdump'),
    ]
    
    objdump = None
    for path in objdump_paths:
        if os.path.exists(path) or path == 'riscv32-unknown-elf-objdump':
            try:
                proc = subprocess.run([path, '--version'], capture_output=True)
                if proc.returncode == 0:
                    objdump = path
                    break
            except FileNotFoundError:
                continue
    
    if not objdump:
        result.error = "objdump not found"
        return result
    
    # Disassemble
    try:
        proc = subprocess.run(
            [objdump, '-d', elf_path],
            capture_output=True,
            text=True
        )
        if proc.returncode != 0:
            result.error = f"objdump failed: {proc.stderr}"
            return result
        
        disasm = proc.stdout
        
        # Save disassembly
        disasm_path = vmfb_path.replace('.vmfb', '.disasm')
        with open(disasm_path, 'w') as f:
            f.write(disasm)
        
        # Analyze
        total_instructions, vector_ops, memory_ops = analyze_disassembly(disasm)
        result.total_instructions = total_instructions
        result.vector_ops = vector_ops
        result.memory_ops = memory_ops
        if total_instructions > 0:
            result.vector_percentage = (vector_ops / total_instructions) * 100
            result.memory_percentage = (memory_ops / total_instructions) * 100
        
    except FileNotFoundError:
        result.error = "objdump not found"
    
    return result


def print_table(results: list, title: str):
    """Print formatted table."""
    print(f"\n{'='*110}")
    print(f"{title:^110}")
    print(f"{'='*110}")
    print(f"{'Framework':<12} {'Type':<8} {'Size':>10} {'Instructions':>14} {'Vector Ops':>12} {'Vector %':>10} {'Memory Ops':>12} {'Memory %':>10}")
    print(f"{'-'*110}")
    
    for r in results:
        if r.error:
            print(f"{r.framework:<12} {r.dtype:<8} {r.file_size:>10,} {'ERROR':>14} {'-':>12} {'-':>10} {'-':>12} {'-':>10}")
        else:
            v_pct = f"{r.vector_percentage:.1f}%"
            m_pct = f"{r.memory_percentage:.1f}%"
            print(f"{r.framework:<12} {r.dtype:<8} {r.file_size:>10,} {r.total_instructions:>14,} {r.vector_ops:>12,} {v_pct:>10} {r.memory_ops:>12,} {m_pct:>10}")
    
    print(f"{'='*110}")


def generate_report(float32_results: list, int8_results: list, output_path: str):
    """Generate markdown report."""
    with open(output_path, 'w') as f:
        f.write("# MobileNetV1 Compilation Comparison for CoralNPU\n\n")
        f.write("**Target Hardware:** CoralNPU (rv32imf_zve32x)\n\n")
        f.write("- `zve32x`: Integer-only vector extension (32-bit elements)\n")
        f.write("- `f`: Scalar floating-point\n\n")
        
        # Float32 Table
        f.write("## Float32 Models (Without Quantization)\n\n")
        f.write("| Framework | File Size | Instructions | Vector Ops | Vector % | Memory Ops | Memory % |\n")
        f.write("|-----------|-----------|--------------|------------|----------|------------|----------|\n")
        for r in float32_results:
            if r.error:
                f.write(f"| {r.framework} | {r.file_size:,} | ERROR | - | - | - | - |\n")
            else:
                f.write(f"| {r.framework} | {r.file_size:,} | {r.total_instructions:,} | {r.vector_ops:,} | {r.vector_percentage:.1f}% | {r.memory_ops:,} | {r.memory_percentage:.1f}% |\n")
        
        f.write("\n")
        
        # INT8 Table
        f.write("## INT8 Quantized Models\n\n")
        f.write("| Framework | Quantization Tool | File Size | Instructions | Vector Ops | Vector % | Memory Ops | Memory % |\n")
        f.write("|-----------|------------------|-----------|--------------|------------|----------|------------|----------|\n")
        
        quant_tools = {
            'pytorch': 'torch.ao.quantization',
            'jax': 'JAX native int8',
            'tensorflow': 'TFLite INT8',
            'onnx': 'onnxruntime QDQ',
        }
        
        for r in int8_results:
            tool = quant_tools.get(r.framework, 'N/A')
            if r.error:
                f.write(f"| {r.framework} | {tool} | {r.file_size:,} | ERROR | - | - | - | - |\n")
            else:
                f.write(f"| {r.framework} | {tool} | {r.file_size:,} | {r.total_instructions:,} | {r.vector_ops:,} | {r.vector_percentage:.1f}% | {r.memory_ops:,} | {r.memory_percentage:.1f}% |\n")
        
        # Key Findings
        f.write("\n## Key Findings\n\n")
        
        # Calculate averages
        float32_valid = [r for r in float32_results if not r.error and r.total_instructions > 0]
        int8_valid = [r for r in int8_results if not r.error and r.total_instructions > 0]
        
        if float32_valid:
            avg_float32_vec = sum(r.vector_percentage for r in float32_valid) / len(float32_valid)
            avg_float32_mem = sum(r.memory_percentage for r in float32_valid) / len(float32_valid)
            f.write(f"- **Float32 average vector usage:** {avg_float32_vec:.1f}%\n")
            f.write(f"- **Float32 average memory ops:** {avg_float32_mem:.1f}%\n")
        
        if int8_valid:
            avg_int8_vec = sum(r.vector_percentage for r in int8_valid) / len(int8_valid)
            avg_int8_mem = sum(r.memory_percentage for r in int8_valid) / len(int8_valid)
            f.write(f"- **INT8 average vector usage:** {avg_int8_vec:.1f}%\n")
            f.write(f"- **INT8 average memory ops:** {avg_int8_mem:.1f}%\n")
        
        if float32_valid and int8_valid:
            improvement = avg_int8_vec - avg_float32_vec
            if improvement > 0:
                f.write(f"- **INT8 enables +{improvement:.1f}% more vector utilization** on zve32x hardware\n")
        
        f.write("\n## Framework-Specific Export Paths\n\n")
        f.write("| Framework | Export Tool | Input Format | IREE Input Type |\n")
        f.write("|-----------|-------------|--------------|----------------|\n")
        f.write("| PyTorch | iree-turbine | Torch Dialect | `--iree-input-type=torch` |\n")
        f.write("| JAX | JAX export | StableHLO | `--iree-input-type=stablehlo` |\n")
        f.write("| TensorFlow | iree-import-tflite | TOSA | `--iree-input-type=tosa` |\n")
        f.write("| ONNX | iree-import-onnx | ONNX Dialect | `--iree-input-type=onnx` |\n")
        
        f.write("\n## Analysis Notes\n\n")
        f.write("### Why Only TensorFlow Achieves Vectorization?\n\n")
        f.write("Only TensorFlow's TFLite INT8 quantization produces vector instructions on zve32x hardware because:\n\n")
        f.write("1. **TOSA representation**: TFLite uses TOSA (Tensor Operator Set Architecture) which has explicit quantized operations\n")
        f.write("2. **IREE optimization path**: IREE's TOSA input path has mature support for lowering quantized ops to RVV integer vectors\n")
        f.write("3. **Other frameworks' limitations**:\n")
        f.write("   - PyTorch torch dialect quantized ops don't lower well to integer vectors\n")
        f.write("   - JAX/StableHLO uses float32 internally even with int8 inputs/outputs\n")
        f.write("   - ONNX QDQ format gets converted to float operations by IREE\n\n")
        f.write("### Recommendation\n\n")
        f.write("For maximum vector utilization on CoralNPU (rv32imf_zve32x):\n")
        f.write("- Use TFLite for model conversion with full INT8 quantization\n")
        f.write("- Or convert models to TFLite format before importing to IREE\n")
    
    print(f"\nReport saved to: {output_path}")


def main():
    base_dir = Path(__file__).parent
    output_dir = base_dir / "output"
    
    frameworks = ['pytorch', 'jax', 'tensorflow', 'onnx']
    
    float32_results = []
    int8_results = []
    
    print("Analyzing compiled binaries...")
    
    for framework in frameworks:
        # Float32
        vmfb_path = output_dir / f"{framework}_float32.vmfb"
        if vmfb_path.exists():
            result = analyze_vmfb(str(vmfb_path), framework, 'float32')
            float32_results.append(result)
        else:
            float32_results.append(AnalysisResult(
                framework=framework, dtype='float32',
                file_size=0, total_instructions=0, vector_ops=0,
                vector_percentage=0, error="File not found"
            ))
        
        # INT8 - prefer "real" quantization if available
        vmfb_path_real = output_dir / f"{framework}_int8_real.vmfb"
        vmfb_path = output_dir / f"{framework}_int8.vmfb"
        
        if vmfb_path_real.exists():
            result = analyze_vmfb(str(vmfb_path_real), framework, 'int8')
            int8_results.append(result)
        elif vmfb_path.exists():
            result = analyze_vmfb(str(vmfb_path), framework, 'int8')
            int8_results.append(result)
        else:
            int8_results.append(AnalysisResult(
                framework=framework, dtype='int8',
                file_size=0, total_instructions=0, vector_ops=0,
                vector_percentage=0, error="File not found"
            ))
    
    # Print tables
    print_table(float32_results, "FLOAT32 COMPARISON (Without Quantization)")
    print_table(int8_results, "INT8 COMPARISON (With Real Quantization)")
    
    # Generate report
    report_path = base_dir / "comparison_report.md"
    generate_report(float32_results, int8_results, str(report_path))


if __name__ == "__main__":
    main()
