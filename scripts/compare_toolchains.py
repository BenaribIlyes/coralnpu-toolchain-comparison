#!/usr/bin/env python3
"""
Compare LiteRT (TFLite Micro) vs IREE compilation of neural networks.
- Compiles same model with both toolchains
- Extracts metrics: instruction count, binary size, cycle estimate
- Generates comparison report
"""

import subprocess
import json
import os
from pathlib import Path

def risc_disassemble(elf_file):
    """Extract assembly from ELF using objdump"""
    # Try different objdump commands
    cmds = [
        f"riscv32-unknown-elf-objdump -d {elf_file}",
        f"riscv64-unknown-elf-objdump -d {elf_file}",
        f"llvm-objdump -d -triple=riscv32 {elf_file}",
    ]
    
    for cmd in cmds:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if result.returncode == 0 and len(result.stdout) > 1000:
            return result.stdout
    
    return None

def count_instructions(disasm):
    """Count instruction types from disassembly"""
    if not disasm:
        return {}
    
    counts = {
        "total": 0,
        "vector_ops": 0,      # vsetvli, vle, vse, vadd, vmul, etc
        "memory_ops": 0,      # lw, sw, ld, sd, etc
        "branch_ops": 0,      # beq, bne, jal, jalr
        "arithmetic_ops": 0,  # add, sub, mul, div, etc
    }
    
    lines = disasm.split('\n')
    for line in lines:
        if ':' not in line or line.strip() == '':
            continue
        
        # Extract instruction mnemonic
        parts = line.split()
        if len(parts) < 3:
            continue
        
        try:
            instr = parts[2]  # Mnemonic is typically 3rd field
        except:
            continue
        
        counts["total"] += 1
        
        # Check instruction types
        if instr.startswith('v'):  # RISC-V Vector
            counts["vector_ops"] += 1
        elif instr in ['lw', 'sw', 'ld', 'sd', 'lb', 'sb', 'lh', 'sh']:
            counts["memory_ops"] += 1
        elif instr in ['beq', 'bne', 'blt', 'bge', 'jal', 'jalr']:
            counts["branch_ops"] += 1
        else:
            counts["arithmetic_ops"] += 1
    
    return counts

def analyze_binary(binary_path):
    """Analyze compiled binary"""
    if not os.path.exists(binary_path):
        return None
    
    # Get file size
    size_bytes = os.path.getsize(binary_path)
    
    # Disassemble
    disasm = risc_disassemble(binary_path)
    
    # Count instructions
    instr_counts = count_instructions(disasm)
    
    return {
        "file_size_bytes": size_bytes,
        "instructions": instr_counts,
        "disassembly_lines": len(disasm.split('\n')) if disasm else 0,
    }

def print_comparison_short(litert_result, iree_result):
    """Print concise comparison of both toolchains"""
    
    print("\n" + "="*70)
    print("TOOLCHAIN COMPARISON: LiteRT vs IREE")
    print("="*70 + "\n")
    
    print(f"{'Metric':<30} {'LiteRT':<20} {'IREE':<20}")
    print("-" * 70)
    
    # Binary size
    if litert_result:
        lr_size = litert_result.get('file_size_bytes', 'N/A')
        print(f"{'Binary Size (bytes)':<30} {lr_size:<20} ", end="")
    else:
        print(f"{'Binary Size (bytes)':<30} {'N/A':<20} ", end="")
    
    if iree_result:
        ir_size = iree_result.get('file_size_bytes', 'N/A')
        print(f"{ir_size:<20}")
    else:
        print("N/A")
    
    # Total instructions
    if litert_result:
        lr_instr = litert_result.get('instructions', {}).get('total', 'N/A')
        print(f"{'Total Instructions':<30} {lr_instr:<20} ", end="")
    else:
        print(f"{'Total Instructions':<30} {'N/A':<20} ", end="")
    
    if iree_result:
        ir_instr = iree_result.get('instructions', {}).get('total', 'N/A')
        print(f"{ir_instr:<20}")
    else:
        print("N/A")
    
    # Vector operations
    if litert_result:
        lr_vec = litert_result.get('instructions', {}).get('vector_ops', 0)
        print(f"{'Vector Ops':<30} {lr_vec:<20} ", end="")
    else:
        print(f"{'Vector Ops':<30} {'N/A':<20} ", end="")
    
    if iree_result:
        ir_vec = iree_result.get('instructions', {}).get('vector_ops', 0)
        print(f"{ir_vec:<20}")
    else:
        print("N/A")
    
    # Vector ops percentage
    if litert_result:
        total = litert_result.get('instructions', {}).get('total', 1)
        vec = litert_result.get('instructions', {}).get('vector_ops', 0)
        pct = (vec / total * 100) if total > 0 else 0
        print(f"{'Vector % of Total':<30} {pct:.1f}%{'':<15} ", end="")
    else:
        print(f"{'Vector % of Total':<30} {'N/A':<20} ", end="")
    
    if iree_result:
        total = iree_result.get('instructions', {}).get('total', 1)
        vec = iree_result.get('instructions', {}).get('vector_ops', 0)
        pct = (vec / total * 100) if total > 0 else 0
        print(f"{pct:.1f}%")
    else:
        print("N/A")
    
    # Memory operations
    if litert_result:
        lr_mem = litert_result.get('instructions', {}).get('memory_ops', 0)
        print(f"{'Memory Ops':<30} {lr_mem:<20} ", end="")
    else:
        print(f"{'Memory Ops':<30} {'N/A':<20} ", end="")
    
    if iree_result:
        ir_mem = iree_result.get('instructions', {}).get('memory_ops', 0)
        print(f"{ir_mem:<20}")
    else:
        print("N/A")
    
    # Branch operations
    if litert_result:
        lr_branch = litert_result.get('instructions', {}).get('branch_ops', 0)
        print(f"{'Branch Ops':<30} {lr_branch:<20} ", end="")
    else:
        print(f"{'Branch Ops':<30} {'N/A':<20} ", end="")
    
    if iree_result:
        ir_branch = iree_result.get('instructions', {}).get('branch_ops', 0)
        print(f"{ir_branch:<20}")
    else:
        print("N/A")
    
    print("\n" + "="*70)
    print("INTERPRETATION")
    print("="*70)
    
    if litert_result and iree_result:
        lr_instr = litert_result.get('instructions', {}).get('total', 1)
        ir_instr = iree_result.get('instructions', {}).get('total', 1)
        ratio = ir_instr / lr_instr if lr_instr > 0 else 0
        
        print(f"\nInstruction count ratio (IREE/LiteRT): {ratio:.2f}x")
        if ratio < 0.9:
            print("  → IREE generates FEWER instructions (better)")
        elif ratio > 1.1:
            print("  → LiteRT generates fewer instructions")
        else:
            print("  → Similar instruction counts")
        
        lr_vec = litert_result.get('instructions', {}).get('vector_ops', 0)
        ir_vec = iree_result.get('instructions', {}).get('vector_ops', 0)
        
        if ir_vec > lr_vec:
            print(f"\n  → IREE uses {ir_vec - lr_vec} MORE vector instructions")
            print("     (Better for CoralNPU performance - leverages hardware acceleration)")
        elif lr_vec > ir_vec:
            print(f"\n  → LiteRT uses {lr_vec - ir_vec} MORE vector instructions")
        else:
            print(f"\n  → Similar vector utilization")
    
    print("\n")

if __name__ == "__main__":
    import sys
    
    # Base path for bazel outputs (different build configs may place files in different locations)
    BAZEL_BIN = "/home/zebre/projet_long/coral_NPU-repo/coralnpu/bazel-bin/tests/cocotb/tutorial/tfmicro"
    BAZEL_OUT = "/home/zebre/projet_long/coral_NPU-repo/coralnpu/bazel-out/k8-fastbuild/bin/tests/cocotb/tutorial/tfmicro"
    
    print("Comparing LiteRT vs IREE Toolchains for CoralNPU")
    print("=" * 70)
    
    # Path to LiteRT compiled binary
    litert_elf = f"{BAZEL_BIN}/run_mobilenet_v1_025_partial_binary.elf"
    
    # Path to IREE compiled binary (may be in bazel-out due to different build config)
    iree_elf = f"{BAZEL_OUT}/mobilenet_v1_iree_iree.elf"
    
    # Also show intermediate TOSA MLIR file
    tosa_mlir = f"{BAZEL_OUT}/mobilenet_v1_iree_stage1_tosa.mlir"
    
    print("\n1. Analyzing LiteRT compiled binary...")
    litert_result = analyze_binary(litert_elf)
    
    if litert_result:
        total = litert_result.get('instructions', {}).get('total', 0)
        print(f"   ✓ Binary size: {litert_result['file_size_bytes']} bytes")
        print(f"   ✓ Instructions: {total}")
    else:
        print(f"   ✗ Binary not found or not readable at {litert_elf}")
    
    print("\n2. Analyzing IREE compiled binary...")
    iree_result = analyze_binary(iree_elf)
    
    if iree_result:
        total = iree_result.get('instructions', {}).get('total', 0)
        print(f"   ✓ Binary size: {iree_result['file_size_bytes']} bytes")
        print(f"   ✓ Instructions: {total}")
    else:
        print(f"   ✗ Binary not found or not readable at {iree_elf}")
    
    # Show intermediate files
    print("\n3. Intermediate IREE Files:")
    if os.path.exists(tosa_mlir):
        print(f"   ✓ TOSA MLIR: {tosa_mlir}")
        print(f"     Size: {os.path.getsize(tosa_mlir)} bytes")
    else:
        print(f"   ✗ TOSA MLIR not found")
    
    # Print comparison
    print_comparison_short(litert_result, iree_result)
