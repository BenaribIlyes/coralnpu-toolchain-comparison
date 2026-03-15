#!/usr/bin/env python3
"""
TensorFlow Model Export to IREE
- Float32: TFLite -> iree-import-tflite
- INT8: TFLite with full integer quantization -> iree-import-tflite
"""

import tensorflow as tf
import os
import sys
import argparse
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import create_model, get_sample_input, get_representative_dataset


def export_float32(output_dir):
    """Export float32 model via TFLite -> MLIR"""
    model = create_model()
    
    # Convert to TFLite (float32)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    
    tflite_path = os.path.join(output_dir, "mobilenet_tensorflow_float32.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"Saved TFLite model: {tflite_path}")
    
    # Convert TFLite to MLIR via iree-import-tflite
    mlir_path = os.path.join(output_dir, "mobilenet_tensorflow_float32.mlir")
    try:
        result = subprocess.run(
            ['iree-import-tflite', tflite_path, '-o', mlir_path],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print(f"Exported float32 MLIR: {mlir_path}")
            return mlir_path
        else:
            print(f"iree-import-tflite error: {result.stderr}")
            return tflite_path  # Return TFLite path so user can convert manually
    except FileNotFoundError:
        print("WARNING: iree-import-tflite not found. TFLite file saved.")
        return tflite_path


def export_int8(output_dir):
    """Export INT8 quantized model via TFLite -> MLIR"""
    model = create_model()
    
    # Convert to TFLite with full integer quantization
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = get_representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    tflite_model = converter.convert()
    
    tflite_path = os.path.join(output_dir, "mobilenet_tensorflow_int8.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"Saved INT8 TFLite model: {tflite_path}")
    
    # Verify INT8 quantization
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print(f"  Input dtype: {input_details[0]['dtype']}")
    print(f"  Output dtype: {output_details[0]['dtype']}")
    
    # Convert TFLite to MLIR via iree-import-tflite
    mlir_path = os.path.join(output_dir, "mobilenet_tensorflow_int8.mlir")
    try:
        result = subprocess.run(
            ['iree-import-tflite', tflite_path, '-o', mlir_path],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            print(f"Exported INT8 MLIR: {mlir_path}")
            return mlir_path
        else:
            print(f"iree-import-tflite error: {result.stderr}")
            return tflite_path
    except FileNotFoundError:
        print("WARNING: iree-import-tflite not found. TFLite file saved.")
        return tflite_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', '-o', default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument('--type', '-t', choices=['float32', 'int8', 'all'], default='all')
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.type in ['float32', 'all']:
        export_float32(args.output_dir)
    
    if args.type in ['int8', 'all']:
        export_int8(args.output_dir)
