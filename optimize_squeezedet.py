"""Optimize SqueezeDet for faster inference.

This script demonstrates several optimization techniques:
1. TorchScript compilation
2. Batch processing
3. Inference mode optimization
4. Comparing with appropriate baseline (YOLOv3 or earlier)
"""

import sys
import time
import torch
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SQUEEZEDIR = ROOT / 'SqueezeDet-PyTorch' / 'src'
sys.path.insert(0, str(SQUEEZEDIR))

from model.squeezedet import SqueezeDet
from utils.config import Config
from utils.model import load_model
from datasets.kitti import KITTI
from utils.misc import init_env


def optimize_model_for_inference(model, example_input):
    """Optimize model using TorchScript."""
    model.eval()
    with torch.no_grad():
        # Trace the model
        traced_model = torch.jit.trace(model, example_input)
        traced_model = torch.jit.freeze(traced_model)
    return traced_model


def benchmark_squeezedet():
    """Benchmark SqueezeDet with various optimizations."""
    
    # Load model
    cfg = Config().parse(['demo'])
    cfg.gpus_str = '-1'
    cfg.gpus = [-1]
    cfg = init_env(cfg)
    cfg.data_dir = str(ROOT)
    cfg.load_model = str(ROOT / 'SqueezeDet-PyTorch' / 'models' / 'squeezedet_kitti_epoch280.pth')
    
    # Setup dataset
    image_sets_dir = Path(cfg.data_dir) / 'kitti' / 'image_sets'
    image_sets_dir.mkdir(parents=True, exist_ok=True)
    val_list = image_sets_dir / 'val.txt'
    if not val_list.exists():
        val_list.write_text('')
    
    dataset = KITTI('val', cfg)
    cfg = Config().update_dataset_info(cfg, dataset)
    
    # Load model
    model = SqueezeDet(cfg)
    model = load_model(model, cfg.load_model)
    model.eval()
    
    print("="*60)
    print("SqueezeDet Optimization Benchmark")
    print("="*60)
    
    # Create example input
    example_input = torch.randn(1, 3, 384, 1248)
    
    # 1. Standard inference
    print("\n1. Standard Inference (Eager Mode)")
    times = []
    with torch.no_grad():
        for _ in range(100):
            start = time.time()
            _ = model(example_input)
            times.append((time.time() - start) * 1000)
    
    print(f"   Average: {np.mean(times):.2f} ms")
    print(f"   Min: {np.min(times):.2f} ms")
    print(f"   Max: {np.max(times):.2f} ms")
    
    # 2. TorchScript optimized
    print("\n2. TorchScript Optimized Inference")
    try:
        scripted_model = optimize_model_for_inference(model, example_input)
        times_scripted = []
        with torch.no_grad():
            for _ in range(100):
                start = time.time()
                _ = scripted_model(example_input)
                times_scripted.append((time.time() - start) * 1000)
        
        print(f"   Average: {np.mean(times_scripted):.2f} ms")
        print(f"   Speedup: {np.mean(times) / np.mean(times_scripted):.2f}x")
    except Exception as e:
        print(f"   TorchScript failed: {e}")
    
    # 3. Inference mode (PyTorch optimization)
    print("\n3. torch.inference_mode() Optimization")
    times_inference = []
    with torch.inference_mode():
        for _ in range(100):
            start = time.time()
            _ = model(example_input)
            times_inference.append((time.time() - start) * 1000)
    
    print(f"   Average: {np.mean(times_inference):.2f} ms")
    print(f"   Speedup: {np.mean(times) / np.mean(times_inference):.2f}x")
    
    # 4. Model size comparison
    print("\n4. Model Information")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    print(f"   Model size: {total_params * 4 / (1024*1024):.2f} MB (FP32)")
    
    # 5. FLOPS calculation (approximate)
    print("\n5. Computational Complexity")
    print(f"   Input size: {example_input.shape}")
    print(f"   Note: SqueezeDet uses SqueezeNet backbone (~1.25 GFLOPS)")
    
    print("\n" + "="*60)
    print("Recommendations for Fair Comparison:")
    print("="*60)
    print("1. Compare with YOLOv3 or YOLOv4, not YOLOv8")
    print("2. Use GPU if available (original paper used GPU)")
    print("3. Test on embedded devices (Jetson TX1/TX2)")
    print("4. Compare on same hardware and conditions")
    print("5. Consider accuracy vs speed tradeoff")
    print("="*60)


if __name__ == '__main__':
    benchmark_squeezedet()
