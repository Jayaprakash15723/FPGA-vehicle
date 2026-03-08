"""Quick test to verify all imports work before running full comparison."""

import sys
from pathlib import Path

print("Testing imports...")
print(f"Python version: {sys.version}")
print()

try:
    import cv2
    print(f"✓ opencv-python: {cv2.__version__}")
except ImportError as e:
    print(f"✗ opencv-python: {e}")

try:
    import numpy as np
    print(f"✓ numpy: {np.__version__}")
except ImportError as e:
    print(f"✗ numpy: {e}")

try:
    import torch
    print(f"✓ torch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"✗ torch: {e}")

try:
    import torchvision
    print(f"✓ torchvision: {torchvision.__version__}")
except ImportError as e:
    print(f"✗ torchvision: {e}")

try:
    from ultralytics import YOLO
    print(f"✓ ultralytics (YOLOv8): imported successfully")
except ImportError as e:
    print(f"✗ ultralytics: {e}")

try:
    import matplotlib
    print(f"✓ matplotlib: {matplotlib.__version__}")
except ImportError as e:
    print(f"✗ matplotlib: {e}")

try:
    import skimage
    print(f"✓ scikit-image: {skimage.__version__}")
except ImportError as e:
    print(f"✗ scikit-image: {e}")

print()

# Test SqueezeDet imports
ROOT = Path(__file__).resolve().parent
SQUEEZEDIR = ROOT / 'SqueezeDet-PyTorch' / 'src'
sys.path.insert(0, str(SQUEEZEDIR))

try:
    from datasets.kitti import KITTI
    from engine.detector import Detector
    from model.squeezedet import SqueezeDet
    from utils.config import Config
    from utils.model import load_model
    print("✓ SqueezeDet modules: all imports successful")
except ImportError as e:
    print(f"✗ SqueezeDet modules: {e}")

print()
print("=" * 60)
print("Import test complete!")
print("If all imports show ✓, you're ready to run the comparison.")
