Compare SqueezeDet with YOLOv8 / YOLOv6 - Complete Performance Analysis

This guide explains how to run a comprehensive comparison of object detection models (SqueezeDet, YOLOv8, YOLOv6)
in the same environment and generate detailed performance analytics with visualizations.

=== Quick Start (PowerShell on Windows) ===

1. Create and activate virtual environment:

   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   (If you get execution policy errors, run: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)

2. Install required packages:

   pip install --upgrade pip
   pip install -r requirements.txt

   For GPU support (recommended), replace torch installation with CUDA version from https://pytorch.org
   Example for CUDA 11.8:
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

3. Run model comparison with accuracy metrics:

   # Basic comparison (timing + detection counts only)
   python compare_models_enhanced.py --images "SqueezeDet-PyTorch/data/samples/kitti/testing/image_2" --out compare_results --max_images 20

   # Full comparison with accuracy metrics (requires ground truth labels)
   python compare_models_enhanced.py --images "dataset/images/val" --labels "dataset/labels/val" --out compare_results --max_images 50

4. Generate performance analysis and plots:

   python analyze_metrics.py --results compare_results --out analysis_output

=== Available Scripts ===

1. compare_models.py (basic)
   - Runs inference on all models
   - Saves timing data and detection visualizations
   - No accuracy metrics

2. compare_models_enhanced.py (recommended)
   - Runs inference on all models
   - Computes accuracy metrics (mAP, precision, recall) when ground truth is provided
   - Saves timing data, visualizations, and metrics.json

3. analyze_metrics.py
   - Reads results from comparison scripts
   - Generates comparison plots:
     * Inference time comparison (bar chart + box plot)
     * Detection count statistics
     * Accuracy metrics (mAP, precision, recall, F1)
     * Speed vs accuracy tradeoff plot
   - Creates summary statistics table

=== Output Files ===

After running compare_models_enhanced.py:
  compare_results/
    ├── squeezedet/        # Detection visualizations
    ├── yolov8/            # Detection visualizations
    ├── timings.csv        # Inference time per image per model
    └── metrics.json       # Accuracy metrics (if labels provided)

After running analyze_metrics.py:
  analysis_output/
    ├── inference_time_comparison.png
    ├── detection_counts.png
    ├── accuracy_metrics.png
    ├── speed_accuracy_tradeoff.png
    └── summary.txt

=== YOLOv6 Support ===

YOLOv6 is optional. There is no single official PyPI package for YOLOv6.
If you want to include YOLOv6:
1. Follow instructions at: https://github.com/meituan/YOLOv6
2. Ensure it's importable as `import yolov6`
3. The comparison scripts will automatically detect and use it

=== Notes ===

- The scripts use SqueezeDet model from: SqueezeDet-PyTorch/models/squeezedet_kitti_epoch280.pth
  Override with: --squeezedet_model <path>

- For fair comparison, all models run on the same device (CPU by default)
  To use GPU, models will auto-detect CUDA availability

- Ground truth labels should be in KITTI format:
  <class> <truncated> <occluded> <alpha> <bbox_left> <bbox_top> <bbox_right> <bbox_bottom> ...

- Accuracy metrics use IoU threshold of 0.5 for matching predictions to ground truth

=== Example Complete Workflow ===

# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run comparison with your validation set
python compare_models_enhanced.py --images "dataset/images/val" --labels "dataset/labels/val" --out results_val --max_images 100

# 3. Generate analysis plots
python analyze_metrics.py --results results_val --out analysis_val

# 4. View results
# Open analysis_val/summary.txt for numerical results
# View analysis_val/*.png for visualizations
