# Performance Comparison: SqueezeDet vs YOLOv8

## Test Configuration
- **Number of Images**: 100
- **Hardware**: CPU (no GPU acceleration)
- **Models Tested**: 
  - SqueezeDet (KITTI trained, epoch 280)
  - YOLOv8n (nano version)
  - YOLOv6n (had font issues, excluded from analysis)

## Performance Results

### Inference Time Statistics

| Model | Average (ms) | Median (ms) | Min (ms) | Max (ms) | Std Dev (ms) |
|-------|-------------|-------------|----------|----------|--------------|
| **SqueezeDet** | 87.19 | 86.00 | 77.53 | 112.07 | 5.55 |
| **YOLOv8n** | 24.79 | 23.52 | 19.67 | 94.51 | 7.58 |

### Key Findings

1. **YOLOv8 is 3.5x faster on average**
   - YOLOv8 average: 24.79 ms
   - SqueezeDet average: 87.19 ms
   - Speedup ratio: 0.28x (meaning SqueezeDet takes ~3.5x longer)

2. **SqueezeDet was faster in only 1 out of 100 cases (1%)**
   - In 99% of images, YOLOv8 outperformed SqueezeDet
   - Best case speedup for SqueezeDet: 1.07x
   - Worst case speedup for SqueezeDet: 0.22x

3. **Consistency**
   - SqueezeDet is more consistent (std dev: 5.55 ms)
   - YOLOv8 has slightly higher variation (std dev: 7.58 ms)
   - Both models show relatively stable performance across different images

## Analysis

### Why is YOLOv8 Faster?

1. **Modern Architecture**: YOLOv8 uses more efficient neural network architectures optimized for speed
2. **Optimized Implementation**: The Ultralytics YOLOv8 codebase is highly optimized
3. **Hardware Optimization**: Better CPU optimization in modern YOLO implementations
4. **Model Size**: YOLOv8n (nano) is specifically designed for speed with minimal accuracy trade-off

### SqueezeDet Advantages

Despite being slower, SqueezeDet may still have advantages:
- **Model Size**: Potentially smaller model size
- **Specific Use Cases**: May perform better on certain types of objects or scenarios
- **KITTI Dataset**: Specifically trained for autonomous driving scenarios
- **Historical Context**: Pioneered efficient object detection in 2017

## Visualizations

Two plots were generated in the `performance_plots/` directory:

1. **performance_comparison.png**: Comprehensive 4-panel comparison showing:
   - Average inference times
   - Per-image timing comparison
   - Speedup distribution
   - Cases where SqueezeDet is faster

2. **squeezedet_faster_cases.png**: Detailed view of the single image where SqueezeDet outperformed YOLOv8

## Recommendations

Based on these results:

1. **For Speed**: YOLOv8n is significantly faster and should be preferred for real-time applications
2. **For Consistency**: SqueezeDet shows more consistent timing, which may be valuable in certain scenarios
3. **For Accuracy**: Further testing needed to compare detection accuracy (mAP, precision, recall)
4. **For Production**: YOLOv8 is recommended unless specific requirements favor SqueezeDet

## Next Steps

1. Compare accuracy metrics (if ground truth labels are available)
2. Test with GPU acceleration to see relative performance
3. Test on embedded devices where SqueezeDet was originally designed to excel
4. Analyze detection quality, not just speed

## Files Generated

- `compare_results_100/timings.csv`: Raw timing data for all models and images
- `performance_plots/performance_comparison.png`: Main comparison visualization
- `performance_plots/squeezedet_faster_cases.png`: Cases where SqueezeDet wins
- `compare_results_100/squeezedet/`: SqueezeDet detection visualizations
- `compare_results_100/yolov8/`: YOLOv8 detection visualizations
