"""Analyze and visualize performance metrics from model comparison results.

This script reads the comparison results (timings.csv and optional results.json with accuracy metrics)
and generates comparison plots and statistics for SqueezeDet, YOLOv8, and YOLOv6.

Usage (PowerShell):
  python analyze_metrics.py --results compare_results --out analysis_output

Generates:
  - Inference time comparison (bar chart, box plot)
  - Detection count comparison
  - Accuracy metrics comparison (if ground truth available: mAP, precision, recall)
  - Summary statistics table
"""

import argparse
import json
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for Windows compatibility

def load_timings(csv_path):
    """Load timing data from CSV file."""
    timings = {'squeezedet': [], 'yolov8': [], 'yolov6': []}
    detections = {'squeezedet': [], 'yolov8': [], 'yolov6': []}
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = row['model']
            if model in timings:
                timings[model].append(float(row['time_ms']))
                detections[model].append(int(row['num_dets']))
    
    return timings, detections


def load_accuracy_metrics(json_path):
    """Load accuracy metrics from JSON file (if available)."""
    if not json_path.exists():
        return None
    
    with open(json_path, 'r') as f:
        return json.load(f)


def plot_inference_time(timings, out_dir):
    """Create inference time comparison plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart of mean inference time
    models = []
    means = []
    stds = []
    
    for model, times in timings.items():
        if len(times) > 0:
            models.append(model.upper())
            means.append(np.mean(times))
            stds.append(np.std(times))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = ax1.bar(models, means, yerr=stds, capsize=5, color=colors[:len(models)], alpha=0.7)
    ax1.set_ylabel('Inference Time (ms)', fontsize=12)
    ax1.set_title('Mean Inference Time Comparison', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.2f}ms',
                ha='center', va='bottom', fontsize=10)
    
    # Box plot for distribution
    data_to_plot = [times for times in timings.values() if len(times) > 0]
    bp = ax2.boxplot(data_to_plot, labels=models, patch_artist=True)
    
    for patch, color in zip(bp['boxes'], colors[:len(models)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_ylabel('Inference Time (ms)', fontsize=12)
    ax2.set_title('Inference Time Distribution', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_dir / 'inference_time_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {out_dir / 'inference_time_comparison.png'}")
    plt.close()


def plot_detection_counts(detections, out_dir):
    """Plot detection count statistics."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = []
    means = []
    
    for model, counts in detections.items():
        if len(counts) > 0:
            models.append(model.upper())
            means.append(np.mean(counts))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = ax.bar(models, means, color=colors[:len(models)], alpha=0.7)
    ax.set_ylabel('Average Detections per Image', fontsize=12)
    ax.set_title('Average Detection Count Comparison', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, mean in zip(bars, means):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mean:.1f}',
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(out_dir / 'detection_counts.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {out_dir / 'detection_counts.png'}")
    plt.close()


def plot_accuracy_metrics(metrics, out_dir):
    """Plot accuracy metrics if available."""
    if metrics is None:
        print("No accuracy metrics available (ground truth not provided)")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Extract model names and metrics
    models = list(metrics.keys())
    
    # Plot 1: mAP comparison
    if all('mAP' in metrics[m] for m in models):
        map_values = [metrics[m]['mAP'] for m in models]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        bars = axes[0, 0].bar([m.upper() for m in models], map_values, 
                              color=colors[:len(models)], alpha=0.7)
        axes[0, 0].set_ylabel('mAP', fontsize=12)
        axes[0, 0].set_title('Mean Average Precision (mAP)', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylim([0, 1])
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, map_values):
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                           f'{val:.3f}',
                           ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Precision comparison
    if all('precision' in metrics[m] for m in models):
        prec_values = [metrics[m]['precision'] for m in models]
        bars = axes[0, 1].bar([m.upper() for m in models], prec_values,
                              color=colors[:len(models)], alpha=0.7)
        axes[0, 1].set_ylabel('Precision', fontsize=12)
        axes[0, 1].set_title('Precision', fontsize=14, fontweight='bold')
        axes[0, 1].set_ylim([0, 1])
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, prec_values):
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                           f'{val:.3f}',
                           ha='center', va='bottom', fontsize=10)
    
    # Plot 3: Recall comparison
    if all('recall' in metrics[m] for m in models):
        rec_values = [metrics[m]['recall'] for m in models]
        bars = axes[1, 0].bar([m.upper() for m in models], rec_values,
                              color=colors[:len(models)], alpha=0.7)
        axes[1, 0].set_ylabel('Recall', fontsize=12)
        axes[1, 0].set_title('Recall', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, rec_values):
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                           f'{val:.3f}',
                           ha='center', va='bottom', fontsize=10)
    
    # Plot 4: F1 Score
    f1_values = []
    for m in models:
        if 'precision' in metrics[m] and 'recall' in metrics[m]:
            p = metrics[m]['precision']
            r = metrics[m]['recall']
            f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
            f1_values.append(f1)
    
    if f1_values:
        bars = axes[1, 1].bar([m.upper() for m in models], f1_values,
                              color=colors[:len(models)], alpha=0.7)
        axes[1, 1].set_ylabel('F1 Score', fontsize=12)
        axes[1, 1].set_title('F1 Score', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, f1_values):
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                           f'{val:.3f}',
                           ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(out_dir / 'accuracy_metrics.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {out_dir / 'accuracy_metrics.png'}")
    plt.close()


def plot_speed_accuracy_tradeoff(timings, metrics, out_dir):
    """Plot speed vs accuracy tradeoff."""
    if metrics is None:
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = []
    mean_times = []
    map_values = []
    
    for model in timings.keys():
        if len(timings[model]) > 0 and model in metrics and 'mAP' in metrics[model]:
            models.append(model.upper())
            mean_times.append(np.mean(timings[model]))
            map_values.append(metrics[model]['mAP'])
    
    if not models:
        return
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    for i, (model, time, map_val) in enumerate(zip(models, mean_times, map_values)):
        ax.scatter(time, map_val, s=300, c=colors[i], alpha=0.7, 
                  edgecolors='black', linewidth=2, label=model)
        ax.annotate(model, (time, map_val), 
                   textcoords="offset points", xytext=(0,10), 
                   ha='center', fontsize=11, fontweight='bold')
    
    ax.set_xlabel('Mean Inference Time (ms)', fontsize=12)
    ax.set_ylabel('mAP', fontsize=12)
    ax.set_title('Speed vs Accuracy Tradeoff', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(out_dir / 'speed_accuracy_tradeoff.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {out_dir / 'speed_accuracy_tradeoff.png'}")
    plt.close()


def generate_summary_table(timings, detections, metrics, out_dir):
    """Generate and save a summary statistics table."""
    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append("MODEL COMPARISON SUMMARY")
    summary_lines.append("=" * 80)
    summary_lines.append("")
    
    # Performance metrics
    summary_lines.append("INFERENCE SPEED (milliseconds):")
    summary_lines.append("-" * 80)
    summary_lines.append(f"{'Model':<15} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12} {'FPS':<10}")
    summary_lines.append("-" * 80)
    
    for model, times in timings.items():
        if len(times) > 0:
            mean_time = np.mean(times)
            std_time = np.std(times)
            min_time = np.min(times)
            max_time = np.max(times)
            fps = 1000.0 / mean_time if mean_time > 0 else 0
            
            summary_lines.append(
                f"{model.upper():<15} {mean_time:<12.2f} {std_time:<12.2f} "
                f"{min_time:<12.2f} {max_time:<12.2f} {fps:<10.1f}"
            )
    
    summary_lines.append("")
    summary_lines.append("DETECTION COUNTS:")
    summary_lines.append("-" * 80)
    summary_lines.append(f"{'Model':<15} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}")
    summary_lines.append("-" * 80)
    
    for model, counts in detections.items():
        if len(counts) > 0:
            summary_lines.append(
                f"{model.upper():<15} {np.mean(counts):<12.2f} {np.std(counts):<12.2f} "
                f"{np.min(counts):<12} {np.max(counts):<12}"
            )
    
    # Accuracy metrics if available
    if metrics:
        summary_lines.append("")
        summary_lines.append("ACCURACY METRICS:")
        summary_lines.append("-" * 80)
        summary_lines.append(f"{'Model':<15} {'mAP':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12}")
        summary_lines.append("-" * 80)
        
        for model, m in metrics.items():
            map_val = m.get('mAP', 0)
            prec = m.get('precision', 0)
            rec = m.get('recall', 0)
            f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
            
            summary_lines.append(
                f"{model.upper():<15} {map_val:<12.4f} {prec:<12.4f} "
                f"{rec:<12.4f} {f1:<12.4f}"
            )
    
    summary_lines.append("")
    summary_lines.append("=" * 80)
    
    # Print to console
    summary_text = "\n".join(summary_lines)
    print("\n" + summary_text)
    
    # Save to file
    with open(out_dir / 'summary.txt', 'w') as f:
        f.write(summary_text)
    
    print(f"\nSaved: {out_dir / 'summary.txt'}")


def main():
    parser = argparse.ArgumentParser(description='Analyze model comparison results')
    parser.add_argument('--results', default='compare_results', 
                       help='Directory containing comparison results')
    parser.add_argument('--out', default='analysis_output',
                       help='Output directory for analysis plots and summary')
    args = parser.parse_args()
    
    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    timings_path = results_dir / 'timings.csv'
    if not timings_path.exists():
        print(f"Error: {timings_path} not found. Run compare_models.py first.")
        return
    
    print(f"Loading timing data from {timings_path}...")
    timings, detections = load_timings(timings_path)
    
    # Load accuracy metrics if available
    metrics_path = results_dir / 'metrics.json'
    metrics = load_accuracy_metrics(metrics_path)
    
    # Generate plots
    print("\nGenerating visualizations...")
    plot_inference_time(timings, out_dir)
    plot_detection_counts(detections, out_dir)
    plot_accuracy_metrics(metrics, out_dir)
    plot_speed_accuracy_tradeoff(timings, metrics, out_dir)
    
    # Generate summary
    print("\nGenerating summary statistics...")
    generate_summary_table(timings, detections, metrics, out_dir)
    
    print(f"\n✓ Analysis complete! All outputs saved to: {out_dir}")
    print("\nGenerated files:")
    print(f"  - inference_time_comparison.png")
    print(f"  - detection_counts.png")
    if metrics:
        print(f"  - accuracy_metrics.png")
        print(f"  - speed_accuracy_tradeoff.png")
    print(f"  - summary.txt")


if __name__ == '__main__':
    main()
