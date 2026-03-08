"""Plot performance comparison between SqueezeDet and YOLO models.

This script analyzes the timing results and creates visualizations showing:
1. Bar chart comparing average inference times
2. Line plot showing per-image inference times
3. Histogram of speedup factors (where SqueezeDet is faster)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

def load_timings(csv_path):
    """Load timing data from CSV."""
    df = pd.read_csv(csv_path)
    return df

def plot_performance_comparison(df, output_dir):
    """Create comprehensive performance comparison plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert time_ms to float
    df['time_ms'] = df['time_ms'].astype(float)
    
    # Get unique models
    models = df['model'].unique()
    print(f"Models found: {models}")
    
    # 1. Average inference time comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Average inference time per model
    avg_times = df.groupby('model')['time_ms'].mean().sort_values()
    ax1 = axes[0, 0]
    colors = ['#2ecc71' if 'squeeze' in m else '#e74c3c' for m in avg_times.index]
    avg_times.plot(kind='bar', ax=ax1, color=colors)
    ax1.set_title('Average Inference Time per Model', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Time (ms)', fontsize=12)
    ax1.set_xlabel('Model', fontsize=12)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(avg_times):
        ax1.text(i, v + 1, f'{v:.2f}ms', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Per-image comparison (line plot)
    ax2 = axes[0, 1]
    pivot_df = df.pivot(index='image', columns='model', values='time_ms')
    
    for model in pivot_df.columns:
        color = '#2ecc71' if 'squeeze' in model else '#e74c3c' if 'yolov8' in model else '#3498db'
        ax2.plot(pivot_df.index, pivot_df[model], label=model, marker='o', 
                markersize=3, linewidth=1.5, alpha=0.7, color=color)
    
    ax2.set_title('Inference Time per Image', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Time (ms)', fontsize=12)
    ax2.set_xlabel('Image Index', fontsize=12)
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    # Show fewer x-axis labels
    ax2.set_xticks(range(0, len(pivot_df), max(1, len(pivot_df)//10)))
    
    # Plot 3: Speedup comparison (SqueezeDet vs others)
    ax3 = axes[1, 0]
    if 'squeezedet' in models:
        squeeze_times = df[df['model'] == 'squeezedet'].set_index('image')['time_ms']
        
        speedups = []
        labels = []
        
        for model in models:
            if model != 'squeezedet':
                model_times = df[df['model'] == model].set_index('image')['time_ms']
                # Align indices
                common_idx = squeeze_times.index.intersection(model_times.index)
                speedup = model_times[common_idx] / squeeze_times[common_idx]
                speedups.extend(speedup.values)
                labels.extend([f'SqueezeDet vs {model}'] * len(speedup))
        
        if speedups:
            speedup_df = pd.DataFrame({'Speedup': speedups, 'Comparison': labels})
            sns.boxplot(data=speedup_df, x='Comparison', y='Speedup', ax=ax3)
            ax3.axhline(y=1.0, color='red', linestyle='--', label='Equal speed', linewidth=2)
            ax3.set_title('Speedup Factor Distribution\n(SqueezeDet vs YOLO models)', 
                         fontsize=14, fontweight='bold')
            ax3.set_ylabel('Speedup Factor (x times)', fontsize=12)
            ax3.set_xlabel('', fontsize=12)
            ax3.tick_params(axis='x', rotation=45)
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    # Plot 4: Cases where SqueezeDet is faster
    ax4 = axes[1, 1]
    if 'squeezedet' in models:
        faster_counts = []
        model_names = []
        
        for model in models:
            if model != 'squeezedet':
                model_times = df[df['model'] == model].set_index('image')['time_ms']
                common_idx = squeeze_times.index.intersection(model_times.index)
                
                faster = (squeeze_times[common_idx] < model_times[common_idx]).sum()
                total = len(common_idx)
                faster_pct = (faster / total * 100) if total > 0 else 0
                
                faster_counts.append(faster_pct)
                model_names.append(model)
        
        if faster_counts:
            bars = ax4.bar(model_names, faster_counts, color=['#e74c3c', '#3498db', '#9b59b6'])
            ax4.set_title('Cases Where SqueezeDet is Faster', fontsize=14, fontweight='bold')
            ax4.set_ylabel('Percentage (%)', fontsize=12)
            ax4.set_xlabel('Model', fontsize=12)
            ax4.set_ylim([0, 100])
            ax4.tick_params(axis='x', rotation=45)
            ax4.grid(True, alpha=0.3, axis='y')
            
            # Add percentage labels on bars
            for bar, pct in zip(bars, faster_counts):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 2,
                        f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plot_path = output_dir / 'performance_comparison.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved comprehensive plot: {plot_path}")
    plt.close()
    
    # Create a focused plot showing only cases where SqueezeDet is faster
    if 'squeezedet' in models and 'yolov8' in models:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        yolo8_times = df[df['model'] == 'yolov8'].set_index('image')['time_ms']
        common_idx = squeeze_times.index.intersection(yolo8_times.index)
        
        # Filter only images where SqueezeDet is faster
        faster_mask = squeeze_times[common_idx] < yolo8_times[common_idx]
        faster_images = common_idx[faster_mask]
        
        if len(faster_images) > 0:
            x_pos = np.arange(len(faster_images))
            width = 0.35
            
            squeeze_vals = squeeze_times[faster_images].values
            yolo_vals = yolo8_times[faster_images].values
            
            ax.bar(x_pos - width/2, squeeze_vals, width, label='SqueezeDet', color='#2ecc71', alpha=0.8)
            ax.bar(x_pos + width/2, yolo_vals, width, label='YOLOv8', color='#e74c3c', alpha=0.8)
            
            ax.set_title(f'Images Where SqueezeDet is Faster than YOLOv8 ({len(faster_images)} images)', 
                        fontsize=16, fontweight='bold')
            ax.set_ylabel('Inference Time (ms)', fontsize=12)
            ax.set_xlabel('Image', fontsize=12)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(faster_images, rotation=90, fontsize=8)
            ax.legend(fontsize=12)
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plot_path = output_dir / 'squeezedet_faster_cases.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"Saved SqueezeDet faster cases plot: {plot_path}")
            plt.close()
    
    # Print statistics
    print("\n" + "="*60)
    print("PERFORMANCE STATISTICS")
    print("="*60)
    
    for model in models:
        model_df = df[df['model'] == model]
        print(f"\n{model.upper()}:")
        print(f"  Average time: {model_df['time_ms'].mean():.2f} ms")
        print(f"  Median time:  {model_df['time_ms'].median():.2f} ms")
        print(f"  Min time:     {model_df['time_ms'].min():.2f} ms")
        print(f"  Max time:     {model_df['time_ms'].max():.2f} ms")
        print(f"  Std dev:      {model_df['time_ms'].std():.2f} ms")
    
    if 'squeezedet' in models:
        print("\n" + "-"*60)
        print("SPEEDUP ANALYSIS (SqueezeDet as baseline)")
        print("-"*60)
        
        squeeze_times = df[df['model'] == 'squeezedet'].set_index('image')['time_ms']
        
        for model in models:
            if model != 'squeezedet':
                model_times = df[df['model'] == model].set_index('image')['time_ms']
                common_idx = squeeze_times.index.intersection(model_times.index)
                
                if len(common_idx) > 0:
                    speedup = model_times[common_idx] / squeeze_times[common_idx]
                    faster_count = (squeeze_times[common_idx] < model_times[common_idx]).sum()
                    
                    print(f"\nSqueezeDet vs {model}:")
                    print(f"  Average speedup: {speedup.mean():.2f}x")
                    print(f"  SqueezeDet faster in: {faster_count}/{len(common_idx)} cases ({faster_count/len(common_idx)*100:.1f}%)")
                    print(f"  Best speedup: {speedup.max():.2f}x")
                    print(f"  Worst speedup: {speedup.min():.2f}x")

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Plot model performance comparison')
    parser.add_argument('--timings', required=False, 
                       default='compare_results/timings.csv',
                       help='Path to timings CSV file')
    parser.add_argument('--output', required=False,
                       default='performance_plots',
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    timings_path = Path(args.timings)
    if not timings_path.exists():
        print(f"Error: Timings file not found: {timings_path}")
        exit(1)
    
    df = load_timings(timings_path)
    plot_performance_comparison(df, args.output)
    
    print("\n✓ Performance analysis complete!")
