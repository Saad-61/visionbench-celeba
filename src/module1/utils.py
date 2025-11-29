"""
Utility Functions for Module 1 Experiments
===========================================
Helper functions for visualization and batch processing.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import seaborn as sns
from pathlib import Path


def visualize_image_grid(images: List[np.ndarray], titles: Optional[List[str]] = None,
                        rows: Optional[int] = None, cols: Optional[int] = None,
                        figsize: Tuple[int, int] = (15, 10), cmap: str = None,
                        save_path: Optional[str] = None):
    """
    Display multiple images in a grid layout.
    
    Args:
        images: List of images to display
        titles: Optional list of titles for each image
        rows: Number of rows (auto-calculated if None)
        cols: Number of columns (auto-calculated if None)
        figsize: Figure size
        cmap: Colormap (None for color, 'gray' for grayscale)
        save_path: Optional path to save the figure
    """
    n_images = len(images)
    
    if rows is None and cols is None:
        cols = min(4, n_images)
        rows = (n_images + cols - 1) // cols
    elif rows is None:
        rows = (n_images + cols - 1) // cols
    elif cols is None:
        cols = (n_images + rows - 1) // rows
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    if n_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    for idx, img in enumerate(images):
        if idx >= len(axes):
            break
        
        # Handle color conversion
        if len(img.shape) == 3 and img.shape[2] == 3:
            # Assume BGR, convert to RGB for display
            display_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[idx].imshow(display_img)
        else:
            # Grayscale
            axes[idx].imshow(img, cmap=cmap or 'gray')
        
        if titles and idx < len(titles):
            axes[idx].set_title(titles[idx], fontsize=10)
        
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(n_images, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    plt.show()


def plot_histogram_comparison(images: List[np.ndarray], titles: List[str],
                              figsize: Tuple[int, int] = (15, 5),
                              save_path: Optional[str] = None):
    """
    Plot histograms for multiple images side by side.
    
    Args:
        images: List of images
        titles: List of titles
        figsize: Figure size
        save_path: Optional save path
    """
    n_images = len(images)
    fig, axes = plt.subplots(1, n_images, figsize=figsize)
    
    if n_images == 1:
        axes = [axes]
    
    for idx, (img, title) in enumerate(zip(images, titles)):
        ax = axes[idx]
        
        if len(img.shape) == 3:
            # Color image - plot RGB channels
            colors = ('r', 'g', 'b')
            for i, color in enumerate(colors):
                hist = cv2.calcHist([img], [i], None, [256], [0, 256])
                ax.plot(hist, color=color, alpha=0.7, label=color.upper())
            ax.legend()
        else:
            # Grayscale
            hist = cv2.calcHist([img], [0], None, [256], [0, 256])
            ax.plot(hist, color='black')
        
        ax.set_title(title)
        ax.set_xlabel('Pixel Value')
        ax.set_ylabel('Frequency')
        ax.set_xlim([0, 256])
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def compare_preprocessing_pipelines(original: np.ndarray, processed_images: dict,
                                   metrics_dict: dict, figsize: Tuple[int, int] = (18, 10),
                                   save_path: Optional[str] = None):
    """
    Comprehensive comparison of preprocessing pipelines.
    
    Args:
        original: Original image
        processed_images: Dict of {method_name: processed_image}
        metrics_dict: Dict of {method_name: metrics_dict}
        figsize: Figure size
        save_path: Optional save path
    """
    n_methods = len(processed_images)
    
    # Create figure with image grid and metrics
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, n_methods + 1, height_ratios=[3, 1])
    
    # Plot original
    ax = fig.add_subplot(gs[0, 0])
    if len(original.shape) == 3:
        ax.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(original, cmap='gray')
    ax.set_title('Original', fontweight='bold')
    ax.axis('off')
    
    # Plot processed images
    for idx, (method, img) in enumerate(processed_images.items(), 1):
        ax = fig.add_subplot(gs[0, idx])
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap='gray')
        ax.set_title(method, fontweight='bold')
        ax.axis('off')
    
    # Plot metrics comparison
    key_metrics = ['PSNR', 'SSIM', 'MSE', 'EPI']
    
    for metric_idx, metric in enumerate(key_metrics):
        if metric_idx >= n_methods + 1:
            break
        
        ax = fig.add_subplot(gs[1, metric_idx])
        methods = list(metrics_dict.keys())
        values = [metrics_dict[m].get(metric, 0) for m in methods]
        
        bars = ax.bar(range(len(methods)), values, color=sns.color_palette('husl', len(methods)))
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=8)
        ax.set_title(metric, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.2f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def visualize_edge_detection_comparison(original: np.ndarray, edge_maps: dict,
                                       figsize: Tuple[int, int] = (15, 8),
                                       save_path: Optional[str] = None):
    """
    Visualize comparison of different edge detection methods.
    
    Args:
        original: Original image
        edge_maps: Dict of {method_name: edge_image}
        figsize: Figure size
        save_path: Optional save path
    """
    n_methods = len(edge_maps)
    cols = min(4, n_methods + 1)
    rows = ((n_methods + 1) + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    # Original
    if len(original.shape) == 3:
        axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    else:
        axes[0].imshow(original, cmap='gray')
    axes[0].set_title('Original', fontweight='bold')
    axes[0].axis('off')
    
    # Edge maps
    for idx, (method, edge_img) in enumerate(edge_maps.items(), 1):
        axes[idx].imshow(edge_img, cmap='gray')
        axes[idx].set_title(method, fontweight='bold')
        axes[idx].axis('off')
    
    # Hide unused
    for idx in range(n_methods + 1, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def visualize_noise_restoration(clean: np.ndarray, noisy: np.ndarray,
                               restored_images: dict, metrics_dict: dict,
                               figsize: Tuple[int, int] = (18, 8),
                               save_path: Optional[str] = None):
    """
    Visualize noise addition and restoration results with metrics.
    
    Args:
        clean: Clean original image
        noisy: Noisy image
        restored_images: Dict of {method_name: restored_image}
        metrics_dict: Dict of {method_name: metrics}
        figsize: Figure size
        save_path: Optional save path
    """
    n_restored = len(restored_images)
    
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, n_restored + 2, height_ratios=[3, 1])
    
    # Clean image
    ax = fig.add_subplot(gs[0, 0])
    if len(clean.shape) == 3:
        ax.imshow(cv2.cvtColor(clean, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(clean, cmap='gray')
    ax.set_title('Clean', fontweight='bold', color='green')
    ax.axis('off')
    
    # Noisy image
    ax = fig.add_subplot(gs[0, 1])
    if len(noisy.shape) == 3:
        ax.imshow(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(noisy, cmap='gray')
    ax.set_title('Noisy', fontweight='bold', color='red')
    ax.axis('off')
    
    # Restored images
    for idx, (method, img) in enumerate(restored_images.items(), 2):
        ax = fig.add_subplot(gs[0, idx])
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap='gray')
        ax.set_title(method, fontweight='bold')
        ax.axis('off')
    
    # Metrics comparison
    key_metrics = ['PSNR', 'SSIM']
    
    for metric_idx, metric in enumerate(key_metrics):
        ax = fig.add_subplot(gs[1, metric_idx])
        methods = list(metrics_dict.keys())
        values = [metrics_dict[m].get(metric, 0) for m in methods]
        
        colors = sns.color_palette('RdYlGn', len(methods))
        bars = ax.bar(range(len(methods)), values, color=colors)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=8)
        ax.set_title(metric, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.2f}', ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def save_results(images_dict: dict, output_dir: str, prefix: str = "result"):
    """
    Save multiple images to disk.
    
    Args:
        images_dict: Dict of {name: image}
        output_dir: Output directory
        prefix: Filename prefix
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for name, img in images_dict.items():
        filename = f"{prefix}_{name}.jpg"
        filepath = output_path / filename
        cv2.imwrite(str(filepath), img)
        print(f"Saved: {filepath}")
    
    print(f"\nAll results saved to: {output_dir}")


def create_comparison_report(original: np.ndarray, pipelines: dict,
                            metrics: dict, output_path: str):
    """
    Create a comprehensive comparison report with images and metrics.
    
    Args:
        original: Original image
        pipelines: Dict of {pipeline_name: processed_image}
        metrics: Dict of {pipeline_name: metrics_dict}
        output_path: Path to save report
    """
    import json
    from datetime import datetime
    
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save images
    for name, img in pipelines.items():
        cv2.imwrite(str(output_dir / f"{name}.jpg"), img)
    
    cv2.imwrite(str(output_dir / "original.jpg"), original)
    
    # Save metrics as JSON
    metrics_file = output_dir / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Create summary text
    summary = []
    summary.append("="*70)
    summary.append("PREPROCESSING PIPELINE COMPARISON REPORT")
    summary.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary.append("="*70)
    summary.append("")
    
    for pipeline, metric_dict in metrics.items():
        summary.append(f"\n{pipeline.upper()}:")
        summary.append("-" * 50)
        for metric, value in metric_dict.items():
            summary.append(f"  {metric:.<30} {value:.4f}")
    
    summary_file = output_dir / "summary.txt"
    with open(summary_file, 'w') as f:
        f.write('\n'.join(summary))
    
    print(f"Report saved to: {output_dir}")
    print(f"  - Images: {len(pipelines) + 1} files")
    print(f"  - Metrics: {metrics_file}")
    print(f"  - Summary: {summary_file}")
