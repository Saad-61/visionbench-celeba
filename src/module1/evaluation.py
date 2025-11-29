"""
Module 1: Evaluation Metrics
=============================
Quantitative metrics for assessing image quality and preprocessing impact.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import matplotlib.pyplot as plt


class ImageQualityMetrics:
    """
    Comprehensive evaluation metrics for image quality assessment.
    """
    
    @staticmethod
    def mse(image1: np.ndarray, image2: np.ndarray) -> float:
        """
        Mean Squared Error (MSE).
        
        MSE = (1/N) Σ(I₁(i,j) - I₂(i,j))²
        
        Lower is better (0 = identical images).
        
        Args:
            image1: Reference image
            image2: Compared image
            
        Returns:
            MSE value
        """
        return np.mean((image1.astype(float) - image2.astype(float)) ** 2)
    
    @staticmethod
    def rmse(image1: np.ndarray, image2: np.ndarray) -> float:
        """
        Root Mean Squared Error (RMSE).
        
        RMSE = sqrt(MSE)
        
        Args:
            image1: Reference image
            image2: Compared image
            
        Returns:
            RMSE value
        """
        return np.sqrt(ImageQualityMetrics.mse(image1, image2))
    
    @staticmethod
    def psnr(image1: np.ndarray, image2: np.ndarray, max_pixel_value: float = 255.0) -> float:
        """
        Peak Signal-to-Noise Ratio (PSNR).
        
        PSNR = 10 * log₁₀(MAX² / MSE)
        
        Higher is better (typical range: 20-50 dB).
        
        Args:
            image1: Reference image
            image2: Compared image
            max_pixel_value: Maximum possible pixel value
            
        Returns:
            PSNR in dB
        """
        mse_value = ImageQualityMetrics.mse(image1, image2)
        if mse_value == 0:
            return float('inf')
        return 10 * np.log10((max_pixel_value ** 2) / mse_value)
    
    @staticmethod
    def ssim(image1: np.ndarray, image2: np.ndarray, multichannel: bool = None) -> float:
        """
        Structural Similarity Index (SSIM).
        
        SSIM considers luminance, contrast, and structure.
        
        Range: [-1, 1], where 1 = perfect similarity.
        
        Args:
            image1: Reference image
            image2: Compared image
            multichannel: Whether image is multichannel
            
        Returns:
            SSIM value
        """
        if multichannel is None:
            multichannel = len(image1.shape) == 3
        
        # For newer scikit-image versions
        try:
            return ssim(image1, image2, channel_axis=2 if multichannel else None, 
                       data_range=255)
        except TypeError:
            # Fallback for older versions
            return ssim(image1, image2, multichannel=multichannel, data_range=255)
    
    @staticmethod
    def mae(image1: np.ndarray, image2: np.ndarray) -> float:
        """
        Mean Absolute Error (MAE).
        
        MAE = (1/N) Σ|I₁(i,j) - I₂(i,j)|
        
        Args:
            image1: Reference image
            image2: Compared image
            
        Returns:
            MAE value
        """
        return np.mean(np.abs(image1.astype(float) - image2.astype(float)))
    
    @staticmethod
    def snr(image: np.ndarray, noise: np.ndarray) -> float:
        """
        Signal-to-Noise Ratio (SNR).
        
        SNR = 10 * log₁₀(P_signal / P_noise)
        
        Args:
            image: Original signal
            noise: Noise component
            
        Returns:
            SNR in dB
        """
        signal_power = np.mean(image.astype(float) ** 2)
        noise_power = np.mean(noise.astype(float) ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        return 10 * np.log10(signal_power / noise_power)
    
    @staticmethod
    def edge_preservation_index(original: np.ndarray, processed: np.ndarray) -> float:
        """
        Edge Preservation Index (EPI).
        
        Measures how well edges are preserved after processing.
        
        Args:
            original: Original image
            processed: Processed image
            
        Returns:
            EPI value (0-1, higher is better)
        """
        # Convert to grayscale if needed
        if len(original.shape) == 3:
            original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        
        # Compute edges
        edges_orig = cv2.Canny(original, 50, 150)
        edges_proc = cv2.Canny(processed, 50, 150)
        
        # Calculate overlap
        intersection = np.logical_and(edges_orig, edges_proc)
        union = np.logical_or(edges_orig, edges_proc)
        
        if np.sum(union) == 0:
            return 0.0
        
        return np.sum(intersection) / np.sum(union)
    
    @staticmethod
    def gradient_magnitude_similarity(image1: np.ndarray, image2: np.ndarray) -> float:
        """
        Gradient Magnitude Similarity (GMS).
        
        Compares gradient maps to assess edge/detail preservation.
        
        Args:
            image1: Reference image
            image2: Compared image
            
        Returns:
            GMS value (0-1, higher is better)
        """
        # Convert to grayscale if needed
        if len(image1.shape) == 3:
            image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
        if len(image2.shape) == 3:
            image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
        
        # Compute gradients
        gx1 = cv2.Sobel(image1, cv2.CV_64F, 1, 0, ksize=3)
        gy1 = cv2.Sobel(image1, cv2.CV_64F, 0, 1, ksize=3)
        mag1 = np.sqrt(gx1**2 + gy1**2)
        
        gx2 = cv2.Sobel(image2, cv2.CV_64F, 1, 0, ksize=3)
        gy2 = cv2.Sobel(image2, cv2.CV_64F, 0, 1, ksize=3)
        mag2 = np.sqrt(gx2**2 + gy2**2)
        
        # Compute similarity
        numerator = 2 * mag1 * mag2 + 1e-10
        denominator = mag1**2 + mag2**2 + 1e-10
        gms = numerator / denominator
        
        return np.mean(gms)
    
    @staticmethod
    def entropy(image: np.ndarray) -> float:
        """
        Calculate image entropy (information content).
        
        Higher entropy = more information/randomness.
        
        Args:
            image: Input image
            
        Returns:
            Entropy value
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate histogram
        hist, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])
        
        # Normalize to get probability distribution
        hist = hist / hist.sum()
        
        # Calculate entropy: -Σ(p * log2(p))
        hist = hist[hist > 0]  # Remove zero probabilities
        entropy = -np.sum(hist * np.log2(hist))
        
        return entropy
    
    @staticmethod
    def contrast(image: np.ndarray) -> float:
        """
        Calculate image contrast (standard deviation of intensity).
        
        Args:
            image: Input image
            
        Returns:
            Contrast value
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        return np.std(image)
    
    @staticmethod
    def sharpness(image: np.ndarray) -> float:
        """
        Calculate image sharpness using Laplacian variance.
        
        Higher values indicate sharper images.
        
        Args:
            image: Input image
            
        Returns:
            Sharpness value
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        return laplacian.var()
    
    @staticmethod
    def comprehensive_evaluation(reference: np.ndarray, 
                                 processed: np.ndarray) -> Dict[str, float]:
        """
        Compute all metrics at once.
        
        Args:
            reference: Reference/ground truth image
            processed: Processed/compared image
            
        Returns:
            Dictionary of metric names and values
        """
        metrics = {
            'MSE': ImageQualityMetrics.mse(reference, processed),
            'RMSE': ImageQualityMetrics.rmse(reference, processed),
            'PSNR': ImageQualityMetrics.psnr(reference, processed),
            'SSIM': ImageQualityMetrics.ssim(reference, processed),
            'MAE': ImageQualityMetrics.mae(reference, processed),
            'EPI': ImageQualityMetrics.edge_preservation_index(reference, processed),
            'GMS': ImageQualityMetrics.gradient_magnitude_similarity(reference, processed),
            'Entropy_Ref': ImageQualityMetrics.entropy(reference),
            'Entropy_Proc': ImageQualityMetrics.entropy(processed),
            'Contrast_Ref': ImageQualityMetrics.contrast(reference),
            'Contrast_Proc': ImageQualityMetrics.contrast(processed),
            'Sharpness_Ref': ImageQualityMetrics.sharpness(reference),
            'Sharpness_Proc': ImageQualityMetrics.sharpness(processed),
        }
        
        return metrics
    
    @staticmethod
    def plot_metrics_comparison(metrics_dict: Dict[str, Dict[str, float]], 
                               figsize: Tuple[int, int] = (12, 6)):
        """
        Visualize metrics comparison across different methods.
        
        Args:
            metrics_dict: Dictionary mapping method names to metric dictionaries
            figsize: Figure size
        """
        # Select key metrics for visualization
        key_metrics = ['PSNR', 'SSIM', 'MSE', 'EPI', 'GMS']
        
        methods = list(metrics_dict.keys())
        n_metrics = len(key_metrics)
        
        fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
        
        for idx, metric in enumerate(key_metrics):
            values = [metrics_dict[method].get(metric, 0) for method in methods]
            
            axes[idx].bar(methods, values)
            axes[idx].set_title(metric)
            axes[idx].set_ylabel('Value')
            axes[idx].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def print_metrics(metrics: Dict[str, float], title: str = "Image Quality Metrics"):
        """
        Pretty print metrics.
        
        Args:
            metrics: Dictionary of metrics
            title: Title for the output
        """
        print(f"\n{'='*50}")
        print(f"{title:^50}")
        print(f"{'='*50}")
        
        for metric, value in metrics.items():
            if 'PSNR' in metric or 'SNR' in metric:
                print(f"{metric:.<30} {value:.4f} dB")
            elif 'MSE' in metric or 'RMSE' in metric or 'MAE' in metric:
                print(f"{metric:.<30} {value:.4f}")
            else:
                print(f"{metric:.<30} {value:.4f}")
        
        print(f"{'='*50}\n")
