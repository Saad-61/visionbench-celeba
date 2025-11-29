"""
Module 1: Noise Modeling and Image Restoration
===============================================
Simulates various types of noise and implements restoration techniques.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import matplotlib.pyplot as plt
from scipy.ndimage import convolve


class NoiseModeling:
    """
    Noise simulation and restoration methods for studying image degradation.
    """
    
    def __init__(self, image: np.ndarray):
        """
        Initialize noise modeling.
        
        Args:
            image: Clean input image
        """
        self.clean_image = image.copy()
        self.image = image.copy()
        self.is_color = len(image.shape) == 3
    
    # ==================== Noise Addition ====================
    
    def add_gaussian_noise(self, mean: float = 0, sigma: float = 25) -> np.ndarray:
        """
        Add Gaussian (normal) noise to image.
        
        Model: g(x,y) = f(x,y) + N(μ, σ²)
        
        Args:
            mean: Mean of Gaussian distribution
            sigma: Standard deviation
            
        Returns:
            Noisy image
        """
        noise = np.random.normal(mean, sigma, self.image.shape)
        noisy = self.image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def add_salt_pepper_noise(self, salt_prob: float = 0.01, 
                              pepper_prob: float = 0.01) -> np.ndarray:
        """
        Add salt-and-pepper (impulse) noise.
        
        Args:
            salt_prob: Probability of salt noise (white pixels)
            pepper_prob: Probability of pepper noise (black pixels)
            
        Returns:
            Noisy image
        """
        noisy = self.image.copy()
        
        # Salt noise
        salt_mask = np.random.random(self.image.shape[:2]) < salt_prob
        noisy[salt_mask] = 255
        
        # Pepper noise
        pepper_mask = np.random.random(self.image.shape[:2]) < pepper_prob
        noisy[pepper_mask] = 0
        
        return noisy
    
    def add_speckle_noise(self, mean: float = 0, variance: float = 0.01) -> np.ndarray:
        """
        Add speckle (multiplicative) noise.
        
        Model: g(x,y) = f(x,y) + f(x,y) * n(x,y)
        where n ~ N(μ, σ²)
        
        Args:
            mean: Mean of noise
            variance: Variance of noise
            
        Returns:
            Noisy image
        """
        noise = np.random.normal(mean, variance**0.5, self.image.shape)
        noisy = self.image.astype(np.float32) + self.image.astype(np.float32) * noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def add_poisson_noise(self) -> np.ndarray:
        """
        Add Poisson noise (photon counting noise).
        
        Common in low-light conditions.
        
        Returns:
            Noisy image
        """
        vals = len(np.unique(self.image))
        vals = 2 ** np.ceil(np.log2(vals))
        noisy = np.random.poisson(self.image * vals) / float(vals)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def add_uniform_noise(self, low: float = -50, high: float = 50) -> np.ndarray:
        """
        Add uniform noise.
        
        Args:
            low: Lower bound
            high: Upper bound
            
        Returns:
            Noisy image
        """
        noise = np.random.uniform(low, high, self.image.shape)
        noisy = self.image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)
    
    def add_motion_blur(self, kernel_size: int = 15, angle: float = 45) -> np.ndarray:
        """
        Simulate motion blur.
        
        Args:
            kernel_size: Size of motion kernel
            angle: Direction of motion in degrees
            
        Returns:
            Blurred image
        """
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
        kernel = kernel / kernel_size
        
        # Rotate kernel
        center = (kernel_size // 2, kernel_size // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        
        return cv2.filter2D(self.image, -1, kernel)
    
    # ==================== Restoration Techniques ====================
    
    def mean_filter_restoration(self, kernel_size: int = 3) -> np.ndarray:
        """
        Mean filter for noise reduction.
        
        Args:
            kernel_size: Filter size
            
        Returns:
            Restored image
        """
        return cv2.blur(self.image, (kernel_size, kernel_size))
    
    def median_filter_restoration(self, kernel_size: int = 3) -> np.ndarray:
        """
        Median filter (effective for salt-and-pepper noise).
        
        Args:
            kernel_size: Filter size
            
        Returns:
            Restored image
        """
        return cv2.medianBlur(self.image, kernel_size)
    
    def gaussian_filter_restoration(self, kernel_size: int = 5, 
                                    sigma: float = 1.0) -> np.ndarray:
        """
        Gaussian filter for noise reduction.
        
        Args:
            kernel_size: Filter size
            sigma: Standard deviation
            
        Returns:
            Restored image
        """
        return cv2.GaussianBlur(self.image, (kernel_size, kernel_size), sigma)
    
    def bilateral_filter_restoration(self, d: int = 9, sigma_color: float = 75,
                                     sigma_space: float = 75) -> np.ndarray:
        """
        Bilateral filter (edge-preserving denoising).
        
        Args:
            d: Diameter of pixel neighborhood
            sigma_color: Filter sigma in color space
            sigma_space: Filter sigma in coordinate space
            
        Returns:
            Restored image
        """
        return cv2.bilateralFilter(self.image, d, sigma_color, sigma_space)
    
    def non_local_means_restoration(self, h: float = 10, template_size: int = 7,
                                    search_size: int = 21) -> np.ndarray:
        """
        Non-Local Means denoising.
        
        Exploits self-similarity in natural images.
        
        Args:
            h: Filter strength
            template_size: Size of template patch
            search_size: Size of search area
            
        Returns:
            Restored image
        """
        if self.is_color:
            return cv2.fastNlMeansDenoisingColored(self.image, None, h, h,
                                                    template_size, search_size)
        else:
            return cv2.fastNlMeansDenoising(self.image, None, h,
                                           template_size, search_size)
    
    def wiener_filter_restoration(self, noise_variance: float = 0.01) -> np.ndarray:
        """
        Simplified Wiener filter implementation.
        
        Optimal MSE linear filter for additive noise.
        
        Args:
            noise_variance: Estimated noise variance
            
        Returns:
            Restored image
        """
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY) if self.is_color else self.image
        
        # Estimate local mean and variance
        local_mean = cv2.blur(gray.astype(np.float32), (5, 5))
        local_sq_mean = cv2.blur(gray.astype(np.float32)**2, (5, 5))
        local_var = local_sq_mean - local_mean**2
        
        # Wiener filter
        result = local_mean + np.maximum(0, local_var - noise_variance) / \
                 np.maximum(local_var, noise_variance) * (gray - local_mean)
        
        return np.clip(result, 0, 255).astype(np.uint8)
    
    def morphological_restoration(self, kernel_size: int = 3,
                                  operation: str = 'opening') -> np.ndarray:
        """
        Morphological operations for noise removal.
        
        Args:
            kernel_size: Structuring element size
            operation: 'opening', 'closing', or 'morphological_gradient'
            
        Returns:
            Restored image
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (kernel_size, kernel_size))
        
        if operation == 'opening':
            return cv2.morphologyEx(self.image, cv2.MORPH_OPEN, kernel)
        elif operation == 'closing':
            return cv2.morphologyEx(self.image, cv2.MORPH_CLOSE, kernel)
        elif operation == 'morphological_gradient':
            return cv2.morphologyEx(self.image, cv2.MORPH_GRADIENT, kernel)
        else:
            raise ValueError(f"Unknown operation: {operation}")
    
    # ==================== Comparative Analysis ====================
    
    def compare_restoration_methods(self, noisy_image: np.ndarray,
                                    methods: list = None) -> dict:
        """
        Compare multiple restoration methods.
        
        Args:
            noisy_image: Noisy input image
            methods: List of method names to compare
            
        Returns:
            Dictionary of restored images
        """
        if methods is None:
            methods = ['mean', 'median', 'gaussian', 'bilateral', 'nlm']
        
        results = {}
        self.image = noisy_image.copy()
        
        for method in methods:
            if method == 'mean':
                results[method] = self.mean_filter_restoration()
            elif method == 'median':
                results[method] = self.median_filter_restoration()
            elif method == 'gaussian':
                results[method] = self.gaussian_filter_restoration()
            elif method == 'bilateral':
                results[method] = self.bilateral_filter_restoration()
            elif method == 'nlm':
                results[method] = self.non_local_means_restoration()
            elif method == 'wiener':
                results[method] = self.wiener_filter_restoration()
        
        return results
    
    def visualize_noise_effects(self, noise_types: list, figsize: Tuple[int, int] = (15, 10)):
        """
        Visualize different noise types.
        
        Args:
            noise_types: List of (name, noisy_image) tuples
            figsize: Figure size
        """
        n = len(noise_types) + 1
        cols = 3
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten()
        
        # Clean image
        if self.is_color:
            axes[0].imshow(cv2.cvtColor(self.clean_image, cv2.COLOR_BGR2RGB))
        else:
            axes[0].imshow(self.clean_image, cmap='gray')
        axes[0].set_title('Clean Image')
        axes[0].axis('off')
        
        # Noisy images
        for idx, (name, img) in enumerate(noise_types, 1):
            if len(img.shape) == 3:
                axes[idx].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(name)
            axes[idx].axis('off')
        
        # Hide unused subplots
        for idx in range(n, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.show()
