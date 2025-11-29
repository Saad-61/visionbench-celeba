"""
Module 1: Filtering and Edge Detection
========================================
Mathematical implementations of various filters and edge extraction methods.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from scipy import signal, ndimage
import matplotlib.pyplot as plt


class ImageFilters:
    """
    Comprehensive filtering operations for image enhancement and analysis.
    Implements both spatial and frequency domain filters.
    """
    
    def __init__(self, image: np.ndarray):
        """
        Initialize filter operations.
        
        Args:
            image: Input image (grayscale or color)
        """
        self.image = image.copy()
        self.is_color = len(image.shape) == 3
    
    # ==================== Smoothing Filters ====================
    
    def gaussian_filter(self, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
        """
        Apply Gaussian filter for noise reduction.
        
        Mathematical formulation:
        G(x, y) = (1 / 2πσ²) * exp(-(x² + y²) / 2σ²)
        
        Args:
            kernel_size: Size of the Gaussian kernel (odd number)
            sigma: Standard deviation of Gaussian distribution
            
        Returns:
            Filtered image
        """
        return cv2.GaussianBlur(self.image, (kernel_size, kernel_size), sigma)
    
    def custom_gaussian_kernel(self, size: int = 5, sigma: float = 1.0) -> np.ndarray:
        """
        Generate custom Gaussian kernel from mathematical definition.
        
        Args:
            size: Kernel size
            sigma: Standard deviation
            
        Returns:
            Gaussian kernel
        """
        ax = np.arange(-size // 2 + 1., size // 2 + 1.)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2. * sigma**2))
        return kernel / np.sum(kernel)
    
    def mean_filter(self, kernel_size: int = 3) -> np.ndarray:
        """
        Apply mean (box) filter.
        
        Args:
            kernel_size: Size of the averaging kernel
            
        Returns:
            Filtered image
        """
        return cv2.blur(self.image, (kernel_size, kernel_size))
    
    def median_filter(self, kernel_size: int = 3) -> np.ndarray:
        """
        Apply median filter (effective against salt-and-pepper noise).
        
        Args:
            kernel_size: Size of the median kernel
            
        Returns:
            Filtered image
        """
        return cv2.medianBlur(self.image, kernel_size)
    
    def bilateral_filter(self, d: int = 9, sigma_color: float = 75, 
                        sigma_space: float = 75) -> np.ndarray:
        """
        Apply bilateral filter (edge-preserving smoothing).
        
        Combines spatial and intensity similarity:
        w(i,j,k,l) = exp(-((i-k)² + (j-l)²) / 2σ_d²) * exp(-(I(i,j) - I(k,l))² / 2σ_r²)
        
        Args:
            d: Diameter of pixel neighborhood
            sigma_color: Filter sigma in the color space
            sigma_space: Filter sigma in the coordinate space
            
        Returns:
            Filtered image
        """
        return cv2.bilateralFilter(self.image, d, sigma_color, sigma_space)
    
    def anisotropic_diffusion(self, iterations: int = 10, kappa: float = 50, 
                             gamma: float = 0.1) -> np.ndarray:
        """
        Perona-Malik anisotropic diffusion for edge-preserving smoothing.
        
        Args:
            iterations: Number of diffusion iterations
            kappa: Conduction coefficient
            gamma: Rate of diffusion (0 < gamma <= 0.25)
            
        Returns:
            Diffused image
        """
        img = self.image.astype(np.float32)
        
        for _ in range(iterations):
            # Compute gradients
            nabla_n = np.roll(img, 1, axis=0) - img  # North
            nabla_s = np.roll(img, -1, axis=0) - img  # South
            nabla_e = np.roll(img, -1, axis=1) - img  # East
            nabla_w = np.roll(img, 1, axis=1) - img  # West
            
            # Compute conduction coefficients
            c_n = np.exp(-(nabla_n / kappa) ** 2)
            c_s = np.exp(-(nabla_s / kappa) ** 2)
            c_e = np.exp(-(nabla_e / kappa) ** 2)
            c_w = np.exp(-(nabla_w / kappa) ** 2)
            
            # Update image
            img += gamma * (c_n * nabla_n + c_s * nabla_s + 
                           c_e * nabla_e + c_w * nabla_w)
        
        return np.clip(img, 0, 255).astype(np.uint8)
    
    # ==================== Sharpening Filters ====================
    
    def laplacian_sharpening(self) -> np.ndarray:
        """
        Apply Laplacian operator for sharpening.
        
        ∇²f = ∂²f/∂x² + ∂²f/∂y²
        
        Returns:
            Sharpened image
        """
        laplacian = cv2.Laplacian(self.image, cv2.CV_64F)
        sharpened = self.image - laplacian
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    
    def unsharp_masking(self, sigma: float = 1.0, amount: float = 1.5, 
                       threshold: int = 0) -> np.ndarray:
        """
        Unsharp masking for image sharpening.
        
        Sharpened = Original + Amount * (Original - Blurred)
        
        Args:
            sigma: Gaussian blur sigma
            amount: Strength of sharpening
            threshold: Minimum brightness change required
            
        Returns:
            Sharpened image
        """
        blurred = cv2.GaussianBlur(self.image, (0, 0), sigma)
        sharpened = cv2.addWeighted(self.image, 1 + amount, blurred, -amount, 0)
        
        if threshold > 0:
            low_contrast_mask = np.abs(self.image - blurred) < threshold
            sharpened = np.where(low_contrast_mask, self.image, sharpened)
        
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    
    # ==================== Edge Detection ====================
    
    def sobel_edges(self, ksize: int = 3, combine: bool = True) -> Tuple[np.ndarray, ...]:
        """
        Sobel edge detection (gradient-based).
        
        Gx = [-1 0 1; -2 0 2; -1 0 1]
        Gy = [-1 -2 -1; 0 0 0; 1 2 1]
        Magnitude = sqrt(Gx² + Gy²)
        
        Args:
            ksize: Kernel size (1, 3, 5, 7)
            combine: If True, return magnitude; else return (Gx, Gy, magnitude, direction)
            
        Returns:
            Edge map(s)
        """
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY) if self.is_color else self.image
        
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        magnitude = np.uint8(np.clip(magnitude, 0, 255))
        
        if combine:
            return magnitude
        else:
            direction = np.arctan2(grad_y, grad_x)
            return grad_x, grad_y, magnitude, direction
    
    def prewitt_edges(self) -> np.ndarray:
        """
        Prewitt edge detection.
        
        Returns:
            Edge magnitude map
        """
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY) if self.is_color else self.image
        
        kernel_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        kernel_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
        
        grad_x = signal.convolve2d(gray, kernel_x, mode='same', boundary='symm')
        grad_y = signal.convolve2d(gray, kernel_y, mode='same', boundary='symm')
        
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return np.uint8(np.clip(magnitude, 0, 255))
    
    def canny_edges(self, low_threshold: int = 50, high_threshold: int = 150,
                    aperture_size: int = 3, l2_gradient: bool = True) -> np.ndarray:
        """
        Canny edge detection (multi-stage algorithm).
        
        Steps:
        1. Gaussian smoothing
        2. Gradient calculation
        3. Non-maximum suppression
        4. Double threshold
        5. Edge tracking by hysteresis
        
        Args:
            low_threshold: Lower threshold for hysteresis
            high_threshold: Upper threshold for hysteresis
            aperture_size: Sobel kernel size
            l2_gradient: Use L2 norm for gradient magnitude
            
        Returns:
            Binary edge map
        """
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY) if self.is_color else self.image
        return cv2.Canny(gray, low_threshold, high_threshold, 
                        apertureSize=aperture_size, L2gradient=l2_gradient)
    
    def laplacian_edges(self, ksize: int = 3) -> np.ndarray:
        """
        Laplacian edge detection (second derivative).
        
        Args:
            ksize: Kernel size
            
        Returns:
            Edge map
        """
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY) if self.is_color else self.image
        laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
        return np.uint8(np.absolute(laplacian))
    
    def laplacian_of_gaussian(self, sigma: float = 1.0) -> np.ndarray:
        """
        Laplacian of Gaussian (LoG) edge detection.
        
        Combines Gaussian smoothing with Laplacian:
        LoG = ∇²(G * I)
        
        Args:
            sigma: Gaussian standard deviation
            
        Returns:
            Edge map
        """
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY) if self.is_color else self.image
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
        log = cv2.Laplacian(blurred, cv2.CV_64F)
        return np.uint8(np.absolute(log))
    
    # ==================== Frequency Domain Filtering ====================
    
    def ideal_lowpass_filter(self, cutoff: int = 30) -> np.ndarray:
        """
        Ideal low-pass filter in frequency domain.
        
        Args:
            cutoff: Cutoff frequency
            
        Returns:
            Filtered image
        """
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY) if self.is_color else self.image
        
        # FFT
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        
        # Create mask
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        mask = np.zeros((rows, cols), np.uint8)
        mask[crow-cutoff:crow+cutoff, ccol-cutoff:ccol+cutoff] = 1
        
        # Apply mask and inverse FFT
        f_shift_filtered = f_shift * mask
        f_inverse_shift = np.fft.ifftshift(f_shift_filtered)
        img_back = np.fft.ifft2(f_inverse_shift)
        img_back = np.abs(img_back)
        
        return np.uint8(np.clip(img_back, 0, 255))
    
    def visualize_filters(self, filter_results: list, figsize: Tuple[int, int] = (15, 10)):
        """
        Visualize multiple filter results.
        
        Args:
            filter_results: List of (name, filtered_image) tuples
            figsize: Figure size
        """
        n = len(filter_results) + 1
        cols = 3
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten()
        
        # Original image
        if self.is_color:
            axes[0].imshow(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
        else:
            axes[0].imshow(self.image, cmap='gray')
        axes[0].set_title('Original')
        axes[0].axis('off')
        
        # Filtered images
        for idx, (name, img) in enumerate(filter_results, 1):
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
