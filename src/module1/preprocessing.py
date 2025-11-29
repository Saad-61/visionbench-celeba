"""
Module 1: Image Preprocessing and Transformations
==================================================
This module implements geometric and intensity-based transformations
for image analysis and preprocessing.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List
import matplotlib.pyplot as plt


class ImagePreprocessor:
    """
    Comprehensive image preprocessing pipeline for Module 1.
    Implements geometric and intensity transformations.
    """
    
    def __init__(self, image: np.ndarray):
        """
        Initialize preprocessor with an image.
        
        Args:
            image: Input image (BGR or grayscale)
        """
        self.original_image = image.copy()
        self.image = image.copy()
        self.is_color = len(image.shape) == 3
        
    def to_grayscale(self) -> np.ndarray:
        """Convert image to grayscale if needed."""
        if self.is_color:
            return cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        return self.image
    
    # ==================== Geometric Transformations ====================
    
    def rotate(self, angle: float, keep_size: bool = False) -> np.ndarray:
        """
        Rotate image by specified angle.
        
        Args:
            angle: Rotation angle in degrees (counter-clockwise)
            keep_size: If True, maintains original dimensions; else expands canvas
            
        Returns:
            Rotated image
        """
        h, w = self.image.shape[:2]
        center = (w // 2, h // 2)
        
        # Compute rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        if not keep_size:
            # Calculate new bounding dimensions
            cos = np.abs(M[0, 0])
            sin = np.abs(M[0, 1])
            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))
            
            # Adjust translation
            M[0, 2] += (new_w / 2) - center[0]
            M[1, 2] += (new_h / 2) - center[1]
            
            rotated = cv2.warpAffine(self.image, M, (new_w, new_h))
        else:
            rotated = cv2.warpAffine(self.image, M, (w, h))
        
        return rotated
    
    def scale(self, scale_x: float, scale_y: float, 
              interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """
        Scale image with specified factors.
        
        Args:
            scale_x: Horizontal scaling factor
            scale_y: Vertical scaling factor
            interpolation: Interpolation method (INTER_LINEAR, INTER_CUBIC, etc.)
            
        Returns:
            Scaled image
        """
        h, w = self.image.shape[:2]
        new_w = int(w * scale_x)
        new_h = int(h * scale_y)
        
        return cv2.resize(self.image, (new_w, new_h), interpolation=interpolation)
    
    def translate(self, tx: int, ty: int) -> np.ndarray:
        """
        Translate image by (tx, ty) pixels.
        
        Args:
            tx: Horizontal translation
            ty: Vertical translation
            
        Returns:
            Translated image
        """
        h, w = self.image.shape[:2]
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        return cv2.warpAffine(self.image, M, (w, h))
    
    def shear(self, shear_x: float = 0.0, shear_y: float = 0.0) -> np.ndarray:
        """
        Apply shear transformation.
        
        Args:
            shear_x: Horizontal shear factor
            shear_y: Vertical shear factor
            
        Returns:
            Sheared image
        """
        h, w = self.image.shape[:2]
        M = np.float32([[1, shear_x, 0], [shear_y, 1, 0]])
        return cv2.warpAffine(self.image, M, (w, h))
    
    # ==================== Intensity Transformations ====================
    
    def histogram_equalization(self) -> np.ndarray:
        """
        Apply histogram equalization for contrast enhancement.
        
        Returns:
            Equalized image
        """
        if self.is_color:
            # Convert to YCrCb and equalize Y channel
            ycrcb = cv2.cvtColor(self.image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        else:
            return cv2.equalizeHist(self.image)
    
    def clahe(self, clip_limit: float = 2.0, tile_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
        """
        Contrast Limited Adaptive Histogram Equalization (CLAHE).
        
        Args:
            clip_limit: Threshold for contrast limiting
            tile_size: Size of grid for histogram equalization
            
        Returns:
            CLAHE enhanced image
        """
        clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        
        if self.is_color:
            lab = cv2.cvtColor(self.image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            return clahe_obj.apply(self.image)
    
    def gamma_correction(self, gamma: float) -> np.ndarray:
        """
        Apply gamma correction for brightness adjustment.
        
        Args:
            gamma: Gamma value (< 1: brighter, > 1: darker)
            
        Returns:
            Gamma corrected image
        """
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                          for i in range(256)]).astype("uint8")
        return cv2.LUT(self.image, table)
    
    def normalize_intensity(self, new_min: int = 0, new_max: int = 255) -> np.ndarray:
        """
        Normalize intensity values to specified range.
        
        Args:
            new_min: New minimum value
            new_max: New maximum value
            
        Returns:
            Normalized image
        """
        return cv2.normalize(self.image, None, new_min, new_max, cv2.NORM_MINMAX)
    
    def log_transform(self, c: float = 1.0) -> np.ndarray:
        """
        Apply logarithmic transformation: s = c * log(1 + r).
        
        Args:
            c: Scaling constant
            
        Returns:
            Log transformed image
        """
        img_float = self.image.astype(np.float32)
        log_img = c * np.log1p(img_float)
        return np.uint8(cv2.normalize(log_img, None, 0, 255, cv2.NORM_MINMAX))
    
    # ==================== Utility Methods ====================
    
    def get_histogram(self, channel: Optional[int] = None) -> np.ndarray:
        """
        Compute image histogram.
        
        Args:
            channel: Color channel (0, 1, 2) or None for grayscale
            
        Returns:
            Histogram array
        """
        if channel is not None and self.is_color:
            return cv2.calcHist([self.image], [channel], None, [256], [0, 256])
        else:
            gray = self.to_grayscale()
            return cv2.calcHist([gray], [0], None, [256], [0, 256])
    
    def visualize_transformations(self, transformations: List[Tuple[str, np.ndarray]],
                                  figsize: Tuple[int, int] = (15, 10)):
        """
        Visualize multiple transformations in a grid.
        
        Args:
            transformations: List of (name, image) tuples
            figsize: Figure size
        """
        n = len(transformations) + 1
        cols = 3
        rows = (n + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten() if n > 1 else [axes]
        
        # Show original
        self._show_image(axes[0], self.original_image, "Original")
        
        # Show transformations
        for idx, (name, img) in enumerate(transformations, 1):
            self._show_image(axes[idx], img, name)
        
        # Hide unused subplots
        for idx in range(n, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def _show_image(self, ax, img: np.ndarray, title: str):
        """Helper to display image on axis."""
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap='gray')
        ax.set_title(title)
        ax.axis('off')
