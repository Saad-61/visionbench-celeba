"""
Data Loader Utility for CelebA Dataset
========================================
Provides convenient functions to load and manage CelebA dataset for Module 1.
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import random
from tqdm import tqdm


class CelebALoader:
    """
    CelebA Dataset Loader with metadata support.
    """
    
    def __init__(self, data_root: str = '../data/raw'):
        """
        Initialize CelebA loader.
        
        Args:
            data_root: Root directory containing CelebA data
        """
        self.data_root = Path(data_root)
        self.img_dir = self.data_root / 'img_align_celeba' / 'img_align_celeba'
        
        # Load metadata files
        self.attributes = None
        self.landmarks = None
        self.bbox = None
        self.partitions = None
        
        self._load_metadata()
        
        # Get list of all images
        self.image_files = sorted(list(self.img_dir.glob('*.jpg')))
        self.num_images = len(self.image_files)
        
        print(f"CelebA Dataset Loaded:")
        print(f"  Total Images: {self.num_images:,}")
        print(f"  Image Directory: {self.img_dir}")
        print(f"  Metadata Files: {self._metadata_status()}")
    
    def _load_metadata(self):
        """Load all metadata CSV files if available."""
        try:
            attr_file = self.data_root / 'list_attr_celeba.csv'
            if attr_file.exists():
                self.attributes = pd.read_csv(attr_file)
                print(f"  ✓ Loaded attributes: {len(self.attributes)} records")
        except Exception as e:
            print(f"  ✗ Could not load attributes: {e}")
        
        try:
            landmarks_file = self.data_root / 'list_landmarks_align_celeba.csv'
            if landmarks_file.exists():
                self.landmarks = pd.read_csv(landmarks_file)
                print(f"  ✓ Loaded landmarks: {len(self.landmarks)} records")
        except Exception as e:
            print(f"  ✗ Could not load landmarks: {e}")
        
        try:
            bbox_file = self.data_root / 'list_bbox_celeba.csv'
            if bbox_file.exists():
                self.bbox = pd.read_csv(bbox_file)
                print(f"  ✓ Loaded bounding boxes: {len(self.bbox)} records")
        except Exception as e:
            print(f"  ✗ Could not load bounding boxes: {e}")
        
        try:
            partition_file = self.data_root / 'list_eval_partition.csv'
            if partition_file.exists():
                self.partitions = pd.read_csv(partition_file)
                print(f"  ✓ Loaded partitions: {len(self.partitions)} records")
        except Exception as e:
            print(f"  ✗ Could not load partitions: {e}")
    
    def _metadata_status(self) -> str:
        """Return metadata availability status."""
        loaded = []
        if self.attributes is not None:
            loaded.append('attributes')
        if self.landmarks is not None:
            loaded.append('landmarks')
        if self.bbox is not None:
            loaded.append('bbox')
        if self.partitions is not None:
            loaded.append('partitions')
        return ', '.join(loaded) if loaded else 'None'
    
    def load_image(self, index: int, color_mode: str = 'BGR') -> np.ndarray:
        """
        Load a single image by index.
        
        Args:
            index: Image index (0 to num_images-1)
            color_mode: 'BGR', 'RGB', or 'GRAY'
            
        Returns:
            Image as numpy array
        """
        if index < 0 or index >= self.num_images:
            raise ValueError(f"Index {index} out of range [0, {self.num_images})")
        
        img_path = self.image_files[index]
        img = cv2.imread(str(img_path))
        
        if img is None:
            raise IOError(f"Could not load image: {img_path}")
        
        if color_mode == 'RGB':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif color_mode == 'GRAY':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        return img
    
    def load_image_by_name(self, filename: str, color_mode: str = 'BGR') -> np.ndarray:
        """
        Load image by filename.
        
        Args:
            filename: Image filename (e.g., '000001.jpg')
            color_mode: 'BGR', 'RGB', or 'GRAY'
            
        Returns:
            Image as numpy array
        """
        img_path = self.img_dir / filename
        
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        
        img = cv2.imread(str(img_path))
        
        if img is None:
            raise IOError(f"Could not load image: {img_path}")
        
        if color_mode == 'RGB':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif color_mode == 'GRAY':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        return img
    
    def load_batch(self, indices: List[int], color_mode: str = 'BGR') -> List[np.ndarray]:
        """
        Load multiple images by indices.
        
        Args:
            indices: List of image indices
            color_mode: 'BGR', 'RGB', or 'GRAY'
            
        Returns:
            List of images
        """
        return [self.load_image(idx, color_mode) for idx in indices]
    
    def sample_random(self, n: int = 10, color_mode: str = 'BGR', 
                     seed: Optional[int] = None) -> Tuple[List[np.ndarray], List[int]]:
        """
        Load random sample of images.
        
        Args:
            n: Number of images to sample
            color_mode: 'BGR', 'RGB', or 'GRAY'
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of (images list, indices list)
        """
        if seed is not None:
            random.seed(seed)
        
        indices = random.sample(range(self.num_images), min(n, self.num_images))
        images = self.load_batch(indices, color_mode)
        
        return images, indices
    
    def sample_with_attributes(self, attribute_filters: Dict[str, int], 
                               n: int = 10, color_mode: str = 'BGR') -> Tuple[List[np.ndarray], List[str]]:
        """
        Sample images based on attribute filters.
        
        Args:
            attribute_filters: Dict of attribute_name: value (1 or -1)
            n: Number of images to sample
            color_mode: 'BGR', 'RGB', or 'GRAY'
            
        Returns:
            Tuple of (images list, filenames list)
            
        Example:
            # Get images with sunglasses and no beard
            images, names = loader.sample_with_attributes(
                {'Eyeglasses': 1, 'No_Beard': 1}, n=20
            )
        """
        if self.attributes is None:
            raise ValueError("Attributes metadata not loaded")
        
        # Filter by attributes
        filtered = self.attributes.copy()
        for attr, value in attribute_filters.items():
            if attr in filtered.columns:
                filtered = filtered[filtered[attr] == value]
        
        # Sample
        sampled = filtered.sample(n=min(n, len(filtered)))
        filenames = sampled['image_id'].tolist()
        
        images = [self.load_image_by_name(fname, color_mode) for fname in filenames]
        
        return images, filenames
    
    def get_challenging_samples(self, n: int = 50, color_mode: str = 'BGR',
                               challenge_type: str = 'varied') -> Tuple[List[np.ndarray], List[str]]:
        """
        Get challenging samples for preprocessing experiments.
        
        Args:
            n: Number of samples
            color_mode: 'BGR', 'RGB', or 'GRAY'
            challenge_type: 'varied', 'occlusion', 'lighting', 'quality'
            
        Returns:
            Tuple of (images list, descriptions list)
        """
        samples = []
        descriptions = []
        
        if self.attributes is None:
            # Random sampling if no metadata
            images, indices = self.sample_random(n, color_mode)
            return images, [f"Random sample {i}" for i in indices]
        
        if challenge_type == 'varied':
            # Mix of different challenging attributes
            categories = [
                ({'Eyeglasses': 1}, 'With glasses (occlusion)'),
                ({'Wearing_Hat': 1}, 'With hat (occlusion)'),
                ({'Male': 1, 'Young': 1}, 'Young male'),
                ({'Male': -1, 'Young': 1}, 'Young female'),
                ({'Smiling': 1}, 'Smiling'),
                ({'Smiling': -1}, 'Not smiling'),
            ]
            
            per_category = n // len(categories)
            
            for filters, desc in categories:
                try:
                    imgs, names = self.sample_with_attributes(filters, per_category, color_mode)
                    samples.extend(imgs)
                    descriptions.extend([desc] * len(imgs))
                except:
                    pass
        
        elif challenge_type == 'occlusion':
            # Images with occlusion
            try:
                imgs, _ = self.sample_with_attributes({'Eyeglasses': 1}, n//2, color_mode)
                samples.extend(imgs)
                descriptions.extend(['Eyeglasses'] * len(imgs))
                
                imgs, _ = self.sample_with_attributes({'Wearing_Hat': 1}, n//2, color_mode)
                samples.extend(imgs)
                descriptions.extend(['Hat'] * len(imgs))
            except:
                pass
        
        # Fill remaining with random if needed
        if len(samples) < n:
            remaining = n - len(samples)
            imgs, indices = self.sample_random(remaining, color_mode)
            samples.extend(imgs)
            descriptions.extend([f"Random {i}" for i in indices])
        
        return samples[:n], descriptions[:n]
    
    def get_image_info(self, index: int) -> Dict:
        """
        Get all available information about an image.
        
        Args:
            index: Image index
            
        Returns:
            Dictionary with image information
        """
        filename = self.image_files[index].name
        info = {
            'filename': filename,
            'index': index,
            'path': str(self.image_files[index])
        }
        
        if self.attributes is not None:
            try:
                attr_row = self.attributes[self.attributes['image_id'] == filename]
                if not attr_row.empty:
                    info['attributes'] = attr_row.iloc[0].to_dict()
            except:
                pass
        
        if self.landmarks is not None:
            try:
                lm_row = self.landmarks[self.landmarks['image_id'] == filename]
                if not lm_row.empty:
                    info['landmarks'] = lm_row.iloc[0].to_dict()
            except:
                pass
        
        return info
    
    def batch_statistics(self, n_samples: int = 100) -> Dict:
        """
        Compute dataset statistics on a sample.
        
        Args:
            n_samples: Number of images to analyze
            
        Returns:
            Dictionary with statistics
        """
        print(f"Computing statistics on {n_samples} samples...")
        
        images, _ = self.sample_random(n_samples, color_mode='BGR', seed=42)
        
        stats = {
            'mean_intensity': [],
            'std_intensity': [],
            'brightness': [],
            'contrast': [],
            'sharpness': [],
            'width': [],
            'height': []
        }
        
        for img in tqdm(images, desc="Analyzing images"):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            stats['mean_intensity'].append(np.mean(gray))
            stats['std_intensity'].append(np.std(gray))
            stats['brightness'].append(np.mean(img))
            stats['contrast'].append(np.std(gray))
            
            # Sharpness (Laplacian variance)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            stats['sharpness'].append(laplacian.var())
            
            stats['height'].append(img.shape[0])
            stats['width'].append(img.shape[1])
        
        # Compute summary statistics
        summary = {}
        for key, values in stats.items():
            summary[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'median': np.median(values)
            }
        
        return summary


def print_statistics(stats: Dict):
    """
    Pretty print dataset statistics.
    
    Args:
        stats: Statistics dictionary from batch_statistics()
    """
    print("\n" + "="*70)
    print("CELEBA DATASET STATISTICS".center(70))
    print("="*70)
    
    for metric, values in stats.items():
        print(f"\n{metric.upper().replace('_', ' ')}:")
        print(f"  Mean:   {values['mean']:>10.2f}")
        print(f"  Std:    {values['std']:>10.2f}")
        print(f"  Min:    {values['min']:>10.2f}")
        print(f"  Max:    {values['max']:>10.2f}")
        print(f"  Median: {values['median']:>10.2f}")
    
    print("\n" + "="*70 + "\n")
