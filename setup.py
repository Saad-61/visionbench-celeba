"""
CV Project - Setup Configuration
"""

from setuptools import setup, find_packages

setup(
    name="cv_project",
    version="0.1.0",
    description="Computer Vision Research Project - Module 1",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "opencv-python>=4.8.0",
        "Pillow>=10.0.0",
        "scikit-image>=0.21.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pandas>=2.0.0",
        "jupyter>=1.0.0",
        "ipykernel>=6.25.0",
        "ipywidgets>=8.1.0",
        "scikit-learn>=1.3.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
    ],
)
