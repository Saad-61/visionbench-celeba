# VisionBench-CelebA: End-to-End Face Analysis Pipeline

VisionBench-CelebA is a complete computer vision project built on CelebA that
connects three stages of vision work into one reproducible pipeline:

- low-level image preprocessing and restoration
- classical handcrafted feature engineering and ablation
- deep multi-label facial attribute classification on GPU

The project is designed for fast local execution and CV presentation while still
producing quantitative artifacts and visual outputs.

## Why this project exists

The core question is not only "which model is more accurate?" but also:

1. How does preprocessing affect signal quality and feature stability?
2. Which handcrafted features separate face patterns best in unsupervised space?
3. How much do deep transfer models improve multi-attribute prediction in a
   constrained quick-run setup?

## Pipeline overview

### Module 1 - Preprocessing and restoration

Focus:
- intensity transformation (CLAHE)
- edge-preserving denoising (bilateral)
- synthetic degradation and restoration (Gaussian noise + Gaussian denoise)
- quality metrics (PSNR, SSIM, MSE, edge preservation)

Runner:
- `src/module1/run_module1_fast.py`

### Module 2 - Classical feature engineering

Focus:
- handcrafted descriptors: HOG, LBP, GLCM, Hu moments
- standardization and fusion PCA
- clustering-driven ablation using silhouette and Davies-Bouldin index

Runner:
- `src/module2/run_module2_fast.py`

### Module 3 - Deep multi-label classification

Focus:
- 5 attributes: Smiling, Male, Young, Eyeglasses, Attractive
- baseline CNN vs ResNet50 transfer
- 1-epoch fast benchmark on GPU for quick comparison

Runner:
- `src/module3/run_module3_fast.py`

## Repository structure

```text
CV_project/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── module1/
│   │   ├── run_module1_fast.py
│   │   └── ...
│   ├── module2/
│   │   ├── run_module2_fast.py
│   │   └── CVModule2.ipynb
│   └── module3/
│       ├── run_module3_fast.py
│       └── CV_M_3.ipynb
├── results/
│   ├── module1/
│   ├── module2/
│   └── module3/
├── notebooks/
├── requirements.txt
└── setup.py
```

## Dataset requirements

Expected local files:

- `data/raw/img_align_celeba/img_align_celeba/*.jpg`
- `data/raw/list_attr_celeba.csv`
- `data/raw/list_eval_partition.csv`
- optional metadata used by Module 1 utilities:
  - `data/raw/list_bbox_celeba.csv`
  - `data/raw/list_landmarks_align_celeba.csv`

## Environment setup

### Recommended (tested)

```powershell
# Python 3.11
"C:\Users\saada\AppData\Local\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Fast run commands

### 1) Module 1 fast check

```powershell
python src/module1/run_module1_fast.py --image-index 0
```

Generated:
- `results/module1/module1_fast_summary.json`
- `results/module1/module1_original_fast.jpg`
- `results/module1/module1_clahe_bilateral_fast.jpg`
- `results/module1/module1_gaussian_noisy_fast.jpg`
- `results/module1/module1_gaussian_restored_fast.jpg`

### 2) Module 2 fast classical run

```powershell
python src/module2/run_module2_fast.py --subset-size 120 --image-size 96 --n-clusters 5 --pca-components 64
```

Generated:
- `results/module2/ablation_study_summary.csv`
- `results/module2/final_recommendations.json`
- `results/module2/run_metadata.json`
- `results/module2/features/*.npy`
- `results/module2/visualizations/ablation_top10.png`

### 3) Module 3 fast deep run (1 epoch)

```powershell
python src/module3/run_module3_fast.py --epochs 1 --run-resnet --subset-train 1200 --subset-val 160 --subset-test 160 --batch-size 32 --image-size 128
```

Generated:
- `results/module3/final_results.json`
- `results/module3/model_comparison.csv`
- `results/module3/checkpoints/*.pth`
- `results/module3/visualizations/model_comparison_fast.png`

## Visual results

### Module 1 sample output (CLAHE + Bilateral)

![Module 1 CLAHE + Bilateral result](results/module1/module1_clahe_bilateral_fast.jpg)

### Module 2 feature ablation (top combinations)

![Module 2 ablation top combinations](results/module2/visualizations/ablation_top10.png)

### Module 3 model comparison (Baseline CNN vs ResNet50)

![Module 3 model comparison](results/module3/visualizations/model_comparison_fast.png)

## Latest fast-run metrics (from committed artifacts)

### Module 1 quality snapshot

From `results/module1/module1_fast_summary.json`:

- CLAHE + Bilateral:
  - PSNR: 20.46
  - SSIM: 0.8878
  - Edge Preservation Index: 0.6591
- Gaussian-noise restoration (Gaussian filter):
  - PSNR: 23.04
  - SSIM: 0.7222
  - Edge Preservation Index: 0.3824

Interpretation:
- bilateral pipeline preserves structure better (higher SSIM/EPI)
- Gaussian restoration yields lower pixel error but weaker edge retention

### Module 2 classical feature ranking

From `results/module2/ablation_study_summary.csv` and
`results/module2/final_recommendations.json`:

- Best combination: `GLCM`
- Silhouette: 0.3005
- Davies-Bouldin: 1.0544

Top combinations (silhouette):
1. GLCM (0.3005)
2. LBP (0.2344)
3. GLCM+Hu (0.1699)

Observation:
- in this quick subset setup, texture statistics (GLCM/LBP) outperform HOG-heavy
  combinations for clustering separability.

### Module 3 deep model comparison

From `results/module3/model_comparison.csv` and
`results/module3/final_results.json`:

- Baseline CNN:
  - Overall Accuracy: 0.7363
  - Overall F1: 0.6569
  - Inference Time: 2.343 s
- ResNet50 Transfer:
  - Overall Accuracy: 0.8600
  - Overall F1: 0.8530
  - Inference Time: 0.596 s

Delta (ResNet50 - Baseline):
- Accuracy: +0.1238
- F1: +0.1961
- Inference time: -1.747 s in this measured batch run

Per-attribute note:
- ResNet50 performs strongly on Smiling, Male, Young, and Eyeglasses.
- Attractive remains the hardest among selected labels in this quick run.

## Practical conclusions

- The project demonstrates a full CV workflow, not just a model training script.
- Classical features remain informative for representation analysis and ablation.
- Transfer learning gives a clear multi-label boost even in a strict 1-epoch,
  subset-constrained experiment.

## Limitations and next steps

Current fast-run limitations:
- subset-based execution for speed
- single-epoch deep training
- no full hyperparameter sweep

Recommended extensions:
1. increase train/val/test subset sizes
2. run 5 to 20 epochs with checkpoint selection by validation F1
3. add calibration and threshold tuning per attribute
4. compare with additional backbones (EfficientNet, MobileNet)

## Author

Saad Asif
