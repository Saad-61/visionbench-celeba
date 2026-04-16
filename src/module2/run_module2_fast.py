"""Fast local runner for Module 2 classical feature pipeline.

This script provides a reproducible, non-Colab execution path focused on
quick CV-ready outputs from CelebA.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _load_subset(
    image_dir: Path,
    attr_csv: Path,
    partition_csv: Path,
    subset_size: int,
    image_size: Tuple[int, int],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    attrs = pd.read_csv(attr_csv)
    partitions = pd.read_csv(partition_csv)

    merged = attrs.merge(partitions, on="image_id", how="inner")
    train = merged[merged["partition"] == 0].copy()

    rng = np.random.default_rng(seed)
    if subset_size > len(train):
        subset_size = len(train)
    sampled_idx = rng.choice(train.index.to_numpy(), size=subset_size, replace=False)
    sampled = train.loc[sampled_idx].reset_index(drop=True)

    images: List[np.ndarray] = []
    valid_rows: List[int] = []
    filenames: List[str] = []
    for idx, row in sampled.iterrows():
        img_path = image_dir / row["image_id"]
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, image_size, interpolation=cv2.INTER_AREA)
        images.append(img)
        valid_rows.append(idx)
        filenames.append(row["image_id"])

    if not images:
        raise RuntimeError("No images were loaded for Module 2 run.")

    valid = sampled.iloc[valid_rows].reset_index(drop=True)
    labels = (valid["Smiling"].to_numpy() == 1).astype(np.int32)
    return np.stack(images), labels, filenames


def _extract_hog(images: np.ndarray, cell_size: int = 8, bins: int = 9) -> np.ndarray:
    hog = cv2.HOGDescriptor(
        _winSize=(
            images.shape[2] // cell_size * cell_size,
            images.shape[1] // cell_size * cell_size,
        ),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(cell_size, cell_size),
        _nbins=bins,
    )
    feats = []
    for img in images:
        resized = cv2.resize(
            img, (hog.winSize[0], hog.winSize[1]), interpolation=cv2.INTER_AREA
        )
        feats.append(hog.compute(resized).flatten())
    return np.asarray(feats, dtype=np.float32)


def _extract_lbp(images: np.ndarray, p: int = 8, r: int = 1) -> np.ndarray:
    feats = []
    n_bins = p + 2
    for img in images:
        lbp = local_binary_pattern(img, p, r, method="uniform")
        hist, _ = np.histogram(
            lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True
        )
        feats.append(hist.astype(np.float32))
    return np.asarray(feats, dtype=np.float32)


def _extract_glcm(images: np.ndarray) -> np.ndarray:
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    feats = []
    for img in images:
        quantized = (img // 16).astype(np.uint8)
        glcm = graycomatrix(
            quantized,
            distances=[1],
            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=16,
            symmetric=True,
            normed=True,
        )
        row = []
        for p in props:
            row.extend(graycoprops(glcm, p).flatten().tolist())
        feats.append(np.asarray(row, dtype=np.float32))
    return np.asarray(feats, dtype=np.float32)


def _extract_hu(images: np.ndarray) -> np.ndarray:
    feats = []
    for img in images:
        moments = cv2.moments(img)
        hu = cv2.HuMoments(moments).flatten()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        feats.append(hu.astype(np.float32))
    return np.asarray(feats, dtype=np.float32)


def _standardize(features: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    return scaler.fit_transform(features), scaler


def _safe_cluster_metrics(
    features: np.ndarray, n_clusters: int, seed: int
) -> Dict[str, float | List[int]]:
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(features)
    silhouette = float(silhouette_score(features, labels))
    davies = float(davies_bouldin_score(features, labels))
    return {
        "silhouette": silhouette,
        "davies_bouldin": davies,
        "inertia": float(kmeans.inertia_),
        "cluster_distribution": np.bincount(labels, minlength=n_clusters)
        .astype(int)
        .tolist(),
    }


def _run_ablation(
    feature_sets: Dict[str, np.ndarray], n_clusters: int, seed: int
) -> pd.DataFrame:
    rows = []

    for name, feats in feature_sets.items():
        metrics = _safe_cluster_metrics(feats, n_clusters=n_clusters, seed=seed)
        rows.append({"Feature Combination": name, **metrics})

    base_names = list(feature_sets.keys())
    for r in (2, 3):
        for combo in combinations(base_names, r):
            name = "+".join(combo)
            combined = np.concatenate([feature_sets[c] for c in combo], axis=1)
            metrics = _safe_cluster_metrics(combined, n_clusters=n_clusters, seed=seed)
            rows.append({"Feature Combination": name, **metrics})

    all_name = "All Features"
    all_feats = np.concatenate([feature_sets[n] for n in base_names], axis=1)
    all_metrics = _safe_cluster_metrics(all_feats, n_clusters=n_clusters, seed=seed)
    rows.append({"Feature Combination": all_name, **all_metrics})

    df = pd.DataFrame(rows)
    return df.sort_values("silhouette", ascending=False).reset_index(drop=True)


def _plot_top_ablation(df: pd.DataFrame, out_png: Path, top_k: int = 10) -> None:
    top = df.head(top_k)
    plt.figure(figsize=(11, 6))
    bars = plt.barh(top["Feature Combination"], top["silhouette"], color="steelblue")
    plt.xlabel("Silhouette Score (higher is better)")
    plt.ylabel("Feature Combination")
    plt.title(f"Module 2 Fast Run: Top {top_k} Combinations")
    plt.gca().invert_yaxis()
    for b, v in zip(bars, top["silhouette"]):
        plt.text(
            v + 0.002,
            b.get_y() + b.get_height() / 2,
            f"{v:.3f}",
            va="center",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def run(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data_root = (repo_root / args.data_root).resolve()
    image_dir = data_root / "img_align_celeba" / "img_align_celeba"
    attr_csv = data_root / "list_attr_celeba.csv"
    partition_csv = data_root / "list_eval_partition.csv"

    out_root = (repo_root / args.output_root).resolve()
    features_dir = out_root / "features"
    visuals_dir = out_root / "visualizations"
    _ensure_dir(out_root)
    _ensure_dir(features_dir)
    _ensure_dir(visuals_dir)

    images, labels, filenames = _load_subset(
        image_dir=image_dir,
        attr_csv=attr_csv,
        partition_csv=partition_csv,
        subset_size=args.subset_size,
        image_size=(args.image_size, args.image_size),
        seed=args.seed,
    )

    hog = _extract_hog(images)
    lbp = _extract_lbp(images)
    glcm = _extract_glcm(images)
    hu = _extract_hu(images)

    hog_s, _ = _standardize(hog)
    lbp_s, _ = _standardize(lbp)
    glcm_s, _ = _standardize(glcm)
    hu_s, _ = _standardize(hu)

    feature_sets = {
        "HOG": hog_s,
        "LBP": lbp_s,
        "GLCM": glcm_s,
        "Hu": hu_s,
    }

    fusion_raw = np.concatenate([hog_s, lbp_s, glcm_s, hu_s], axis=1)
    pca_components = min(args.pca_components, fusion_raw.shape[0], fusion_raw.shape[1])
    pca = PCA(n_components=pca_components, random_state=args.seed)
    fusion_pca = pca.fit_transform(fusion_raw)
    feature_sets["FusionPCA"] = fusion_pca

    np.save(features_dir / "hog_standardized.npy", hog_s)
    np.save(features_dir / "lbp_standardized.npy", lbp_s)
    np.save(features_dir / "glcm_standardized.npy", glcm_s)
    np.save(features_dir / "hu_standardized.npy", hu_s)
    np.save(features_dir / "fusion_pca.npy", fusion_pca)

    ablation_df = _run_ablation(
        feature_sets=feature_sets, n_clusters=args.n_clusters, seed=args.seed
    )
    ablation_csv = out_root / "ablation_study_summary.csv"
    ablation_df.to_csv(ablation_csv, index=False)

    best_row = ablation_df.iloc[0]
    recommendations = {
        "best_combination": str(best_row["Feature Combination"]),
        "best_silhouette": float(best_row["silhouette"]),
        "best_davies_bouldin": float(best_row["davies_bouldin"]),
        "subset_size": int(images.shape[0]),
        "image_size": int(args.image_size),
        "n_clusters": int(args.n_clusters),
        "pca_components": int(fusion_pca.shape[1]),
    }

    with (out_root / "final_recommendations.json").open("w", encoding="utf-8") as f:
        json.dump(recommendations, f, indent=2)

    with (out_root / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "filenames_sample": filenames[: min(10, len(filenames))],
                "num_images": int(images.shape[0]),
                "label_positive_ratio_smiling": float(labels.mean()),
            },
            f,
            indent=2,
        )

    _plot_top_ablation(
        ablation_df, visuals_dir / "ablation_top10.png", top_k=min(10, len(ablation_df))
    )

    print("=" * 80)
    print("MODULE 2 FAST RUN COMPLETE")
    print("=" * 80)
    print(
        f"Loaded images: {images.shape[0]} | image shape: {images.shape[1:]} | seed: {args.seed}"
    )
    print(f"Top combination: {recommendations['best_combination']}")
    print(f"Top silhouette: {recommendations['best_silhouette']:.4f}")
    print(f"Saved summary: {ablation_csv}")
    print(f"Saved recommendations: {out_root / 'final_recommendations.json'}")
    print(f"Saved visualization: {visuals_dir / 'ablation_top10.png'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Module 2 fast local pipeline")
    parser.add_argument(
        "--data-root", default="data/raw", help="CelebA data root relative to repo"
    )
    parser.add_argument(
        "--output-root", default="results/module2", help="Output root relative to repo"
    )
    parser.add_argument(
        "--subset-size", type=int, default=120, help="Number of images for quick run"
    )
    parser.add_argument(
        "--image-size", type=int, default=96, help="Square resize dimension"
    )
    parser.add_argument("--n-clusters", type=int, default=5, help="KMeans clusters")
    parser.add_argument(
        "--pca-components", type=int, default=64, help="Fusion PCA components"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
