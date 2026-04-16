"""Fast local runner for Module 1 preprocessing and restoration checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2


def run(args: argparse.Namespace) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    repo_root = Path(__file__).resolve().parents[2]
    src_root = repo_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    from module1.data_loader import CelebALoader
    from module1.evaluation import ImageQualityMetrics
    from module1.filters import ImageFilters
    from module1.noise_modeling import NoiseModeling
    from module1.preprocessing import ImagePreprocessor

    output_root = (repo_root / args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    loader = CelebALoader(data_root=str((repo_root / args.data_root).resolve()))
    image = loader.load_image(args.image_index, color_mode="BGR")

    pre = ImagePreprocessor(image)
    clahe = pre.clahe(clip_limit=2.0, tile_size=(8, 8))

    filt = ImageFilters(clahe)
    bilateral = filt.bilateral_filter(d=9, sigma_color=75, sigma_space=75)

    noise = NoiseModeling(image)
    gaussian_noisy = noise.add_gaussian_noise(mean=0, sigma=20)
    restorer = NoiseModeling(gaussian_noisy)
    gaussian_restored = restorer.gaussian_filter_restoration(kernel_size=5, sigma=1.0)

    metrics = {
        "clahe_bilateral": ImageQualityMetrics.comprehensive_evaluation(
            image, bilateral
        ),
        "gaussian_restoration": ImageQualityMetrics.comprehensive_evaluation(
            image, gaussian_restored
        ),
    }

    cv2.imwrite(str(output_root / "module1_original_fast.jpg"), image)
    cv2.imwrite(str(output_root / "module1_clahe_bilateral_fast.jpg"), bilateral)
    cv2.imwrite(str(output_root / "module1_gaussian_noisy_fast.jpg"), gaussian_noisy)
    cv2.imwrite(
        str(output_root / "module1_gaussian_restored_fast.jpg"), gaussian_restored
    )

    summary = {
        "image_index": int(args.image_index),
        "image_shape": list(image.shape),
        "metrics": metrics,
    }
    with (output_root / "module1_fast_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 80)
    print("MODULE 1 FAST RUN COMPLETE")
    print("=" * 80)
    print(f"Processed image index: {args.image_index}")
    print(f"Saved summary: {output_root / 'module1_fast_summary.json'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run fast Module 1 pipeline")
    parser.add_argument("--data-root", default="data/raw", help="CelebA data root")
    parser.add_argument("--output-root", default="results/module1", help="Output root")
    parser.add_argument(
        "--image-index", type=int, default=0, help="Image index to process"
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
