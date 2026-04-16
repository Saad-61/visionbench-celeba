"""Fast local runner for Module 3 deep learning pipeline.

Runs a reproducible, quick 1-epoch multi-label classification experiment on
CelebA using a baseline CNN and (optionally) ResNet50 transfer learning.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


SELECTED_ATTRIBUTES = ["Smiling", "Male", "Young", "Eyeglasses", "Attractive"]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CelebAAttributeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        attributes: List[str],
        transform: transforms.Compose,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.attributes = attributes
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = self.image_dir / row["image_id"]
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self.transform(image)
        labels = torch.tensor(
            (row[self.attributes].to_numpy(dtype=np.int32) == 1).astype(np.float32)
        )
        return image, labels


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ResNetTransfer(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.model = models.resnet50(weights=weights)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float


def _build_split_frames(
    attr_csv: Path,
    partition_csv: Path,
    subset_train: int,
    subset_val: int,
    subset_test: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    attrs = pd.read_csv(attr_csv)
    partitions = pd.read_csv(partition_csv)
    merged = attrs.merge(partitions, on="image_id", how="inner")

    rng = np.random.default_rng(seed)

    def _sample(part_value: int, n: int) -> pd.DataFrame:
        frame = merged[merged["partition"] == part_value]
        n = min(n, len(frame))
        idx = rng.choice(frame.index.to_numpy(), size=n, replace=False)
        return frame.loc[idx, ["image_id", *SELECTED_ATTRIBUTES]].reset_index(drop=True)

    train_df = _sample(0, subset_train)
    val_df = _sample(1, subset_val)
    test_df = _sample(2, subset_test)
    return train_df, val_df, test_df


def _to_loader(
    df: pd.DataFrame, image_dir: Path, image_size: int, batch_size: int, shuffle: bool
) -> DataLoader:
    tfm = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    ds = CelebAAttributeDataset(
        df, image_dir=image_dir, attributes=SELECTED_ATTRIBUTES, transform=tfm
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    train: bool,
) -> EpochMetrics:
    if train:
        model.train()
    else:
        model.eval()

    losses = []
    preds_all = []
    labels_all = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()
        losses.append(loss.item())
        preds = (torch.sigmoid(logits) > 0.5).float()
        preds_all.append(preds.detach().cpu().numpy())
        labels_all.append(y.detach().cpu().numpy())

    pred = np.concatenate(preds_all, axis=0)
    lbl = np.concatenate(labels_all, axis=0)
    acc = accuracy_score(lbl.flatten(), pred.flatten())
    return EpochMetrics(loss=float(np.mean(losses)), accuracy=float(acc))


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    probs_all = []
    preds_all = []
    labels_all = []
    start = time.time()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > 0.5).astype(np.float32)
            probs_all.append(probs)
            preds_all.append(preds)
            labels_all.append(y.numpy())
    inference_time = time.time() - start

    probs = np.concatenate(probs_all, axis=0)
    preds = np.concatenate(preds_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)

    overall_acc = accuracy_score(labels.flatten(), preds.flatten())
    overall_f1 = f1_score(labels.flatten(), preds.flatten(), zero_division=0)

    attr_results = []
    for idx, attr in enumerate(SELECTED_ATTRIBUTES):
        y_true = labels[:, idx]
        y_pred = preds[:, idx]
        y_prob = probs[:, idx]
        try:
            auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            auc = float("nan")
        attr_results.append(
            {
                "Attribute": attr,
                "Accuracy": float(accuracy_score(y_true, y_pred)),
                "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
                "AUC": auc,
            }
        )

    return {
        "overall_acc": float(overall_acc),
        "overall_f1": float(overall_f1),
        "inference_time": float(inference_time),
        "attr_results": attr_results,
    }


def _save_comparison_plot(
    baseline: Dict[str, object], resnet: Dict[str, object], out_png: Path
) -> None:
    labels = ["Overall Accuracy", "Overall F1"]
    baseline_vals = [baseline["overall_acc"], baseline["overall_f1"]]
    resnet_vals = [resnet["overall_acc"], resnet["overall_f1"]]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, baseline_vals, width, label="Baseline CNN", color="steelblue")
    ax.bar(x + width / 2, resnet_vals, width, label="ResNet50 Transfer", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Module 3 Fast Run Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def _train_and_eval_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
) -> Tuple[Dict[str, object], Dict[str, float]]:
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    t0 = time.time()
    history = {}
    for epoch in range(epochs):
        tr = _run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va = _run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        history = {
            "epoch": epoch + 1,
            "train_loss": tr.loss,
            "train_acc": tr.accuracy,
            "val_loss": va.loss,
            "val_acc": va.accuracy,
        }
        print(
            f"[{model_name}] epoch {epoch + 1}/{epochs} "
            f"train_loss={tr.loss:.4f} val_loss={va.loss:.4f} val_acc={va.accuracy:.4f}"
        )
    train_minutes = (time.time() - t0) / 60.0
    results = _evaluate(model, test_loader, device)
    results["training_time_minutes"] = float(train_minutes)
    return results, history


def run(args: argparse.Namespace) -> None:
    _seed_everything(args.seed)

    repo_root = Path(__file__).resolve().parents[2]
    data_root = (repo_root / args.data_root).resolve()
    image_dir = data_root / "img_align_celeba" / "img_align_celeba"
    attr_csv = data_root / "list_attr_celeba.csv"
    partition_csv = data_root / "list_eval_partition.csv"

    out_root = (repo_root / args.output_root).resolve()
    checkpoints = out_root / "checkpoints"
    visuals = out_root / "visualizations"
    _ensure_dir(out_root)
    _ensure_dir(checkpoints)
    _ensure_dir(visuals)

    train_df, val_df, test_df = _build_split_frames(
        attr_csv=attr_csv,
        partition_csv=partition_csv,
        subset_train=args.subset_train,
        subset_val=args.subset_val,
        subset_test=args.subset_test,
        seed=args.seed,
    )

    train_loader = _to_loader(
        train_df,
        image_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = _to_loader(
        val_df,
        image_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = _to_loader(
        test_df,
        image_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    baseline_model = SimpleCNN(num_classes=len(SELECTED_ATTRIBUTES)).to(device)
    baseline_results, baseline_hist = _train_and_eval_model(
        model_name="BaselineCNN",
        model=baseline_model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr_baseline,
    )
    torch.save(baseline_model.state_dict(), checkpoints / "baseline_cnn_fast.pth")

    run_resnet = args.run_resnet
    resnet_results = None
    resnet_hist = None
    if run_resnet:
        resnet_model = ResNetTransfer(
            num_classes=len(SELECTED_ATTRIBUTES), pretrained=True
        ).to(device)
        resnet_results, resnet_hist = _train_and_eval_model(
            model_name="ResNet50",
            model=resnet_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr_resnet,
        )
        torch.save(
            resnet_model.state_dict(), checkpoints / "resnet50_transfer_fast.pth"
        )

    final_results = {
        "experiment_info": {
            "dataset": "CelebA",
            "attributes": SELECTED_ATTRIBUTES,
            "train_size": int(len(train_df)),
            "val_size": int(len(val_df)),
            "test_size": int(len(test_df)),
            "image_size": f"{args.image_size}x{args.image_size}",
            "epochs": int(args.epochs),
            "device": str(device),
        },
        "baseline_cnn": {
            "architecture": "SimpleCNN",
            "history": baseline_hist,
            "test_metrics": baseline_results,
        },
    }

    if resnet_results is not None:
        final_results["resnet50_transfer"] = {
            "architecture": "ResNet50",
            "history": resnet_hist,
            "test_metrics": resnet_results,
        }

    with (out_root / "final_results.json").open("w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    summary_rows = [
        {
            "Model": "Baseline CNN",
            "Overall Accuracy": baseline_results["overall_acc"],
            "Overall F1": baseline_results["overall_f1"],
            "Inference Time (s)": baseline_results["inference_time"],
            "Train Time (min)": baseline_results["training_time_minutes"],
        }
    ]
    if resnet_results is not None:
        summary_rows.append(
            {
                "Model": "ResNet50 Transfer",
                "Overall Accuracy": resnet_results["overall_acc"],
                "Overall F1": resnet_results["overall_f1"],
                "Inference Time (s)": resnet_results["inference_time"],
                "Train Time (min)": resnet_results["training_time_minutes"],
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_root / "model_comparison.csv", index=False)

    if resnet_results is not None:
        _save_comparison_plot(
            {
                "overall_acc": baseline_results["overall_acc"],
                "overall_f1": baseline_results["overall_f1"],
            },
            {
                "overall_acc": resnet_results["overall_acc"],
                "overall_f1": resnet_results["overall_f1"],
            },
            visuals / "model_comparison_fast.png",
        )

    print("=" * 80)
    print("MODULE 3 FAST RUN COMPLETE")
    print("=" * 80)
    print(f"Train/Val/Test: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    print(
        f"Baseline acc/f1: {baseline_results['overall_acc']:.4f}/{baseline_results['overall_f1']:.4f}"
    )
    if resnet_results is not None:
        print(
            f"ResNet50 acc/f1: {resnet_results['overall_acc']:.4f}/{resnet_results['overall_f1']:.4f}"
        )
    print(f"Saved final results: {out_root / 'final_results.json'}")
    print(f"Saved comparison CSV: {out_root / 'model_comparison.csv'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Module 3 fast local deep learning pipeline"
    )
    parser.add_argument(
        "--data-root", default="data/raw", help="CelebA data root relative to repo"
    )
    parser.add_argument(
        "--output-root", default="results/module3", help="Output root relative to repo"
    )
    parser.add_argument(
        "--subset-train", type=int, default=1200, help="Subset size for training split"
    )
    parser.add_argument(
        "--subset-val", type=int, default=160, help="Subset size for validation split"
    )
    parser.add_argument(
        "--subset-test", type=int, default=160, help="Subset size for test split"
    )
    parser.add_argument("--image-size", type=int, default=128, help="Input image size")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument(
        "--lr-baseline", type=float, default=1e-3, help="Learning rate for baseline CNN"
    )
    parser.add_argument(
        "--lr-resnet", type=float, default=5e-4, help="Learning rate for ResNet50"
    )
    parser.add_argument(
        "--run-resnet", action="store_true", help="Run ResNet50 transfer model"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
