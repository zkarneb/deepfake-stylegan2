"""Evaluation script for Deepfake Detection model."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import DeepfakeDataset, get_eval_transform
from models import StyleGAN2Discriminator


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    """Load trained model from checkpoint."""
    model = StyleGAN2Discriminator().to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def get_test_loader(data_dir: str, batch_size: int, device: torch.device) -> DataLoader:
    """Create test dataloader."""
    test_dataset = DeepfakeDataset(
        split_dir=Path(data_dir) / "test",
        transform=get_eval_transform(),
    )
    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )


def evaluate_frame_level(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[Path]]:
    """Run frame-level evaluation and return predictions."""
    all_labels = []
    all_probs = []
    all_preds = []
    all_video_ids = []
    all_frame_paths = []

    with torch.no_grad():
        for images, labels, video_ids, frame_paths in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images).squeeze(1)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_video_ids.extend(video_ids)
            all_frame_paths.extend(frame_paths)

    return (
        np.array(all_labels),
        np.array(all_probs),
        np.array(all_preds),
        all_video_ids,
        all_frame_paths,
    )


def compute_frame_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
) -> Dict:
    """Compute frame-level metrics."""
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "auc_roc": float(auc),
    }


def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray, output_path: Path) -> None:
    """Save confusion matrix plot."""
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Frame-Level)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curve(labels: np.ndarray, probs: np.ndarray, output_path: Path) -> None:
    """Save ROC curve plot."""
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Frame-Level)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate_video_level(
    video_ids: List[str],
    labels: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
) -> Dict:
    """Aggregate frame predictions to video-level."""
    video_data = defaultdict(lambda: {"probs": [], "labels": [], "preds": []})

    for vid, label, prob, pred in zip(video_ids, labels, probs, preds):
        video_data[vid]["probs"].append(prob)
        video_data[vid]["labels"].append(label)
        video_data[vid]["preds"].append(pred)

    video_labels = []
    video_probs = []
    video_preds = []

    for vid, data in video_data.items():
        video_labels.append(data["labels"][0])  # All frames from same video have same label
        video_probs.append(np.mean(data["probs"]))
        video_preds.append(1.0 if np.mean(data["probs"]) > 0.5 else 0.0)

    video_labels = np.array(video_labels)
    video_probs = np.array(video_probs)
    video_preds = np.array(video_preds)

    accuracy = accuracy_score(video_labels, video_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        video_labels, video_preds, average="macro", zero_division=0
    )
    try:
        auc = roc_auc_score(video_labels, video_probs)
    except ValueError:
        auc = 0.5

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "auc_roc": float(auc),
        "num_videos": len(video_data),
    }


def print_summary_table(frame_metrics: Dict, video_metrics: Dict) -> None:
    """Print formatted summary table."""
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Metric':<20} {'Frame-Level':>15} {'Video-Level':>15}")
    print("-" * 70)
    for metric in ["accuracy", "precision", "recall", "f1_score", "auc_roc"]:
        frame_val = frame_metrics.get(metric, 0)
        video_val = video_metrics.get(metric, 0)
        print(f"{metric.capitalize():<20} {frame_val:>15.4f} {video_val:>15.4f}")
    print("-" * 70)
    print(f"{'Num Videos':<20} {'-':>15} {video_metrics.get('num_videos', 0):>15}")
    print("=" * 70)


def save_metrics_json(
    frame_metrics: Dict,
    video_metrics: Dict,
    output_path: Path,
) -> None:
    """Save all metrics to JSON."""
    output = {
        "frame_level": frame_metrics,
        "video_level": video_metrics,
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Deepfake Detector")
    parser.add_argument("--data_dir", type=str, default="data/splits", help="Data splits directory")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Model checkpoint path")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Output directory for plots and metrics")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Device")
    args = parser.parse_args()

    device = get_device(args.device)
    print(f"Using device: {device}")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading model from {checkpoint_path}...")
    model = load_model(checkpoint_path, device)

    print("Loading test data...")
    test_loader = get_test_loader(args.data_dir, args.batch_size, device)
    print(f"Test samples: {len(test_loader.dataset)}")

    print("Running frame-level evaluation...")
    labels, probs, preds, video_ids, frame_paths = evaluate_frame_level(model, test_loader, device)

    frame_metrics = compute_frame_metrics(labels, probs, preds)

    print("Running video-level evaluation...")
    video_metrics = evaluate_video_level(video_ids, labels, probs, preds)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating plots...")
    plot_confusion_matrix(labels, preds, output_dir / "confusion_matrix.png")
    plot_roc_curve(labels, probs, output_dir / "roc_curve.png")

    print("Saving metrics...")
    save_metrics_json(frame_metrics, video_metrics, output_dir / "test_metrics.json")

    print_summary_table(frame_metrics, video_metrics)
    print(f"\nPlots saved to: {output_dir}")
    print(f"Metrics saved to: {output_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    from tqdm import tqdm
    main()