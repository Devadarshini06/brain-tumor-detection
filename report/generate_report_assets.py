from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.cnn_model import BrainTumorClassifier
from common.data_utils import CLASS_NAMES, BraTSSegmentationDataset, TumorClassificationDataset, image_to_uint8, stratified_split_indices
from segmentation.unet import UNet


REPORT_DIR = PROJECT_ROOT / "report"
ASSETS_DIR = REPORT_DIR / "assets"


def _load_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint format in {path}")
    return checkpoint


def _checkpoint_state_dict(checkpoint: dict) -> dict:
    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    return checkpoint


def _parameter_count(model: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _dice_score(pred_mask: np.ndarray, target_mask: np.ndarray) -> float:
    pred = pred_mask.astype(np.float32).reshape(-1)
    target = target_mask.astype(np.float32).reshape(-1)
    intersection = float((pred * target).sum())
    denominator = float(pred.sum() + target.sum())
    if denominator == 0:
        return 1.0
    return (2.0 * intersection) / denominator


def _iou_score(pred_mask: np.ndarray, target_mask: np.ndarray) -> float:
    pred = pred_mask.astype(bool)
    target = target_mask.astype(bool)
    intersection = float(np.logical_and(pred, target).sum())
    union = float(np.logical_or(pred, target).sum())
    if union == 0:
        return 1.0
    return intersection / union


def _predict_segmentation(model: UNet, image: torch.Tensor, device: torch.device, threshold: float) -> np.ndarray:
    with torch.no_grad():
        logits = model(image.to(device))
        probabilities = torch.sigmoid(logits).cpu().numpy()[0, 0]
    return (probabilities > threshold).astype(np.uint8)


def _plot_summary_metrics(segmentation_metrics: Dict[str, float], classification_metrics: Dict[str, float]) -> None:
    labels = ["Segmentation Dice", "Segmentation IoU", "Classification Accuracy", "Macro F1"]
    values = [
        segmentation_metrics["mean_dice"],
        segmentation_metrics["mean_iou"],
        classification_metrics["accuracy"],
        classification_metrics["macro_f1"],
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#3b82f6", "#0ea5e9", "#10b981", "#22c55e"]
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model Validation Metrics")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.02, f"{value:.3f}", ha="center", va="bottom")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "summary_metrics.png", dpi=200)
    plt.close(fig)


def _plot_class_distribution(class_counts: Dict[str, int]) -> None:
    labels = list(class_counts.keys())
    values = list(class_counts.values())

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=["#ef4444", "#f59e0b", "#10b981", "#6366f1"])
    ax.set_title("Classification Dataset Distribution")
    ax.set_ylabel("Number of Images")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + max(values) * 0.01, str(value), ha="center")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "classification_dataset_distribution.png", dpi=200)
    plt.close(fig)


def _plot_confusion_matrix(matrix: np.ndarray, labels: List[str]) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Classification Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            color = "white" if matrix[row, col] > threshold else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "classification_confusion_matrix.png", dpi=200)
    plt.close(fig)


def _plot_classwise_f1(report_dict: dict, labels: List[str]) -> None:
    scores = [float(report_dict[label]["f1-score"]) for label in labels]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, scores, color=["#ef4444", "#f59e0b", "#10b981", "#6366f1"])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("F1-score")
    ax.set_title("Class-wise Classification F1-score")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    for bar, value in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2.0, value + 0.02, f"{value:.3f}", ha="center")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "classification_classwise_f1.png", dpi=200)
    plt.close(fig)


def _plot_segmentation_histogram(dice_scores: List[float]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(dice_scores, bins=20, color="#3b82f6", edgecolor="white")
    ax.set_title("Segmentation Validation Dice Distribution")
    ax.set_xlabel("Dice score")
    ax.set_ylabel("Validation slices")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "segmentation_dice_histogram.png", dpi=200)
    plt.close(fig)


def _plot_segmentation_examples(examples: List[Dict[str, np.ndarray]]) -> None:
    rows = len(examples)
    fig, axes = plt.subplots(rows, 4, figsize=(12, 3.5 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    columns = ["MRI Slice", "Ground Truth Mask", "Predicted Mask", "Overlay"]
    for col, title in enumerate(columns):
        axes[0, col].set_title(title)

    for row, example in enumerate(examples):
        images = [
            example["image"],
            example["ground_truth"],
            example["prediction"],
            example["overlay"],
        ]
        cmaps = ["gray", "gray", "gray", None]

        for col, (image, cmap) in enumerate(zip(images, cmaps)):
            if cmap is None:
                axes[row, col].imshow(image)
            else:
                axes[row, col].imshow(image, cmap=cmap)
            axes[row, col].axis("off")

    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "segmentation_examples.png", dpi=200)
    plt.close(fig)


def _overlay_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    base = np.stack([image, image, image], axis=-1)
    overlay = base.copy()
    overlay[mask > 0] = np.array([255, 120, 120], dtype=np.uint8)
    blended = (0.7 * base + 0.3 * overlay).astype(np.uint8)
    return blended


def evaluate_segmentation(segmentation_max_patients: int = 100, batch_size: int = 1) -> Dict[str, object]:
    checkpoint_path = PROJECT_ROOT / "models" / "segmentation_model.pth"
    checkpoint = _load_checkpoint(checkpoint_path)
    threshold = float(checkpoint.get("threshold", 0.5))
    modality = str(checkpoint.get("modality", "flair"))

    dataset = BraTSSegmentationDataset(
        data_dir=PROJECT_ROOT / "dataset" / "brats2021",
        modality=modality,
        image_size=(240, 240),
        tumor_only=True,
        max_patients=segmentation_max_patients,
    )

    total_samples = len(dataset)
    val_size = max(1, int(total_samples * 0.2))
    train_size = total_samples - val_size
    generator = torch.Generator().manual_seed(42)
    _, val_subset = torch.utils.data.random_split(dataset, [train_size, val_size], generator=generator)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    model = UNet(in_channels=1, out_channels=1)
    model.load_state_dict(_checkpoint_state_dict(checkpoint))
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dice_scores: List[float] = []
    iou_scores: List[float] = []
    losses: List[Tuple[float, int]] = []
    examples: List[Dict[str, np.ndarray]] = []

    for index, (images, masks) in enumerate(val_loader):
        prediction = _predict_segmentation(model, images, device, threshold)
        ground_truth = masks.numpy()[0, 0].astype(np.uint8)
        image = image_to_uint8(images.numpy()[0, 0])

        dice = _dice_score(prediction, ground_truth)
        iou = _iou_score(prediction, ground_truth)
        dice_scores.append(dice)
        iou_scores.append(iou)
        losses.append((abs(dice - np.mean(dice_scores)), index))

        if len(examples) < 3:
            examples.append(
                {
                    "image": image,
                    "ground_truth": ground_truth * 255,
                    "prediction": prediction * 255,
                    "overlay": _overlay_mask(image, prediction),
                }
            )

    _plot_segmentation_histogram(dice_scores)
    _plot_segmentation_examples(examples)

    return {
        "checkpoint_path": str(checkpoint_path),
        "modality": modality,
        "threshold": threshold,
        "patients_used_for_index": segmentation_max_patients,
        "total_slices": total_samples,
        "validation_slices": len(val_subset),
        "mean_dice": float(np.mean(dice_scores)),
        "std_dice": float(np.std(dice_scores)),
        "mean_iou": float(np.mean(iou_scores)),
        "best_val_dice_from_checkpoint": float(checkpoint.get("best_val_dice", np.mean(dice_scores))),
    }


def evaluate_classification() -> Dict[str, object]:
    checkpoint_path = PROJECT_ROOT / "models" / "classification_model.pth"
    checkpoint = _load_checkpoint(checkpoint_path)

    dataset = TumorClassificationDataset(data_dir=PROJECT_ROOT / "dataset" / "classification", image_size=(240, 240))
    labels = [label for _, label in dataset.samples]
    train_indices, val_indices = stratified_split_indices(labels, validation_fraction=0.2, seed=42)
    val_loader = DataLoader(Subset(dataset, val_indices), batch_size=16, shuffle=False)

    model = BrainTumorClassifier(in_channels=1, num_classes=len(CLASS_NAMES))
    model.load_state_dict(_checkpoint_state_dict(checkpoint))
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    all_targets: List[int] = []
    all_predictions: List[int] = []
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, target in val_loader:
            images = images.to(device)
            logits = model(images)
            prediction = torch.argmax(logits, dim=1).cpu().numpy()
            targets = target.numpy()

            all_predictions.extend(int(value) for value in prediction)
            all_targets.extend(int(value) for value in targets)
            total_correct += int((prediction == targets).sum())
            total_samples += int(target.size(0))

    matrix = confusion_matrix(all_targets, all_predictions, labels=list(range(len(CLASS_NAMES))))
    report_dict = classification_report(
        all_targets,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    class_counts = {name: 0 for name in CLASS_NAMES}
    for _, label in dataset.samples:
        class_counts[CLASS_NAMES[int(label)]] += 1

    _plot_class_distribution(class_counts)
    _plot_confusion_matrix(matrix, CLASS_NAMES)
    _plot_classwise_f1(report_dict, CLASS_NAMES)

    return {
        "checkpoint_path": str(checkpoint_path),
        "total_images": len(dataset),
        "validation_images": len(val_indices),
        "accuracy": float(total_correct / max(total_samples, 1)),
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "best_val_accuracy_from_checkpoint": float(checkpoint.get("best_val_accuracy", total_correct / max(total_samples, 1))),
        "class_distribution": class_counts,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report_dict,
    }


def collect_environment_details() -> Dict[str, object]:
    gpu_name = None
    cuda_version = torch.version.cuda
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    segmentation_model = UNet(in_channels=1, out_channels=1)
    classification_model = BrainTumorClassifier(in_channels=1, num_classes=len(CLASS_NAMES))

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "segmentation_parameters": _parameter_count(segmentation_model),
        "classification_parameters": _parameter_count(classification_model),
    }


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    segmentation_metrics = evaluate_segmentation(segmentation_max_patients=100)
    classification_metrics = evaluate_classification()
    environment = collect_environment_details()

    _plot_summary_metrics(segmentation_metrics, classification_metrics)

    summary = {
        "environment": environment,
        "segmentation": segmentation_metrics,
        "classification": classification_metrics,
    }

    with open(REPORT_DIR / "metrics_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
