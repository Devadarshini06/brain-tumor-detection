from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.cnn_model import BrainTumorClassifier
from common.data_utils import CLASS_NAMES, IMAGE_SIZE, TumorClassificationDataset, stratified_split_indices


def train_one_epoch(
    model: BrainTumorClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predictions = torch.argmax(logits, dim=1)
        total_correct += int((predictions == labels).sum().item())
        total_samples += labels.size(0)

    average_loss = total_loss / max(len(loader), 1)
    accuracy = total_correct / max(total_samples, 1)
    return average_loss, accuracy


@torch.no_grad()
def validate(
    model: BrainTumorClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        total_loss += criterion(logits, labels).item()
        predictions = torch.argmax(logits, dim=1)
        total_correct += int((predictions == labels).sum().item())
        total_samples += labels.size(0)

    average_loss = total_loss / max(len(loader), 1)
    accuracy = total_correct / max(total_samples, 1)
    return average_loss, accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the brain tumor classification CNN.")
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "dataset" / "classification"))
    parser.add_argument("--model-path", type=str, default=str(PROJECT_ROOT / "models" / "classification_model.pth"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE[0])
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Building classification dataset index from {args.data_dir}.")
    dataset_start = time.perf_counter()
    dataset = TumorClassificationDataset(data_dir=args.data_dir, image_size=(args.image_size, args.image_size))
    dataset_duration = time.perf_counter() - dataset_start
    print(f"Indexed {len(dataset)} images in {dataset_duration:.1f} seconds.")
    labels = [label for _, label in dataset.samples]
    train_indices, val_indices = stratified_split_indices(labels, validation_fraction=args.val_split, seed=args.seed)
    print(f"Train samples: {len(train_indices)} | Validation samples: {len(val_indices)}")

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = BrainTumorClassifier(in_channels=1, num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_accuracy = -1.0
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = validate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": CLASS_NAMES,
                    "image_size": [args.image_size, args.image_size],
                    "best_val_accuracy": best_val_accuracy,
                },
                model_path,
            )
            print(f"Saved best classification model to {model_path}")


if __name__ == "__main__":
    main()
