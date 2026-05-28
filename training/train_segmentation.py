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

from common.data_utils import BraTSSegmentationDataset, IMAGE_SIZE
from segmentation.unet import UNet


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    intersection = torch.sum(probabilities * targets)
    denominator = torch.sum(probabilities) + torch.sum(targets)
    return 1.0 - ((2.0 * intersection + smooth) / (denominator + smooth))


class BCEDiceLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets) + dice_loss(logits, targets)


def compute_dice_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    predictions = (torch.sigmoid(logits) > threshold).float()
    intersection = torch.sum(predictions * targets).item()
    denominator = torch.sum(predictions).item() + torch.sum(targets).item()
    if denominator == 0:
        return 1.0
    return float((2.0 * intersection) / denominator)


def train_one_epoch(
    model: UNet,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0

    for images, masks in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    return running_loss / max(len(loader), 1)


@torch.no_grad()
def validate(
    model: UNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0

    for images, masks in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        total_loss += criterion(logits, masks).item()
        total_dice += compute_dice_score(logits, masks)

    divisor = max(len(loader), 1)
    return total_loss / divisor, total_dice / divisor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the brain tumor segmentation U-Net.")
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "dataset" / "brats2021"))
    parser.add_argument("--model-path", type=str, default=str(PROJECT_ROOT / "models" / "segmentation_model.pth"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--modality", type=str, default="flair")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE[0])
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(
        f"Building segmentation dataset index from {args.data_dir}. "
        "This can take several minutes on the full BraTS dataset."
    )
    dataset_start = time.perf_counter()
    dataset = BraTSSegmentationDataset(
        data_dir=args.data_dir,
        modality=args.modality,
        image_size=(args.image_size, args.image_size),
        tumor_only=True,
        max_patients=args.max_patients,
    )
    dataset_duration = time.perf_counter() - dataset_start
    print(f"Indexed {len(dataset)} slices in {dataset_duration:.1f} seconds.")

    total_samples = len(dataset)
    val_size = max(1, int(total_samples * args.val_split))
    train_size = total_samples - val_size
    generator = torch.Generator().manual_seed(args.seed)
    train_subset, val_subset = torch.utils.data.random_split(dataset, [train_size, val_size], generator=generator)
    print(f"Train samples: {len(train_subset)} | Validation samples: {len(val_subset)}")

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = UNet(in_channels=1, out_channels=1).to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_dice = -1.0
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_dice = validate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_dice={val_dice:.4f}"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "modality": args.modality,
                    "image_size": [args.image_size, args.image_size],
                    "threshold": 0.5,
                    "best_val_dice": best_val_dice,
                },
                model_path,
            )
            print(f"Saved best segmentation model to {model_path}")


if __name__ == "__main__":
    main()
