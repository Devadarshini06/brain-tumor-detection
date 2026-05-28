from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.cnn_model import BrainTumorClassifier
from common.data_utils import (
    CLASS_NAMES,
    IMAGE_SIZE,
    choose_informative_slice_index,
    image_to_uint8,
    is_nifti_file,
    load_volume,
    preprocess_slice,
)
from segmentation.unet import UNet


def create_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    base_image = cv2.cvtColor(image_to_uint8(image), cv2.COLOR_GRAY2RGB)
    colored_mask = np.zeros_like(base_image)
    colored_mask[mask > 0] = (255, 64, 64)
    return cv2.addWeighted(base_image, 0.8, colored_mask, 0.4, 0.0)


def _checkpoint_state_dict(checkpoint: object) -> Tuple[dict, dict]:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        metadata = dict(checkpoint)
        state_dict = metadata.pop("model_state_dict")
        return state_dict, metadata
    if isinstance(checkpoint, dict):
        return checkpoint, {}
    raise ValueError("Unsupported checkpoint format.")


class BrainTumorPredictor:
    def __init__(
        self,
        segmentation_model_path: str | Path | None = None,
        classification_model_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.segmentation_model_path = Path(segmentation_model_path or PROJECT_ROOT / "models" / "segmentation_model.pth")
        self.classification_model_path = Path(
            classification_model_path or PROJECT_ROOT / "models" / "classification_model.pth"
        )

        if not self.segmentation_model_path.exists():
            raise FileNotFoundError(
                f"Segmentation model not found: {self.segmentation_model_path}. "
                "Train it with training/train_segmentation.py first."
            )
        if not self.classification_model_path.exists():
            raise FileNotFoundError(
                f"Classification model not found: {self.classification_model_path}. "
                "Train it with training/train_classifier.py first."
            )

        self.segmentation_model = UNet(in_channels=1, out_channels=1).to(self.device)
        self.classification_model = BrainTumorClassifier(in_channels=1, num_classes=len(CLASS_NAMES)).to(self.device)

        segmentation_checkpoint = torch.load(self.segmentation_model_path, map_location=self.device)
        segmentation_state_dict, segmentation_metadata = _checkpoint_state_dict(segmentation_checkpoint)
        self.segmentation_model.load_state_dict(segmentation_state_dict)
        self.segmentation_model.eval()

        classification_checkpoint = torch.load(self.classification_model_path, map_location=self.device)
        classification_state_dict, classification_metadata = _checkpoint_state_dict(classification_checkpoint)
        self.classification_model.load_state_dict(classification_state_dict)
        self.classification_model.eval()

        self.image_size = tuple(segmentation_metadata.get("image_size", IMAGE_SIZE))
        self.segmentation_threshold = float(segmentation_metadata.get("threshold", 0.5))
        self.class_names = classification_metadata.get("class_names", CLASS_NAMES)

    def _prepare_slices(self, data: np.ndarray) -> Tuple[List[np.ndarray], List[int]]:
        if data.ndim == 2:
            return [data.astype(np.float32)], [0]
        if data.ndim == 4:
            data = data[..., 0]
        if data.ndim != 3:
            raise ValueError(f"Expected a 2D or 3D MRI volume, got shape {data.shape}")

        slices = [data[:, :, idx].astype(np.float32) for idx in range(data.shape[2])]
        indices = list(range(data.shape[2]))
        return slices, indices

    @torch.no_grad()
    def predict(self, input_path: str | Path) -> Dict[str, object]:
        volume = load_volume(input_path)
        raw_slices, slice_indices = self._prepare_slices(volume)
        processed_slices = np.stack([preprocess_slice(slice_, size=self.image_size) for slice_ in raw_slices], axis=0)

        batched_input = torch.from_numpy(processed_slices[:, None, :, :]).float()
        predicted_masks: List[np.ndarray] = []

        for start in range(0, batched_input.shape[0], 16):
            batch = batched_input[start : start + 16].to(self.device)
            logits = self.segmentation_model(batch)
            probabilities = torch.sigmoid(logits).cpu().numpy()[:, 0]
            predicted_masks.extend(probabilities)

        mask_probabilities = np.stack(predicted_masks, axis=0)
        binary_masks = (mask_probabilities > self.segmentation_threshold).astype(np.uint8)
        tumor_areas = binary_masks.reshape(binary_masks.shape[0], -1).sum(axis=1)

        if tumor_areas.max() > 0:
            selected_position = int(np.argmax(tumor_areas))
        else:
            selected_position = choose_informative_slice_index(volume)

        selected_slice = processed_slices[selected_position]
        selected_mask = binary_masks[selected_position]
        classification_tensor = torch.from_numpy(selected_slice[None, None, :, :]).float().to(self.device)
        classification_logits = self.classification_model(classification_tensor)
        probabilities = torch.softmax(classification_logits, dim=1).cpu().numpy()[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_class = str(self.class_names[predicted_index])
        confidence = float(probabilities[predicted_index])
        tumor_area_ratio = float(selected_mask.mean())

        return {
            "input_path": str(input_path),
            "slice_index": int(slice_indices[selected_position]),
            "original_image": image_to_uint8(selected_slice),
            "segmentation_mask": (selected_mask * 255).astype(np.uint8),
            "overlay_image": create_overlay(selected_slice, selected_mask),
            "predicted_class": predicted_class,
            "confidence": confidence,
            "class_probabilities": {
                class_name: float(probability) for class_name, probability in zip(self.class_names, probabilities)
            },
            "tumor_detected": bool(tumor_areas[selected_position] > 0),
            "tumor_area_ratio": tumor_area_ratio,
            "device": str(self.device),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on a brain MRI image or volume.")
    parser.add_argument("input_path", type=str, help="Path to a .nii, .nii.gz, .png, .jpg, or .jpeg MRI image.")
    parser.add_argument("--segmentation-model", type=str, default=str(PROJECT_ROOT / "models" / "segmentation_model.pth"))
    parser.add_argument("--classification-model", type=str, default=str(PROJECT_ROOT / "models" / "classification_model.pth"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = BrainTumorPredictor(
        segmentation_model_path=args.segmentation_model,
        classification_model_path=args.classification_model,
    )
    result = predictor.predict(args.input_path)

    print(f"Input: {result['input_path']}")
    print(f"Slice index: {result['slice_index']}")
    print(f"Tumor detected: {result['tumor_detected']}")
    print(f"Predicted class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Tumor area ratio: {result['tumor_area_ratio']:.4f}")
    for class_name, probability in result["class_probabilities"].items():
        print(f"  {class_name}: {probability:.4f}")


if __name__ == "__main__":
    main()
