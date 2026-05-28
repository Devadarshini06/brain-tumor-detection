from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_SIZE: Tuple[int, int] = (240, 240)
CLASS_NAMES: List[str] = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]

_CLASS_ALIASES: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary",
    "pituitary_tumor": "Pituitary",
    "no_tumor": "No Tumor",
    "notumor": "No Tumor",
    "no-tumor": "No Tumor",
    "no tumor": "No Tumor",
}


def is_nifti_file(path: str | Path) -> bool:
    return str(path).lower().endswith((".nii", ".nii.gz"))


def canonical_class_name(name: str) -> str | None:
    return _CLASS_ALIASES.get(name.strip().lower().replace(" ", "_"))


def load_volume(path: str | Path) -> np.ndarray:
    path = Path(path)
    if is_nifti_file(path):
        data = nib.load(str(path)).get_fdata().astype(np.float32)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Unable to read image: {path}")
        data = image.astype(np.float32)
    return np.asarray(data, dtype=np.float32)


def resize_array(array: np.ndarray, size: Tuple[int, int] = IMAGE_SIZE, is_mask: bool = False) -> np.ndarray:
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.resize(array.astype(np.float32), size, interpolation=interpolation)


def normalize_slice(image_slice: np.ndarray) -> np.ndarray:
    image_slice = np.nan_to_num(image_slice.astype(np.float32), copy=False)
    foreground = image_slice != 0
    if foreground.any():
        pixels = image_slice[foreground]
        image_slice = (image_slice - pixels.mean()) / (pixels.std() + 1e-6)
    else:
        image_slice = image_slice - image_slice.mean()

    image_slice = np.clip(image_slice, -5.0, 5.0)
    min_value = float(image_slice.min())
    max_value = float(image_slice.max())
    return (image_slice - min_value) / (max_value - min_value + 1e-6)


def preprocess_slice(image_slice: np.ndarray, size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    normalized = normalize_slice(image_slice)
    return resize_array(normalized, size=size, is_mask=False).astype(np.float32)


def prepare_mask(mask_slice: np.ndarray, size: Tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    binary_mask = (mask_slice > 0).astype(np.float32)
    return resize_array(binary_mask, size=size, is_mask=True).astype(np.float32)


def choose_informative_slice_index(volume: np.ndarray) -> int:
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim == 2:
        return 0
    if volume.ndim == 4:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise ValueError(f"Expected 2D/3D/4D input, got shape {volume.shape}")

    scores: List[float] = []
    for idx in range(volume.shape[2]):
        current_slice = volume[:, :, idx]
        nonzero = float(np.count_nonzero(current_slice))
        variance = float(np.std(current_slice))
        scores.append(nonzero + (variance * 1000.0))
    return int(np.argmax(scores))


def extract_slice(volume: np.ndarray, slice_index: int | None = None) -> np.ndarray:
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim == 2:
        return volume
    if volume.ndim == 4:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise ValueError(f"Expected 2D/3D/4D input, got shape {volume.shape}")

    if slice_index is None:
        slice_index = choose_informative_slice_index(volume)
    return volume[:, :, int(slice_index)]


def image_to_uint8(image: np.ndarray) -> np.ndarray:
    image = np.clip(image.astype(np.float32), 0.0, 1.0)
    return (image * 255.0).astype(np.uint8)


def mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.float32) > 0.5).astype(np.uint8) * 255


def find_patient_file(patient_dir: Path, suffix: str) -> Path:
    matches = sorted(patient_dir.glob(f"*_{suffix}.nii*"))
    if not matches:
        raise FileNotFoundError(f"Missing '*_{suffix}.nii*' file in {patient_dir}")
    return matches[0]


class BraTSSegmentationDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        modality: str = "flair",
        image_size: Tuple[int, int] = IMAGE_SIZE,
        tumor_only: bool = True,
        min_tumor_pixels: int = 32,
        max_patients: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.modality = modality
        self.image_size = image_size
        self.tumor_only = tumor_only
        self.min_tumor_pixels = min_tumor_pixels
        self.samples: List[Tuple[Path, Path, int]] = []

        self._cache_key: str | None = None
        self._cached_image: np.ndarray | None = None
        self._cached_mask: np.ndarray | None = None

        patient_dirs = sorted(path for path in self.data_dir.iterdir() if path.is_dir())
        if max_patients is not None:
            patient_dirs = patient_dirs[:max_patients]

        for patient_dir in patient_dirs:
            try:
                image_path = find_patient_file(patient_dir, self.modality)
                mask_path = find_patient_file(patient_dir, "seg")
            except FileNotFoundError:
                continue

            mask_volume = load_volume(mask_path)
            if mask_volume.ndim != 3:
                continue

            for slice_index in range(mask_volume.shape[2]):
                tumor_pixels = int((mask_volume[:, :, slice_index] > 0).sum())
                if self.tumor_only and tumor_pixels < self.min_tumor_pixels:
                    continue
                self.samples.append((image_path, mask_path, slice_index))

        if not self.samples:
            raise ValueError(
                f"No segmentation samples found in {self.data_dir}. "
                "Confirm the BraTS folder exists and contains segmentation masks."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _load_cached_volumes(self, image_path: Path, mask_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        cache_key = f"{image_path}|{mask_path}"
        if self._cache_key != cache_key:
            self._cached_image = load_volume(image_path)
            self._cached_mask = load_volume(mask_path)
            self._cache_key = cache_key
        return self._cached_image, self._cached_mask  # type: ignore[return-value]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path, slice_index = self.samples[index]
        image_volume, mask_volume = self._load_cached_volumes(image_path, mask_path)

        image_slice = preprocess_slice(image_volume[:, :, slice_index], size=self.image_size)
        mask_slice = prepare_mask(mask_volume[:, :, slice_index], size=self.image_size)

        image_tensor = torch.from_numpy(image_slice[None, ...]).float()
        mask_tensor = torch.from_numpy(mask_slice[None, ...]).float()
        return image_tensor, mask_tensor


class TumorClassificationDataset(Dataset):
    def __init__(self, data_dir: str | Path, image_size: Tuple[int, int] = IMAGE_SIZE) -> None:
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.class_names = CLASS_NAMES
        self.samples: List[Tuple[Path, int]] = []

        if not self.data_dir.exists():
            raise ValueError(
                f"Classification dataset folder not found: {self.data_dir}. "
                "Create class folders named glioma, meningioma, pituitary, and no_tumor."
            )

        discovered_classes = set()
        for class_dir in sorted(path for path in self.data_dir.iterdir() if path.is_dir()):
            canonical_name = canonical_class_name(class_dir.name)
            if canonical_name is None:
                continue

            class_index = CLASS_NAMES.index(canonical_name)
            discovered_classes.add(canonical_name)
            for file_path in sorted(class_dir.rglob("*")):
                if file_path.is_dir():
                    continue
                if is_nifti_file(file_path) or file_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    self.samples.append((file_path, class_index))

        missing = sorted(set(CLASS_NAMES) - discovered_classes)
        if missing:
            missing_text = ", ".join(missing)
            raise ValueError(
                "Classification dataset is incomplete. Missing class folders for: "
                f"{missing_text}."
            )

        if not self.samples:
            raise ValueError(f"No classification images found in {self.data_dir}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path, label = self.samples[index]
        image = load_volume(image_path)
        image_slice = preprocess_slice(extract_slice(image), size=self.image_size)
        image_tensor = torch.from_numpy(image_slice[None, ...]).float()
        label_tensor = torch.tensor(label, dtype=torch.long)
        return image_tensor, label_tensor


def stratified_split_indices(
    labels: Sequence[int],
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    train_indices: List[int] = []
    val_indices: List[int] = []
    label_to_indices: Dict[int, List[int]] = {}

    for idx, label in enumerate(labels):
        label_to_indices.setdefault(int(label), []).append(idx)

    rng = random.Random(seed)
    for indices in label_to_indices.values():
        rng.shuffle(indices)
        if len(indices) <= 1:
            train_indices.extend(indices)
            continue

        val_count = max(1, int(round(len(indices) * validation_fraction)))
        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    if not val_indices and train_indices:
        val_indices.append(train_indices.pop())

    return train_indices, val_indices
