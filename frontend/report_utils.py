from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Mapping

import cv2
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches


NO_TUMOR_CLASS = "No Tumor"


def build_display_result(raw_result: Mapping[str, object]) -> dict[str, object]:
    predicted_class = str(raw_result["predicted_class"])
    class_probabilities = {
        str(name): float(probability)
        for name, probability in dict(raw_result.get("class_probabilities", {})).items()
    }
    confidence = float(raw_result.get("confidence", class_probabilities.get(predicted_class, 0.0)))
    display_tumor_detected = predicted_class != NO_TUMOR_CLASS

    return {
        **dict(raw_result),
        "display_tumor_detected": display_tumor_detected,
        "display_confidence": confidence,
        "display_class_probabilities": class_probabilities,
        "display_segmentation_mask": raw_result["segmentation_mask"] if display_tumor_detected else None,
        "display_overlay_image": raw_result["overlay_image"] if display_tumor_detected else None,
    }


def _write_report_image(path: Path, image: object) -> None:
    array = np.asarray(image)
    if array.ndim == 2:
        cv2.imwrite(str(path), array)
        return
    if array.ndim == 3 and array.shape[2] == 3:
        cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
        return
    raise ValueError(f"Unsupported image shape for report export: {array.shape}")


def build_report_document(source_name: str, result: Mapping[str, object]) -> bytes:
    document = Document()
    document.add_heading("Brain Tumor Segmentation and Classification Report", level=0)
    document.add_paragraph(f"Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}")
    document.add_paragraph(f"Source file: {source_name}")

    summary_rows = [
        ("Tumor Detected", "Yes" if bool(result["display_tumor_detected"]) else "No"),
        ("Predicted Tumor Type", str(result["predicted_class"])),
        ("Confidence Score", f"{float(result['display_confidence']) * 100:.2f}%"),
    ]
    summary_table = document.add_table(rows=0, cols=2)
    summary_table.alignment = WD_TABLE_ALIGNMENT.LEFT
    summary_table.style = "Light Grid Accent 1"
    for label, value in summary_rows:
        row = summary_table.add_row().cells
        row[0].text = label
        row[1].text = value

    with TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        original_path = temp_dir_path / "original_scan.png"
        _write_report_image(original_path, result["original_image"])

        document.add_heading("Original MRI", level=1)
        document.add_picture(str(original_path), width=Inches(4.9))

        if bool(result["display_tumor_detected"]):
            segmentation_path = temp_dir_path / "segmentation_mask.png"
            overlay_path = temp_dir_path / "segmented_tumor.png"
            _write_report_image(segmentation_path, result["display_segmentation_mask"])
            _write_report_image(overlay_path, result["display_overlay_image"])

            document.add_heading("Tumor Segmentation Mask", level=1)
            document.add_picture(str(segmentation_path), width=Inches(4.9))
            document.add_heading("Segmented Tumor Overlay", level=1)
            document.add_picture(str(overlay_path), width=Inches(4.9))
        else:
            document.add_heading("Segmentation Summary", level=1)
            document.add_paragraph(
                "No tumor was detected, so the segmentation mask and overlay were hidden in the report."
            )

        document.add_heading("Class Probabilities", level=1)
        for class_name, probability in dict(result["display_class_probabilities"]).items():
            document.add_paragraph(f"{class_name}: {float(probability) * 100:.2f}%")

        output = BytesIO()
        document.save(output)
        return output.getvalue()
