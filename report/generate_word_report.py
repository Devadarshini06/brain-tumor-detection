from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "report"
ASSETS_DIR = REPORT_DIR / "assets"
SUMMARY_PATH = REPORT_DIR / "metrics_summary.json"
OUTPUT_PATH = REPORT_DIR / "Brain_Tumor_Project_Report.docx"


def set_document_defaults(document: Document) -> None:
    styles = document.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    styles["Normal"].font.size = Pt(11)
    styles["Title"].font.name = "Calibri"
    styles["Title"].font.size = Pt(20)


def add_title_page(document: Document) -> None:
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Brain Tumor Segmentation and Classification Project Report")
    run.bold = True
    run.font.size = Pt(22)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("Generated from trained checkpoints and evaluation assets").italic = True

    document.add_paragraph()
    document.add_paragraph("Project Workspace: D:\\brain_tumor_segmentation").alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("Submission Format: Technical Project Report").alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_page_break()


def add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, header in enumerate(headers):
        table.rows[0].cells[idx].text = str(header)

    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)

    document.add_paragraph()


def add_image(document: Document, image_name: str, caption: str, width: float = 6.2) -> None:
    image_path = ASSETS_DIR / image_name
    if not image_path.exists():
        return

    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(image_path), width=Inches(width))

    caption_paragraph = document.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_run = caption_paragraph.add_run(caption)
    caption_run.italic = True


def load_summary() -> dict:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def format_float(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def main() -> None:
    summary = load_summary()
    environment = summary["environment"]
    segmentation = summary["segmentation"]
    classification = summary["classification"]
    report = classification["classification_report"]

    document = Document()
    set_document_defaults(document)
    add_title_page(document)

    document.add_heading("1. Abstract", level=1)
    document.add_paragraph(
        "This project implements an end-to-end brain tumor analysis system that accepts MRI data, "
        "segments the tumor region, classifies the tumor category, and serves the result through "
        "a Streamlit web application. The pipeline uses PyTorch models for segmentation and "
        "classification, supports MRI volumes and image files, and runs with CUDA acceleration "
        "when available."
    )

    document.add_heading("2. Problem Statement", level=1)
    document.add_paragraph(
        "The purpose of the project is to automate brain tumor detection from MRI scans by "
        "performing tumor localization and diagnostic classification in a single deployable system."
    )

    document.add_heading("3. Objectives", level=1)
    add_bullets(
        document,
        [
            "Build a web-based brain tumor detection system.",
            "Segment tumor regions from MRI input using U-Net.",
            "Classify MRI scans into Glioma, Meningioma, Pituitary, and No Tumor.",
            "Support .nii / .nii.gz medical image input.",
            "Use GPU acceleration for model execution.",
        ],
    )

    document.add_heading("4. Technology Stack", level=1)
    add_table(
        document,
        ["Component", "Value"],
        [
            ["Python", environment["python_version"]],
            ["PyTorch", environment["torch_version"]],
            ["CUDA Available", str(environment["cuda_available"])],
            ["CUDA Version", str(environment["cuda_version"])],
            ["GPU", str(environment["gpu_name"])],
            ["Platform", environment["platform"]],
            ["Frontend", "Streamlit"],
            ["Medical Volume I/O", "nibabel"],
            ["Image Processing", "OpenCV, NumPy"],
        ],
    )

    document.add_heading("5. Dataset Summary", level=1)
    document.add_paragraph("Segmentation dataset:")
    add_table(
        document,
        ["Item", "Value"],
        [
            ["BraTS patient folders available", "1251"],
            ["Patients used for evaluated checkpoint subset", str(segmentation["patients_used_for_index"])],
            ["Tumor-containing 2D slices indexed", str(segmentation["total_slices"])],
            ["Validation slices", str(segmentation["validation_slices"])],
            ["Training modality stored in checkpoint", str(segmentation["modality"])],
            ["Input image size", "240 x 240"],
        ],
    )

    document.add_paragraph("Classification dataset:")
    class_distribution = classification["class_distribution"]
    add_table(
        document,
        ["Class", "Images"],
        [
            ["Glioma", str(class_distribution["Glioma"])],
            ["Meningioma", str(class_distribution["Meningioma"])],
            ["Pituitary", str(class_distribution["Pituitary"])],
            ["No Tumor", str(class_distribution["No Tumor"])],
            ["Total", str(classification["total_images"])],
            ["Validation Images", str(classification["validation_images"])],
        ],
    )

    document.add_heading("6. Model Architecture", level=1)
    document.add_paragraph("Segmentation Model: 2D U-Net")
    add_bullets(
        document,
        [
            "Encoder-decoder architecture with skip connections.",
            "Double convolution blocks with BatchNorm and ReLU.",
            "Max pooling for downsampling and transposed convolutions for upsampling.",
            "Single-channel sigmoid output for binary tumor mask prediction.",
        ],
    )
    document.add_paragraph("Classification Model: Compact CNN")
    add_bullets(
        document,
        [
            "Four convolutional feature extraction blocks.",
            "Batch normalization, ReLU activation, and max pooling.",
            "Adaptive average pooling and fully connected classifier head.",
            "Four output classes.",
        ],
    )
    add_table(
        document,
        ["Model", "Parameter Count"],
        [
            ["Segmentation U-Net", f"{environment['segmentation_parameters']:,}"],
            ["Classification CNN", f"{environment['classification_parameters']:,}"],
        ],
    )

    document.add_heading("7. Training Configuration", level=1)
    add_table(
        document,
        ["Setting", "Value"],
        [
            ["Optimizer", "Adam"],
            ["Batch Size", "2"],
            ["Epochs", "20"],
            ["Segmentation Loss", "BCE + Dice loss"],
            ["Classification Loss", "Cross-entropy"],
            ["Validation Split", "20%"],
            ["Image Size", "240 x 240"],
            ["GPU Support", "CUDA auto-detected"],
        ],
    )

    document.add_heading("8. Quantitative Results", level=1)
    add_table(
        document,
        ["Metric", "Value"],
        [
            ["Segmentation mean Dice", format_float(segmentation["mean_dice"])],
            ["Segmentation best validation Dice", format_float(segmentation["best_val_dice_from_checkpoint"])],
            ["Segmentation mean IoU", format_float(segmentation["mean_iou"])],
            ["Classification accuracy", format_float(classification["accuracy"])],
            ["Classification macro precision", format_float(classification["macro_precision"])],
            ["Classification macro recall", format_float(classification["macro_recall"])],
            ["Classification macro F1-score", format_float(classification["macro_f1"])],
        ],
    )
    add_image(document, "summary_metrics.png", "Figure 1. Overall validation metrics")

    document.add_heading("9. Segmentation Evaluation", level=1)
    add_table(
        document,
        ["Metric", "Value"],
        [
            ["Mean Dice", format_float(segmentation["mean_dice"])],
            ["Dice Standard Deviation", format_float(segmentation["std_dice"])],
            ["Mean IoU", format_float(segmentation["mean_iou"])],
            ["Best Validation Dice Stored in Checkpoint", format_float(segmentation["best_val_dice_from_checkpoint"])],
            ["Inference Threshold", str(segmentation["threshold"])],
        ],
    )
    add_image(document, "segmentation_dice_histogram.png", "Figure 2. Segmentation Dice score distribution")
    add_image(document, "segmentation_examples.png", "Figure 3. Example segmentation outputs", width=6.5)

    document.add_heading("10. Classification Evaluation", level=1)
    add_table(
        document,
        ["Metric", "Value"],
        [
            ["Accuracy", format_float(classification["accuracy"])],
            ["Macro Precision", format_float(classification["macro_precision"])],
            ["Macro Recall", format_float(classification["macro_recall"])],
            ["Macro F1-score", format_float(classification["macro_f1"])],
            ["Validation Images", str(classification["validation_images"])],
        ],
    )
    add_image(document, "classification_dataset_distribution.png", "Figure 4. Classification dataset distribution")
    add_image(document, "classification_confusion_matrix.png", "Figure 5. Classification confusion matrix")
    add_image(document, "classification_classwise_f1.png", "Figure 6. Class-wise F1-score")

    document.add_paragraph("Class-wise classification metrics:")
    add_table(
        document,
        ["Class", "Precision", "Recall", "F1-score", "Support"],
        [
            ["Glioma", format_float(report["Glioma"]["precision"]), format_float(report["Glioma"]["recall"]), format_float(report["Glioma"]["f1-score"]), str(int(report["Glioma"]["support"]))],
            ["Meningioma", format_float(report["Meningioma"]["precision"]), format_float(report["Meningioma"]["recall"]), format_float(report["Meningioma"]["f1-score"]), str(int(report["Meningioma"]["support"]))],
            ["Pituitary", format_float(report["Pituitary"]["precision"]), format_float(report["Pituitary"]["recall"]), format_float(report["Pituitary"]["f1-score"]), str(int(report["Pituitary"]["support"]))],
            ["No Tumor", format_float(report["No Tumor"]["precision"]), format_float(report["No Tumor"]["recall"]), format_float(report["No Tumor"]["f1-score"]), str(int(report["No Tumor"]["support"]))],
        ],
    )

    document.add_heading("11. Web Application", level=1)
    add_bullets(
        document,
        [
            "Upload MRI image or NIfTI volume.",
            "Display original MRI slice.",
            "Display segmentation mask and overlay.",
            "Display predicted tumor class and confidence score.",
            "Load saved checkpoints from the models folder without retraining.",
        ],
    )

    document.add_heading("12. Strengths", level=1)
    add_bullets(
        document,
        [
            "End-to-end workflow from training to deployment.",
            "Support for medical imaging formats and web inference.",
            "Clear visual outputs for segmentation and classification.",
            "CUDA-capable model execution.",
            "Modular and maintainable codebase.",
        ],
    )

    document.add_heading("13. Limitations", level=1)
    add_bullets(
        document,
        [
            "Current checkpoints store only best metrics, not full epoch-by-epoch history.",
            "The segmentation model is 2D rather than full-volume 3D.",
            "The classifier uses a lightweight custom CNN instead of a pretrained backbone.",
            "Modality mismatch between training and inference data can reduce segmentation quality.",
            "Additional post-processing would further improve mask quality.",
        ],
    )

    document.add_heading("14. Future Work", level=1)
    add_bullets(
        document,
        [
            "Save training metrics to CSV for true learning curves in future reports.",
            "Add augmentation to both training pipelines.",
            "Train segmentation on modality-aligned data such as T1ce when required.",
            "Replace the custom CNN with ResNet18 or EfficientNet.",
            "Use segmentation-guided ROI cropping before classification.",
            "Add morphological mask cleanup and connected-component filtering.",
        ],
    )

    document.add_heading("15. Conclusion", level=1)
    document.add_paragraph(
        "The project delivers a complete brain tumor segmentation and classification system with a "
        "deployable Streamlit interface. The saved models achieved a best segmentation validation "
        f"Dice of {format_float(segmentation['best_val_dice_from_checkpoint'])}, classification "
        f"accuracy of {format_float(classification['accuracy'])}, and macro F1-score of "
        f"{format_float(classification['macro_f1'])}. These results support the project as a "
        "strong academic submission and provide a clear foundation for future model improvements."
    )

    document.add_heading("16. Reproducibility", level=1)
    document.add_paragraph("Regenerate report assets with: python report\\generate_report_assets.py")
    document.add_paragraph("Generate this Word report with: python report\\generate_word_report.py")
    document.add_paragraph("Run the application with: streamlit run frontend\\app.py")

    document.save(str(OUTPUT_PATH))
    print(f"Saved Word report to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
