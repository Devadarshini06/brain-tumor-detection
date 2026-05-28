from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "report"
ASSETS_DIR = REPORT_DIR / "assets"
SUMMARY_PATH = REPORT_DIR / "metrics_summary.json"
OUTPUT_PATH = REPORT_DIR / "Brain_Tumor_Project_Report_V2_Submission.docx"
DOWNLOADS_OUTPUT_PATH = Path.home() / "Downloads" / OUTPUT_PATH.name
WORKFLOW_IMAGE_PATH = ASSETS_DIR / "system_workflow_v2.png"
SCREENSHOT_PLACEHOLDER_PATHS = [
    ASSETS_DIR / "result_placeholder_1.png",
    ASSETS_DIR / "result_placeholder_2.png",
    ASSETS_DIR / "result_placeholder_3.png",
]


def load_summary() -> dict:
    with SUMMARY_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def set_run_font(run, *, size: float = 14, bold: bool = False, italic: bool = False) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def style_paragraph(
    paragraph,
    *,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    line_spacing: float = 1.5,
    space_before: float = 0,
    space_after: float = 0,
) -> None:
    paragraph.alignment = align
    fmt = paragraph.paragraph_format
    fmt.line_spacing = line_spacing
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(space_after)


def add_text_paragraph(
    document: Document,
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    size: float = 14,
    space_before: float = 0,
    space_after: float = 0,
) -> None:
    paragraph = document.add_paragraph()
    style_paragraph(paragraph, align=align, space_before=space_before, space_after=space_after)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic)


def add_bullets(document: Document, items: Iterable[str]) -> None:
    for item in items:
        add_text_paragraph(document, f"• {item}")


def add_chapter(document: Document, chapter_number: int, title: str, *, first: bool = False) -> None:
    if not first:
        document.add_page_break()
    add_text_paragraph(
        document,
        f"CHAPTER {chapter_number}",
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=14,
    )
    add_text_paragraph(
        document,
        title.upper(),
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        size=14,
    )


def add_section_heading(document: Document, title: str) -> None:
    add_text_paragraph(document, title, bold=True)


def add_subheading(document: Document, title: str) -> None:
    add_text_paragraph(document, title, bold=True)


def format_table_font(table, *, header_size: float = 11, body_size: float = 11) -> None:
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                style_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.15)
                for run in paragraph.runs:
                    set_run_font(run, size=header_size if row_index == 0 else body_size, bold=row_index == 0)


def add_table(document: Document, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = True
    header_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        header_cells[idx].text = str(header)

    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)

    format_table_font(table)
    document.add_paragraph()


def add_boxed_notes(document: Document, title: str, items: Sequence[str]) -> None:
    table = document.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]
    cell.text = ""
    paragraph = cell.paragraphs[0]
    style_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.35)
    title_run = paragraph.add_run(title + "\n")
    set_run_font(title_run, size=13, bold=True)
    for index, item in enumerate(items, start=1):
        run = paragraph.add_run(f"{index}. {item}\n")
        set_run_font(run, size=12)
    document.add_paragraph()


def add_figure(document: Document, image_path: Path, caption: str, *, width: float = 5.9) -> None:
    if not image_path.exists():
        return
    paragraph = document.add_paragraph()
    style_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0)
    paragraph.add_run().add_picture(str(image_path), width=Inches(width))

    caption_paragraph = document.add_paragraph()
    style_paragraph(caption_paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0)
    caption_run = caption_paragraph.add_run(caption)
    set_run_font(caption_run, size=12, italic=True)


def set_document_layout(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)
    section.start_type = WD_SECTION_START.NEW_PAGE

    normal_style = document.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal_style.font.size = Pt(14)

    footer = section.footer
    footer_para = footer.paragraphs[0]
    style_paragraph(footer_para, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0)
    page_run = footer_para.add_run()
    set_run_font(page_run, size=11)

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    page_run._r.extend([fld_begin, instr_text, fld_end])


def draw_box(canvas: np.ndarray, top_left: tuple[int, int], bottom_right: tuple[int, int], lines: Sequence[str]) -> None:
    cv2.rectangle(canvas, top_left, bottom_right, (226, 236, 255), thickness=-1)
    cv2.rectangle(canvas, top_left, bottom_right, (76, 112, 196), thickness=3)
    y = top_left[1] + 42
    for line in lines:
        text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        x = top_left[0] + ((bottom_right[0] - top_left[0] - text_size[0]) // 2)
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (24, 40, 72), 2, cv2.LINE_AA)
        y += 34


def draw_arrow(canvas: np.ndarray, start: tuple[int, int], end: tuple[int, int], label: str | None = None) -> None:
    cv2.arrowedLine(canvas, start, end, (64, 94, 168), 4, tipLength=0.04)
    if label:
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        x = int((start[0] + end[0] - text_size[0]) / 2)
        y = int((start[1] + end[1]) / 2) - 12
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (46, 66, 121), 2, cv2.LINE_AA)


def create_workflow_figure() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    canvas = np.full((920, 1600, 3), 255, dtype=np.uint8)

    cv2.putText(
        canvas,
        "Brain Tumor Segmentation and Classification Workflow",
        (255, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (17, 39, 85),
        3,
        cv2.LINE_AA,
    )

    boxes = [
        ((60, 180), (300, 340), ["MRI Input", "NIfTI or image"]),
        ((360, 180), (650, 340), ["Preprocessing", "normalize", "resize", "slice selection"]),
        ((710, 100), (1010, 260), ["2D U-Net", "tumor mask", "prediction"]),
        ((710, 380), (1010, 540), ["CNN Classifier", "Glioma /", "Meningioma /", "Pituitary / No Tumor"]),
        ((1080, 180), (1500, 340), ["Streamlit Interface", "original MRI", "mask, overlay", "final diagnosis"]),
        ((1080, 600), (1500, 760), ["DOCX Report", "summary", "inserted images", "download"]),
    ]

    for top_left, bottom_right, lines in boxes:
        draw_box(canvas, top_left, bottom_right, lines)

    draw_arrow(canvas, (300, 260), (360, 260))
    draw_arrow(canvas, (650, 240), (710, 180), "mask path")
    draw_arrow(canvas, (650, 280), (710, 460), "class path")
    draw_arrow(canvas, (1010, 180), (1080, 240))
    draw_arrow(canvas, (1010, 460), (1080, 300))
    draw_arrow(canvas, (1290, 340), (1290, 600), "save report")

    cv2.putText(
        canvas,
        "The interface hides segmentation visuals when the predicted class is No Tumor.",
        (255, 860),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (60, 80, 120),
        2,
        cv2.LINE_AA,
    )

    cv2.imwrite(str(WORKFLOW_IMAGE_PATH), canvas)


def create_result_placeholders() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    placeholder_titles = [
        "Insert Screenshot 1 Here",
        "Insert Screenshot 2 Here",
        "Insert Screenshot 3 Here",
    ]
    for path, title in zip(SCREENSHOT_PLACEHOLDER_PATHS, placeholder_titles):
        canvas = np.full((760, 1200, 3), 255, dtype=np.uint8)
        cv2.rectangle(canvas, (40, 40), (1160, 720), (110, 110, 110), thickness=5)
        cv2.putText(canvas, title, (330, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 40), 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "Replace this placeholder with your final project screenshot.",
            (180, 320),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (80, 80, 80),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Keep the figure number and caption in the report.",
            (280, 390),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (80, 80, 80),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(path), canvas)


def metric(value: float) -> str:
    return f"{value:.4f}"


def build_report() -> Path:
    summary = load_summary()
    environment = summary["environment"]
    segmentation = summary["segmentation"]
    classification = summary["classification"]
    class_report = classification["classification_report"]
    create_workflow_figure()
    create_result_placeholders()

    document = Document()
    set_document_layout(document)

    add_chapter(document, 1, "Introduction", first=True)
    add_section_heading(document, "1.1\tABOUT THE PROJECT")
    add_text_paragraph(
        document,
        "This project is a lightweight framework for brain tumor segmentation and classification using MRI data. "
        "It is designed as a full working application, not just a research model. "
        "The system accepts MRI volumes or image files, prepares the scan, predicts the tumor region, classifies the scan into four classes, and presents the result through a clean Streamlit interface. "
        "It also supports direct report export, so the output can be saved immediately in Word format for academic submission and presentation.",
    )
    add_text_paragraph(
        document,
        "The development focuses on practical use, clear output, and easy explanation. "
        "Instead of using a heavy and difficult pipeline, the project uses a balanced design with a U-Net for segmentation, a compact CNN for classification, and a frontend that highlights the important information for the user. "
        "This makes the project simple to run, easy to demonstrate, and strong enough for final submission.",
    )

    add_section_heading(document, "1.2\tPROBLEM STATEMENT")
    add_text_paragraph(
        document,
        "Brain tumor analysis from MRI scans is important for early diagnosis and treatment planning. "
        "Manual review of every scan takes time and depends on expert experience. "
        "Tumors can differ in size, shape, and intensity, so accurate analysis is not easy. "
        "The main project problem is to build a system that can localize the tumor region clearly, classify the scan correctly, and present the result in a form that is useful for project demonstration and documentation.",
    )

    add_subheading(document, "1.2.1\tExisting System")
    add_text_paragraph(
        document,
        "Current brain tumor analysis systems use different methods such as manual review, classical image processing, detection models, transfer learning models, and segmentation networks. "
        "Some systems are very strong in classification, while others are better in segmentation. "
        "A few systems also provide visualization support, but many of them are aimed more at research evaluation than practical student-level deployment.",
    )

    add_subheading(document, "1.2.2\tDrawbacks of Existing System")
    add_bullets(
        document,
        [
            "Some systems depend on heavy preprocessing and are difficult to explain clearly in a project report.",
            "A number of methods are strong in classification but do not produce detailed tumor masks.",
            "Some segmentation methods are accurate but slow or computationally expensive.",
            "Several research workflows are not designed with a direct user interface or ready report output.",
            "It is still difficult to convert many research ideas into a simple, working project demonstration.",
        ],
    )

    add_section_heading(document, "1.3\tOBJECTIVE")
    add_bullets(
        document,
        [
            "Build a complete brain tumor project that performs segmentation and classification in one workflow.",
            "Use a U-Net model to predict the tumor mask from MRI slices.",
            "Use a CNN classifier to label the scan as Glioma, Meningioma, Pituitary, or No Tumor.",
            "Provide a simple Streamlit interface for upload, visualization, and result display.",
            "Generate a clean Word report with figures and project results.",
            "Present the developed system in simple and practical form for final submission.",
        ],
    )

    add_section_heading(document, "1.4\tSCOPE AND LIMITATIONS OF THE STUDY")
    add_text_paragraph(
        document,
        "The scope of this study is to build a practical academic project around brain tumor analysis. "
        "The system covers data loading, preprocessing, tumor segmentation, tumor classification, web-based visualization, and report export. "
        "It supports BraTS-style segmentation data and a folder-based classification dataset.",
    )
    add_text_paragraph(document, "Limitations:", bold=True)
    add_bullets(
        document,
        [
            "The segmentation network works on 2D slices rather than full 3D volumes.",
            "Segmentation and classification are trained on different datasets.",
            "Clinical validation is outside the scope of this student project.",
            "Prediction quality depends on the quality and similarity of the input MRI data.",
        ],
    )

    add_chapter(document, 2, "Literature Survey")
    add_section_heading(document, "2.1\tINTRODUCTION ABOUT LITERATURE SURVEY")
    add_text_paragraph(
        document,
        "The earlier conference paper focused mainly on segmentation. "
        "For this final project report, the literature survey is used to understand how recent systems handle segmentation, classification, speed, and usability. "
        "The review shows that a balanced project should be accurate, easy to use, and simple to explain.",
    )

    add_section_heading(document, "2.2\tREVIEW OF LITERATURE SURVEY")
    literature_entries = [
        (
            "2.2.1\tFarhan et al. (2025)",
            "Farhan et al. proposed a Brain Tumour Diagnostics and Analysis system that supports segmentation, analysis, and interactive output in one workflow. "
            "Their work shows that brain tumor analysis becomes more useful when the user can see the output clearly. "
            "It is a strong reference for application-level design, although the architecture is more complex than a lightweight student project.",
        ),
        (
            "2.2.2\tQarni et al. (2025)",
            "Qarni et al. presented a fast brain tumor detection and segmentation framework using YOLOv11. "
            "The main advantage of their system is speed. "
            "However, the segmentation output is not as precise as a dedicated medical segmentation network, so it is less suitable when the project needs clear tumor boundaries.",
        ),
        (
            "2.2.3\tRahman and Sana (2025)",
            "Rahman and Sana developed a deep learning method for brain tumor detection and classification using multi-plane MRI scans. "
            "Their approach improves diagnostic understanding because it looks at more than one MRI view. "
            "Still, the system is more focused on detection and classification than on detailed tumor mask generation.",
        ),
        (
            "2.2.4\tParvathavarthini et al. (2025)",
            "Parvathavarthini et al. used Grad-CAM++ with YOLOv8 to improve the explanation of predictions in brain tumor detection. "
            "This is helpful because users can better understand why a model produced a result. "
            "Even so, the work is more related to detection explanation than to full tumor segmentation.",
        ),
        (
            "2.2.5\tNagaraj et al. (2025)",
            "Nagaraj et al. proposed a deep learning system with strong tumor classification performance. "
            "Their work is useful for identifying tumor categories accurately. "
            "However, it gives more attention to classification quality than to detailed region segmentation.",
        ),
        (
            "2.2.6\tGovind et al. (2025)",
            "Govind et al. classified different types of brain tumors using CNNs and transfer learning. "
            "Their model achieved reliable classification performance, showing the value of deep feature learning. "
            "The limitation is that the method depends on classification images and does not provide volumetric tumor localization.",
        ),
        (
            "2.2.7\tSolaiman et al. (2025)",
            "Solaiman et al. studied transfer learning for multi-class brain tumor classification from MRI images. "
            "Their method is useful for tumor type prediction, especially in multi-class settings. "
            "Still, the process does not include an automated segmentation stage, so the tumor position is not shown clearly.",
        ),
        (
            "2.2.8\tÜnlü et al. (2025)",
            "Ünlü et al. designed a model for brain tumor analysis using CNN and YOLOv8. "
            "The study shows that detection and class prediction can work together in a practical way. "
            "The main focus, however, is not fine-grained segmentation of the tumor area.",
        ),
        (
            "2.2.9\tHamawy et al. (2025)",
            "Hamawy et al. examined deep learning models for tumor analysis and region extraction. "
            "Their results show that modern deep learning models are powerful for medical image analysis. "
            "At the same time, the approach can become computationally expensive when extraction and refinement are heavy.",
        ),
        (
            "2.2.10\tNavya et al. (2025)",
            "Navya et al. used deep learning techniques for brain tumor detection in neurology applications. "
            "The study confirms that neural networks are effective for identifying abnormal scans. "
            "But it does not fully describe the complete segmentation process required for detailed tumor mapping.",
        ),
        (
            "2.2.11\tKavitha et al. (2025)",
            "Kavitha et al. proposed an InceptionV3-based system with tunicate optimisation for brain tumor image classification. "
            "This improves classification efficiency and shows the usefulness of optimized deep learning. "
            "However, the tumor region still needs to be defined separately, which reduces automation.",
        ),
        (
            "2.2.12\tKhan et al. (2025)",
            "Khan et al. presented a YOLO11-based method for brain tumor sectioning and MRI analysis. "
            "Their approach improves localization speed and is useful for quick screening. "
            "Still, it does not cover both detailed segmentation quality and tumor-type classification in one clear workflow.",
        ),
        (
            "2.2.13\tTiwary et al. (2025)",
            "Tiwary et al. proposed an EfficientNet-enhanced U-Net for MRI brain tumor segmentation. "
            "This work is important because it improves feature extraction inside the segmentation network and can increase mask quality. "
            "However, the architecture is more advanced and computationally heavier than a compact student project model.",
        ),
        (
            "2.2.14\tAlmufareh et al. (2024/2025)",
            "Almufareh et al. developed an automated brain tumor segmentation and classification system using YOLO-based deep learning. "
            "The study shows that a single intelligent workflow can support more than one prediction task. "
            "At the same time, YOLO-style approaches are more focused on fast localization and may not always provide the clean medical segmentation boundaries expected from U-Net-based methods.",
        ),
        (
            "2.2.15\tAsif et al. (2025)",
            "Asif et al. introduced an Attention Gate ResU-Net for automatic MRI brain tumor segmentation. "
            "The attention mechanism helps the model focus on the most important tumor region and improves feature selection. "
            "This is a strong medical segmentation idea, but the method is still focused on segmentation alone and does not include a project-level classification and reporting workflow.",
        ),
    ]
    for title, body in literature_entries:
        add_subheading(document, title)
        add_text_paragraph(document, body)

    add_text_paragraph(document, "TABLE 2.1 INFERENCES FROM LITERATURE SURVEY", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_table(
        document,
        ["Study", "Main Focus", "Strength", "Limitation", "Project Relevance"],
        [
            ["Farhan et al. (2025)", "Integrated tumor analysis", "Interactive and application-oriented", "Complex design", "Useful for frontend and reporting ideas"],
            ["Qarni et al. (2025)", "YOLOv11 detection and segmentation", "Very fast processing", "Mask precision is limited", "Useful for speed comparison"],
            ["Rahman and Sana (2025)", "Multi-plane detection and classification", "Good diagnostic coverage", "No detailed segmentation stage", "Useful for classification context"],
            ["Parvathavarthini et al. (2025)", "Grad-CAM++ and YOLOv8", "Better explanation of predictions", "Not focused on segmentation", "Useful for interpretability ideas"],
            ["Nagaraj et al. (2025)", "Deep classification", "Strong tumor category prediction", "Limited tumor region detail", "Useful for classifier motivation"],
            ["Govind et al. (2025)", "CNN and transfer learning", "Reliable classification output", "No volumetric localization", "Useful for multi-class design"],
            ["Solaiman et al. (2025)", "MRI multi-class classification", "Good class prediction", "No automated segmentation", "Useful for class probability design"],
            ["Ünlü et al. (2025)", "CNN with YOLOv8", "Practical tumor analysis flow", "Fine segmentation is limited", "Useful for combined workflow study"],
            ["Hamawy et al. (2025)", "Deep learning tumor analysis", "Strong analysis capability", "Heavy processing cost", "Useful for model selection balance"],
            ["Navya et al. (2025)", "Deep learning detection", "Shows medical AI effectiveness", "Segmentation pipeline not complete", "Useful for detection background"],
            ["Kavitha et al. (2025)", "InceptionV3 with optimization", "Efficient classification", "Needs separate tumor region definition", "Useful for classifier comparison"],
            ["Khan et al. (2025)", "YOLO11 tumor localization", "Fast localization", "Incomplete segmentation and classification workflow", "Useful for localization comparison"],
            ["Tiwary et al. (2025)", "EfficientNet-enhanced U-Net", "Strong segmentation features", "Heavier architecture", "Useful for segmentation improvement ideas"],
            ["Almufareh et al. (2024/2025)", "YOLO-based segmentation and classification", "Automated multi-task workflow", "Segmentation detail may be limited", "Useful for integrated system comparison"],
            ["Asif et al. (2025)", "Attention Gate ResU-Net", "Better tumor focus", "No project-level classification workflow", "Useful for attention-based segmentation ideas"],
        ],
    )
    add_text_paragraph(
        document,
        "The full literature survey confirms that brain tumor research is moving toward faster, smarter, and more automated deep learning systems. "
        "At the same time, the survey also shows a clear need for project-ready solutions that are accurate, visually clear, easy to explain, and practical to deploy. "
        "The present project addresses that need by using a clean implementation strategy, strong medical-image segmentation, class prediction, and report-ready output in one framework.",
    )

    add_chapter(document, 3, "System Specification")
    add_section_heading(document, "3.1\tINTRODUCTION")
    add_text_paragraph(
        document,
        "This chapter explains the hardware and software requirements for training the models and running the application. "
        "The values below match the current project setup and the evaluation environment stored in the report assets.",
    )

    add_section_heading(document, "3.2\tHARDWARE SPECIFICATION")
    add_bullets(
        document,
        [
            "Processor: Intel Core i5 or higher",
            "RAM: Minimum 8 GB",
            "Storage: Minimum 20 GB free space",
            f"GPU: CUDA-capable NVIDIA GPU recommended ({environment['gpu_name']})",
        ],
    )

    add_section_heading(document, "3.3\tSOFTWARE SPECIFICATION")
    add_bullets(
        document,
        [
            f"Programming Language: Python {environment['python_version']}",
            f"Deep Learning Framework: PyTorch {environment['torch_version']}",
            "Frontend Framework: Streamlit",
            "Medical Image Loading: nibabel",
            "Image Processing: OpenCV and NumPy",
            "Operating Environment: Windows with CUDA support",
        ],
    )

    add_section_heading(document, "3.4\tSOFTWARE DESCRIPTION")
    add_text_paragraph(
        document,
        "The application is built as a modular Python project. "
        "The segmentation model, classification model, preprocessing utilities, inference logic, frontend, and report generation are placed in separate folders. "
        "This makes the code easier to train, test, and explain in a project demonstration.",
    )

    add_section_heading(document, "3.5\tFEATURES IMPLEMENTED")
    add_bullets(
        document,
        [
            "Upload MRI scans in .nii, .nii.gz, .png, .jpg, or .jpeg format",
            "Show the original MRI slice used for inference",
            "Display the tumor segmentation mask when a tumor is detected",
            "Display the segmented tumor overlay on the MRI image",
            "Predict one of four classes: Glioma, Meningioma, Pituitary, or No Tumor",
            "Hide segmentation visuals when the predicted class is No Tumor",
            "Save a DOCX report with inserted result images",
        ],
    )

    add_section_heading(document, "3.6\tINPUT DATA SPECIFICATION")
    add_text_paragraph(
        document,
        "The project supports both medical-volume input and image input. "
        "For segmentation, BraTS-style MRI folders with image volumes and tumor masks are used. "
        "For classification, the project uses a folder-based dataset with the class names Glioma, Meningioma, Pituitary, and No Tumor. "
        "This dual-data design makes the project more flexible during development and demonstration.",
    )
    add_table(
        document,
        ["Input Type", "Supported Format", "Purpose"],
        [
            ["MRI Volume", ".nii / .nii.gz", "Used for volumetric scan loading and slice extraction"],
            ["MRI Image", ".png / .jpg / .jpeg", "Used for direct image inference"],
            ["Segmentation Mask", "BraTS segmentation label", "Used during segmentation training"],
            ["Class Folder Label", "Folder name", "Used during classification training"],
        ],
    )

    add_section_heading(document, "3.7\tMODEL AND STORAGE REQUIREMENTS")
    add_text_paragraph(
        document,
        "The project stores trained checkpoints inside the models folder and loads them during inference. "
        "This improves startup speed because the system does not need to retrain when the frontend opens. "
        "The segmentation checkpoint stores the best validation Dice score and threshold metadata, while the classification checkpoint stores the class names and the best validation accuracy.",
    )
    add_text_paragraph(
        document,
        "The storage requirement is also important because MRI datasets and result images take noticeable disk space. "
        "The report assets, confusion matrix, sample result figures, and generated Word reports are stored separately in the report folder so that the project remains organized.",
    )

    add_section_heading(document, "3.8\tDEPLOYMENT AND PERFORMANCE REQUIREMENTS")
    add_text_paragraph(
        document,
        "The system is designed to run on a normal development laptop, but GPU support improves performance during training and inference. "
        "The current environment uses an NVIDIA RTX 4060 Laptop GPU with CUDA support, which helps the models process images more quickly. "
        "Even when CUDA is not available, the project can still run on CPU for demonstration purposes.",
    )
    add_text_paragraph(
        document,
        "Performance in this project does not only mean prediction speed. "
        "It also includes responsive result display, clean image rendering, proper loading of checkpoints, and stable report creation. "
        "These practical requirements are important because a project submission should work smoothly during evaluation.",
    )

    add_section_heading(document, "3.9\tUSER INTERFACE AND OUTPUT REQUIREMENTS")
    add_text_paragraph(
        document,
        "The user interface must be simple enough for fast interaction and clear enough for explanation during viva or project review. "
        "For this reason, the system presents the original MRI, the segmentation outputs, the tumor class, and the download option in a structured layout. "
        "The output should help the user understand the prediction without needing to read raw tensors or backend logs.",
    )
    add_boxed_notes(
        document,
        "Why the Final Project Version is Better",
        [
            "The current version is more innovative because it moves beyond model training and gives a complete user-facing application.",
            "The project now includes a direct report export workflow, which makes documentation easier.",
            "The interface handles No Tumor cases more clearly, improving result quality during demonstration.",
            "The code structure is cleaner and more deployment-ready than an early prototype version.",
        ],
    )

    add_chapter(document, 4, "Proposed Method")
    add_section_heading(document, "4.1\tGAP IDENTIFIED FROM LITERATURE SURVEY")
    add_bullets(
        document,
        [
            "Most studies do not combine segmentation, classification, frontend display, and report export in one small project.",
            "Classification-only systems do not show where the tumor is present.",
            "Segmentation-only systems do not provide tumor type prediction.",
            "Many research implementations are difficult to present in a final-year project demonstration.",
        ],
    )

    add_section_heading(document, "4.2\tPROPOSED METHOD")
    add_text_paragraph(
        document,
        "The proposed method combines a 2D U-Net segmentation model and a compact CNN classifier into one working application. "
        "The uploaded MRI scan is preprocessed first. "
        "Then the segmentation model predicts the tumor mask and the classifier predicts the tumor type. "
        "Finally, the system shows the MRI image, segmentation result, classification result, and a report export option.",
    )

    add_section_heading(document, "4.3\tDATA SOURCE / INPUT PARAMETER")
    add_bullets(
        document,
        [
            "Segmentation dataset: BraTS-style MRI volumes with tumor masks",
            "Classification dataset: Folder-based MRI dataset with four class labels",
            "Segmentation input size: 240 x 240 grayscale slices",
            "Supported demo inputs: .nii, .nii.gz, .png, .jpg, .jpeg",
            "Output: tumor mask, overlay image, predicted class, and report file",
        ],
    )

    add_section_heading(document, "4.4\tTOOLS AND TECHNOLOGIES")
    add_bullets(
        document,
        [
            "PyTorch for model building, training, and inference",
            "Streamlit for the browser-based user interface",
            "nibabel for reading MRI volumes",
            "OpenCV and NumPy for preprocessing and image conversion",
            "python-docx for report generation",
        ],
    )

    add_section_heading(document, "4.5\tMODULES AND ALGORITHMS")
    add_subheading(document, "4.5.1\tPreprocessing Module")
    add_text_paragraph(
        document,
        "The preprocessing module loads the MRI file, handles volume-to-slice conversion when needed, normalizes intensity values, and resizes the input to 240 x 240. "
        "This keeps the input consistent for both models.",
    )
    add_subheading(document, "4.5.2\tSegmentation Module")
    add_text_paragraph(
        document,
        "The segmentation module uses a 2D U-Net. "
        "The network learns the tumor area from axial MRI slices and predicts a binary mask. "
        "Training uses a combination of Binary Cross-Entropy loss and Dice loss to improve overlap quality.",
    )
    add_subheading(document, "4.5.3\tClassification Module")
    add_text_paragraph(
        document,
        "The classification module uses a compact CNN with four convolution blocks and a fully connected classifier head. "
        "It predicts whether the scan belongs to Glioma, Meningioma, Pituitary, or No Tumor.",
    )
    add_subheading(document, "4.5.4\tInference and Interface Module")
    add_text_paragraph(
        document,
        "The inference module selects the most useful slice from the MRI volume, runs segmentation, runs classification, and returns the final result to the Streamlit interface. "
        "If the predicted class is No Tumor, the frontend hides the segmentation mask and overlay to keep the output clean and easy to understand.",
    )
    add_subheading(document, "4.5.5\tReport Generation Module")
    add_text_paragraph(
        document,
        "The report generation module creates a DOCX report with the original MRI image and the result images. "
        "This makes the project easier to submit and present because the output can be saved directly from the application.",
    )

    add_section_heading(document, "4.6\tALGORITHMS USED")
    add_subheading(document, "4.6.1\tU-Net Encoder-Decoder Algorithm")
    add_text_paragraph(
        document,
        "The main segmentation algorithm is U-Net. "
        "The encoder part learns deeper features from the MRI slice, and the decoder part rebuilds the tumor mask. "
        "Skip connections are used between the encoder and decoder so that important spatial details are not lost during downsampling. "
        "This is very useful in medical imaging because the model must keep fine boundary information while also learning high-level structure.",
    )
    add_subheading(document, "4.6.2\tConvolution and Feature Extraction")
    add_text_paragraph(
        document,
        "Both the segmentation model and the classification model use convolution layers to learn patterns from MRI images. "
        "These layers detect edges, textures, shapes, and tumor-specific features step by step. "
        "The classifier uses four convolution blocks with batch normalization, ReLU activation, and max pooling so that feature extraction remains stable and efficient.",
    )
    add_subheading(document, "4.6.3\tDice and Binary Cross-Entropy Loss")
    add_text_paragraph(
        document,
        "The segmentation model is trained with a combined Binary Cross-Entropy and Dice loss. "
        "Binary Cross-Entropy helps the model learn pixel-wise tumor and non-tumor differences. "
        "Dice loss improves the overlap between the predicted mask and the ground truth mask. "
        "Using both together helps the network learn more accurate tumor boundaries.",
    )
    add_subheading(document, "4.6.4\tSoftmax Classification")
    add_text_paragraph(
        document,
        "The classification model uses a softmax layer at the output stage. "
        "This converts the raw network scores into class probabilities for Glioma, Meningioma, Pituitary, and No Tumor. "
        "The class with the highest probability becomes the final prediction.",
    )
    add_subheading(document, "4.6.5\tActivation Functions")
    add_text_paragraph(
        document,
        "ReLU activation is used inside the hidden layers to make the network learn non-linear image patterns efficiently. "
        "The segmentation output uses a sigmoid function because the tumor mask is a binary prediction. "
        "These activation functions help the model stay simple, stable, and effective.",
    )
    add_subheading(document, "4.6.6\tVisualization Algorithm")
    add_text_paragraph(
        document,
        "After the mask is predicted, the system creates an overlay image by placing the tumor region on top of the original MRI slice. "
        "This step makes the result easier to understand visually and helps the user connect the classification result with the image region that matters.",
    )

    add_section_heading(document, "4.7\tIMPLEMENTATION TECHNIQUES")
    add_text_paragraph(
        document,
        "The project uses several practical implementation techniques to make the system strong, fast, and easy to present. "
        "The code is divided into modules for training, inference, frontend, and report generation. "
        "This structure keeps the project clean and easy to maintain.",
    )
    add_bullets(
        document,
        [
            "Checkpoint-based loading is used so the frontend runs quickly without retraining models.",
            "Automatic device selection allows the project to use CUDA when available.",
            "Slice preparation and normalization keep both models consistent during inference.",
            "The interface supports both MRI volumes and common image formats for flexibility.",
            "The result view hides segmentation panels for No Tumor scans to keep the output meaningful.",
            "Report generation is built directly into the workflow so project output can be saved instantly.",
        ],
    )

    add_section_heading(document, "4.8\tINNOVATION IN THE DEVELOPED SYSTEM")
    add_text_paragraph(
        document,
        "The innovation in this project comes from the way the system is developed as a practical and presentation-ready medical AI framework. "
        "The project is not limited to only training a model. "
        "It brings together segmentation, classification, clean output logic, visual explanation, and direct report generation in one lightweight workflow. "
        "This makes the developed system more useful in a final-year project setting and easier to understand by non-expert users.",
    )
    add_boxed_notes(
        document,
        "Innovation Highlights",
        [
            "The system supports both segmentation and multi-class classification in one application flow.",
            "The frontend is designed to show only meaningful output, especially for No Tumor cases.",
            "The project includes direct DOCX report export with inserted result images.",
            "The workflow is modular, so training, testing, inference, and reporting are clearly separated.",
            "The implementation balances strong deep learning performance with simple deployment and explanation.",
        ],
    )

    add_section_heading(document, "4.9\tSYSTEM WORKFLOW")
    add_text_paragraph(
        document,
        "Figure 4.1 shows the workflow of the proposed system. "
        "The data moves from MRI input to preprocessing, then to segmentation and classification, and finally to the frontend and report export stage.",
    )
    add_figure(document, WORKFLOW_IMAGE_PATH, "Figure 4.1 System workflow of the proposed project", width=6.0)

    add_section_heading(document, "4.10\tJUSTIFICATION OF CHOSEN APPROACH")
    add_bullets(
        document,
        [
            "U-Net is well suited for pixel-level medical image segmentation.",
            "A lightweight CNN keeps the classification module simple and fast.",
            "Streamlit helps convert the models into a real demonstration project quickly.",
            "The modular design makes the report, code, and frontend easier to explain.",
        ],
    )

    add_chapter(document, 5, "System Overview")
    add_section_heading(document, "5.1\tINTRODUCTION")
    add_text_paragraph(
        document,
        "This chapter describes how the project works as a complete application. "
        "The modules are connected in a simple order so that the system can be trained, tested, and demonstrated without manual pipeline changes.",
    )
    add_text_paragraph(
        document,
        "The system is designed to look modern and practical during execution. "
        "Once an MRI file is uploaded, the application processes the input, loads the trained checkpoints, creates the visual outputs, and prepares the downloadable report. "
        "This gives the project a finished and professional form instead of a notebook-only result.",
    )

    add_section_heading(document, "5.2\tMODULE DESCRIPTION")
    module_descriptions = [
        (
            "5.2.1\tData Loading and Slice Selection",
            "The system loads MRI data from either medical volumes or image files. "
            "For 3D volumes, it prepares all slices and selects the slice with the strongest tumor response or the most informative content for display.",
        ),
        (
            "5.2.2\tTumor Segmentation",
            "The U-Net model predicts a tumor mask for each slice. "
            "The mask is thresholded to create the final segmentation output and is later used to build the overlay image.",
        ),
        (
            "5.2.3\tTumor Classification",
            "The classifier receives the selected slice and predicts the tumor class. "
            "The final class is taken from the highest softmax probability among the four classes.",
        ),
        (
            "5.2.4\tResult Visualization",
            "The frontend displays the original MRI, segmentation mask, and overlay image. "
            "When the predicted class is No Tumor, the system keeps the no-tumor message and does not show segmentation visuals.",
        ),
        (
            "5.2.5\tSave Report Module",
            "The interface can export a DOCX report that includes the MRI image, segmentation outputs when available, the final prediction, and the class probabilities.",
        ),
    ]
    for title, body in module_descriptions:
        add_subheading(document, title)
        add_text_paragraph(document, body)

    add_section_heading(document, "5.3\tTECHNOLOGY")
    add_subheading(document, "5.3.1\tPyTorch and Model Files")
    add_text_paragraph(
        document,
        f"The segmentation model contains {environment['segmentation_parameters']:,} parameters and the classifier contains {environment['classification_parameters']:,} parameters. "
        "Both are loaded from saved checkpoints and used directly for inference.",
    )
    add_subheading(document, "5.3.2\tStreamlit Frontend")
    add_text_paragraph(
        document,
        "Streamlit provides the interactive interface for uploading MRI scans, viewing images, and saving the report. "
        "This keeps the project lightweight and easy to run on a local system.",
    )
    add_subheading(document, "5.3.3\tnibabel, OpenCV, and NumPy")
    add_text_paragraph(
        document,
        "nibabel handles NIfTI MRI files, while OpenCV and NumPy are used for image conversion, normalization, resizing, mask creation, and overlay generation.",
    )
    add_subheading(document, "5.3.4\tFrontend and Report Handling")
    add_text_paragraph(
        document,
        "The Streamlit interface is styled to present the MRI scan, result panels, and download section in a clean way. "
        "The report handling module creates a Word document automatically so the user can keep the result as a formal project record. "
        "This is an important practical feature because it connects model output with documentation.",
    )

    add_section_heading(document, "5.4\tEND-TO-END OPERATIONAL FLOW")
    add_text_paragraph(
        document,
        "The end-to-end flow begins when the user uploads an MRI file. "
        "The system checks the file format, loads the scan into memory, prepares the input, and routes the data into the segmentation and classification pipeline. "
        "After prediction, the interface shows the final outputs and keeps the report export ready for download. "
        "This flow helps the project look complete and reliable during demonstration.",
    )
    add_bullets(
        document,
        [
            "Step 1: Upload MRI volume or image.",
            "Step 2: Normalize and resize the input data.",
            "Step 3: Run U-Net to generate the tumor mask.",
            "Step 4: Run CNN to classify the selected MRI slice.",
            "Step 5: Render the MRI, mask, overlay, and class result.",
            "Step 6: Save the final result as a DOCX report when needed.",
        ],
    )

    add_section_heading(document, "5.5\tIMPLEMENTATION DETAILS")
    add_text_paragraph(
        document,
        "The implementation is split into reusable Python modules. "
        "The common folder contains preprocessing logic, the segmentation folder contains the U-Net implementation, the classification folder contains the CNN model, the inference folder contains the prediction pipeline, and the frontend folder contains the Streamlit application. "
        "This separation improves readability and makes the project easier to update later.",
    )
    add_text_paragraph(
        document,
        "The training scripts are also separated by task. "
        "One script is responsible for the U-Net segmentation model and another script is responsible for the classification model. "
        "This design makes the project more manageable because each task can be improved independently without breaking the rest of the system.",
    )

    add_section_heading(document, "5.6\tHOW THE FINAL VERSION IMPROVES THE PROJECT")
    add_text_paragraph(
        document,
        "The final version of the project is better than the earlier stage because it is more polished, more useful, and more innovative in development. "
        "It no longer stays at the level of a model idea or a small experimental paper. "
        "Instead, it behaves like a full application with user interaction, prediction handling, cleaner no-tumor presentation, figures for analysis, and direct documentation support.",
    )
    add_boxed_notes(
        document,
        "Improvement Highlights in the Final Version",
        [
            "Classification is now integrated with the segmentation workflow in a cleaner project structure.",
            "The user interface is more modern and easier to explain during a project review.",
            "Result handling is improved through image panels, cleaner no-tumor output, and report export.",
            "The report assets folder now supports charts, result figures, and generated documentation.",
            "The project can be shown as a developed product, not only as a research concept.",
        ],
    )

    add_section_heading(document, "5.7\tPROJECT WORKFLOW DURING DEMONSTRATION")
    add_text_paragraph(
        document,
        "During demonstration, the user can open the app, upload an MRI file, and immediately show how the system processes the scan. "
        "The interface then presents the most important outputs in a visually clear form. "
        "If the scan contains a tumor, the mask and overlay are shown. "
        "If the scan is predicted as No Tumor, the output remains clean and avoids unnecessary visual noise. "
        "This behavior makes the developed project easier to present to faculty and reviewers.",
    )

    add_section_heading(document, "5.8\tPRACTICAL VALUE OF THE SYSTEM")
    add_text_paragraph(
        document,
        "The practical value of the project comes from the fact that it combines model performance with real project usability. "
        "The user does not need to open multiple notebooks or scripts to show the result. "
        "The application, charts, and generated Word report all work together. "
        "This gives the project a stronger final impression and makes it more suitable for submission, demonstration, and future extension.",
    )

    add_chapter(document, 6, "Result of the Project")
    add_text_paragraph(
        document,
        "This chapter presents the real validation results collected from the saved checkpoints and report assets in the project workspace. "
        "The results show that the current project is strong enough for academic submission and practical demonstration.",
    )

    add_section_heading(document, "6.1\tOVERALL RESULTS")
    add_table(
        document,
        ["Metric", "Value"],
        [
            ["Segmentation mean Dice", metric(segmentation["mean_dice"])],
            ["Segmentation mean IoU", metric(segmentation["mean_iou"])],
            ["Best segmentation validation Dice", metric(segmentation["best_val_dice_from_checkpoint"])],
            ["Classification accuracy", metric(classification["accuracy"])],
            ["Classification macro precision", metric(classification["macro_precision"])],
            ["Classification macro recall", metric(classification["macro_recall"])],
            ["Classification macro F1-score", metric(classification["macro_f1"])],
        ],
    )
    add_figure(document, ASSETS_DIR / "summary_metrics.png", "Figure 6.1 Overall validation metrics", width=5.8)

    add_section_heading(document, "6.2\tSEGMENTATION RESULTS")
    add_text_paragraph(
        document,
        "The segmentation model achieved strong overlap scores on the validation subset. "
        "The best validation Dice stored in the checkpoint is 0.8959, and the mean Dice across the evaluated slices is 0.8413. "
        "These values show that the model can capture the tumor region clearly on many MRI slices.",
    )
    add_table(
        document,
        ["Segmentation Item", "Value"],
        [
            ["Patients used for indexed evaluation subset", str(segmentation["patients_used_for_index"])],
            ["Tumor-containing slices indexed", str(segmentation["total_slices"])],
            ["Validation slices", str(segmentation["validation_slices"])],
            ["Training modality", str(segmentation["modality"])],
            ["Inference threshold", str(segmentation["threshold"])],
        ],
    )
    add_figure(document, ASSETS_DIR / "segmentation_examples.png", "Figure 6.2 Sample segmentation outputs", width=5.9)
    add_figure(document, ASSETS_DIR / "segmentation_dice_histogram.png", "Figure 6.3 Segmentation Dice distribution", width=5.6)
    add_text_paragraph(
        document,
        "The qualitative examples show that the predicted masks generally follow the tumor area well. "
        "The histogram also confirms that most validation slices achieve high Dice scores, although a smaller number of difficult cases still reduce the average.",
    )

    add_section_heading(document, "6.3\tCLASSIFICATION RESULTS")
    add_text_paragraph(
        document,
        "The classification model achieved an overall accuracy of 0.8884 and a macro F1-score of 0.8927 on 1693 validation images. "
        "The strongest performance appears in the No Tumor and Pituitary classes, while the largest confusion occurs between Glioma and Meningioma.",
    )
    add_table(
        document,
        ["Class", "Precision", "Recall", "F1-score", "Support"],
        [
            ["Glioma", metric(class_report["Glioma"]["precision"]), metric(class_report["Glioma"]["recall"]), metric(class_report["Glioma"]["f1-score"]), str(int(class_report["Glioma"]["support"]))],
            ["Meningioma", metric(class_report["Meningioma"]["precision"]), metric(class_report["Meningioma"]["recall"]), metric(class_report["Meningioma"]["f1-score"]), str(int(class_report["Meningioma"]["support"]))],
            ["Pituitary", metric(class_report["Pituitary"]["precision"]), metric(class_report["Pituitary"]["recall"]), metric(class_report["Pituitary"]["f1-score"]), str(int(class_report["Pituitary"]["support"]))],
            ["No Tumor", metric(class_report["No Tumor"]["precision"]), metric(class_report["No Tumor"]["recall"]), metric(class_report["No Tumor"]["f1-score"]), str(int(class_report["No Tumor"]["support"]))],
        ],
    )
    add_figure(document, ASSETS_DIR / "classification_confusion_matrix.png", "Figure 6.4 Classification confusion matrix", width=5.6)
    add_figure(document, ASSETS_DIR / "classification_classwise_f1.png", "Figure 6.5 Class-wise F1-score", width=5.5)
    add_figure(document, ASSETS_DIR / "classification_dataset_distribution.png", "Figure 6.6 Classification dataset distribution", width=5.5)

    add_section_heading(document, "6.4\tDISCUSSION")
    add_bullets(
        document,
        [
            "The segmentation result is strong enough for project-level visualization and reporting.",
            "The classifier performs well across all four classes, especially for No Tumor and Pituitary.",
            "The main classification challenge is separating Glioma from Meningioma in some scans.",
            "The modular frontend makes the project easier to demonstrate than a research-only notebook workflow.",
            "The report export feature improves the practical value of the developed system.",
        ],
    )

    add_section_heading(document, "6.5\tRESULT OF THE PROJECT")
    add_text_paragraph(
        document,
        "The figures below are reserved for final project screenshots. "
        "You can replace the placeholders with your own screenshots from the application before submission. "
        "Each figure already has a caption area and a feature list so the presentation part of the report will look complete.",
    )

    add_figure(document, SCREENSHOT_PLACEHOLDER_PATHS[0], "Figure 6.7 Final project screenshot: upload and prediction dashboard", width=5.7)
    add_bullets(
        document,
        [
            "Shows the upload area and first screen of the application.",
            "Shows the clean user interface used for project demonstration.",
            "Shows how the MRI file is prepared before result generation.",
        ],
    )

    add_figure(document, SCREENSHOT_PLACEHOLDER_PATHS[1], "Figure 6.8 Final project screenshot: tumor detection and visualization", width=5.7)
    add_bullets(
        document,
        [
            "Shows the original MRI image, segmentation mask, and overlay output.",
            "Shows the final tumor class predicted by the model.",
            "Shows the result layout that makes the project look complete and innovative.",
        ],
    )

    add_figure(document, SCREENSHOT_PLACEHOLDER_PATHS[2], "Figure 6.9 Final project screenshot: no-tumor case or report export screen", width=5.7)
    add_bullets(
        document,
        [
            "Shows the clean output for a No Tumor case or the DOCX report export screen.",
            "Shows how the system handles final project reporting and documentation.",
            "Shows one more practical feature of the developed system for submission.",
        ],
    )

    add_chapter(document, 7, "Conclusion and Future Work")
    add_section_heading(document, "7.1\tCONCLUSION")
    add_text_paragraph(
        document,
        "This report presents a complete brain tumor segmentation and classification project built from the current codebase. "
        "The developed system combines medical image preprocessing, tumor segmentation, tumor classification, visual result presentation, and report generation in one practical workflow. "
        "The measured results show good performance for a lightweight system, with strong segmentation quality and high classification accuracy. "
        "The project is innovative in the way it converts deep learning output into a clean, user-ready application that is suitable for final submission, demonstration, and future development.",
    )

    add_section_heading(document, "7.2\tFUTURE WORK")
    future_items = [
        (
            "7.2.1\tSegmentation Refinement",
            "Future work can add better mask cleanup, connected-component filtering, and skull/background suppression to reduce false positives.",
        ),
        (
            "7.2.2\tStronger Classification Backbone",
            "The current CNN is lightweight. A pretrained model such as ResNet18 or EfficientNet could improve accuracy further.",
        ),
        (
            "7.2.3\t3D and Multi-Modal Extension",
            "A future version can use 3D U-Net or multi-modal MRI input so that the segmentation model uses more spatial context.",
        ),
        (
            "7.2.4\tBroader Evaluation and Clinical Readiness",
            "More datasets, expert review, and prospective validation would be needed before any clinical use.",
        ),
    ]
    for title, body in future_items:
        add_subheading(document, title)
        add_text_paragraph(document, body)

    add_section_heading(document, "REFERENCES")
    references = [
        "[1] A. S. Farhan, U. Manzoor, and M. Khalid, \"Brain Tumour Diagnostics and Analysis (TDA): Segmentation, Classification and Interactive Interface,\" Proc. IEEE Conf. on Artificial Intelligence (CAI), pp. 1-6, 2025.",
        "[2] A. M. Qarni, S. Anwar, and G. M. Khan, \"YOLOv11-Based Brain Tumor Detection and Segmentation for Clinical Decision Support,\" Proc. Int. Conf. on Emerging Technologies in Electronics, Computing, and Communication (ICETECC), IEEE, pp. 1-6, 2025.",
        "[3] J. U. Rahman and S. Sana, \"Deep Learning to Revolutionize Brain Tumor Detection and Classification Using Multi-Plane MRI Scans,\" Proc. Int. Conf. on Emerging Technologies in Electronics, Computing, and Communication (ICETECC), IEEE, pp. 1-6, 2025.",
        "[4] S. Parvathavarthini, V. S. Danushree, N. S. Krupa, and R. Sowndharya, \"Integrating YOLOv8 and Grad-CAM++ for Enhanced Brain Tumor Detection and Interpretation,\" Proc. Int. Conf. on Inventive Computation Technologies (ICICT), IEEE, pp. 1-6, 2025.",
        "[5] P. Nagaraj, V. Muneeswaran, B. Nikhitha, B. Visali, B. Akshitha, and B. Snehalatha, \"Deep Learning Advancement for Brain-Tumor Classification and Comprehensive Diagnosis,\" Proc. Int. Conf. on Communication, Security, and Artificial Intelligence (ICCSAI), IEEE, pp. 1-6, 2025.",
        "[6] S. R. Govind, B. Moparthi, A. S. Oliver, and M. Kituthika, \"Robust Brain Tumor Classification Using Transfer Learning and Convolutional Neural Networks,\" Proc. Int. Conf. on Pervasive Computational Technologies (ICPCT), IEEE, pp. 1-6, 2025.",
        "[7] F. Solaiman and M. Solaiman, \"Beneath the Skull: Leveraging Transfer Learning for Multi-Class Brain Tumor Classification,\" Proc. Interdisciplinary Conf. on Electrics and Computer (INTCEC), IEEE, pp. 1-6, 2025.",
        "[8] T. T. Ünlü, S. Kahraman, and M. Sezgin, \"Improved CNN and YOLOv8 Based Deep Learning Model for Brain Tumor Classification,\" Proc. Innovations in Intelligent Systems and Applications Conf. (ASYU), IEEE, pp. 1-6, 2025.",
        "[9] L. Hamawy, T. Mawed, K. Teres, A. Diab, M. Hajj-Hassan, and F. Sbeity, \"Brain Tumor Detection Using Deep Learning Models,\" Proc. Eighth Int. Conf. on Advances in Biomedical Engineering (ICABME), IEEE, pp. 1-6, 2025.",
        "[10] S. K. Navya, A. Alam, M. Z. Rahman, H. R. B. Johar, M. Shakir, and M. Z. Bellary, \"Deep Learning in Neuro-Oncology: An Approach to Brain Tumor Detection,\" Proc. Int. Conf. on New Frontiers in Communication, Automation, Management and Security (ICCAMS), IEEE, pp. 1-6, 2025.",
        "[11] T. Kavitha, M. Sathya, N. C. Rani, T. Jarin, and E. Jyotsna, \"A Tunicate Optimization Based InceptionV3 Model for Brain Tumor Classification Using MRI,\" Proc. Int. Conf. on Advances in Computing, Communication, Embedded and Secure Systems (ACCESS), IEEE, pp. 1-6, 2025.",
        "[12] M. R. Khan, U. Sutradhar, P. Sarkar, M. I. A. Imran, and S. A. Dipa, \"Deep Learning-Driven Brain Tumor Sectionalisation: Leveraging YOLO11 for MRI Analysis,\" Proc. Int. Conf. on Quantum Photonics, Artificial Intelligence, and Networking (QPAIN), IEEE, pp. 1-6, 2025.",
        "[13] P. K. Tiwary, P. Johri, A. Katiyar, and M. K. Chhipa, \"Deep Learning-Based MRI Brain Tumor Segmentation with EfficientNet-Enhanced U-Net,\" IEEE Access, vol. 13, pp. 54920-54937, 2025, DOI:10.1109/ACCESS.2025.3554405.",
        "[14] M. F. Almufareh, M. Imran, A. Khan, M. Humayun, and M. Asim, \"Automated Brain Tumor Segmentation and Classification in MRI Using YOLO-Based Deep Learning,\" IEEE Access, vol. 12, pp. 16189-16207, 2024/2025.",
        "[15] S. Asif, M. Zhao, X. Chen, and Y. Zhu, \"Attention Gate ResU-Net for Automatic MRI Brain Tumor Segmentation,\" IEEE Access, vol. 11, pp. 58533-58545, early access 2025.",
    ]
    for reference in references:
        add_text_paragraph(document, reference, size=12.5)

    document.save(str(OUTPUT_PATH))
    shutil.copyfile(OUTPUT_PATH, DOWNLOADS_OUTPUT_PATH)
    return OUTPUT_PATH


def main() -> None:
    output_path = build_report()
    print(f"Saved report to {output_path}")
    print(f"Copied report to {DOWNLOADS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
