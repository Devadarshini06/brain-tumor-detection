from __future__ import annotations

import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "report"
OVERLEAF_DIR = REPORT_DIR / "overleaf_paper"
FIGURES_DIR = OVERLEAF_DIR / "figures"
TEX_PATH = OVERLEAF_DIR / "main.tex"
DOCX_OUTPUT_PATH = REPORT_DIR / "Paper_2D_Final.docx"
DOWNLOAD_DOCX_PATH = Path.home() / "Downloads" / "Paper_2D_Final.docx"
DOWNLOAD_DOC_PATH = Path.home() / "Downloads" / "Paper_2D_Final.doc"

SCREENSHOT_SOURCES = [
    Path.home() / "OneDrive" / "Pictures" / "Screenshots" / "Screenshot (138).png",
    Path.home() / "OneDrive" / "Pictures" / "Screenshots" / "Screenshot (139).png",
    Path.home() / "OneDrive" / "Pictures" / "Screenshots" / "Screenshot (140).png",
]
SCREENSHOT_TARGETS = [
    FIGURES_DIR / "ui_screen_1.png",
    FIGURES_DIR / "ui_screen_2.png",
    FIGURES_DIR / "ui_screen_3.png",
]


def sync_screenshots() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for source, target in zip(SCREENSHOT_SOURCES, SCREENSHOT_TARGETS):
        if not source.exists():
            raise FileNotFoundError(f"Missing screenshot: {source}")
        shutil.copyfile(source, target)


def set_document_layout(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    section.start_type = WD_SECTION_START.NEW_PAGE

    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.font.size = Pt(12)


def add_page_number_footer(document: Document) -> None:
    footer = document.sections[0].footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(10)

    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_begin, instr_text, fld_end])


def set_run_font(run, *, size: float = 12, bold: bool = False, italic: bool = False) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def style_paragraph(paragraph, *, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after: float = 6, line_spacing: float = 1.15) -> None:
    paragraph.alignment = align
    fmt = paragraph.paragraph_format
    fmt.space_after = Pt(space_after)
    fmt.line_spacing = line_spacing


def add_text(document: Document, text: str, *, size: float = 12, bold: bool = False, italic: bool = False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after: float = 6) -> None:
    paragraph = document.add_paragraph()
    style_paragraph(paragraph, align=align, space_after=space_after)
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic)


def extract_braced(text: str, command: str) -> str:
    start = text.find(command)
    if start == -1:
        return ""
    brace_start = text.find("{", start)
    if brace_start == -1:
        return ""
    depth = 0
    chars: list[str] = []
    for index in range(brace_start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
            if depth == 1:
                continue
        elif char == "}":
            depth -= 1
            if depth == 0:
                break
        if depth >= 1:
            chars.append(char)
    return "".join(chars)


def clean_text(text: str) -> str:
    text = text.replace("~", " ")
    text = text.replace(r"\%", "%")
    text = text.replace(r"\&", "&")
    text = text.replace(r"\_", "_")
    text = text.replace(r"\times", "x")
    text = text.replace(r"\oplus", "+")
    text = re.sub(r"\\(texttt|textit|mathrm|mathbf|mathcal)\{([^{}]*)\}", r"\2", text)
    text = re.sub(r"\\cite\{[^{}]*\}", "", text)
    text = re.sub(r"Fig\.\s*\\ref\{[^{}]*\}", "the figure", text)
    text = re.sub(r"Table\s*~?\\ref\{[^{}]*\}", "the table", text)
    text = re.sub(r"\\ref\{[^{}]*\}", "", text)
    text = text.replace(r"\(", "")
    text = text.replace(r"\)", "")
    text = text.replace("{", "")
    text = text.replace("}", "")
    text = text.replace("\\", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_equation(text: str) -> str:
    text = text.strip()
    text = text.replace(r"\sum", "sum")
    text = text.replace(r"\frac", "frac")
    text = text.replace(r"\mathcal", "")
    text = text.replace("{", "")
    text = text.replace("}", "")
    text = text.replace("\\", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_authors(tex: str) -> list[tuple[str, str]]:
    pattern = re.compile(r"\\IEEEauthorblockN\{([^{}]+)\}\s*\\IEEEauthorblockA\{([^}]*)\}", re.DOTALL)
    authors: list[tuple[str, str]] = []
    for name, block in pattern.findall(tex):
        details = clean_text(block.replace("\\\\", "\n"))
        authors.append((clean_text(name), details))
    return authors


def add_title_and_authors(document: Document, tex: str) -> None:
    title = clean_text(extract_braced(tex, r"\title"))
    authors = parse_authors(tex)

    add_text(document, title, size=18, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)
    for name, details in authors:
        paragraph = document.add_paragraph()
        style_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4, line_spacing=1.0)
        run = paragraph.add_run(name)
        set_run_font(run, size=12, bold=True)
        details_run = paragraph.add_run("\n" + details.replace("\n", "\n"))
        set_run_font(details_run, size=10.5)
    document.add_paragraph()


def add_heading(document: Document, text: str, level: int) -> None:
    paragraph = document.add_paragraph()
    style_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=4)
    size = 14 if level == 1 else 12
    run = paragraph.add_run(text)
    set_run_font(run, size=size, bold=True)


def add_list_item(document: Document, text: str, *, number: int | None = None) -> None:
    prefix = f"{number}. " if number is not None else "• "
    add_text(document, prefix + clean_text(text))


def parse_tabular_rows(block: str) -> list[list[str]]:
    match = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", block, re.DOTALL)
    if not match:
        return []
    raw = match.group(1)
    rows: list[list[str]] = []
    for line in raw.splitlines():
        current = line.strip()
        if not current or current.startswith(r"\toprule") or current.startswith(r"\midrule") or current.startswith(r"\bottomrule"):
            continue
        if current.endswith(r"\\"):
            current = current[:-2].strip()
        if "&" in current:
            rows.append([clean_text(cell) for cell in current.split("&")])
    return rows


def add_table(document: Document, block: str) -> None:
    caption_match = re.search(r"\\caption\{([^{}]*)\}", block)
    rows = parse_tabular_rows(block)
    if caption_match:
        add_text(document, clean_text(caption_match.group(1)), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3)
    if not rows:
        return
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            style_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0, line_spacing=1.0)
            run = paragraph.add_run(value)
            set_run_font(run, size=10.5, bold=row_index == 0)
    document.add_paragraph()


def add_figure(document: Document, block: str) -> None:
    image_paths = re.findall(r"\\includegraphics\[.*?\]\{([^{}]+)\}", block)
    subcaptions = re.findall(r"\\subfloat\[([^]]+)\]", block)
    caption_match = re.search(r"\\caption\{([^{}]*)\}", block)

    if not image_paths:
        return

    resolved_paths = [(OVERLEAF_DIR / image_path).resolve() for image_path in image_paths]

    if len(resolved_paths) == 1:
        paragraph = document.add_paragraph()
        style_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3, line_spacing=1.0)
        paragraph.add_run().add_picture(str(resolved_paths[0]), width=Inches(6.0))
    else:
        table = document.add_table(rows=1, cols=len(resolved_paths))
        table.autofit = True
        for index, image_path in enumerate(resolved_paths):
            cell = table.cell(0, index)
            paragraph = cell.paragraphs[0]
            style_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2, line_spacing=1.0)
            paragraph.add_run().add_picture(str(image_path), width=Inches(2.0))
            if index < len(subcaptions):
                caption_paragraph = cell.add_paragraph()
                style_paragraph(caption_paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0, line_spacing=1.0)
                run = caption_paragraph.add_run(clean_text(subcaptions[index]))
                set_run_font(run, size=9, italic=True)
        document.add_paragraph()

    if caption_match:
        add_text(document, clean_text(caption_match.group(1)), size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)


def extract_bibliography_entries(tex: str) -> list[str]:
    if r"\begin{thebibliography}" not in tex:
        return []
    block = tex.split(r"\begin{thebibliography}", 1)[1].split(r"\end{thebibliography}", 1)[0]
    parts = re.split(r"\\bibitem\{[^{}]*\}", block)
    entries = [clean_text(part) for part in parts[1:] if clean_text(part)]
    return entries


def parse_body(document: Document, tex: str) -> None:
    body = tex.split(r"\begin{document}", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    lines = body.splitlines()
    index = 0
    paragraph_buffer: list[str] = []
    list_mode: str | None = None
    number_index = 1

    def flush_paragraph() -> None:
        nonlocal paragraph_buffer
        if paragraph_buffer:
            text = clean_text(" ".join(paragraph_buffer))
            if text:
                add_text(document, text)
            paragraph_buffer = []

    while index < len(lines):
        line = lines[index].strip()
        if not line or line.startswith("%"):
            flush_paragraph()
            index += 1
            continue
        if line == r"\maketitle":
            index += 1
            continue
        if line.startswith(r"\begin{abstract}"):
            flush_paragraph()
            block_lines: list[str] = []
            index += 1
            while index < len(lines) and r"\end{abstract}" not in lines[index]:
                block_lines.append(lines[index].strip())
                index += 1
            add_heading(document, "Abstract", 1)
            add_text(document, clean_text(" ".join(block_lines)))
            index += 1
            continue
        if line.startswith(r"\begin{IEEEkeywords}"):
            flush_paragraph()
            block_lines: list[str] = []
            index += 1
            while index < len(lines) and r"\end{IEEEkeywords}" not in lines[index]:
                block_lines.append(lines[index].strip())
                index += 1
            add_heading(document, "Keywords", 1)
            add_text(document, clean_text(" ".join(block_lines)))
            index += 1
            continue
        if line.startswith(r"\section{"):
            flush_paragraph()
            add_heading(document, clean_text(extract_braced(line, r"\section")), 1)
            index += 1
            continue
        if line.startswith(r"\subsection{"):
            flush_paragraph()
            add_heading(document, clean_text(extract_braced(line, r"\subsection")), 2)
            index += 1
            continue
        if line.startswith(r"\begin{itemize}"):
            flush_paragraph()
            list_mode = "bullet"
            index += 1
            continue
        if line.startswith(r"\begin{enumerate}"):
            flush_paragraph()
            list_mode = "number"
            number_index = 1
            index += 1
            continue
        if line.startswith(r"\end{itemize}") or line.startswith(r"\end{enumerate}"):
            list_mode = None
            index += 1
            continue
        if line.startswith(r"\item"):
            flush_paragraph()
            item_text = line[len(r"\item") :].strip()
            add_list_item(document, item_text, number=number_index if list_mode == "number" else None)
            if list_mode == "number":
                number_index += 1
            index += 1
            continue
        if line.startswith(r"\begin{table"):
            flush_paragraph()
            block_lines = [line]
            index += 1
            while index < len(lines):
                block_lines.append(lines[index])
                if r"\end{table}" in lines[index]:
                    break
                index += 1
            add_table(document, "\n".join(block_lines))
            index += 1
            continue
        if line.startswith(r"\begin{figure"):
            flush_paragraph()
            block_lines = [line]
            index += 1
            while index < len(lines):
                block_lines.append(lines[index])
                if r"\end{figure" in lines[index]:
                    break
                index += 1
            add_figure(document, "\n".join(block_lines))
            index += 1
            continue
        if line.startswith(r"\begin{equation}"):
            flush_paragraph()
            equation_lines: list[str] = []
            index += 1
            while index < len(lines) and r"\end{equation}" not in lines[index]:
                equation_lines.append(lines[index].strip())
                index += 1
            add_text(document, clean_equation(" ".join(equation_lines)), italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
            index += 1
            continue
        paragraph_buffer.append(line)
        index += 1

    flush_paragraph()


def add_references(document: Document, tex: str) -> None:
    add_heading(document, "References", 1)
    for idx, entry in enumerate(extract_bibliography_entries(tex), start=1):
        add_text(document, f"[{idx}] {entry}", size=10.5, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)


def save_doc_copy_via_word(docx_path: Path, doc_path: Path) -> None:
    try:
        import win32com.client  # type: ignore
    except ModuleNotFoundError:
        return

    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    try:
        document = word.Documents.Open(str(docx_path.resolve()))
        # 0 = wdFormatDocument (.doc)
        document.SaveAs(str(doc_path.resolve()), FileFormat=0)
        document.Close(False)
    finally:
        word.Quit()


def build_document() -> Path:
    sync_screenshots()
    tex = TEX_PATH.read_text(encoding="utf-8")

    document = Document()
    set_document_layout(document)
    add_page_number_footer(document)

    add_title_and_authors(document, tex)
    parse_body(document, tex)
    add_references(document, tex)

    DOCX_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(DOCX_OUTPUT_PATH))
    shutil.copyfile(DOCX_OUTPUT_PATH, DOWNLOAD_DOCX_PATH)
    save_doc_copy_via_word(DOWNLOAD_DOCX_PATH, DOWNLOAD_DOC_PATH)
    return DOCX_OUTPUT_PATH


def main() -> None:
    output = build_document()
    print(f"Saved DOCX to {output}")
    print(f"Copied DOCX to {DOWNLOAD_DOCX_PATH}")
    print(f"Saved DOC copy to {DOWNLOAD_DOC_PATH}")


if __name__ == "__main__":
    main()
