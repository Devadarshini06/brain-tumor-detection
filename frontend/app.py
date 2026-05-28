from __future__ import annotations

import html
import sys
import tempfile
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.report_utils import build_display_result, build_report_document
from inference.predict import BrainTumorPredictor


APP_TITLE = "Lightweight Framework for Brain Tumor Segmentation and Classification"
THEMES = {
    "light": {
        "bg_start": "#eef4ff",
        "bg_mid": "#d9e8ff",
        "bg_end": "#a4c0f7",
        "radial_glow": "rgba(255, 255, 255, 0.92)",
        "card": "rgba(255, 255, 255, 0.9)",
        "card_strong": "rgba(255, 255, 255, 0.97)",
        "hero_bg": "linear-gradient(180deg, rgba(255, 255, 255, 0.94) 0%, rgba(246, 249, 255, 0.86) 100%)",
        "line": "rgba(65, 91, 166, 0.2)",
        "text_main": "#0f203d",
        "text_soft": "#3f5477",
        "accent": "#435bff",
        "accent_strong": "#1f8eff",
        "accent_warm": "#ff5b94",
        "shadow": "0 28px 60px rgba(56, 84, 152, 0.16)",
        "panel_border": "rgba(255, 255, 255, 0.7)",
        "empty_bg": "linear-gradient(180deg, rgba(255, 255, 255, 0.82) 0%, rgba(241, 246, 255, 0.98) 100%)",
        "track": "rgba(67, 91, 255, 0.14)",
        "code_bg": "#172033",
        "code_text": "#edf3ff",
        "button_text": "#ffffff",
        "toggle_label": "Switch to Dark Mode",
        "toggle_caption": "Light mode active",
    },
    "dark": {
        "bg_start": "#091d2f",
        "bg_mid": "#10263d",
        "bg_end": "#18395a",
        "radial_glow": "rgba(80, 129, 184, 0.2)",
        "card": "rgba(11, 24, 39, 0.84)",
        "card_strong": "rgba(12, 27, 44, 0.92)",
        "hero_bg": "linear-gradient(180deg, rgba(16, 34, 55, 0.95) 0%, rgba(10, 22, 36, 0.88) 100%)",
        "line": "rgba(143, 178, 224, 0.22)",
        "text_main": "#eef5ff",
        "text_soft": "#b6cae6",
        "accent": "#6c8cff",
        "accent_strong": "#33b0ff",
        "accent_warm": "#ff7ba7",
        "shadow": "0 28px 60px rgba(0, 0, 0, 0.32)",
        "panel_border": "rgba(145, 180, 224, 0.18)",
        "empty_bg": "linear-gradient(180deg, rgba(16, 31, 50, 0.9) 0%, rgba(10, 23, 38, 0.98) 100%)",
        "track": "rgba(108, 140, 255, 0.2)",
        "code_bg": "#09111d",
        "code_text": "#edf3ff",
        "button_text": "#ffffff",
        "toggle_label": "Switch to Light Mode",
        "toggle_caption": "Dark mode active",
    },
}


def apply_theme_css(theme_name: str) -> None:
    theme = THEMES[theme_name]
    st.markdown(
        f"""
        <style>
        :root {{
            --bg-start: {theme["bg_start"]};
            --bg-mid: {theme["bg_mid"]};
            --bg-end: {theme["bg_end"]};
            --radial-glow: {theme["radial_glow"]};
            --card: {theme["card"]};
            --card-strong: {theme["card_strong"]};
            --hero-bg: {theme["hero_bg"]};
            --line: {theme["line"]};
            --text-main: {theme["text_main"]};
            --text-soft: {theme["text_soft"]};
            --accent: {theme["accent"]};
            --accent-strong: {theme["accent_strong"]};
            --accent-warm: {theme["accent_warm"]};
            --shadow: {theme["shadow"]};
            --panel-border: {theme["panel_border"]};
            --empty-bg: {theme["empty_bg"]};
            --track: {theme["track"]};
            --code-bg: {theme["code_bg"]};
            --code-text: {theme["code_text"]};
            --button-text: {theme["button_text"]};
        }}

        [data-testid="stAppViewContainer"] {{
            color: var(--text-main);
            background:
                radial-gradient(circle at top left, var(--radial-glow) 0%, rgba(255, 255, 255, 0) 30%),
                linear-gradient(135deg, var(--bg-start) 0%, var(--bg-mid) 45%, var(--bg-end) 100%);
        }}

        [data-testid="stAppViewContainer"] .stMarkdown,
        [data-testid="stAppViewContainer"] .stMarkdown p,
        [data-testid="stAppViewContainer"] .stMarkdown li,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] *,
        [data-testid="stAppViewContainer"] .stCaption,
        [data-testid="stAppViewContainer"] .stText,
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] span,
        [data-testid="stAppViewContainer"] small,
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h4,
        [data-testid="stAppViewContainer"] h5,
        [data-testid="stAppViewContainer"] h6,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] [data-testid="stExpander"],
        [data-testid="stAppViewContainer"] [data-testid="stExpander"] *,
        [data-testid="stAppViewContainer"] [data-testid="stFileUploader"],
        [data-testid="stAppViewContainer"] [data-testid="stFileUploader"] *,
        [data-testid="stAppViewContainer"] .stAlert,
        [data-testid="stAppViewContainer"] .stAlert *,
        [data-testid="stAppViewContainer"] .st-emotion-cache-1wivap2,
        [data-testid="stAppViewContainer"] .st-emotion-cache-ue6h4q {{
            color: var(--text-main) !important;
            opacity: 1 !important;
        }}

        [data-testid="stAppViewContainer"] a {{
            color: var(--accent) !important;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="collapsedControl"] {{
            display: none;
        }}

        section[data-testid="stSidebar"] {{
            display: none;
        }}

        #MainMenu, footer {{
            visibility: hidden;
        }}

        .block-container {{
            max-width: 1180px;
            padding-top: 2.25rem;
            padding-bottom: 3rem;
        }}

        .theme-toolbar {{
            display: flex;
            justify-content: flex-start;
            align-items: center;
            margin-bottom: 0.85rem;
        }}

        .theme-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.78rem 1rem;
            border-radius: 999px;
            background: color-mix(in srgb, var(--card-strong) 86%, transparent);
            border: 1px solid color-mix(in srgb, var(--accent) 16%, var(--panel-border));
            box-shadow: 0 12px 28px rgba(74, 98, 164, 0.12);
            color: var(--text-main) !important;
            font-weight: 700;
            letter-spacing: 0.04em;
        }}

        .theme-pill::before {{
            content: "";
            width: 0.72rem;
            height: 0.72rem;
            border-radius: 999px;
            background: linear-gradient(135deg, var(--accent), var(--accent-strong));
            box-shadow: 0 0 0 0.2rem color-mix(in srgb, var(--accent) 16%, transparent);
        }}

        .hero-shell {{
            padding: 2rem 2.15rem;
            border-radius: 30px;
            background: var(--hero-bg);
            border: 1px solid var(--panel-border);
            box-shadow: var(--shadow);
            backdrop-filter: blur(14px);
        }}

        .hero-kicker {{
            color: var(--accent) !important;
            font-family: "Bahnschrift", "Aptos", "Trebuchet MS", sans-serif;
            font-size: 0.78rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            font-weight: 700;
            margin-bottom: 0.9rem;
            opacity: 1 !important;
        }}

        .hero-title {{
            color: var(--text-main) !important;
            font-family: "Bahnschrift", "Aptos Display", "Trebuchet MS", sans-serif;
            font-size: clamp(2rem, 3vw, 3.2rem);
            line-height: 1.02;
            margin: 0;
            opacity: 1 !important;
            -webkit-text-fill-color: var(--text-main);
        }}

        .hero-copy {{
            max-width: 760px;
            margin-top: 1rem;
            color: var(--text-soft) !important;
            font-size: 1rem;
            line-height: 1.75;
            opacity: 1 !important;
        }}

        .hero-chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-top: 1.15rem;
        }}

        .hero-chip {{
            padding: 0.65rem 1rem;
            border-radius: 999px;
            background: color-mix(in srgb, var(--accent) 12%, transparent);
            color: var(--text-main) !important;
            border: 1px solid color-mix(in srgb, var(--accent) 22%, transparent);
            font-size: 0.92rem;
            font-weight: 600;
            opacity: 1 !important;
        }}

        .section-title {{
            margin: 1.75rem 0 0.85rem 0;
            color: var(--text-main) !important;
            font-family: "Bahnschrift", "Aptos Display", "Trebuchet MS", sans-serif;
            font-size: 1.2rem;
            font-weight: 700;
        }}

        .upload-caption {{
            color: var(--text-soft) !important;
            margin-bottom: 0.7rem;
            opacity: 1 !important;
        }}

        [data-testid="stFileUploader"] {{
            background: var(--card-strong);
            border: 1.5px dashed color-mix(in srgb, var(--accent) 36%, transparent);
            border-radius: 26px;
            padding: 1rem 1rem 0.25rem 1rem;
            box-shadow: var(--shadow);
        }}

        [data-testid="stFileUploader"] section {{
            padding: 1rem 0.5rem;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            background: transparent;
        }}

        [data-testid="stFileUploader"] button,
        [data-testid="stFileUploader"] button * {{
            color: var(--button-text) !important;
        }}

        .upload-status {{
            margin-top: 0.9rem;
            padding: 0.95rem 1rem;
            border-radius: 22px;
            background: var(--card-strong);
            border: 1px solid var(--line);
            box-shadow: 0 14px 32px rgba(84, 109, 177, 0.12);
        }}

        .upload-status-name {{
            color: var(--text-main) !important;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }}

        .upload-status-meta {{
            color: var(--text-soft) !important;
            font-size: 0.92rem;
        }}

        .result-card {{
            min-height: 136px;
            padding: 1.1rem 1.15rem;
            border-radius: 24px;
            background: var(--card);
            border: 1px solid var(--panel-border);
            box-shadow: 0 20px 48px rgba(72, 97, 162, 0.14);
        }}

        .result-label {{
            color: var(--text-soft) !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.75rem;
            font-weight: 700;
            opacity: 1 !important;
        }}

        .result-value {{
            color: var(--text-main) !important;
            font-family: "Bahnschrift", "Aptos Display", "Trebuchet MS", sans-serif;
            font-size: 2rem;
            line-height: 1.15;
            margin-top: 0.7rem;
            font-weight: 700;
        }}

        .result-note {{
            color: var(--text-soft) !important;
            margin-top: 0.65rem;
            font-size: 0.92rem;
            line-height: 1.55;
            opacity: 1 !important;
        }}

        .panel-title {{
            color: var(--text-main) !important;
            font-family: "Bahnschrift", "Aptos Display", "Trebuchet MS", sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            margin: 0.4rem 0 0.75rem 0;
        }}

        [data-testid="stImage"] img {{
            border-radius: 24px;
            border: 1px solid var(--panel-border);
            box-shadow: 0 20px 42px rgba(72, 97, 162, 0.16);
        }}

        .empty-panel {{
            min-height: 340px;
            border-radius: 24px;
            border: 1.5px dashed color-mix(in srgb, var(--accent) 28%, transparent);
            background: var(--empty-bg);
            color: var(--text-main) !important;
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 1.5rem;
            box-shadow: 0 20px 42px rgba(72, 97, 162, 0.11);
            line-height: 1.7;
            font-weight: 600;
        }}

        .likelihood-shell {{
            margin-top: 0.2rem;
            padding: 1.1rem 1.2rem;
            border-radius: 24px;
            background: var(--card);
            border: 1px solid var(--panel-border);
            box-shadow: 0 20px 48px rgba(72, 97, 162, 0.14);
        }}

        .likelihood-note {{
            color: var(--text-soft) !important;
            margin-bottom: 1rem;
            line-height: 1.65;
            opacity: 1 !important;
        }}

        .probability-row {{
            margin-bottom: 1rem;
            padding: 0.95rem 1rem;
            border-radius: 20px;
            background: var(--card-strong);
            border: 1px solid var(--line);
            box-shadow: 0 12px 26px rgba(72, 97, 162, 0.09);
        }}

        .probability-meta {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            color: var(--text-main) !important;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }}

        .probability-track {{
            width: 100%;
            height: 10px;
            border-radius: 999px;
            overflow: hidden;
            background: var(--track);
        }}

        .probability-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(135deg, var(--accent), var(--accent-strong));
        }}

        .probability-fill--highlight {{
            background: linear-gradient(135deg, var(--accent-warm), var(--accent));
        }}

        .report-card {{
            padding: 1.2rem 1.25rem;
            border-radius: 24px;
            background: var(--card);
            border: 1px solid var(--panel-border);
            box-shadow: 0 20px 48px rgba(72, 97, 162, 0.14);
        }}

        .report-copy {{
            color: var(--text-soft) !important;
            line-height: 1.7;
            margin-bottom: 0.95rem;
            opacity: 1 !important;
        }}

        .stDownloadButton > button {{
            width: 100%;
        }}

        .stButton > button, .stDownloadButton > button {{
            border: 0;
            border-radius: 999px;
            padding: 0.78rem 1.1rem;
            background: linear-gradient(135deg, var(--accent), var(--accent-strong));
            color: var(--button-text) !important;
            font-weight: 700;
            box-shadow: 0 18px 34px rgba(76, 99, 255, 0.28);
        }}

        .stButton > button *,
        .stDownloadButton > button * {{
            color: var(--button-text) !important;
        }}

        .stButton > button:hover, .stDownloadButton > button:hover {{
            background: linear-gradient(135deg, color-mix(in srgb, var(--accent) 92%, black), color-mix(in srgb, var(--accent-strong) 92%, black));
            color: var(--button-text) !important;
        }}

        .stExpander {{
            background: var(--card-strong);
            border-radius: 18px;
            border: 1px solid var(--panel-border);
        }}

        .stAlert {{
            border-radius: 20px;
            background: var(--card-strong);
        }}

        .streamlit-expanderHeader {{
            color: var(--text-main) !important;
            font-weight: 700;
        }}

        pre, code, .stCode {{
            background: var(--code-bg) !important;
            color: var(--code-text) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title=APP_TITLE, layout="wide")
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"

current_theme = st.session_state.theme_mode
apply_theme_css(current_theme)


@st.cache_resource
def load_predictor() -> BrainTumorPredictor:
    return BrainTumorPredictor()


def save_uploaded_file(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> Path:
    suffix = "".join(Path(uploaded_file.name).suffixes) or ".tmp"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


def format_file_size(size_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    size = float(size_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size_bytes} B"


def render_summary_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">{html.escape(label)}</div>
            <div class="result-value">{html.escape(value)}</div>
            <div class="result-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bar(label: str, probability: float, highlight: bool = False) -> None:
    width = min(100.0, max(0.0, float(probability) * 100.0))
    fill_class = "probability-fill probability-fill--highlight" if highlight else "probability-fill"
    st.markdown(
        f"""
        <div class="probability-row">
            <div class="probability-meta">
                <span>{html.escape(label)}</span>
                <span>{float(probability) * 100:.2f}%</span>
            </div>
            <div class="probability-track">
                <div class="{fill_class}" style="width: {width:.2f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_media_section(title: str, image: object | None, *, clamp: bool = False) -> None:
    st.markdown(f'<div class="panel-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if image is None:
        st.markdown(
            '<div class="empty-panel">No tumor detected.<br/>The segmentation output is hidden for this scan.</div>',
            unsafe_allow_html=True,
        )
        return
    st.image(image, clamp=clamp, use_container_width=True)


def toggle_theme_mode() -> None:
    st.session_state.theme_mode = "dark" if st.session_state.theme_mode == "light" else "light"


toolbar_status_col, toolbar_button_col = st.columns([0.72, 0.28])
with toolbar_status_col:
    st.markdown(
        f'<div class="theme-toolbar"><div class="theme-pill">{html.escape(THEMES[current_theme]["toggle_caption"])}</div></div>',
        unsafe_allow_html=True,
    )
with toolbar_button_col:
    if st.button(THEMES[current_theme]["toggle_label"], key="theme_toggle", use_container_width=True):
        toggle_theme_mode()
        st.rerun()


st.markdown(
    """
    <div class="hero-shell">
        <div class="hero-kicker">MRI Analysis</div>
        <h1 class="hero-title">Lightweight Framework for Brain Tumor Segmentation and Classification</h1>
        <div class="hero-copy">
            Upload a scan, review the tumor or no-tumor view, and export a clean DOCX report that opens in Google Docs.
        </div>
        <div class="hero-chip-row">
            <div class="hero-chip">Upload MRI</div>
            <div class="hero-chip">View segmentation</div>
            <div class="hero-chip">Export DOCX</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-title">Upload MRI Scan</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="upload-caption">Click the card below to upload or drag and drop an MRI image or volume.</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload MRI image",
    type=["nii", "gz", "png", "jpg", "jpeg"],
    help="Supported formats: .nii, .nii.gz, .png, .jpg, .jpeg",
    label_visibility="collapsed",
)

with st.expander("Model assets and notes"):
    st.code(str(PROJECT_ROOT / "models" / "segmentation_model.pth"))
    st.code(str(PROJECT_ROOT / "models" / "classification_model.pth"))
    st.caption("The application loads saved checkpoints only and does not retrain inside the UI.")

if uploaded_file is None:
    st.info("Upload a file to begin inference.")
else:
    st.markdown(
        f"""
        <div class="upload-status">
            <div class="upload-status-name">{html.escape(uploaded_file.name)}</div>
            <div class="upload-status-meta">{html.escape(format_file_size(uploaded_file.size))} ready for analysis</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        predictor = load_predictor()
        temp_path = save_uploaded_file(uploaded_file)
        raw_result = predictor.predict(temp_path)
        result = build_display_result(raw_result)
        report_bytes = build_report_document(uploaded_file.name, result)

        st.markdown('<div class="section-title">Prediction Summary</div>', unsafe_allow_html=True)
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        with summary_col1:
            render_summary_card(
                "Tumor Detected",
                "Yes" if bool(result["display_tumor_detected"]) else "No",
                "This status follows the predicted tumor class so No Tumor stays visually clean.",
            )
        with summary_col2:
            render_summary_card(
                "Predicted Tumor Type",
                str(result["predicted_class"]),
                "Primary class selected from the saved classifier checkpoint.",
            )
        with summary_col3:
            render_summary_card(
                "Confidence Score",
                f"{float(result['display_confidence']) * 100:.2f}%",
                "Confidence score from the saved classifier checkpoint.",
            )

        st.markdown('<div class="section-title">Scan Visuals</div>', unsafe_allow_html=True)
        image_col1, image_col2, image_col3 = st.columns(3)
        with image_col1:
            render_media_section("Original MRI", result["original_image"], clamp=True)
        with image_col2:
            render_media_section("Tumor Segmentation Mask", result["display_segmentation_mask"], clamp=True)
        with image_col3:
            render_media_section("Segmented Tumor", result["display_overlay_image"])

        st.markdown('<div class="section-title">Classification View</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="likelihood-shell"><div class="likelihood-note">The bars below show the class probabilities returned by the classifier for the uploaded scan.</div></div>',
            unsafe_allow_html=True,
        )
        for class_name, probability in dict(result["display_class_probabilities"]).items():
            render_probability_bar(
                class_name,
                float(probability),
                highlight=class_name == str(result["predicted_class"]),
            )

        st.markdown('<div class="section-title">Report Export</div>', unsafe_allow_html=True)
        report_col1, report_col2 = st.columns([0.9, 1.1])
        with report_col1:
            st.download_button(
                "Save Report (.docx)",
                data=report_bytes,
                file_name=f"{Path(uploaded_file.name).stem}_brain_tumor_report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        with report_col2:
            st.markdown(
                """
                <div class="report-card">
                    <div class="report-copy">
                        The exported DOCX includes the MRI preview, the segmentation views when a tumor is detected,
                        and a summary block that opens cleanly in Google Docs.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    except FileNotFoundError as exc:
        st.error(str(exc))
        st.caption(
            "Train the models first with `python training/train_segmentation.py` and "
            "`python training/train_classifier.py`."
        )
    except Exception as exc:
        st.exception(exc)
    finally:
        if "temp_path" in locals() and temp_path.exists():
            temp_path.unlink(missing_ok=True)
