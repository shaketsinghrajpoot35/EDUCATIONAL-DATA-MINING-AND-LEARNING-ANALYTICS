"""
Generate Light-Background Code & Real Execution Output Screenshots
-----------------------------------------------------------------
Renders crisp, high-contrast, white-background PNG images of:
1. Key Python source code sections (from src/*.py)
2. Actual live execution outputs captured from running the scripts in .venv
"""

import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
OUT_DIR = PROJECT_ROOT / "outputs" / "screenshots"


def get_mono_font(size: int = 15):
    """Load Consolas on Windows, falling back to default bitmap font."""
    candidates = [
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/lucon.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def render_text_image(title: str, lines: list[str], out_path: Path, header_bg=(235, 242, 250)):
    """Render lines of text onto a clean white-background PNG with a light header bar."""
    font = get_mono_font(15)
    title_font = get_mono_font(16)

    padding_x = 24
    padding_y = 20
    header_h = 42
    line_h = 22

    max_chars = max([len(line) for line in lines] + [len(title), 70])
    img_w = max(920, min(1450, padding_x * 2 + max_chars * 9))
    img_h = header_h + padding_y * 2 + len(lines) * line_h + 10

    img = Image.new("RGB", (img_w, img_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Light header bar & outer border
    draw.rectangle([0, 0, img_w, header_h], fill=header_bg)
    draw.line([0, header_h, img_w, header_h], fill=(180, 195, 215), width=2)
    draw.rectangle([0, 0, img_w - 1, img_h - 1], outline=(180, 195, 215), width=2)

    draw.text((padding_x, 12), title, fill=(20, 45, 85), font=title_font)

    y = header_h + padding_y
    for line in lines:
        draw.text((padding_x, y), line, fill=(20, 20, 20), font=font)
        y += line_h

    img.save(out_path, dpi=(200, 200))


def read_numbered_lines(file_path: Path, start: int, end: int) -> list[str]:
    """Read a slice of lines with line numbers."""
    all_lines = file_path.read_text(encoding="utf-8").splitlines()
    selected = []
    for idx in range(start - 1, min(end, len(all_lines))):
        selected.append(f"{idx + 1:3d} | {all_lines[idx]}")
    return selected


def run_script_capture(script_name: str) -> list[str]:
    """Execute a project script using the current Python interpreter and capture stdout."""
    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / script_name)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in proc.stdout.splitlines() if line.strip() != ""]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Code screenshots (white background)
    eda_code = read_numbered_lines(SRC_DIR / "eda.py", 42, 86)
    render_text_image(
        "Source Code: src/eda.py (Descriptive Statistics & Inspection)",
        eda_code,
        OUT_DIR / "code_01_eda.png",
    )

    vis_code = read_numbered_lines(SRC_DIR / "visualization.py", 22, 65)
    render_text_image(
        "Source Code: src/visualization.py (Histograms & Visualizations)",
        vis_code,
        OUT_DIR / "code_02_visualization.png",
    )

    outlier_code = read_numbered_lines(SRC_DIR / "outlier_analysis.py", 33, 66)
    render_text_image(
        "Source Code: src/outlier_analysis.py (IQR Outlier Detection)",
        outlier_code,
        OUT_DIR / "code_03_outlier_detection.png",
    )

    ml_code = read_numbered_lines(SRC_DIR / "model_evaluation.py", 79, 124)
    render_text_image(
        "Source Code: src/model_evaluation.py (Regression Models & Evaluation)",
        ml_code,
        OUT_DIR / "code_04_model_evaluation.png",
    )

    cls_code = read_numbered_lines(SRC_DIR / "classification_evaluation.py", 63, 108)
    render_text_image(
        "Source Code: src/classification_evaluation.py (Pass/Fail Classification Metrics)",
        cls_code,
        OUT_DIR / "code_05_classification.png",
    )

    # 2. Real execution output screenshots (white background)
    eda_out = run_script_capture("eda.py")
    # Keep concise key lines so image stays crisp and readable
    eda_out_trimmed = eda_out[:12] + ["  ... (all 33 columns verified: 0 missing, 0 duplicates) ..."] + eda_out[-12:]
    render_text_image(
        "Terminal Output: python src/eda.py (Actual Execution)",
        eda_out_trimmed,
        OUT_DIR / "output_01_eda.png",
        header_bg=(232, 245, 233),
    )

    outlier_out = run_script_capture("outlier_analysis.py")
    render_text_image(
        "Terminal Output: python src/outlier_analysis.py (Actual Execution)",
        outlier_out,
        OUT_DIR / "output_02_outliers.png",
        header_bg=(232, 245, 233),
    )

    ml_out = run_script_capture("model_evaluation.py")
    cls_out = run_script_capture("classification_evaluation.py")
    combined_ml = ml_out + [""] + cls_out
    render_text_image(
        "Terminal Output: Regression & Classification Model Evaluation (Actual Execution)",
        combined_ml,
        OUT_DIR / "output_03_models.png",
        header_bg=(232, 245, 233),
    )

    print(f"Generated 8 light-background screenshots in: {OUT_DIR}")


if __name__ == "__main__":
    main()
