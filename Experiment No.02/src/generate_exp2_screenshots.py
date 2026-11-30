"""
Generate Light-Background Code & Execution Output Screenshots for Experiment 2
------------------------------------------------------------------------------
Reuses the white-background rendering utilities from generate_light_screenshots.py
and saves all Experiment 2 screenshots under outputs/experiment2/screenshots/.
"""

import subprocess
import sys
from pathlib import Path

from generate_light_screenshots import read_numbered_lines, render_text_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
OUT_DIR = PROJECT_ROOT / "outputs" / "experiment2" / "screenshots"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. White-background code screenshots from src/experiment2_preprocessing.py
    code_imp = read_numbered_lines(SRC_DIR / "experiment2_preprocessing.py", 94, 157)
    render_text_image(
        "Source Code: src/experiment2_preprocessing.py (Missing Data, Mean Imputation & Interpolation)",
        code_imp,
        OUT_DIR / "code_exp2_01_missing_imputation.png",
    )

    code_out = read_numbered_lines(SRC_DIR / "experiment2_preprocessing.py", 159, 241)
    render_text_image(
        "Source Code: src/experiment2_preprocessing.py (Z-Score, Modified Z-Score & Winsorization)",
        code_out,
        OUT_DIR / "code_exp2_02_zscore_modified_zscore.png",
    )

    # 2. Live execution output screenshots (white background)
    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / "experiment2_preprocessing.py")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip() != ""]

    # Split output logically into two readable screenshots
    split_idx = next(
        (i for i, l in enumerate(lines) if "--- Z-Score Outliers" in l),
        len(lines) // 2,
    )
    part1 = lines[:split_idx]
    part2 = lines[split_idx:]

    # Find Imputation Comparison inside part2 if it comes after outliers
    imp_idx = next((i for i, l in enumerate(part2) if "--- Imputation Comparison" in l), None)
    out_treat_idx = next((i for i, l in enumerate(part2) if "--- Outlier Treatment Comparison" in l), None)

    if imp_idx is not None and out_treat_idx is not None:
        missing_and_imp = part1 + [""] + part2[imp_idx:out_treat_idx]
        outliers_and_treat = part2[:imp_idx] + [""] + part2[out_treat_idx:]
    else:
        missing_and_imp = part1
        outliers_and_treat = part2

    render_text_image(
        "Execution Output: Missing Value Summary, Mean Imputation & Sequential Interpolation",
        missing_and_imp,
        OUT_DIR / "output_exp2_01_missing_and_imputation.png",
        header_bg=(232, 245, 238),
    )

    render_text_image(
        "Execution Output: Z-Score, Modified Z-Score & Outlier Treatment Comparison",
        outliers_and_treat,
        OUT_DIR / "output_exp2_02_outliers_and_impact.png",
        header_bg=(232, 245, 238),
    )

    print(f"Saved Experiment 2 light-background screenshots to: {OUT_DIR}")


if __name__ == "__main__":
    main()
