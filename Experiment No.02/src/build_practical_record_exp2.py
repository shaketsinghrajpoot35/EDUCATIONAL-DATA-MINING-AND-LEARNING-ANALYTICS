"""
Build EXPERIMENT-02.docx (Standalone Experiment 2 Report Only)
-----------------------------------------------------------
Creates a clean standalone Experiment 2 practical report without the
Front Page & Index template, using the exact same A4 layout, margins,
page border, header, and light-background figures as Experiment 1.
"""

from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from build_practical_record import (
    add_body,
    add_bullet,
    add_figure,
    add_heading_1,
    add_heading_2,
    add_page_number_footer,
    add_styled_table,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DOCX = PROJECT_ROOT / "EXPERIMENT-02.docx"
EXP2_RESULTS_DIR = PROJECT_ROOT / "outputs" / "experiment2" / "results"
EXP2_GRAPHS_DIR = PROJECT_ROOT / "outputs" / "experiment2" / "graphs"
EXP2_SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "experiment2" / "screenshots"


def add_exp2_header_and_border(section) -> None:
    """Add Date, Exp: 02, Reg No header and thin page border matching Experiment 1."""
    header = section.header
    header.is_linked_to_previous = False
    section.header_distance = Inches(0.35)

    if header.paragraphs:
        header.paragraphs[0].paragraph_format.space_after = Pt(0)
        header.paragraphs[0].paragraph_format.space_before = Pt(0)

    tbl = header.add_table(rows=1, cols=3, width=Inches(6.67))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    tblPr = tbl._tbl.tblPr
    no_borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(no_borders)

    widths = [Inches(1.8), Inches(2.6), Inches(2.27)]
    texts = ["Date: 30/11/2026", "Exp: 02", "Reg No. 24BET10013"]
    aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT]

    for idx, cell in enumerate(tbl.rows[0].cells):
        cell.width = widths[idx]
        p = cell.paragraphs[0]
        p.alignment = aligns[idx]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(texts[idx])
        run.font.name = "Times New Roman"
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(0, 0, 0)

    sectPr = section._sectPr
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        f'<w:top w:val="single" w:sz="6" w:space="18" w:color="808080"/>'
        f'<w:left w:val="single" w:sz="6" w:space="18" w:color="808080"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="18" w:color="808080"/>'
        f'<w:right w:val="single" w:sz="6" w:space="18" w:color="808080"/>'
        f'</w:pgBorders>'
    )
    sectPr.append(pgBorders)


def main() -> None:
    # Load dynamic Experiment 2 CSV results
    miss_df = pd.read_csv(EXP2_RESULTS_DIR / "missing_value_summary.csv")
    imp_df = pd.read_csv(EXP2_RESULTS_DIR / "imputation_comparison.csv")
    z_df = pd.read_csv(EXP2_RESULTS_DIR / "zscore_outlier_summary.csv")
    mz_df = pd.read_csv(EXP2_RESULTS_DIR / "modified_zscore_outlier_summary.csv")
    out_treat_df = pd.read_csv(EXP2_RESULTS_DIR / "outlier_treatment_comparison.csv")
    impact_df = pd.read_csv(EXP2_RESULTS_DIR / "preprocessing_impact_summary.csv")

    # Create a fresh document without Front Page & Index
    doc = Document()
    exp2_sec = doc.sections[0]
    exp2_sec.page_width = Inches(8.27)
    exp2_sec.page_height = Inches(11.69)
    exp2_sec.left_margin = Inches(0.8)
    exp2_sec.right_margin = Inches(0.8)
    exp2_sec.top_margin = Inches(0.85)
    exp2_sec.bottom_margin = Inches(0.75)
    add_exp2_header_and_border(exp2_sec)
    add_page_number_footer(exp2_sec)

    # Experiment 2 Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(10)
    r_title = p_title.add_run("EXPERIMENT 2: DATA PREPROCESSING FOR MISSING DATA AND OUTLIERS")
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(16)
    r_title.font.color.rgb = RGBColor(0, 0, 0)

    # 1. AIM
    add_heading_1(doc, "1. AIM")
    add_body(
        doc,
        "To inspect the UCI Student Performance dataset (student-mat.csv) for missing data and outliers, "
        "handle missing values using mean imputation and sequential linear interpolation, detect and treat "
        "outliers using Z-score and Modified Z-score (MAD) analysis with Winsorization, and evaluate the "
        "impact of each preprocessing technique on dataset characteristics and subsequent analysis.",
    )

    # 2. PLATFORM / SOFTWARE
    add_heading_1(doc, "2. PLATFORM / SOFTWARE")
    add_bullet(doc, "Operating System: ", "Windows 11 (64-bit)")
    add_bullet(doc, "Programming Language: ", "Python 3.13.3 (isolated project virtual environment .venv)")
    add_bullet(doc, "IDE / Editor: ", "Visual Studio Code (Light Theme)")
    add_bullet(doc, "Core Libraries: ", "pandas, numpy, matplotlib, seaborn, Pillow, python-docx")
    add_bullet(
        doc,
        "Dataset Reused: ",
        "UCI Student Performance Dataset (dataset/student-mat.csv, 395 x 33) and controlled Experiment 2 "
        "experimental copy (dataset/student_performance_exp2.csv, random_state=42).",
    )

    # 3. THEORY
    add_heading_1(doc, "3. THEORY")
    add_body(
        doc,
        "Real-world educational datasets frequently suffer from incomplete records (missing values) and "
        "extreme observations (outliers). Preprocessing ensures statistical validity, clean visualizations, "
        "and reliable downstream machine learning models.",
    )
    add_bullet(
        doc,
        "Missing Data: ",
        "Occurs when attribute values are unrecorded (MCAR, MAR, or MNAR). Because student-mat.csv "
        "contains 0 natural missing values, 8% controlled MCAR missingness (32 cells per column across "
        "G1, G2, absences, studytime, age; 160 cells = 1.23% overall, excluding target G3) was introduced "
        "with random_state=42 for demonstration.",
    )
    add_bullet(
        doc,
        "Mean Imputation: ",
        "Replaces missing values in a numerical column with the pre-imputation arithmetic mean "
        "(e.g., G1 mean = 10.8678, G2 mean = 10.8182, absences mean = 5.7080). While simple and "
        "sample-size preserving (n=395), it artificially reduces variance (G1 variance drops from 11.0171 to 9.8215).",
    )
    add_bullet(
        doc,
        "Linear Interpolation: ",
        "Estimates missing values linearly between adjacent ordered observations. Row-wise interpolation "
        "across independent students is invalid; instead, linear interpolation was applied across each "
        "student's ordered grading sequence (G1 -> G2 -> G3), recovering 27 of 32 missing G2 scores "
        "while preserving variance (13.8273 vs original 14.1489).",
    )
    add_bullet(
        doc,
        "Outliers & Standard Z-Score: ",
        "An outlier deviates markedly from the bulk of observations. Z = (x - mean) / std_dev flags "
        "observations with |Z| > 3. On absences (mean=5.7089, std=8.0031), 6 observations exceed |Z| > 3 "
        "(up to 75 absences, Z = 8.66). However, on G2 (mean=10.7139, std=3.7615), 13 zero-grade values "
        "inflate std_dev and mask themselves (|Z| = 2.85 < 3).",
    )
    add_bullet(
        doc,
        "Modified Z-Score & MAD: ",
        "Uses robust location and scale: Modified Z-score = 0.6745 * (x - median) / MAD, where "
        "MAD = median(|x - median|), flagging |MZ| > 3.5. On G2 (median=11.0, MAD=2.0), Modified Z-score "
        "successfully detects all 13 zero-grade outliers (|MZ| = 3.71 > 3.5). When MAD = 0 (discrete "
        "columns such as failures, Dalc, traveltime, studytime), division by zero is safely guarded by "
        "setting MZ = 0.",
    )
    add_bullet(
        doc,
        "Outlier Treatment (Winsorization vs Removal): ",
        "Because extreme absences or zero grades can represent genuine student behavior, blind deletion "
        "discards valid cases. Winsorization caps extreme values at chosen percentiles (absences capped "
        "at 95th percentile = 18.0; G2 floored at 5th percentile = 5.0), retaining all 395 students "
        "while reducing absences variance from 64.0495 to 27.5214.",
    )

    # 4. METHODOLOGY
    add_heading_1(doc, "4. METHODOLOGY")
    add_bullet(doc, "Step 1 — Inspection & Experimental Copy: ", "Load student-mat.csv (read-only), verify 0 natural missing values, and create student_performance_exp2.csv (random_state=42) with 8% missingness in G1, G2, absences, studytime, and age.")
    add_bullet(doc, "Step 2 — Missing Value Imputation: ", "Compute pre-imputation means, apply mean imputation, and demonstrate sequential linear interpolation across (G1 -> G2 -> G3) for missing G2.")
    add_bullet(doc, "Step 3 — Outlier Detection: ", "Compute Z-scores (|Z| > 3) and Modified Z-scores (|MZ| > 3.5) across all 16 numerical features with safe MAD = 0 handling.")
    add_bullet(doc, "Step 4 — Outlier Handling: ", "Apply Winsorization (95th percentile cap on absences, 5th percentile floor on G2) and compare against Z-score row removal.")
    add_bullet(doc, "Step 5 — Impact & Visual Analysis: ", "Compare descriptive statistics (Mean, Median, Std Dev, Variance, Min, Max, Outlier Counts) across all stages and generate 9 white-background figures.")

    # 5. PROGRAM
    add_heading_1(doc, "5. PROGRAM")
    add_body(
        doc,
        "The Experiment 2 pipeline is implemented in src/experiment2_preprocessing.py, reusing the existing "
        "virtual environment and plotting theme while writing all Experiment 2 outputs to outputs/experiment2/.",
    )
    add_figure(
        doc,
        EXP2_SCREENSHOTS_DIR / "code_exp2_01_missing_imputation.png",
        "Figure 1: Source Code (src/experiment2_preprocessing.py) — Controlled Missingness, Mean Imputation & Sequential Interpolation",
    )
    add_figure(
        doc,
        EXP2_SCREENSHOTS_DIR / "code_exp2_02_zscore_modified_zscore.png",
        "Figure 2: Source Code (src/experiment2_preprocessing.py) — Z-Score, Modified Z-Score (Safe MAD=0) & Winsorization",
    )

    # 6. RESULT AND ANALYSIS
    add_heading_1(doc, "6. RESULT AND ANALYSIS")

    add_heading_2(doc, "6.1 Execution Output Screenshots")
    add_figure(
        doc,
        EXP2_SCREENSHOTS_DIR / "output_exp2_01_missing_and_imputation.png",
        "Figure 3: Execution Output — Missing Value Summary, Mean Imputation & Sequential Interpolation",
    )
    add_figure(
        doc,
        EXP2_SCREENSHOTS_DIR / "output_exp2_02_outliers_and_impact.png",
        "Figure 4: Execution Output — Z-Score, Modified Z-Score & Outlier Treatment Comparison",
    )

    add_heading_2(doc, "6.2 Missing-Value & Imputation Analysis")
    exp2_miss_sub = miss_df[
        (miss_df["Dataset"] == "Exp2 Copy (Controlled Missing)")
        & (miss_df["Column"].isin(["G1", "G2", "absences", "studytime", "age", "G3"]))
    ]
    add_styled_table(
        doc,
        ["Column", "Data Type", "Missing Count", "Missing %", "Role in Exp 2"],
        [
            [
                r["Column"],
                r["Dtype"],
                str(int(r["Missing_Count"])),
                f"{r['Missing_Percentage']:.2f}%",
                "Target (Untouched)" if r["Column"] == "G3" else "Controlled MCAR (8%)",
            ]
            for _, r in exp2_miss_sub.iterrows()
        ],
    )

    add_styled_table(
        doc,
        ["Variable", "Stage", "Valid", "Missing", "Mean", "Median", "Std Dev", "Variance"],
        [
            [
                r["Variable"],
                r["Stage"],
                str(int(r["Valid_Count"])),
                str(int(r["Missing_Count"])),
                f"{r['Mean']:.4f}",
                f"{r['Median']:.4f}",
                f"{r['Std_Dev']:.4f}",
                f"{r['Variance']:.4f}",
            ]
            for _, r in imp_df.iterrows()
        ],
    )

    add_figure(doc, EXP2_GRAPHS_DIR / "01_missing_values_visualization.png", "Figure 5: Missing Values Visualization (Bar Chart & Missingness Pattern Matrix)")
    add_figure(doc, EXP2_GRAPHS_DIR / "02_histogram_before_imputation.png", "Figure 6: Histograms Before Imputation (G1, G2, absences)")
    add_figure(doc, EXP2_GRAPHS_DIR / "03_histogram_after_mean_imputation.png", "Figure 7: Histograms After Mean Imputation (Spike at Mean & Reduced Variance)")
    add_figure(doc, EXP2_GRAPHS_DIR / "04_histogram_after_interpolation.png", "Figure 8: G2 After Sequential Interpolation (G1 -> G2 -> G3) & KDE Comparison")

    add_heading_2(doc, "6.3 Outlier Detection (Z-Score vs Modified Z-Score)")
    z_pos = z_df[z_df["Outlier_Count"] > 0]
    add_styled_table(
        doc,
        ["Variable (Z-Score)", "Mean", "Std Dev", "Threshold", "Outlier Count", "Outlier %"],
        [
            [r["Variable"], f"{r['Mean']:.4f}", f"{r['Std_Dev']:.4f}", r["Threshold"], str(int(r["Outlier_Count"])), f"{r['Outlier_Percentage']:.2f}%"]
            for _, r in z_pos.iterrows()
        ],
    )

    mz_pos = mz_df[mz_df["Outlier_Count"] > 0]
    add_styled_table(
        doc,
        ["Variable (Modified Z)", "Median", "MAD", "Threshold", "Outlier Count", "Outlier %"],
        [
            [r["Variable"], f"{r['Median']:.4f}", f"{r['MAD']:.4f}", r["Threshold"], str(int(r["Outlier_Count"])), f"{r['Outlier_Percentage']:.2f}%"]
            for _, r in mz_pos.iterrows()
        ],
    )

    add_figure(doc, EXP2_GRAPHS_DIR / "08_zscore_outlier_visualization.png", "Figure 9: Standard Z-Score Outlier Visualization (|Z| > 3)")
    add_figure(doc, EXP2_GRAPHS_DIR / "09_modified_zscore_outlier_visualization.png", "Figure 10: Modified Z-Score Outlier Visualization (|MZ| > 3.5)")

    add_heading_2(doc, "6.4 Outlier Handling & Preprocessing Impact Analysis")
    add_styled_table(
        doc,
        ["Variable", "Stage", "Valid", "Mean", "Median", "Std Dev", "Variance", "Min", "Max", "|Z|>3", "|MZ|>3.5"],
        [
            [
                r["Variable"],
                r["Stage"],
                str(int(r["Valid_Count"])),
                f"{r['Mean']:.2f}",
                f"{r['Median']:.2f}",
                f"{r['Std_Dev']:.2f}",
                f"{r['Variance']:.2f}",
                f"{r['Min']:.1f}",
                f"{r['Max']:.1f}",
                str(int(r["Z_Outliers_gt3"])),
                str(int(r["MZ_Outliers_gt3_5"])),
            ]
            for _, r in impact_df.iterrows()
        ],
    )

    add_figure(doc, EXP2_GRAPHS_DIR / "05_boxplot_before_outlier_treatment.png", "Figure 11: Boxplots Before Outlier Treatment (absences & G2)")
    add_figure(doc, EXP2_GRAPHS_DIR / "06_boxplot_after_outlier_treatment.png", "Figure 12: Boxplots After Winsorization (95th Pct Cap on absences, 5th Pct Floor on G2)")
    add_figure(doc, EXP2_GRAPHS_DIR / "07_comparison_original_vs_cleaned.png", "Figure 13: Comparison of Original, Mean-Imputed & Winsorized Distributions")

    add_body(
        doc,
        "Mean imputation restored completeness (395/395) but compressed variance and caused G2's Z-score "
        "outlier count to jump from 0 to 10 due to the smaller standard deviation. Sequential interpolation "
        "preserved G2's variance (13.83 vs 14.15) better than mean imputation (12.69). Winsorization "
        "eliminated extreme skew in absences (variance 64.05 -> 27.52, max 75 -> 18) without discarding "
        "any of the 395 student records.",
        bold_prefix="Impact Summary: ",
    )

    # 7. CONCLUSION
    add_heading_1(doc, "7. CONCLUSION")
    add_body(
        doc,
        "Experiment 2 successfully demonstrated missing-value imputation and outlier preprocessing on the "
        "UCI Student Performance dataset while keeping Experiment 1 completely intact. Mean imputation "
        "eliminated all 160 controlled missing cells (random_state=42) at the cost of variance compression, "
        "whereas sequential grade-period interpolation (G1 -> G2 -> G3) preserved distribution spread. "
        "Modified Z-score (|MZ| > 3.5) proved more robust than standard Z-score (|Z| > 3) by detecting "
        "13 zero-grade G2 outliers that standard Z-score missed, and Winsorization reduced absences "
        "variance by 57.0% (64.05 to 27.52) while retaining all 395 student observations.",
    )

    # 8. REFERENCES
    add_heading_1(doc, "8. REFERENCES")
    add_bullet(doc, "Dataset Reference: ", "Cortez, P., & Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance. UCI Machine Learning Repository (student-mat.csv).")
    add_bullet(doc, "Original GitHub Baseline: ", "https://github.com/VanshBakshi/Student-Performance-Prediction-System")
    add_bullet(doc, "Personal GitHub Repository: ", "https://github.com/shaketsinghrajpoot35/EDUCATIONAL-DATA-MINING")

    doc.save(str(OUT_DOCX))
    print(f"Saved combined practical record: {OUT_DOCX}")


if __name__ == "__main__":
    main()
