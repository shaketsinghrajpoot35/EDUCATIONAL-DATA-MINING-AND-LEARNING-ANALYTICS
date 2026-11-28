"""
Build Student_Performance_EDA_Practical_Record.docx
-------------------------------------------------
Loads the professor-provided template:
    Report File/Practical Record Front Page and Index.docx
Preserves the original VIT Bhopal University front page and Index page intact,
populates Row 1 of the Index table with Experiment 1, and appends the complete
practical report following the professor's handwritten formatting rules:
    1. AIM
    2. PLATFORM / SOFTWARE
    2.1 THEORY (with dynamic values, formulas, regression & classification metrics)
    3. METHODOLOGY (5 concise steps)
    4. PROGRAM (architecture, key code, light-background code screenshots, GitHub links)
    5. RESULT, ANALYSIS AND CONCLUSION (output screenshots, tables, 13 light-background graphs, analysis, conclusion)
    6. REFERENCES
"""

from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "Report File" / "Practical Record Front Page and Index.docx"
OUT_DOCX = PROJECT_ROOT / "Student_Performance_EDA_Practical_Record.docx"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"


def add_page_number_footer(section):
    """Add centered page numbers to the section footer (without linking to front page)."""
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run_prefix = p.add_run("Page ")
    run_prefix.font.name = "Calibri"
    run_prefix.font.size = Pt(10)
    run_prefix.font.color.rgb = RGBColor(60, 60, 60)

    fldSimple = OxmlElement("w:fldSimple")
    fldSimple.set(qn("w:instr"), "PAGE")
    p._p.append(fldSimple)


def add_exp_header_and_border(section):
    """Add Date, Exp.No, Reg.No header and thin page border to pages 3+ only."""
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
    texts = ["Date: 23/11/2026", "Exp: 01", "Reg No. 24BET10013"]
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


def set_cell_shading(cell, fill_hex: str):
    """Apply clean light background shading to a table cell."""
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, color="B0B8C4"):
    """Apply thin light-gray borders to a table."""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_heading_1(doc: Document, text: str):
    """Add a 14pt bold dark-navy section heading."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(20, 45, 90)
    return p


def add_heading_2(doc: Document, text: str):
    """Add a 12pt bold subsection heading."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(30, 60, 110)
    return p


def add_body(doc: Document, text: str, bold_prefix: str = None, space_after: int = 5):
    """Add an 11pt black body paragraph with optional bold prefix."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(11)
        r_pre.font.color.rgb = RGBColor(0, 0, 0)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def add_bullet(doc: Document, bold_prefix: str, text: str):
    """Add a clean bullet point without relying on template-specific styles."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.15)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    r_dot = p.add_run("• ")
    r_dot.bold = True
    r_dot.font.name = "Calibri"
    r_dot.font.size = Pt(11)
    r_dot.font.color.rgb = RGBColor(20, 45, 90)
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(11)
        r_pre.font.color.rgb = RGBColor(0, 0, 0)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]):
    """Add a clean white/light-gray academic table."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header row
    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        set_cell_shading(hdr_cells[idx], "E8EEF5")
        p = hdr_cells[idx].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(h)
        run.bold = True
        run.font.name = "Calibri"
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(15, 35, 70)

    # Data rows
    for r_idx, row in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg = "FFFFFF" if r_idx % 2 == 0 else "F8FAFC"
        for c_idx, val in enumerate(row):
            set_cell_shading(row_cells[c_idx], bg)
            p = row_cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(val))
            run.font.name = "Calibri"
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0, 0, 0)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return table


def add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.1):
    """Insert a centered white-background figure with a numbered caption."""
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r_cap = p_cap.add_run(caption)
    r_cap.italic = True
    r_cap.font.name = "Calibri"
    r_cap.font.size = Pt(10)
    r_cap.font.color.rgb = RGBColor(50, 50, 50)


def main():
    # Load dynamic results from CSVs
    stats_df = pd.read_csv(RESULTS_DIR / "descriptive_statistics.csv")
    corr_df = pd.read_csv(RESULTS_DIR / "g3_correlations.csv")
    outlier_df = pd.read_csv(RESULTS_DIR / "outlier_summary.csv")
    impact_df = pd.read_csv(RESULTS_DIR / "outlier_impact_comparison.csv")
    reg_df = pd.read_csv(RESULTS_DIR / "model_evaluation_results.csv")
    noprior_df = pd.read_csv(RESULTS_DIR / "no_prior_grades_results.csv")
    imp_df = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    cls_df = pd.read_csv(RESULTS_DIR / "classification_results.csv")

    def stat_val(var, col):
        return stats_df.loc[stats_df["Variable"] == var, col].iloc[0]

    # Open original template preserving Front Page & Index
    doc = Document(str(TEMPLATE_PATH))

    # Populate Row 2 (first empty experiment row) in Index table (Table 0)
    index_table = doc.tables[0]
    if len(index_table.rows) > 2:
        row2 = index_table.rows[2].cells
        row2[0].text = "1"
        row2[2].text = "Exploratory Data Analysis of Student Performance"
        for cell_idx in (0, 2):
            for p in row2[cell_idx].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if cell_idx == 0 else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.name = "Calibri"
                    r.font.size = Pt(10.5)

    # Start Experiment 1 on a fresh page with clean academic margins
    exp_section = doc.add_section(WD_SECTION.NEW_PAGE)
    exp_section.page_width = Inches(8.27)
    exp_section.page_height = Inches(11.69)
    exp_section.left_margin = Inches(0.8)
    exp_section.right_margin = Inches(0.8)
    exp_section.top_margin = Inches(0.85)
    exp_section.bottom_margin = Inches(0.75)
    add_exp_header_and_border(exp_section)
    add_page_number_footer(exp_section)

    # Main Experiment Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(10)
    r_title = p_title.add_run("EXPERIMENT 1: EXPLORATORY DATA ANALYSIS OF STUDENT PERFORMANCE")
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(16)
    r_title.font.color.rgb = RGBColor(15, 35, 80)

    # ---------------------------------------------------------
    # 1. AIM
    # ---------------------------------------------------------
    add_heading_1(doc, "1. AIM")
    add_body(
        doc,
        "Perform exploratory data analysis on student performance data to understand academic score "
        "distributions, relationships among variables, descriptive statistics, and potential outliers.",
    )

    # ---------------------------------------------------------
    # 2. PLATFORM / SOFTWARE
    # ---------------------------------------------------------
    add_heading_1(doc, "2. PLATFORM / SOFTWARE")
    add_bullet(doc, "Operating System: ", "Windows 11")
    add_bullet(doc, "IDE / Code Editor: ", "Visual Studio Code (VS Code)")
    add_bullet(doc, "Programming Language: ", "Python 3.13.3 (virtual environment .venv)")
    add_bullet(doc, "Libraries Used: ", "Pandas (data manipulation), NumPy (numerical computation), Matplotlib & Seaborn (light-theme visualization), and Scikit-learn (regression and classification modeling & evaluation).")

    # ---------------------------------------------------------
    # 2.1 THEORY (WITH DYNAMIC VALUES)
    # ---------------------------------------------------------
    add_heading_1(doc, "2.1 THEORY")
    add_body(
        doc,
        "Exploratory Data Analysis (EDA) is the systematic process of inspecting, summarizing, and visualizing "
        "a dataset to discover underlying patterns, check data quality, identify anomalies, and guide predictive modeling. "
        "In this experiment, we analyze the UCI Student Performance Mathematics dataset (student-mat.csv) sourced from "
        "GitHub (VanshBakshi/Student-Performance-Prediction-System), which contains 395 student records and 33 attributes "
        "(16 numerical, 17 categorical) with 0 missing values and 0 duplicate rows. The target variable is the final "
        "Mathematics grade G3 (scale 0 to 20).",
    )

    add_heading_2(doc, "A. Descriptive Statistics (with Computed Dataset Values)")
    add_bullet(
        doc,
        "Mean (x̄ = Σxᵢ / n): ",
        f"Arithmetic average of observations. For final grade G3 (n = 395), the mean is {stat_val('G3', 'Mean')}. "
        f"For G1 and G2, the means are {stat_val('G1', 'Mean')} and {stat_val('G2', 'Mean')}.",
    )
    add_bullet(
        doc,
        "Median (Q2): ",
        f"Middle value when data is sorted. For G3, G2, and G1, the median is {stat_val('G3', 'Median')}. "
        f"For absences, the median is {stat_val('absences', 'Median')} compared to a mean of {stat_val('absences', 'Mean')}.",
    )
    add_bullet(
        doc,
        "Mode: ",
        f"Most frequently occurring value. The mode of G3 is {stat_val('G3', 'Mode')}, studytime is {stat_val('studytime', 'Mode')}, and absences is {stat_val('absences', 'Mode')}.",
    )
    add_bullet(
        doc,
        "Variance (s² = Σ(xᵢ - x̄)² / (n - 1)) & Standard Deviation (s = √s²): ",
        f"Measure spread around the mean. G3 has a variance of {stat_val('G3', 'Variance')} and standard deviation of {stat_val('G3', 'Std_Dev')}. "
        f"Absences has a high variance of {stat_val('absences', 'Variance')} (Std Dev = {stat_val('absences', 'Std_Dev')}) due to extreme values.",
    )
    add_bullet(
        doc,
        "Quartiles (Q1, Q2, Q3) & Range: ",
        f"Divide sorted data into four equal parts. For G3: Min = {stat_val('G3', 'Min')}, Q1 (25%) = {stat_val('G3', 'Q1_25%')}, "
        f"Median = {stat_val('G3', 'Q2_50%')}, Q3 (75%) = {stat_val('G3', 'Q3_75%')}, Max = {stat_val('G3', 'Max')}, Range = {stat_val('G3', 'Range')}.",
    )

    add_heading_2(doc, "B. Visualization & Correlation Theory")
    add_bullet(doc, "Histogram: ", "Groups numerical values into bins to show frequency distribution, central tendency, and skewness (G3 skewness = -0.7327).")
    add_bullet(doc, "Boxplot: ", "Displays the five-number summary (Min, Q1, Median, Q3, Max) and highlights outlier points beyond the whiskers.")
    add_bullet(doc, "Scatter Plot & Pearson Correlation (r): ", "Scatter plots visualize bivariate relationships. Pearson r = Σ((xᵢ - x̄)(yᵢ - ȳ)) / √(Σ(xᵢ - x̄)² Σ(yᵢ - ȳ)²) measures linear association from -1 to +1. In our dataset, G2 (r = +0.9049) and G1 (r = +0.8015) strongly correlate with G3, while past failures (r = -0.3604) correlates negatively.")

    add_heading_2(doc, "C. Outlier Detection (IQR Method) and Noise")
    add_body(
        doc,
        "Outliers are observations far from the bulk of the data, whereas noise refers to random error or unexplained variance "
        "(such as G3 = 0 entries where G1 was non-zero, or high-variance behavior). Using the Interquartile Range (IQR) rule: "
        "IQR = Q3 - Q1, Lower Bound = Q1 - 1.5 × IQR, Upper Bound = Q3 + 1.5 × IQR. For absences (Q1 = 0, Q3 = 8, IQR = 8), "
        "the Upper Bound is 20.0, flagging 15 students (3.80%) with up to 75 absences.",
    )

    add_heading_2(doc, "D. Regression vs. Classification Evaluation Metrics (Dynamic Values)")
    add_body(
        doc,
        "Important Distinction: Predicting the numerical grade G3 (0–20) is a regression problem, so a Confusion Matrix "
        "(TP, TN, FP, FN) does not apply directly to continuous regression outputs; instead, MAE, MSE, RMSE, and R² are used. "
        "However, to also evaluate standard classification metrics (TP, TN, FP, FN, Accuracy, Precision, Recall, F1 Score) on the "
        "same dataset, we conducted an additional binary Pass/Fail classification experiment (Pass = 1 if G3 >= 10, Fail = 0 if G3 < 10; "
        "265 Pass, 130 Fail) on an 80/20 stratified test split (79 students):",
    )
    add_bullet(
        doc,
        "Regression Metrics (Best Model — Gradient Boosting Regressor): ",
        "MAE = 1.0997, MSE = 3.1863, RMSE = √MSE = 1.7850 grade points, and R² = 0.8446 (explaining 84.46% of variance in G3).",
    )
    add_bullet(
        doc,
        "Confusion Matrix & Classification Metrics (Logistic Regression & Gradient Boosting Classifier on 79 test students): ",
        "TP = 46 (actual Pass predicted Pass), TN = 23 (actual Fail predicted Fail), FP = 3 (actual Fail predicted Pass), "
        "FN = 7 (actual Pass predicted Fail). Using these values: "
        "Accuracy = (TP + TN) / Total = (46 + 23) / 79 = 0.8734 (87.34%); "
        "Precision = TP / (TP + FP) = 46 / (46 + 3) = 0.9388 (93.88%); "
        "Recall = TP / (TP + FN) = 46 / (46 + 7) = 0.8679 (86.79%); "
        "F1 Score = 2 × (Precision × Recall) / (Precision + Recall) = 0.9020.",
    )

    # ---------------------------------------------------------
    # 3. METHODOLOGY (5 CLEAR STEPS)
    # ---------------------------------------------------------
    add_heading_1(doc, "3. METHODOLOGY")
    add_body(doc, "1. Environment & Source Setup: Cloned the verified GitHub repository (VanshBakshi/Student-Performance-Prediction-System) into github_source/, set up a Python 3.13.3 virtual environment (.venv), and copied student-mat.csv into dataset/.", space_after=4)
    add_body(doc, "2. Data Loading & Inspection (src/eda.py): Loaded the semicolon-separated CSV using Pandas, verified its shape (395 × 33), checked data types, confirmed zero missing values and zero duplicates, and computed descriptive statistics.", space_after=4)
    add_body(doc, "3. Exploratory Visualization (src/visualization.py): Created white-background histograms, boxplots, scatter plots with trendlines, and a Pearson correlation heatmap to study distributions and bivariate relationships.", space_after=4)
    add_body(doc, "4. IQR Outlier Analysis (src/outlier_analysis.py): Applied the 1.5 × IQR rule across all numerical columns and ran a controlled comparison experiment removing absences outliers to measure impact on mean, standard deviation, and model accuracy.", space_after=4)
    add_body(doc, "5. Model Execution & Evaluation (src/model_evaluation.py & src/classification_evaluation.py): Executed the GitHub regression models (Linear Regression, Random Forest, Gradient Boosting) with and without prior grades (G1, G2), and evaluated binary Pass/Fail classification (TP, TN, FP, FN, Accuracy, Precision, Recall, F1 Score).", space_after=6)

    # ---------------------------------------------------------
    # 4. PROGRAM
    # ---------------------------------------------------------
    add_heading_1(doc, "4. PROGRAM")
    add_body(
        doc,
        "The project is modularized into five Python scripts inside src/ (eda.py, visualization.py, outlier_analysis.py, "
        "model_evaluation.py, and classification_evaluation.py). All scripts use a clean white-background visual theme. "
        "Below are the light-background source code screenshots of the main implementation:",
    )

    add_figure(doc, SCREENSHOTS_DIR / "code_01_eda.png", "Figure 1: Source Code — Dataset Inspection & Descriptive Statistics (src/eda.py)", 6.2)
    add_figure(doc, SCREENSHOTS_DIR / "code_02_visualization.png", "Figure 2: Source Code — Histogram & EDA Visualization (src/visualization.py)", 6.2)
    add_figure(doc, SCREENSHOTS_DIR / "code_03_outlier_detection.png", "Figure 3: Source Code — IQR Outlier Detection (src/outlier_analysis.py)", 6.2)
    add_figure(doc, SCREENSHOTS_DIR / "code_04_model_evaluation.png", "Figure 4: Source Code — GitHub Regression Models & Evaluation (src/model_evaluation.py)", 6.2)
    add_figure(doc, SCREENSHOTS_DIR / "code_05_classification.png", "Figure 5: Source Code — Pass/Fail Classification & Confusion Matrix (src/classification_evaluation.py)", 6.2)

    # ---------------------------------------------------------
    # 5. RESULT, ANALYSIS AND CONCLUSION
    # ---------------------------------------------------------
    add_heading_1(doc, "5. RESULT, ANALYSIS AND CONCLUSION")

    add_heading_2(doc, "5.1 Actual Execution Output Screenshots")
    add_figure(doc, SCREENSHOTS_DIR / "output_01_eda.png", "Figure 6: Actual Terminal Output — Dataset Inspection & Descriptive Statistics", 6.2)
    add_figure(doc, SCREENSHOTS_DIR / "output_02_outliers.png", "Figure 7: Actual Terminal Output — IQR Outlier Summary & Removal Experiment", 6.2)
    add_figure(doc, SCREENSHOTS_DIR / "output_03_models.png", "Figure 8: Actual Terminal Output — Regression & Classification Evaluation Results", 6.2)

    add_heading_2(doc, "5.2 Descriptive Statistics Table")
    key_vars = ["G3", "G2", "G1", "studytime", "absences", "failures", "age"]
    sub_stats = stats_df[stats_df["Variable"].isin(key_vars)].set_index("Variable").loc[key_vars].reset_index()
    stat_headers = ["Variable", "Count", "Mean", "Median", "Mode", "Std Dev", "Variance", "Min", "Q1", "Q3", "Max", "IQR"]
    stat_rows = [
        [
            r["Variable"], int(r["Count"]), r["Mean"], r["Median"], r["Mode"],
            r["Std_Dev"], r["Variance"], r["Min"], r["Q1_25%"], r["Q3_75%"], r["Max"], r["IQR"]
        ]
        for _, r in sub_stats.iterrows()
    ]
    add_styled_table(doc, stat_headers, stat_rows)

    add_heading_2(doc, "5.3 Visual Analysis (Histograms, Boxplots, Scatter Plots & Correlation)")
    add_figure(doc, GRAPHS_DIR / "01_final_grade_histogram.png", "Figure 9: Distribution of Final Mathematics Grade (G3)", 5.6)
    add_body(
        doc,
        "Histogram Analysis: Figure 9 shows that G3 is centered around 10–11 (Mean = 10.42, Median = 11.0), with a noticeable "
        "spike at 0 representing students who scored zero or dropped out. This spike produces a negative skewness of -0.7327.",
    )

    add_figure(doc, GRAPHS_DIR / "02_academic_histograms.png", "Figure 10: Distributions of G1, G2, Study Time, and Absences", 5.8)
    add_figure(doc, GRAPHS_DIR / "03_grade_boxplot.png", "Figure 11: Boxplots of G1, G2, G3, and School Absences", 5.8)
    add_body(
        doc,
        "Boxplot Analysis: In Figure 11, G1, G2, and G3 share a median of 11.0, while G3 has the widest spread (IQR = 6.0). "
        "G2 shows lower-tail outliers (< 3.0), and absences shows numerous upper-tail outliers above 20 absences (reaching 75).",
    )

    add_figure(doc, GRAPHS_DIR / "04_studytime_vs_g3_scatter.png", "Figure 12: Scatter Plot — Weekly Study Time vs Final Grade (G3)", 5.4)
    add_figure(doc, GRAPHS_DIR / "05_previous_grades_vs_g3_scatter.png", "Figure 13: Scatter Plots — Previous Grades (G1 & G2) vs Final Grade (G3)", 5.8)
    add_figure(doc, GRAPHS_DIR / "06_absences_vs_g3_scatter.png", "Figure 14: Scatter Plot — School Absences vs Final Grade (G3)", 5.4)
    add_body(
        doc,
        "Scatter Plot Analysis: G1 and G2 exhibit a strong positive linear relationship with G3 (Figure 13), whereas studytime "
        "(r = 0.0978) and absences (r = 0.0342) show weak linear trends on their own (Figures 12 & 14). Correlation does not imply causation.",
    )

    add_figure(doc, GRAPHS_DIR / "07_correlation_heatmap.png", "Figure 15: Pearson Correlation Heatmap of Key Student Variables", 5.8)
    add_body(
        doc,
        "Correlation Analysis: From Figure 15, the strongest positive correlations with G3 are G2 (r = +0.9049) and G1 (r = +0.8015), "
        "followed by mother's education Medu (r = +0.2171). The strongest negative correlation is past failures (r = -0.3604).",
    )

    add_heading_2(doc, "5.4 Outlier Detection & Impact Analysis")
    out_show = outlier_df[outlier_df["Outlier_Count"] > 0].sort_values("Outlier_Count", ascending=False)
    out_headers = ["Variable", "Q1", "Q3", "IQR", "Lower Bound", "Upper Bound", "Outliers", "Outlier %"]
    out_rows = [
        [r["Variable"], r["Q1"], r["Q3"], r["IQR"], r["Lower_Bound"], r["Upper_Bound"], int(r["Outlier_Count"]), f"{r['Outlier_Percentage']}%"]
        for _, r in out_show.iterrows()
    ]
    add_styled_table(doc, out_headers, out_rows)
    add_figure(doc, GRAPHS_DIR / "08_outlier_visualization.png", "Figure 16: IQR Outlier Detection Across Numerical Variables", 5.8)
    add_body(
        doc,
        "Outlier Impact: Removing the 15 absences outliers (> 20) reduced absences mean from 5.7089 to 4.6026 and standard deviation "
        "from 8.0031 to 4.9682, improving Linear Regression R² from 0.7962 to 0.8565. However, because these are valid student attendance "
        "records (and failures > 0 are valid struggling students), outliers were retained in the main dataset.",
    )

    add_heading_2(doc, "5.5 Machine Learning Evaluation (Regression & Classification)")
    reg_headers = ["Model", "Features", "Train R²", "Test MAE", "Test MSE", "Test RMSE", "Test R²"]
    reg_rows = [
        [r["Model"], r["Feature_Set"], r["Train_R2"], r["Test_MAE"], r["Test_MSE"], r["Test_RMSE"], r["Test_R2"]]
        for _, r in reg_df.iterrows()
    ]
    add_styled_table(doc, reg_headers, reg_rows)

    add_body(doc, "Classification Results (Pass = G3 >= 10, Fail = G3 < 10; Test Set = 79 Students):", bold_prefix="Binary Classification: ")
    cls_headers = ["Model", "TP", "TN", "FP", "FN", "Accuracy", "Precision", "Recall", "F1 Score"]
    cls_rows = [
        [r["Model"], int(r["TP"]), int(r["TN"]), int(r["FP"]), int(r["FN"]), r["Accuracy"], r["Precision"], r["Recall"], r["F1_Score"]]
        for _, r in cls_df.iterrows()
    ]
    add_styled_table(doc, cls_headers, cls_rows)

    add_figure(doc, GRAPHS_DIR / "09_model_comparison.png", "Figure 17: Regression Model Comparison (Test RMSE & Test R²)", 5.8)
    add_figure(doc, GRAPHS_DIR / "10_actual_vs_predicted.png", "Figure 18: Actual vs Predicted Final Grade (G3) — Gradient Boosting Regressor", 5.2)
    add_figure(doc, GRAPHS_DIR / "11_feature_importance.png", "Figure 19: Feature Importance (Random Forest & Gradient Boosting)", 5.4)
    add_figure(doc, GRAPHS_DIR / "12_confusion_matrices.png", "Figure 20: Confusion Matrices for Binary Pass/Fail Classification", 6.0)
    add_figure(doc, GRAPHS_DIR / "13_classification_comparison.png", "Figure 21: Classification Metrics Comparison (Accuracy, Precision, Recall, F1)", 5.6)

    add_body(
        doc,
        "Model Analysis: Gradient Boosting Regressor (4 features) achieved the best regression result (Test RMSE = 1.7850, Test R² = 0.8446). "
        "G2 dominates feature importance (0.8308 in Gradient Boosting, 0.8154 in Random Forest). When G1 and G2 were removed in a separate "
        "experiment, Test R² dropped to 0.3100, confirming strong dependency on prior grades. In Pass/Fail classification, Logistic Regression "
        "and Gradient Boosting Classifier both achieved 87.34% accuracy and an F1 score of 0.9020.",
    )

    add_heading_2(doc, "5.6 Conclusion")
    add_body(
        doc,
        "Exploratory Data Analysis and predictive modeling were successfully executed on the UCI Student Performance dataset (395 × 33). "
        "Prior grades (G1, G2) and past failures are the strongest indicators of final Mathematics performance (G3). "
        "Gradient Boosting Regressor achieved the highest regression accuracy (RMSE = 1.7850, R² = 0.8446), while binary Pass/Fail "
        "classification achieved 87.34% accuracy and 0.9020 F1 score. Outliers in absences and failures represent valid student behaviors "
        "and should be analyzed rather than blindly deleted.",
    )

    # ---------------------------------------------------------
    # 6. REFERENCES & GITHUB SOURCE
    # ---------------------------------------------------------
    add_heading_1(doc, "6. REFERENCES & GITHUB SOURCE")
    add_bullet(doc, "Original GitHub Source (Verified): ", "https://github.com/VanshBakshi/Student-Performance-Prediction-System")
    add_bullet(doc, "Personal GitHub Repository: ", "[Insert Your Personal GitHub Repository URL Here]")
    add_bullet(doc, "Dataset Reference: ", "Cortez, P., & Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance. UCI Machine Learning Repository.")

    doc.save(str(OUT_DOCX))
    print(f"Successfully created: {OUT_DOCX}")


if __name__ == "__main__":
    main()
