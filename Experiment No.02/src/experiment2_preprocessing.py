"""
Experiment 2: Data Preprocessing for Missing Data and Outliers
--------------------------------------------------------------
Reuses the UCI Student Performance Dataset (dataset/student-mat.csv) from
Experiment 1 without modifying any Experiment 1 files or outputs.

Tasks implemented:
1. Inspect original dataset for natural missing values and natural outliers.
2. Create a reproducible experimental copy (dataset/student_performance_exp2.csv,
   random_state=42) with controlled missing values in selected numerical
   columns (excluding target G3) for demonstration.
3. Handle missing values via:
   - Mean imputation (G1, G2, absences, studytime, age)
   - Sequential linear interpolation on ordered grade periods (G1 -> G2 -> G3)
     for missing G2, with explicit justification of why row-wise interpolation
     across independent student rows is inappropriate.
4. Detect outliers using:
   - Standard Z-score (|Z| > 3)
   - Modified Z-score using Median and MAD (|Modified Z| > 3.5), safely
     handling MAD = 0.
5. Handle outliers using Winsorization (percentile capping) on an experimental
   copy while also comparing against outlier removal, preserving genuine
   observations in the original dataset.
6. Compare descriptive statistics and impact before and after preprocessing.
7. Generate 9 white-background visualizations under outputs/experiment2/graphs/
   and summary tables under outputs/experiment2/results/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Reproducibility
RANDOM_STATE = 42

# Paths (Experiment 1 untouched; Experiment 2 isolated)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP1_DATA_PATH = PROJECT_ROOT / "dataset" / "student-mat.csv"
EXP2_DATA_PATH = PROJECT_ROOT / "dataset" / "student_performance_exp2.csv"
EXP2_GRAPHS_DIR = PROJECT_ROOT / "outputs" / "experiment2" / "graphs"
EXP2_RESULTS_DIR = PROJECT_ROOT / "outputs" / "experiment2" / "results"

# White-background plotting theme matching Experiment 1
sns.set_theme(
    style="whitegrid",
    palette="deep",
    rc={
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    },
)
DPI = 300

# Columns selected for controlled missing-value demonstration (target G3 excluded)
MISSING_DEMO_COLS = ["G1", "G2", "absences", "studytime", "age"]
MISSING_FRACTION = 0.08  # 8% controlled missingness per selected column


def save_fig(fig: plt.Figure, filename: str) -> None:
    """Save figure with guaranteed white background and close it."""
    fig.patch.set_facecolor("white")
    fig.savefig(
        EXP2_GRAPHS_DIR / filename,
        dpi=DPI,
        facecolor="white",
        edgecolor="none",
        bbox_inches="tight",
    )
    plt.close(fig)


def compute_missing_summary(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Compute per-column and overall missing value counts and percentages."""
    total_rows = len(df)
    rows = []
    for col in df.columns:
        miss_cnt = int(df[col].isnull().sum())
        miss_pct = (miss_cnt / total_rows) * 100.0
        rows.append(
            {
                "Dataset": label,
                "Column": col,
                "Dtype": str(df[col].dtype),
                "Missing_Count": miss_cnt,
                "Missing_Percentage": round(miss_pct, 2),
            }
        )
    return pd.DataFrame(rows)


def introduce_controlled_missing(
    df: pd.DataFrame,
    cols: list[str],
    fraction: float,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Introduce reproducible MCAR missing values into selected numerical columns."""
    rng = np.random.default_rng(seed)
    df_exp = df.copy()
    n_rows = len(df_exp)
    n_missing = int(round(n_rows * fraction))

    for col in cols:
        idx = rng.choice(df_exp.index.to_numpy(), size=n_missing, replace=False)
        df_exp.loc[idx, col] = np.nan

    return df_exp


def compute_col_stats(series: pd.Series, stage: str, variable: str) -> dict:
    """Compute core descriptive statistics for a numeric series."""
    clean = series.dropna()
    return {
        "Variable": variable,
        "Stage": stage,
        "Valid_Count": int(clean.count()),
        "Missing_Count": int(series.isnull().sum()),
        "Mean": round(float(clean.mean()), 4),
        "Median": round(float(clean.median()), 4),
        "Std_Dev": round(float(clean.std(ddof=1)), 4),
        "Variance": round(float(clean.var(ddof=1)), 4),
        "Min": round(float(clean.min()), 4),
        "Max": round(float(clean.max()), 4),
    }


def apply_mean_imputation(df_missing: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Impute missing values in selected columns using each column's pre-imputation mean."""
    df_imputed = df_missing.copy()
    pre_means = {}
    for col in cols:
        col_mean = float(df_imputed[col].mean())
        pre_means[col] = round(col_mean, 4)
        df_imputed[col] = df_imputed[col].fillna(col_mean)
    return df_imputed, pre_means


def apply_sequential_grade_interpolation(df_missing: pd.DataFrame) -> pd.DataFrame:
    """
    Demonstrate linear interpolation on a valid ordered numeric series:
    each student's chronological grade progression (G1 -> G2 -> G3).

    Note: Interpolating across independent student rows is NOT valid because
    row i-1 and row i+1 represent unrelated students. Here we interpolate
    across the 3 ordered grading periods (Period 1 -> Period 2 -> Period 3)
    for students missing G2 where G1 and G3 are observed.
    """
    df_interp = df_missing.copy()
    grade_seq = df_interp[["G1", "G2", "G3"]].copy()
    # Linear interpolation across columns (axis=1) for G1 -> G2 -> G3
    grade_seq_interp = grade_seq.interpolate(method="linear", axis=1)
    df_interp["G2"] = grade_seq_interp["G2"]
    return df_interp


def detect_outliers_zscore(df: pd.DataFrame, threshold: float = 3.0) -> tuple[pd.DataFrame, dict]:
    """Compute Z-score = (x - mean) / std for all numerical columns."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    rows = []
    z_map = {}

    for col in num_cols:
        series = df[col].dropna()
        mean_val = float(series.mean())
        std_val = float(series.std(ddof=1))
        if std_val == 0:
            z_scores = pd.Series(0.0, index=series.index)
        else:
            z_scores = (series - mean_val) / std_val

        z_map[col] = z_scores
        outlier_mask = z_scores.abs() > threshold
        count = int(outlier_mask.sum())
        pct = (count / len(series)) * 100.0

        rows.append(
            {
                "Variable": col,
                "Mean": round(mean_val, 4),
                "Std_Dev": round(std_val, 4),
                "Threshold": f"|Z| > {threshold}",
                "Outlier_Count": count,
                "Outlier_Percentage": round(pct, 2),
            }
        )

    return pd.DataFrame(rows), z_map


def detect_outliers_modified_zscore(df: pd.DataFrame, threshold: float = 3.5) -> tuple[pd.DataFrame, dict]:
    """
    Compute Modified Z-score = 0.6745 * (x - median) / MAD for all numerical columns.
    Safely handles MAD = 0 (sets Modified Z-score to 0 and flags MAD_Zero=True).
    """
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    rows = []
    mz_map = {}

    for col in num_cols:
        series = df[col].dropna()
        med_val = float(series.median())
        mad_val = float((series - med_val).abs().median())
        mad_zero = mad_val == 0.0

        if mad_zero:
            mz_scores = pd.Series(0.0, index=series.index)
        else:
            mz_scores = 0.6745 * (series - med_val) / mad_val

        mz_map[col] = mz_scores
        outlier_mask = mz_scores.abs() > threshold
        count = int(outlier_mask.sum())
        pct = (count / len(series)) * 100.0

        rows.append(
            {
                "Variable": col,
                "Median": round(med_val, 4),
                "MAD": round(mad_val, 4),
                "MAD_Zero": mad_zero,
                "Threshold": f"|MZ| > {threshold}",
                "Outlier_Count": count,
                "Outlier_Percentage": round(pct, 2),
            }
        )

    return pd.DataFrame(rows), mz_map


def winsorize_series(series: pd.Series, lower_q: float = 0.01, upper_q: float = 0.95) -> tuple[pd.Series, float, float]:
    """Cap extreme values at specified quantile bounds (Winsorization)."""
    low_bound = float(series.quantile(lower_q))
    high_bound = float(series.quantile(upper_q))
    capped = series.clip(lower=low_bound, upper=high_bound)
    return capped, round(low_bound, 4), round(high_bound, 4)


# ---------------------------------------------------------------------------
# Visualization Functions (All White Background)
# ---------------------------------------------------------------------------

def plot_missing_values(miss_df: pd.DataFrame, df_missing: pd.DataFrame) -> None:
    """1. Missing values bar chart and missingness pattern heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("white")

    # Left: Bar chart of missing percentages for columns with missingness (plus G3=0% reference)
    subset = miss_df[miss_df["Column"].isin(MISSING_DEMO_COLS + ["G3"])].sort_values(
        "Missing_Percentage", ascending=True
    )
    colors = ["#adb5bd" if c == "G3" else "#e76f51" for c in subset["Column"]]
    bars = axes[0].barh(subset["Column"], subset["Missing_Percentage"], color=colors, edgecolor="black")
    axes[0].set_title("Controlled Missing Values by Column (Exp 2 Copy)", fontweight="bold")
    axes[0].set_xlabel("Missing Percentage (%)")
    axes[0].set_xlim(0, max(subset["Missing_Percentage"].max() * 1.25, 10))
    for bar, cnt in zip(bars, subset["Missing_Count"]):
        axes[0].text(
            bar.get_width() + 0.25,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.1f}% (n={cnt})",
            va="center",
            fontsize=9,
        )

    # Right: Missingness matrix for selected columns
    miss_matrix = df_missing[MISSING_DEMO_COLS + ["G3"]].isnull().astype(int)
    sns.heatmap(
        miss_matrix.T,
        cmap=["#edf2f4", "#d62728"],
        cbar=False,
        xticklabels=False,
        ax=axes[1],
    )
    axes[1].set_title("Missingness Pattern Matrix (Red = Missing, White = Present)", fontweight="bold")
    axes[1].set_xlabel("Student Observations (0 to 394)")
    axes[1].set_ylabel("Columns")

    plt.suptitle("Experiment 2: Missing Value Inspection (random_state=42)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "01_missing_values_visualization.png")


def plot_histograms_before_imputation(df_missing: pd.DataFrame) -> None:
    """2. Histograms before imputation for G1, G2, and absences."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    cols = [("G1", "#1f77b4"), ("G2", "#ff7f0e"), ("absences", "#d62728")]

    for ax, (col, color) in zip(axes, cols):
        s = df_missing[col].dropna()
        sns.histplot(s, bins=18, kde=True, color=color, edgecolor="black", alpha=0.75, ax=ax)
        ax.axvline(s.mean(), color="black", linestyle="--", linewidth=1.8, label=f"Mean = {s.mean():.2f}")
        ax.axvline(s.median(), color="#2ca02c", linestyle="-.", linewidth=1.8, label=f"Median = {s.median():.2f}")
        ax.set_title(f"{col} Before Imputation (n={len(s)})", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    plt.suptitle("Distributions Before Imputation (With Controlled Missing Values)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "02_histogram_before_imputation.png")


def plot_histograms_after_mean_imputation(df_mean_imp: pd.DataFrame) -> None:
    """3. Histograms after mean imputation for G1, G2, and absences."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    cols = [("G1", "#1f77b4"), ("G2", "#ff7f0e"), ("absences", "#d62728")]

    for ax, (col, color) in zip(axes, cols):
        s = df_mean_imp[col]
        sns.histplot(s, bins=18, kde=True, color=color, edgecolor="black", alpha=0.75, ax=ax)
        ax.axvline(s.mean(), color="black", linestyle="--", linewidth=1.8, label=f"Mean = {s.mean():.2f}")
        ax.axvline(s.median(), color="#2ca02c", linestyle="-.", linewidth=1.8, label=f"Median = {s.median():.2f}")
        ax.set_title(f"{col} After Mean Imputation (n={len(s)})", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    plt.suptitle("Distributions After Mean Imputation (Note Spike at Mean & Reduced Variance)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "03_histogram_after_mean_imputation.png")


def plot_histogram_after_interpolation(
    df_orig: pd.DataFrame, df_mean_imp: pd.DataFrame, df_interp: pd.DataFrame
) -> None:
    """4. Histogram comparing G2 after sequential grade interpolation vs original & mean imputation."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    s_int = df_interp["G2"].dropna()
    sns.histplot(s_int, bins=18, kde=True, color="#2a9d8f", edgecolor="black", alpha=0.75, ax=axes[0])
    axes[0].axvline(s_int.mean(), color="black", linestyle="--", linewidth=1.8, label=f"Mean = {s_int.mean():.2f}")
    axes[0].axvline(s_int.median(), color="#d62728", linestyle="-.", linewidth=1.8, label=f"Median = {s_int.median():.2f}")
    axes[0].set_title("G2 After Sequential Interpolation (G1 -> G2 -> G3)", fontweight="bold")
    axes[0].set_xlabel("Second-Period Grade (G2)")
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=9)

    sns.kdeplot(df_orig["G2"], label="Original G2", color="#1f77b4", linewidth=2.2, ax=axes[1])
    sns.kdeplot(df_mean_imp["G2"], label="Mean Imputed G2", color="#ff7f0e", linestyle="--", linewidth=2.0, ax=axes[1])
    sns.kdeplot(s_int, label="Interpolated G2", color="#2a9d8f", linestyle="-.", linewidth=2.0, ax=axes[1])
    axes[1].set_title("KDE Comparison of G2 Imputation Methods", fontweight="bold")
    axes[1].set_xlabel("Second-Period Grade (G2)")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=9)

    plt.suptitle("Sequential Grade-Period Linear Interpolation Analysis (G2)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "04_histogram_after_interpolation.png")


def plot_boxplots_before_outlier_treatment(df_orig: pd.DataFrame) -> None:
    """5. Boxplots before outlier treatment (absences and G2)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.boxplot(x=df_orig["absences"], color="#e76f51", ax=axes[0])
    axes[0].set_title("Absences Before Outlier Treatment (Max = 75)", fontweight="bold")
    axes[0].set_xlabel("Number of Absences")

    sns.boxplot(x=df_orig["G2"], color="#457b9d", ax=axes[1])
    axes[1].set_title("Second-Period Grade (G2) Before Outlier Treatment", fontweight="bold")
    axes[1].set_xlabel("G2 Score (0-20)")

    plt.suptitle("Boxplots Before Outlier Treatment (Original Natural Outliers)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "05_boxplot_before_outlier_treatment.png")


def plot_boxplots_after_outlier_treatment(df_treated: pd.DataFrame, abs_cap: float, g2_low: float) -> None:
    """6. Boxplots after Winsorization (capping) outlier treatment."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.boxplot(x=df_treated["absences"], color="#2a9d8f", ax=axes[0])
    axes[0].axvline(abs_cap, color="#d62728", linestyle="--", linewidth=1.6, label=f"95th Pct Cap = {abs_cap:.1f}")
    axes[0].set_title("Absences After Winsorization (95th Percentile Cap)", fontweight="bold")
    axes[0].set_xlabel("Number of Absences")
    axes[0].legend()

    sns.boxplot(x=df_treated["G2"], color="#2a9d8f", ax=axes[1])
    axes[1].axvline(g2_low, color="#d62728", linestyle="--", linewidth=1.6, label=f"5th Pct Floor = {g2_low:.1f}")
    axes[1].set_title("G2 After Winsorization (5th Percentile Floor)", fontweight="bold")
    axes[1].set_xlabel("G2 Score (0-20)")
    axes[1].legend()

    plt.suptitle("Boxplots After Outlier Treatment (Winsorization)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "06_boxplot_after_outlier_treatment.png")


def plot_original_vs_cleaned_comparison(
    df_orig: pd.DataFrame, df_mean_imp: pd.DataFrame, df_treated: pd.DataFrame
) -> None:
    """7. Comparison plot of original, mean-imputed, and outlier-treated distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.kdeplot(df_orig["absences"], label="Original", color="#1f77b4", linewidth=2.2, ax=axes[0])
    sns.kdeplot(df_mean_imp["absences"], label="Mean Imputed", color="#ff7f0e", linestyle="--", linewidth=2.0, ax=axes[0])
    sns.kdeplot(df_treated["absences"], label="Winsorized (Outlier-Treated)", color="#2ca02c", linestyle="-.", linewidth=2.2, ax=axes[0])
    axes[0].set_title("Absences: Original vs Imputed vs Treated", fontweight="bold")
    axes[0].set_xlabel("Number of Absences")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sns.kdeplot(df_orig["G2"], label="Original", color="#1f77b4", linewidth=2.2, ax=axes[1])
    sns.kdeplot(df_mean_imp["G2"], label="Mean Imputed", color="#ff7f0e", linestyle="--", linewidth=2.0, ax=axes[1])
    sns.kdeplot(df_treated["G2"], label="Winsorized (Outlier-Treated)", color="#2ca02c", linestyle="-.", linewidth=2.2, ax=axes[1])
    axes[1].set_title("G2: Original vs Imputed vs Treated", fontweight="bold")
    axes[1].set_xlabel("G2 Score (0-20)")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    plt.suptitle("Comparison of Original and Preprocessed Distributions", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "07_comparison_original_vs_cleaned.png")


def plot_zscore_outliers(df_orig: pd.DataFrame, z_map: dict) -> None:
    """8. Z-score outlier visualization (|Z| > 3) for absences and G2."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, col in zip(axes, ["absences", "G2"]):
        z = z_map[col]
        is_out = z.abs() > 3.0
        ax.scatter(z.index[~is_out], z[~is_out], color="#457b9d", alpha=0.65, s=22, label="Normal (|Z| <= 3)")
        ax.scatter(z.index[is_out], z[is_out], color="#d62728", s=45, edgecolor="black", label=f"Outlier (|Z| > 3, n={is_out.sum()})")
        ax.axhline(3.0, color="#d62728", linestyle="--", linewidth=1.6, label="Threshold Z = +3")
        ax.axhline(-3.0, color="#d62728", linestyle="--", linewidth=1.6, label="Threshold Z = -3")
        ax.set_title(f"Z-Score Analysis: {col}", fontweight="bold")
        ax.set_xlabel("Observation Index")
        ax.set_ylabel("Z-Score")
        ax.legend(fontsize=8)

    plt.suptitle("Standard Z-Score Outlier Detection (|Z| > 3)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "08_zscore_outlier_visualization.png")


def plot_modified_zscore_outliers(df_orig: pd.DataFrame, mz_map: dict) -> None:
    """9. Modified Z-score outlier visualization (|MZ| > 3.5) for absences and G2."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, col in zip(axes, ["absences", "G2"]):
        mz = mz_map[col]
        is_out = mz.abs() > 3.5
        ax.scatter(mz.index[~is_out], mz[~is_out], color="#2a9d8f", alpha=0.65, s=22, label="Normal (|MZ| <= 3.5)")
        ax.scatter(mz.index[is_out], mz[is_out], color="#d62728", s=45, edgecolor="black", label=f"Outlier (|MZ| > 3.5, n={is_out.sum()})")
        ax.axhline(3.5, color="#d62728", linestyle="--", linewidth=1.6, label="Threshold MZ = +3.5")
        ax.axhline(-3.5, color="#d62728", linestyle="--", linewidth=1.6, label="Threshold MZ = -3.5")
        ax.set_title(f"Modified Z-Score Analysis: {col}", fontweight="bold")
        ax.set_xlabel("Observation Index")
        ax.set_ylabel("Modified Z-Score")
        ax.legend(fontsize=8)

    plt.suptitle("Modified Z-Score Outlier Detection (|Modified Z| > 3.5, Median & MAD)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "09_modified_zscore_outlier_visualization.png")


def main() -> None:
    EXP2_GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    EXP2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load original Experiment 1 dataset (read-only)
    df_orig = pd.read_csv(EXP1_DATA_PATH, sep=";")
    orig_missing_total = int(df_orig.isnull().sum().sum())

    # 2. Create controlled Experiment 2 dataset with reproducible missingness
    df_exp2 = introduce_controlled_missing(df_orig, MISSING_DEMO_COLS, MISSING_FRACTION, RANDOM_STATE)
    df_exp2.to_csv(EXP2_DATA_PATH, sep=";", index=False)

    # 3. Missing value analysis
    miss_orig_df = compute_missing_summary(df_orig, "Original (student-mat.csv)")
    miss_exp2_df = compute_missing_summary(df_exp2, "Exp2 Copy (Controlled Missing)")
    miss_combined = pd.concat([miss_orig_df, miss_exp2_df], ignore_index=True)
    miss_combined.to_csv(EXP2_RESULTS_DIR / "missing_value_summary.csv", index=False)

    exp2_total_missing = int(df_exp2.isnull().sum().sum())
    exp2_total_cells = df_exp2.shape[0] * df_exp2.shape[1]
    exp2_missing_pct = (exp2_total_missing / exp2_total_cells) * 100.0

    # 4. Handle missing values: Mean Imputation & Sequential Grade Interpolation
    df_mean_imp, pre_means = apply_mean_imputation(df_exp2, MISSING_DEMO_COLS)
    df_interp = apply_sequential_grade_interpolation(df_exp2)

    # 5. Outlier detection on original dataset (natural outliers)
    z_summary_df, z_map = detect_outliers_zscore(df_orig, threshold=3.0)
    mz_summary_df, mz_map = detect_outliers_modified_zscore(df_orig, threshold=3.5)
    z_summary_df.to_csv(EXP2_RESULTS_DIR / "zscore_outlier_summary.csv", index=False)
    mz_summary_df.to_csv(EXP2_RESULTS_DIR / "modified_zscore_outlier_summary.csv", index=False)

    # 6. Outlier handling on an experimental copy (Winsorization vs Removal)
    df_treated = df_mean_imp.copy()
    df_treated["absences"], abs_low, abs_high = winsorize_series(df_treated["absences"], lower_q=0.0, upper_q=0.95)
    df_treated["G2"], g2_low, g2_high = winsorize_series(df_treated["G2"], lower_q=0.05, upper_q=1.0)

    # Also compute outlier-removed copy for absences (|Z| <= 3) to compare
    abs_z_orig = z_map["absences"]
    df_abs_removed = df_orig.loc[abs_z_orig.abs() <= 3.0].copy()

    # 7. Build comparison & impact tables
    imp_rows = []
    for col in ["G1", "G2", "absences"]:
        imp_rows.append(compute_col_stats(df_orig[col], "1. Original", col))
        imp_rows.append(compute_col_stats(df_exp2[col], "2. With Missing (8%)", col))
        imp_rows.append(compute_col_stats(df_mean_imp[col], "3. Mean Imputed", col))
        if col == "G2":
            imp_rows.append(compute_col_stats(df_interp[col], "4. Sequential Interpolated (G1->G2->G3)", col))
    imp_comp_df = pd.DataFrame(imp_rows)
    imp_comp_df.to_csv(EXP2_RESULTS_DIR / "imputation_comparison.csv", index=False)

    # Outlier treatment comparison
    out_rows = [
        compute_col_stats(df_orig["absences"], "1. Original (Natural Outliers)", "absences"),
        compute_col_stats(df_abs_removed["absences"], "2. Z-Score Outliers Removed (|Z|>3)", "absences"),
        compute_col_stats(df_treated["absences"], "3. Winsorized (95th Pct Cap)", "absences"),
        compute_col_stats(df_orig["G2"], "1. Original (Natural Outliers)", "G2"),
        compute_col_stats(df_treated["G2"], "3. Winsorized (5th Pct Floor)", "G2"),
    ]
    out_comp_df = pd.DataFrame(out_rows)
    out_comp_df.to_csv(EXP2_RESULTS_DIR / "outlier_treatment_comparison.csv", index=False)

    # Full before-and-after impact summary including outlier counts
    impact_rows = []
    for col in ["G1", "G2", "absences"]:
        for stage_name, dframe in [
            ("Original", df_orig),
            ("With Controlled Missing", df_exp2),
            ("Mean Imputed", df_mean_imp),
            ("Winsorized (Imputed + Outlier Capped)", df_treated),
        ]:
            s = dframe[col].dropna()
            z_out = int(((s - s.mean()) / s.std(ddof=1)).abs().gt(3.0).sum()) if s.std(ddof=1) > 0 else 0
            med = float(s.median())
            mad = float((s - med).abs().median())
            mz_out = int((0.6745 * (s - med).abs() / mad).gt(3.5).sum()) if mad > 0 else 0
            row = compute_col_stats(dframe[col], stage_name, col)
            row["Z_Outliers_gt3"] = z_out
            row["MZ_Outliers_gt3_5"] = mz_out
            impact_rows.append(row)

    impact_df = pd.DataFrame(impact_rows)
    impact_df.to_csv(EXP2_RESULTS_DIR / "preprocessing_impact_summary.csv", index=False)

    # 8. Generate all 9 white-background visualizations
    plot_missing_values(miss_exp2_df, df_exp2)
    plot_histograms_before_imputation(df_exp2)
    plot_histograms_after_mean_imputation(df_mean_imp)
    plot_histogram_after_interpolation(df_orig, df_mean_imp, df_interp)
    plot_boxplots_before_outlier_treatment(df_orig)
    plot_boxplots_after_outlier_treatment(df_treated, abs_high, g2_low)
    plot_original_vs_cleaned_comparison(df_orig, df_mean_imp, df_treated)
    plot_zscore_outliers(df_orig, z_map)
    plot_modified_zscore_outliers(df_orig, mz_map)

    # 9. Save & print readable summary
    summary_lines = [
        "=" * 70,
        "EXPERIMENT 2: DATA PREPROCESSING FOR MISSING DATA & OUTLIERS",
        "=" * 70,
        f"Source Dataset (Unchanged) : {EXP1_DATA_PATH}",
        f"Exp 2 Experimental Copy    : {EXP2_DATA_PATH} (random_state={RANDOM_STATE})",
        f"Original Missing Values    : {orig_missing_total} (0.00%)",
        f"Exp 2 Controlled Missing   : {exp2_total_missing} cells ({exp2_missing_pct:.2f}% overall; {MISSING_FRACTION*100:.0f}% in {MISSING_DEMO_COLS})",
        f"Pre-Imputation Means       : {pre_means}",
        f"Winsorization Bounds       : absences capped at <= {abs_high} (95th pct); G2 floored at >= {g2_low} (5th pct)",
        "",
        "--- Z-Score Outliers (|Z| > 3) ---",
        z_summary_df[z_summary_df["Outlier_Count"] > 0].to_string(index=False),
        "",
        "--- Modified Z-Score Outliers (|MZ| > 3.5) ---",
        mz_summary_df[mz_summary_df["Outlier_Count"] > 0].to_string(index=False),
        "",
        "--- Imputation Comparison (G1, G2, absences) ---",
        imp_comp_df.to_string(index=False),
        "",
        "--- Outlier Treatment Comparison (absences, G2) ---",
        out_comp_df.to_string(index=False),
        "=" * 70,
    ]
    summary_text = "\n".join(summary_lines)
    (EXP2_RESULTS_DIR / "experiment2_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
