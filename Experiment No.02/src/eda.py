"""
Exploratory Data Analysis (EDA) & Descriptive Statistics
------------------------------------------------------
Loads the UCI Student Performance Dataset (student-mat.csv), inspects its
structure, checks data quality (missing values, duplicates, data types),
and computes comprehensive descriptive statistics for numerical features.
"""

from pathlib import Path
import pandas as pd
import numpy as np

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "student-mat.csv"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"


def inspect_dataset(df: pd.DataFrame) -> str:
    """Inspect dataset shape, columns, types, missing values, duplicates, and unique values."""
    lines = []
    lines.append("=" * 60)
    lines.append("DATASET INSPECTION SUMMARY")
    lines.append("=" * 60)
    lines.append(f"Dataset Path : {DATA_PATH}")
    lines.append(f"Shape        : {df.shape[0]} rows x {df.shape[1]} columns")
    lines.append(f"Duplicates   : {df.duplicated().sum()} duplicate rows")
    lines.append(f"Total Missing: {df.isnull().sum().sum()} missing values")
    lines.append(f"Target Variable: G3 (Final Mathematics Grade, range {df['G3'].min()} to {df['G3'].max()})")
    lines.append("\nColumns and Data Types:")
    for col in df.columns:
        lines.append(f"  - {col:<12} | dtype={str(df[col].dtype):<8} | missing={df[col].isnull().sum()} | unique={df[col].nunique()}")

    lines.append("\nCategorical Columns Unique Values:")
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in cat_cols:
        vals = df[col].unique().tolist()
        lines.append(f"  - {col:<12} ({len(vals)}): {vals}")

    return "\n".join(lines)


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for all numerical columns."""
    num_df = df.select_dtypes(include=[np.number])
    stats_list = []

    for col in num_df.columns:
        series = num_df[col].dropna()
        mode_vals = series.mode()
        mode_val = mode_vals.iloc[0] if not mode_vals.empty else np.nan
        q1 = series.quantile(0.25)
        median = series.quantile(0.50)
        q3 = series.quantile(0.75)

        stats_list.append({
            "Variable": col,
            "Count": int(series.count()),
            "Mean": round(float(series.mean()), 4),
            "Median": round(float(median), 4),
            "Mode": round(float(mode_val), 4) if pd.notna(mode_val) else np.nan,
            "Std_Dev": round(float(series.std(ddof=1)), 4),
            "Variance": round(float(series.var(ddof=1)), 4),
            "Min": round(float(series.min()), 4),
            "Q1_25%": round(float(q1), 4),
            "Q2_50%": round(float(median), 4),
            "Q3_75%": round(float(q3), 4),
            "Max": round(float(series.max()), 4),
            "Range": round(float(series.max() - series.min()), 4),
            "IQR": round(float(q3 - q1), 4),
            "Skewness": round(float(series.skew()), 4),
        })

    return pd.DataFrame(stats_list)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset (semicolon-separated as provided in UCI dataset)
    df = pd.read_csv(DATA_PATH, sep=";")

    # Inspect dataset
    summary_text = inspect_dataset(df)
    print(summary_text)
    (RESULTS_DIR / "dataset_summary.txt").write_text(summary_text, encoding="utf-8")

    # Save categorical summary table
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    cat_rows = []
    for col in cat_cols:
        vc = df[col].value_counts()
        cat_rows.append({
            "Column": col,
            "Unique_Count": df[col].nunique(),
            "Most_Frequent": vc.index[0],
            "Top_Freq_Count": int(vc.iloc[0]),
            "Categories": ", ".join(map(str, df[col].unique().tolist())),
        })
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(RESULTS_DIR / "categorical_summary.csv", index=False)

    # Compute descriptive statistics
    stats_df = compute_descriptive_statistics(df)
    stats_path = RESULTS_DIR / "descriptive_statistics.csv"
    stats_df.to_csv(stats_path, index=False)

    print("\n" + "=" * 60)
    print("DESCRIPTIVE STATISTICS (KEY ACADEMIC VARIABLES)")
    print("=" * 60)
    key_vars = ["studytime", "absences", "failures", "age", "G1", "G2", "G3"]
    print(stats_df[stats_df["Variable"].isin(key_vars)].to_string(index=False))
    print(f"\nSaved descriptive statistics to: {stats_path}")


if __name__ == "__main__":
    main()
