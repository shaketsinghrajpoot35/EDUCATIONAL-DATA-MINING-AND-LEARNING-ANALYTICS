"""
Outlier Detection & Impact Analysis (IQR Method)
------------------------------------------------
Implements the Interquartile Range (IQR) method:
    IQR = Q3 - Q1
    Lower Bound = Q1 - 1.5 * IQR
    Upper Bound = Q3 + 1.5 * IQR

Generates:
- outputs/results/outlier_summary.csv
- outputs/results/outlier_impact_comparison.csv
- outputs/graphs/08_outlier_visualization.png
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "student-mat.csv"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

sns.set_theme(style="whitegrid")
DPI = 300


def detect_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate IQR bounds and outlier counts for all numerical columns."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    rows = []

    for col in num_cols:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = series[(series < lower) | (series > upper)]
        count = int(len(outliers))
        pct = (count / len(series)) * 100.0

        rows.append({
            "Variable": col,
            "Q1": round(q1, 4),
            "Q3": round(q3, 4),
            "IQR": round(iqr, 4),
            "Lower_Bound": round(lower, 4),
            "Upper_Bound": round(upper, 4),
            "Outlier_Count": count,
            "Outlier_Percentage": round(pct, 2),
        })

    return pd.DataFrame(rows)


def plot_outliers(df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    """Visualize outliers in key numerical variables."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 1. Absences boxplot with IQR upper bound annotated
    abs_row = summary_df[summary_df["Variable"] == "absences"].iloc[0]
    sns.boxplot(x=df["absences"], color="#e76f51", ax=axes[0, 0])
    axes[0, 0].axvline(abs_row["Upper_Bound"], color="#d62728", linestyle="--", linewidth=1.8,
                       label=f"Upper Bound = {abs_row['Upper_Bound']:.1f}")
    axes[0, 0].set_title(f"Absences Outliers (Count = {int(abs_row['Outlier_Count'])})", fontweight="bold")
    axes[0, 0].legend()

    # 2. G2 boxplot with IQR lower bound annotated
    g2_row = summary_df[summary_df["Variable"] == "G2"].iloc[0]
    sns.boxplot(x=df["G2"], color="#457b9d", ax=axes[0, 1])
    axes[0, 1].axvline(g2_row["Lower_Bound"], color="#d62728", linestyle="--", linewidth=1.8,
                       label=f"Lower Bound = {g2_row['Lower_Bound']:.1f}")
    axes[0, 1].set_title(f"Second-Period Grade (G2) Outliers (Count = {int(g2_row['Outlier_Count'])})", fontweight="bold")
    axes[0, 1].legend()

    # 3. G3 boxplot (showing 0-grade observations vs IQR bounds)
    g3_row = summary_df[summary_df["Variable"] == "G3"].iloc[0]
    sns.boxplot(x=df["G3"], color="#2a9d8f", ax=axes[1, 0])
    axes[1, 0].set_title(f"Final Grade (G3) Distribution (IQR Outliers = {int(g3_row['Outlier_Count'])})", fontweight="bold")

    # 4. Bar chart of outlier counts across variables that have outliers
    has_outliers = summary_df[summary_df["Outlier_Count"] > 0].sort_values("Outlier_Count", ascending=True)
    axes[1, 1].barh(has_outliers["Variable"], has_outliers["Outlier_Count"], color="#264653", edgecolor="black")
    axes[1, 1].set_title("Number of IQR Outliers by Numerical Variable", fontweight="bold")
    axes[1, 1].set_xlabel("Outlier Count")

    plt.suptitle("IQR Outlier Detection & Visualization", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "08_outlier_visualization.png", dpi=DPI, bbox_inches="tight")
    plt.close()


def compare_outlier_impact(df: pd.DataFrame, summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare summary statistics and model performance on:
    1) Original dataset (395 rows)
    2) Dataset with IQR-detected 'absences' outliers removed (experiment only)
    """
    abs_upper = float(summary_df.loc[summary_df["Variable"] == "absences", "Upper_Bound"].iloc[0])
    df_no_abs_outliers = df[df["absences"] <= abs_upper].copy()

    features = ["studytime", "absences", "G1", "G2"]
    results = []

    for label, sub_df in [("Original Dataset", df), ("Without Absences Outliers", df_no_abs_outliers)]:
        X = sub_df[features]
        y = sub_df["G3"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

        lr = LinearRegression().fit(X_train, y_train)
        lr_pred = lr.predict(X_test)

        gb = GradientBoostingRegressor(random_state=42).fit(X_train, y_train)
        gb_pred = gb.predict(X_test)

        results.append({
            "Dataset_Version": label,
            "Rows": len(sub_df),
            "Absences_Mean": round(float(sub_df["absences"].mean()), 4),
            "Absences_Std": round(float(sub_df["absences"].std(ddof=1)), 4),
            "G3_Mean": round(float(sub_df["G3"].mean()), 4),
            "G3_Std": round(float(sub_df["G3"].std(ddof=1)), 4),
            "LR_RMSE": round(float(np.sqrt(mean_squared_error(y_test, lr_pred))), 4),
            "LR_R2": round(float(r2_score(y_test, lr_pred)), 4),
            "GB_RMSE": round(float(np.sqrt(mean_squared_error(y_test, gb_pred))), 4),
            "GB_R2": round(float(r2_score(y_test, gb_pred)), 4),
        })

    return pd.DataFrame(results)


def main():
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, sep=";")
    summary_df = detect_outliers_iqr(df)
    summary_df.to_csv(RESULTS_DIR / "outlier_summary.csv", index=False)

    print("=" * 60)
    print("IQR OUTLIER DETECTION SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False))

    plot_outliers(df, summary_df)

    impact_df = compare_outlier_impact(df, summary_df)
    impact_df.to_csv(RESULTS_DIR / "outlier_impact_comparison.csv", index=False)

    print("\n" + "=" * 60)
    print("OUTLIER REMOVAL EXPERIMENT (ORIGINAL VS FILTERED ABSENCES)")
    print("=" * 60)
    print(impact_df.to_string(index=False))


if __name__ == "__main__":
    main()
