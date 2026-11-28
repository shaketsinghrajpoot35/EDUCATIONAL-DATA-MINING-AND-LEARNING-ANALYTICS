"""
Exploratory Data Visualization
------------------------------
Generates publication-quality charts for the Student Performance dataset:
1. Final grade (G3) histogram with mean and median markers
2. Histograms of academic variables (G1, G2, studytime, absences)
3. Boxplots for grade variables (G1, G2, G3) and numerical features
4. Scatter plots (studytime vs G3, G1/G2 vs G3, absences vs G3)
5. Pearson correlation heatmap and correlation tables
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "student-mat.csv"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"

sns.set_theme(style="whitegrid", palette="deep")
DPI = 300


def plot_final_grade_histogram(df: pd.DataFrame) -> None:
    """Create histogram of final Mathematics grade (G3)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["G3"], bins=21, kde=True, color="#2b5c8f", edgecolor="black", alpha=0.75, ax=ax)

    mean_val = df["G3"].mean()
    median_val = df["G3"].median()
    ax.axvline(mean_val, color="#d62728", linestyle="--", linewidth=2, label=f"Mean = {mean_val:.2f}")
    ax.axvline(median_val, color="#2ca02c", linestyle="-.", linewidth=2, label=f"Median = {median_val:.2f}")

    ax.set_title("Distribution of Final Mathematics Grade (G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Final Grade (G3, scale 0-20)", fontsize=11)
    ax.set_ylabel("Number of Students", fontsize=11)
    ax.legend()
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "01_final_grade_histogram.png", dpi=DPI)
    plt.close()


def plot_academic_histograms(df: pd.DataFrame) -> None:
    """Create a 2x2 grid of histograms for G1, G2, studytime, and absences."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    # G1
    sns.histplot(df["G1"], bins=18, kde=True, color="#1f77b4", edgecolor="black", ax=axes[0, 0])
    axes[0, 0].set_title("First-Period Grade (G1) Distribution", fontweight="bold")
    axes[0, 0].set_xlabel("G1 Grade (0-20)")
    axes[0, 0].set_ylabel("Count")

    # G2
    sns.histplot(df["G2"], bins=18, kde=True, color="#ff7f0e", edgecolor="black", ax=axes[0, 1])
    axes[0, 1].set_title("Second-Period Grade (G2) Distribution", fontweight="bold")
    axes[0, 1].set_xlabel("G2 Grade (0-20)")
    axes[0, 1].set_ylabel("Count")

    # Study Time
    study_counts = df["studytime"].value_counts().sort_index()
    axes[1, 0].bar(study_counts.index.astype(str), study_counts.values, color="#2ca02c", edgecolor="black", alpha=0.8)
    axes[1, 0].set_title("Weekly Study Time Distribution (1=<2h, 4=>10h)", fontweight="bold")
    axes[1, 0].set_xlabel("Study Time Category (1 to 4)")
    axes[1, 0].set_ylabel("Number of Students")

    # Absences
    sns.histplot(df["absences"], bins=20, kde=True, color="#d62728", edgecolor="black", ax=axes[1, 1])
    axes[1, 1].set_title("School Absences Distribution", fontweight="bold")
    axes[1, 1].set_xlabel("Number of Absences")
    axes[1, 1].set_ylabel("Number of Students")

    plt.suptitle("Academic & Study Behavior Distributions", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "02_academic_histograms.png", dpi=DPI, bbox_inches="tight")
    plt.close()


def plot_grade_boxplots(df: pd.DataFrame) -> None:
    """Create boxplots for G1, G2, G3 and key numerical features."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Grade variables boxplot
    grade_melted = df[["G1", "G2", "G3"]].melt(var_name="Grade Period", value_name="Score")
    sns.boxplot(data=grade_melted, x="Grade Period", y="Score", hue="Grade Period",
                palette="Set2", legend=False, ax=axes[0])
    axes[0].set_title("Boxplots of G1, G2, and Final Grade (G3)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Grade Period")
    axes[0].set_ylabel("Score (0-20)")

    # Absences & Studytime / Failures boxplots (standardized view or separate subplots)
    sns.boxplot(y=df["absences"], color="#e76f51", ax=axes[1])
    axes[1].set_title("Boxplot of School Absences (Outlier Check)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Number of Absences")
    axes[1].set_xlabel("absences")

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "03_grade_boxplot.png", dpi=DPI)
    plt.close()


def plot_scatter_relationships(df: pd.DataFrame) -> None:
    """Create scatter plots exploring relationships with final grade (G3)."""
    # 1. Study Time vs G3 (with slight horizontal jitter so overlapping points are visible)
    fig, ax = plt.subplots(figsize=(8, 5))
    rng = np.random.default_rng(42)
    jittered_study = df["studytime"] + rng.uniform(-0.12, 0.12, size=len(df))
    ax.scatter(jittered_study, df["G3"], alpha=0.6, color="#2a9d8f", edgecolor="white", linewidth=0.5)
    z = np.polyfit(df["studytime"], df["G3"], 1)
    p = np.poly1d(z)
    x_line = np.array([1, 2, 3, 4])
    ax.plot(x_line, p(x_line), color="#d62728", linestyle="--", linewidth=2, label=f"Trendline (slope={z[0]:.2f})")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1 (<2h)", "2 (2-5h)", "3 (5-10h)", "4 (>10h)"])
    ax.set_title("Study Time vs Final Grade (G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Weekly Study Time Category", fontsize=11)
    ax.set_ylabel("Final Grade (G3)", fontsize=11)
    ax.legend()
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "04_studytime_vs_g3_scatter.png", dpi=DPI)
    plt.close()

    # 2. Previous Grades (G1 and G2) vs G3
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.regplot(data=df, x="G1", y="G3", scatter_kws={"alpha": 0.6, "color": "#1f77b4"},
                line_kws={"color": "#d62728", "linewidth": 2}, ax=axes[0])
    axes[0].set_title(f"G1 vs Final Grade G3 (r = {df['G1'].corr(df['G3']):.3f})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("First-Period Grade (G1)")
    axes[0].set_ylabel("Final Grade (G3)")

    sns.regplot(data=df, x="G2", y="G3", scatter_kws={"alpha": 0.6, "color": "#ff7f0e"},
                line_kws={"color": "#d62728", "linewidth": 2}, ax=axes[1])
    axes[1].set_title(f"G2 vs Final Grade G3 (r = {df['G2'].corr(df['G3']):.3f})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Second-Period Grade (G2)")
    axes[1].set_ylabel("Final Grade (G3)")

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "05_previous_grades_vs_g3_scatter.png", dpi=DPI)
    plt.close()

    # 3. Absences vs G3
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.regplot(data=df, x="absences", y="G3", scatter_kws={"alpha": 0.6, "color": "#6a4c93"},
                line_kws={"color": "#d62728", "linewidth": 2}, ax=ax)
    ax.set_title(f"School Absences vs Final Grade G3 (r = {df['absences'].corr(df['G3']):.3f})",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Absences", fontsize=11)
    ax.set_ylabel("Final Grade (G3)", fontsize=11)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "06_absences_vs_g3_scatter.png", dpi=DPI)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Compute Pearson correlations and generate a correlation heatmap."""
    # Full numerical correlation matrix
    num_df = df.select_dtypes(include=[np.number])
    full_corr = num_df.corr(method="pearson")
    full_corr.round(4).to_csv(RESULTS_DIR / "correlation_matrix.csv")

    # Correlations with G3 sorted
    g3_corr = full_corr["G3"].drop("G3").sort_values(ascending=False).reset_index()
    g3_corr.columns = ["Feature", "Pearson_r_with_G3"]
    g3_corr["Pearson_r_with_G3"] = g3_corr["Pearson_r_with_G3"].round(4)
    g3_corr.to_csv(RESULTS_DIR / "g3_correlations.csv", index=False)

    # Focused heatmap for readability
    selected_cols = [
        "G3", "G2", "G1", "failures", "Medu", "Fedu",
        "age", "studytime", "absences", "goout", "Dalc", "Walc", "health"
    ]
    corr_sub = df[selected_cols].corr(method="pearson")

    fig, ax = plt.subplots(figsize=(11, 8.5))
    sns.heatmap(
        corr_sub,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        square=True,
        cbar_kws={"shrink": 0.85, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Heatmap of Key Academic & Student Variables", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "07_correlation_heatmap.png", dpi=DPI)
    plt.close()

    print("\nTop correlations with G3:")
    print(g3_corr.to_string(index=False))


def main():
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, sep=";")
    plot_final_grade_histogram(df)
    plot_academic_histograms(df)
    plot_grade_boxplots(df)
    plot_scatter_relationships(df)
    plot_correlation_heatmap(df)

    print(f"\nAll EDA visualizations saved in: {GRAPHS_DIR}")


if __name__ == "__main__":
    main()
