"""
Binary Pass/Fail Classification Evaluation (TP, TN, FP, FN, Accuracy, Precision, Recall, F1)
------------------------------------------------------------------------------------------
Converts the final Mathematics grade (G3, scale 0-20) into a binary Pass/Fail target
using the standard threshold:
    Pass (1) if G3 >= 10
    Fail (0) if G3 < 10

Evaluates Logistic Regression, Random Forest Classifier, and Gradient Boosting Classifier
on the primary 4 predictors ['studytime', 'absences', 'G1', 'G2'] (80/20 split, random_state=42).

Generates:
- outputs/results/classification_results.csv
- outputs/graphs/12_confusion_matrices.png
- outputs/graphs/13_classification_comparison.png
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "student-mat.csv"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
RANDOM_STATE = 42

sns.set_theme(style="whitegrid")
DPI = 300


def main():
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, sep=";").drop_duplicates().copy()

    # Binary target: Pass (1) if G3 >= 10, Fail (0) if G3 < 10
    df["Pass_Fail"] = (df["G3"] >= 10).astype(int)

    features = ["studytime", "absences", "G1", "G2"]
    X = df[features]
    y = df["Pass_Fail"]

    print("=" * 65)
    print("PASS / FAIL CLASS DISTRIBUTION (Pass >= 10, Fail < 10)")
    print("=" * 65)
    counts = y.value_counts().sort_index()
    print(f"Fail (0): {counts.get(0, 0)} students ({counts.get(0, 0) / len(y) * 100:.2f}%)")
    print(f"Pass (1): {counts.get(1, 0)} students ({counts.get(1, 0) / len(y) * 100:.2f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    classifiers = {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    results = []
    conf_matrices = {}

    for name, clf in classifiers.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", clf),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # confusion_matrix with labels=[0, 1] -> [[TN, FP], [FN, TP]]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results.append({
            "Model": name,
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Accuracy": round(float(acc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1_Score": round(float(f1), 4),
        })
        conf_matrices[name] = cm

    results_df = pd.DataFrame(results).sort_values("F1_Score", ascending=False)
    results_path = RESULTS_DIR / "classification_results.csv"
    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 65)
    print("CLASSIFICATION EVALUATION RESULTS (TEST SET: 79 STUDENTS)")
    print("=" * 65)
    print(results_df.to_string(index=False))
    print(f"\nSaved classification results to: {results_path}")

    # 1. Confusion Matrix Heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    labels = ["Fail (0)", "Pass (1)"]
    for ax, (name, cm) in zip(axes, conf_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(f"{name}\nConfusion Matrix", fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    plt.suptitle("Confusion Matrices for Pass/Fail Prediction (G3 >= 10)", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "12_confusion_matrices.png", dpi=DPI, bbox_inches="tight")
    plt.close()

    # 2. Classification Metrics Bar Chart
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].str.replace("_", " ")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", palette="Set2", ax=ax)
    ax.set_title("Classification Metrics Comparison (Accuracy, Precision, Recall, F1)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0 to 1)")
    ax.set_xlabel("Evaluation Metric")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    plt.legend(title="Model", loc="lower right")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "13_classification_comparison.png", dpi=DPI)
    plt.close()


if __name__ == "__main__":
    main()
