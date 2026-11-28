"""
Machine Learning Model Evaluation & Feature Importance
------------------------------------------------------
Reproduces and extends the GitHub source models
(VanshBakshi/Student-Performance-Prediction-System):
1. Primary 4-feature models: Linear Regression, Random Forest, Gradient Boosting
   using ['studytime', 'absences', 'G1', 'G2'] -> G3 (80/20 split, random_state=42).
2. Full-feature Gradient Boosting Regressor (32 predictors with One-Hot Encoding).
3. Experiment without previous grades (G1, G2) to evaluate predictive power
   from demographic/behavioral features alone (avoiding grade-leakage dominance).
4. Computes MAE, MSE, RMSE, R2 on both Training and Test sets to check overfitting.
5. Generates model comparison, actual-vs-predicted, and feature importance charts.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "student-mat.csv"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
RANDOM_STATE = 42

sns.set_theme(style="whitegrid")
DPI = 300


def compute_metrics(y_true, y_pred) -> dict:
    """Compute MAE, MSE, RMSE, and R2."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": round(float(mae), 4),
        "MSE": round(float(mse), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4),
    }


def evaluate_pipeline(name: str, pipe: Pipeline, X_train, X_test, y_train, y_test, feature_set: str):
    """Fit pipeline and return train/test metrics and test predictions."""
    pipe.fit(X_train, y_train)
    train_pred = pipe.predict(X_train)
    test_pred = pipe.predict(X_test)

    train_m = compute_metrics(y_train, train_pred)
    test_m = compute_metrics(y_test, test_pred)

    row = {
        "Model": name,
        "Feature_Set": feature_set,
        "Train_MAE": train_m["MAE"],
        "Train_RMSE": train_m["RMSE"],
        "Train_R2": train_m["R2"],
        "Test_MAE": test_m["MAE"],
        "Test_MSE": test_m["MSE"],
        "Test_RMSE": test_m["RMSE"],
        "Test_R2": test_m["R2"],
    }
    return row, test_pred, pipe


def main():
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH, sep=";").drop_duplicates().copy()

    # ---------------------------------------------------------
    # 1. Primary GitHub Models (studytime, absences, G1, G2)
    # ---------------------------------------------------------
    primary_features = ["studytime", "absences", "G1", "G2"]
    X = df[primary_features]
    y = df["G3"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    base_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    all_results = []
    test_predictions = {}
    fitted_pipes = {}

    for name, estimator in base_models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ])
        row, pred, fitted = evaluate_pipeline(
            name, pipe, X_train, X_test, y_train, y_test, "Primary (4 features)"
        )
        all_results.append(row)
        test_predictions[name] = pred
        fitted_pipes[name] = fitted

    # ---------------------------------------------------------
    # 2. Full-Feature Gradient Boosting (from GitHub source)
    # ---------------------------------------------------------
    X_full = df.drop(columns=["G3"])
    y_full = df["G3"]
    cat_cols = X_full.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X_full.select_dtypes(exclude=["object", "string"]).columns.tolist()

    preprocessor_full = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols),
    ])

    Xf_train, Xf_test, yf_train, yf_test = train_test_split(
        X_full, y_full, test_size=0.20, random_state=RANDOM_STATE
    )

    full_gb_pipe = Pipeline([
        ("preprocessor", preprocessor_full),
        ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])
    full_row, full_pred, full_fitted = evaluate_pipeline(
        "Gradient Boosting (Full Features)", full_gb_pipe,
        Xf_train, Xf_test, yf_train, yf_test, "All 32 features"
    )
    all_results.append(full_row)

    results_df = pd.DataFrame(all_results).sort_values("Test_RMSE")
    results_df.to_csv(RESULTS_DIR / "model_evaluation_results.csv", index=False)

    print("=" * 60)
    print("MODEL EVALUATION RESULTS (WITH PRIOR GRADES G1, G2)")
    print("=" * 60)
    print(results_df.to_string(index=False))

    # ---------------------------------------------------------
    # 3. Experiment WITHOUT G1 and G2 (No Prior Grades)
    # ---------------------------------------------------------
    X_noprior = df.drop(columns=["G1", "G2", "G3"])
    cat_np = X_noprior.select_dtypes(include=["object", "string"]).columns.tolist()
    num_np = X_noprior.select_dtypes(exclude=["object", "string"]).columns.tolist()

    prep_np = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_np),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_np),
    ])

    Xnp_train, Xnp_test, ynp_train, ynp_test = train_test_split(
        X_noprior, y_full, test_size=0.20, random_state=RANDOM_STATE
    )

    noprior_results = []
    for name, estimator in base_models.items():
        np_pipe = Pipeline([
            ("preprocessor", prep_np),
            ("model", clone(estimator)),
        ])
        row, _, _ = evaluate_pipeline(
            name, np_pipe, Xnp_train, Xnp_test, ynp_train, ynp_test, "No Prior Grades (30 features)"
        )
        noprior_results.append(row)

    noprior_df = pd.DataFrame(noprior_results).sort_values("Test_RMSE")
    noprior_df.to_csv(RESULTS_DIR / "no_prior_grades_results.csv", index=False)

    print("\n" + "=" * 60)
    print("EXPERIMENT WITHOUT PRIOR GRADES (G1, G2 REMOVED)")
    print("=" * 60)
    print(noprior_df.to_string(index=False))

    # ---------------------------------------------------------
    # 4. Model Comparison Chart
    # ---------------------------------------------------------
    primary_df = results_df[results_df["Feature_Set"] == "Primary (4 features)"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.barplot(data=primary_df, x="Model", y="Test_RMSE", hue="Model", palette="Blues_d", legend=False, ax=axes[0])
    axes[0].set_title("Model Comparison: Test RMSE (Lower is Better)", fontweight="bold")
    axes[0].set_ylabel("Test RMSE (Grade Points)")
    axes[0].set_xlabel("")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=3)

    sns.barplot(data=primary_df, x="Model", y="Test_R2", hue="Model", palette="Greens_d", legend=False, ax=axes[1])
    axes[1].set_title("Model Comparison: Test R² Score (Higher is Better)", fontweight="bold")
    axes[1].set_ylabel("Test R² Score")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_xlabel("")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", padding=3)

    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "09_model_comparison.png", dpi=DPI)
    plt.close()

    # ---------------------------------------------------------
    # 5. Actual vs Predicted Plot (Best Primary Model)
    # ---------------------------------------------------------
    best_name = primary_df.iloc[0]["Model"]
    best_pred = test_predictions[best_name]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(y_test, best_pred, alpha=0.75, color="#1f77b4", edgecolor="white", linewidth=0.5)
    low = min(y_test.min(), best_pred.min())
    high = max(y_test.max(), best_pred.max())
    ax.plot([low, high], [low, high], linestyle="--", color="#d62728", linewidth=2, label="Perfect Prediction (y = x)")
    ax.set_title(f"Actual vs Predicted Final Grade (G3) — {best_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual G3")
    ax.set_ylabel("Predicted G3")
    ax.legend()
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "10_actual_vs_predicted.png", dpi=DPI)
    plt.close()

    # ---------------------------------------------------------
    # 6. Feature Importance (Random Forest & Gradient Boosting)
    # ---------------------------------------------------------
    rf_imp = fitted_pipes["Random Forest"].named_steps["model"].feature_importances_
    gb_imp = fitted_pipes["Gradient Boosting"].named_steps["model"].feature_importances_

    imp_df = pd.DataFrame({
        "Feature": primary_features,
        "Random_Forest_Importance": np.round(rf_imp, 4),
        "Gradient_Boosting_Importance": np.round(gb_imp, 4),
    }).sort_values("Random_Forest_Importance", ascending=False)
    imp_df.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE (PRIMARY 4 FEATURES)")
    print("=" * 60)
    print(imp_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))
    imp_melted = imp_df.melt(id_vars="Feature", var_name="Model", value_name="Importance")
    imp_melted["Model"] = imp_melted["Model"].str.replace("_Importance", "").str.replace("_", " ")
    sns.barplot(data=imp_melted, x="Importance", y="Feature", hue="Model", palette="Set2", ax=ax)
    ax.set_title("Feature Importance in Predicting Final Grade (G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Feature Importance")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "11_feature_importance.png", dpi=DPI)
    plt.close()


if __name__ == "__main__":
    main()
