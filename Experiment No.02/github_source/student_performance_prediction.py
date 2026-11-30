"""
Student Performance Prediction System
-------------------------------------
Predicts final Mathematics grade (G3) using:
- studytime
- absences (attendance proxy; lower absences generally means better attendance)
- previous grades G1 and G2

Also demonstrates categorical preprocessing using all available predictors
in an optional full-feature model.

Dataset: UCI Student Performance Dataset
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "student-mat.csv"
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42


def evaluate(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    return rmse, r2, pred


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load data
    df = pd.read_csv(DATA_PATH, sep=";")

    print("Shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nData types:")
    print(df.dtypes)

    # 2. Basic cleaning
    df = df.drop_duplicates().copy()

    # 3. Exploratory Data Analysis
    print("\nDescriptive statistics:")
    print(df[["studytime", "absences", "G1", "G2", "G3"]].describe())

    plt.figure(figsize=(7, 5))
    plt.hist(df["G3"], bins=11, edgecolor="black")
    plt.title("Distribution of Final Grade (G3)")
    plt.xlabel("Final Grade")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "g3_distribution.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(df["studytime"], df["G3"], alpha=0.65)
    plt.title("Study Time vs Final Grade")
    plt.xlabel("Study Time")
    plt.ylabel("Final Grade (G3)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "studytime_vs_g3.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(df["absences"], df["G3"], alpha=0.65)
    plt.title("Absences vs Final Grade")
    plt.xlabel("Number of Absences")
    plt.ylabel("Final Grade (G3)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "absences_vs_g3.png"), dpi=150)
    plt.close()

    corr = df[["studytime", "absences", "G1", "G2", "G3"]].corr()
    plt.figure(figsize=(7, 5))
    plt.imshow(corr, aspect="auto")
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns)
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_matrix.png"), dpi=150)
    plt.close()

    # 4. Primary model: requested predictors
    # Absences is used as the available attendance proxy.
    features = ["studytime", "absences", "G1", "G2"]
    X = df[features]
    y = df["G3"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }

    results = []
    predictions = {}

    for name, estimator in models.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ])
        rmse, r2, pred = evaluate(
            pipe, X_train, X_test, y_train, y_test
        )
        results.append({"Model": name, "RMSE": rmse, "R2": r2})
        predictions[name] = pred

    results_df = pd.DataFrame(results).sort_values("RMSE")
    print("\nPrimary model results:")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)

    # 5. Best model: actual vs predicted plot
    best_name = results_df.iloc[0]["Model"]
    best_pred = predictions[best_name]

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, best_pred, alpha=0.7)
    low = min(y_test.min(), best_pred.min())
    high = max(y_test.max(), best_pred.max())
    plt.plot([low, high], [low, high], linestyle="--")
    plt.title(f"Actual vs Predicted G3 - {best_name}")
    plt.xlabel("Actual G3")
    plt.ylabel("Predicted G3")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"), dpi=150)
    plt.close()

    # 6. Optional full-feature model to demonstrate categorical encoding
    X_full = df.drop(columns=["G3"])
    y_full = df["G3"]

    categorical = X_full.select_dtypes(include=["object"]).columns.tolist()
    numerical = X_full.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numerical),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    Xf_train, Xf_test, yf_train, yf_test = train_test_split(
        X_full, y_full, test_size=0.20, random_state=RANDOM_STATE
    )

    full_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(random_state=RANDOM_STATE))
    ])

    full_rmse, full_r2, _ = evaluate(
        full_model, Xf_train, Xf_test, yf_train, yf_test
    )

    print("\nOptional full-feature Gradient Boosting:")
    print(f"RMSE: {full_rmse:.4f}")
    print(f"R2:   {full_r2:.4f}")

    print("\nBest primary model:", best_name)
    print("All output files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
