# Exploratory Data Analysis of Student Performance

## 1. Experiment Title
**Exploratory Data Analysis of Student Performance**

---

## 2. Aim
To perform Exploratory Data Analysis (EDA), descriptive statistical analysis, data visualization, IQR-based outlier detection, and regression-based machine learning evaluation on a real-world student performance dataset sourced from GitHub (`VanshBakshi/Student-Performance-Prediction-System`), and to interpret the factors affecting students' final Mathematics grades (`G3`).

---

## 3. Objectives
1. Inspect and load the UCI Student Performance dataset (`student-mat.csv`) from the verified GitHub source.
2. Check data quality including shape, data types, missing values, and duplicate records.
3. Compute descriptive statistics (count, mean, median, mode, standard deviation, variance, min, max, range, quartiles, IQR, skewness).
4. Create clear visualizations: histograms, boxplots, scatter plots, and a Pearson correlation heatmap.
5. Detect outliers using the Interquartile Range (IQR) method and analyze their impact on statistics and models.
6. Run and evaluate the existing GitHub machine learning models (Linear Regression, Random Forest Regressor, Gradient Boosting Regressor) using MAE, MSE, RMSE, and $R^2$ score.
7. Analyze feature importance and test model performance without prior grades (`G1`, `G2`) to examine grade-leakage dependency.

---

## 4. Problem Statement
Educational institutions collect academic, attendance, and demographic data about students, but raw tabular records do not directly reveal patterns or at-risk students. By applying Exploratory Data Analysis (EDA) and machine learning regression techniques to the UCI Student Performance Mathematics dataset (`student-mat.csv`), we aim to understand grade distributions, identify relationships between study habits, absences, prior grades, and final performance (`G3`), detect anomalous observations (outliers), and evaluate how accurately final grades can be predicted.

---

## 5. Dataset Source and GitHub Repository
- **GitHub Repository:** `https://github.com/VanshBakshi/Student-Performance-Prediction-System` (preserved untouched inside `github_source/`).
- **Original Dataset:** UCI Machine Learning Repository — Student Performance Dataset (`student-mat.csv`, Cortez & Silva, 2008).
- **Working Copy:** `dataset/student-mat.csv`
- **Original GitHub Script:** `github_source/student_performance_prediction.py` (uses Linear Regression, Random Forest Regressor, and Gradient Boosting Regressor to predict `G3`).

---

## 6. Dataset Description
The dataset contains **395 student records** and **33 attributes** (16 numerical integer attributes and 17 categorical string attributes), separated by semicolons (`;`).

Key variables used in this practical:
- **`G3`** *(Target Variable)*: Final Mathematics grade (integer from 0 to 20).
- **`G1`**: First-period grade (0 to 20).
- **`G2`**: Second-period grade (0 to 20).
- **`studytime`**: Weekly study time category (`1`: <2 hours, `2`: 2–5 hours, `3`: 5–10 hours, `4`: >10 hours).
- **`absences`**: Number of school absences (0 to 75).
- **`failures`**: Number of past class failures (0 to 3).
- **`Medu` / `Fedu`**: Mother's and Father's education level (0 to 4).
- **Other attributes**: School (`GP`, `MS`), sex (`F`, `M`), age (15–22), family size, internet access, romantic relationship, alcohol consumption (`Dalc`, `Walc`), health, and free time.

---

## 7. Software and Libraries Used
- **Operating System:** Windows 11
- **IDE:** Visual Studio Code (VS Code)
- **Language:** Python 3.13.3
- **Libraries:**
  - `pandas` (data loading, cleaning, descriptive statistics)
  - `numpy` (numerical operations)
  - `matplotlib` & `seaborn` (visualizations)
  - `scikit-learn` (preprocessing, train-test split, regression models, metrics)

---

## 8. Methodology
1. **Environment & Data Setup:** Cloned the GitHub repository into `github_source/`, created a Python virtual environment (`.venv`), installed dependencies from `requirements.txt`, and copied `student-mat.csv` to `dataset/`.
2. **Data Inspection & Descriptive Statistics (`src/eda.py`):** Checked dimensions, data types, missing values, duplicates, categorical unique values, and computed numerical descriptive statistics saved to `outputs/results/descriptive_statistics.csv`.
3. **Visualization (`src/visualization.py`):** Generated histograms, boxplots, scatter plots, and a Pearson correlation heatmap saved to `outputs/graphs/`.
4. **Outlier Detection (`src/outlier_analysis.py`):** Applied the IQR rule ($Q1 - 1.5 \times \text{IQR}$ to $Q3 + 1.5 \times \text{IQR}$) and compared model performance with and without `absences` outliers.
5. **Model Training & Evaluation (`src/model_evaluation.py`):** Reproduced the GitHub models (80/20 split, `random_state=42`), computed Train and Test MAE, MSE, RMSE, and $R^2$, extracted feature importances, and ran an experiment excluding `G1` and `G2`.

---

## 9. Data Loading and Preprocessing
- **Shape:** 395 rows × 33 columns.
- **Missing Values:** **0 missing values** across all 33 columns.
- **Duplicate Rows:** **0 duplicate rows**.
- **Data Types:** 16 `int64` columns and 17 `str` (categorical) columns.
- **Preprocessing in ML Pipeline:** Median imputation (`SimpleImputer(strategy="median")`) for numerical features, and most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categorical features in the full-feature and no-prior-grades experiments.

---

## 10. Exploratory Data Analysis
Initial inspection confirmed that the dataset is clean with no missing or duplicate entries. The target variable `G3` spans the full 0–20 grading scale, whereas `G1` ranges from 3 to 19 and `G2` ranges from 0 to 19. Notably, several students received a final grade of `G3 = 0` even when their `G1` was non-zero, which strongly influences the lower tail of the grade distribution.

---

## 11. Descriptive Statistics
Descriptive statistics were computed for all 16 numerical variables (`outputs/results/descriptive_statistics.csv`). The key academic variables are summarized below:

| Variable | Count | Mean | Median | Mode | Std Dev | Variance | Min | Q1 (25%) | Q3 (75%) | Max | Range | IQR | Skewness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G3` | 395 | 10.4152 | 11.0 | 10.0 | 4.5814 | 20.9896 | 0.0 | 8.0 | 14.0 | 20.0 | 20.0 | 6.0 | -0.7327 |
| `G2` | 395 | 10.7139 | 11.0 | 9.0 | 3.7615 | 14.1489 | 0.0 | 9.0 | 13.0 | 19.0 | 19.0 | 4.0 | -0.4316 |
| `G1` | 395 | 10.9089 | 11.0 | 10.0 | 3.3192 | 11.0171 | 3.0 | 8.0 | 13.0 | 19.0 | 16.0 | 5.0 | 0.2406 |
| `studytime` | 395 | 2.0354 | 2.0 | 2.0 | 0.8392 | 0.7043 | 1.0 | 1.0 | 2.0 | 4.0 | 3.0 | 1.0 | 0.6321 |
| `absences` | 395 | 5.7089 | 4.0 | 0.0 | 8.0031 | 64.0495 | 0.0 | 0.0 | 8.0 | 75.0 | 75.0 | 8.0 | 3.6716 |
| `failures` | 395 | 0.3342 | 0.0 | 0.0 | 0.7437 | 0.5530 | 0.0 | 0.0 | 0.0 | 3.0 | 3.0 | 0.0 | 2.3870 |
| `age` | 395 | 16.6962 | 17.0 | 16.0 | 1.2760 | 1.6283 | 15.0 | 16.0 | 18.0 | 22.0 | 7.0 | 2.0 | 0.4663 |

**Statistical Interpretation:**
- The average final grade (`G3`) is **10.42** out of 20, while the median is **11.0**. Because the mean is slightly lower than the median and skewness is **-0.7327**, the distribution is negatively (left) skewed due to students scoring 0.
- `absences` has a mean of **5.71** but a median of **4.0** and a mode of **0.0**, with a high standard deviation (**8.00**) and skewness (**3.67**). This indicates most students have few absences, while a small number of students have very high absences (up to 75).
- `studytime` has a median and mode of **2** (2–5 hours per week), showing most students fall in the moderate study category.

---

## 12. Histogram Analysis

![Final Grade Histogram](outputs/graphs/01_final_grade_histogram.png)

![Academic Histograms](outputs/graphs/02_academic_histograms.png)

- **Final Grade (`G3`):** Roughly bell-shaped between 5 and 20, centered near 10–11, with a noticeable spike at **0** (students who failed to complete or scored zero). This spike creates the negative skewness (-0.7327).
- **Previous Grades (`G1`, `G2`):** `G1` is slightly right-skewed (+0.2406) with no zero scores (min = 3), while `G2` has a few zero scores (min = 0, skewness = -0.4316).
- **Study Time:** Concentrated in categories 1 and 2, with fewer students in categories 3 and 4.
- **Absences:** Strongly right-skewed (+3.6716); most students have between 0 and 8 absences, with a long right tail reaching 75.

---

## 13. Boxplot Analysis

![Grade and Absences Boxplots](outputs/graphs/03_grade_boxplot.png)

- The boxplots for `G1`, `G2`, and `G3` show similar medians (11.0) and interquartile ranges (4 to 6 points), with `G3` having the widest spread (Std Dev = 4.58) and lowest whisker reaching 0.
- `G2` displays outlier dots at the bottom (scores below 3.0, i.e., 0-grade entries).
- The `absences` boxplot clearly highlights numerous upper-tail outliers above 20 absences, reaching up to 75.

---

## 14. Scatter Plot Analysis

![Study Time vs G3](outputs/graphs/04_studytime_vs_g3_scatter.png)

![Previous Grades vs G3](outputs/graphs/05_previous_grades_vs_g3_scatter.png)

![Absences vs G3](outputs/graphs/06_absences_vs_g3_scatter.png)

- **Study Time vs `G3`:** Shows a very slight upward trendline, but grades vary widely within every study-time category. Study time alone has a weak linear relationship with `G3`.
- **Previous Grades (`G1`, `G2`) vs `G3`:** Both scatter plots show a tight, strong upward linear pattern, especially `G2` vs `G3` ($r = 0.9049$). Students who score well in `G1` and `G2` almost always score well in `G3`, though a few students with moderate `G1`/`G2` drop to `G3 = 0`.
- **Absences vs `G3`:** Shows almost no linear trend ($r = 0.0342$). Interestingly, students with `G3 = 0` often have 0 recorded absences (possibly dropouts or exam absences), which weakens any simple linear correlation.

*(Note: Correlation does not imply causation. Even strong relationships like `G2` and `G3` reflect cumulative academic progression rather than `G2` directly causing `G3`.)*

---

## 15. Correlation Analysis

![Correlation Heatmap](outputs/graphs/07_correlation_heatmap.png)

From `outputs/results/g3_correlations.csv`, the Pearson correlations with `G3` are:
- **Strong Positive Correlations:** `G2` (**+0.9049**), `G1` (**+0.8015**).
- **Weak Positive Correlations:** `Medu` (+0.2171), `Fedu` (+0.1525), `studytime` (+0.0978), `famrel` (+0.0514), `absences` (+0.0342), `freetime` (+0.0113).
- **Moderate/Weak Negative Correlations:** `failures` (**-0.3604**), `age` (-0.1616), `goout` (-0.1328), `traveltime` (-0.1171), `health` (-0.0613), `Dalc` (-0.0547), `Walc` (-0.0519).

In simple terms, prior term grades (`G1`, `G2`) are by far the strongest linear predictors of the final grade `G3`, while past `failures` has the strongest negative association.

---

## 16. Outlier Detection

Using the IQR method ($\text{IQR} = Q3 - Q1$, $\text{Lower} = Q1 - 1.5 \times \text{IQR}$, $\text{Upper} = Q3 + 1.5 \times \text{IQR}$), we obtained (`outputs/results/outlier_summary.csv`):

| Variable | Q1 | Q3 | IQR | Lower Bound | Upper Bound | Outlier Count | Outlier % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `failures` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 83 | 21.01% |
| `studytime` | 1.0 | 2.0 | 1.0 | -0.5 | 3.5 | 27 | 6.84% |
| `famrel` | 4.0 | 5.0 | 1.0 | 2.5 | 6.5 | 26 | 6.58% |
| `freetime` | 3.0 | 4.0 | 1.0 | 1.5 | 5.5 | 19 | 4.81% |
| `Dalc` | 1.0 | 2.0 | 1.0 | -0.5 | 3.5 | 18 | 4.56% |
| `absences` | 0.0 | 8.0 | 8.0 | -12.0 | 20.0 | 15 | 3.80% |
| `G2` | 9.0 | 13.0 | 4.0 | 3.0 | 19.0 | 13 | 3.29% |
| `traveltime` | 1.0 | 2.0 | 1.0 | -0.5 | 3.5 | 8 | 2.03% |
| `Fedu` | 2.0 | 3.0 | 1.0 | 0.5 | 4.5 | 2 | 0.51% |
| `age` | 16.0 | 18.0 | 2.0 | 13.0 | 21.0 | 1 | 0.25% |
| `G3` | 8.0 | 14.0 | 6.0 | -1.0 | 23.0 | 0 | 0.00% |

![Outlier Visualization](outputs/graphs/08_outlier_visualization.png)

**Discussion & Outlier Removal Experiment:**
- **Why observations are flagged:** In `absences`, 15 students had more than 20 absences (up to 75). In `failures`, because >75% of students had 0 failures ($Q1 = Q3 = 0$), any student with 1–3 failures is mechanically flagged as an outlier.
- **Valid observations vs. errors:** These are valid student records, not data-entry errors. Deleting `failures > 0` or `studytime = 4` would destroy valuable information about struggling or high-effort students.
- **Impact Experiment (`outputs/results/outlier_impact_comparison.csv`):** Removing the 15 `absences` outliers (>20) reduced `absences` mean from **5.71** to **4.60** and standard deviation from **8.00** to **4.97**. On the test split, Linear Regression $R^2$ rose from **0.7962** to **0.8565** (RMSE: 2.0443 → 1.9735), and Gradient Boosting $R^2$ rose from **0.8446** to **0.8722** (though RMSE slightly increased from 1.7850 to 1.8623 due to the changed test split). We retained all 395 valid records in the main analysis.

---

## 17. Machine Learning Models
From `github_source/student_performance_prediction.py`, the following regression models were evaluated using an **80/20 train-test split** (`random_state=42`):
1. **Linear Regression** (Primary 4 features: `studytime`, `absences`, `G1`, `G2`)
2. **Random Forest Regressor** (`n_estimators=300`, `random_state=42`, Primary 4 features)
3. **Gradient Boosting Regressor** (`random_state=42`, Primary 4 features)
4. **Gradient Boosting Regressor (Full Features)** (All 32 predictors with median imputation + One-Hot Encoding)
5. **No-Prior-Grades Experiment** (30 predictors with `G1` and `G2` removed to evaluate prediction without prior grades)

---

## 18. Model Evaluation Metrics
- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual grades. Easy to interpret in grade points.
- **MSE (Mean Squared Error):** Average of squared errors; penalizes large prediction errors more heavily.
- **RMSE (Root Mean Squared Error):** Square root of MSE, expressed in the same unit as `G3` (0–20 grade points). Lower is better.
- **$R^2$ Score (Coefficient of Determination):** Proportion of variance in `G3` explained by the model (closer to 1.0 is better).

---

## 19. Model Comparison

### A. With Prior Grades (`outputs/results/model_evaluation_results.csv`)

| Model | Feature Set | Train MAE | Train RMSE | Train $R^2$ | Test MAE | Test MSE | Test RMSE | Test $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | Primary (4) | 0.7134 | 1.2401 | 0.9268 | **1.0997** | **3.1863** | **1.7850** | **0.8446** |
| **Random Forest** | Primary (4) | 0.4791 | 0.9465 | 0.9573 | 1.1024 | 3.2558 | 1.8044 | 0.8412 |
| **Gradient Boosting (Full)** | All 32 | 0.4869 | 0.7144 | 0.9757 | 1.1483 | 3.9254 | 1.9813 | 0.8086 |
| **Linear Regression** | Primary (4) | 1.1485 | 1.8706 | 0.8334 | 1.3126 | 4.1790 | 2.0443 | 0.7962 |

### B. Without Prior Grades (`outputs/results/no_prior_grades_results.csv`)

| Model | Feature Set | Train RMSE | Train $R^2$ | Test MAE | Test RMSE | Test $R^2$ |
|---|---|---:|---:|---:|---:|---:|
| **Random Forest** | No Prior Grades (30) | 1.4562 | 0.8990 | 3.0095 | 3.7613 | 0.3100 |
| **Gradient Boosting** | No Prior Grades (30) | 2.0665 | 0.7967 | 3.1077 | 3.9299 | 0.2468 |
| **Linear Regression** | No Prior Grades (30) | 3.8651 | 0.2888 | 3.3953 | 4.1957 | 0.1415 |

![Model Comparison](outputs/graphs/09_model_comparison.png)

![Actual vs Predicted](outputs/graphs/10_actual_vs_predicted.png)

**Key Observations:**
- **Gradient Boosting (Primary 4 features)** achieved the best test performance with **Test RMSE = 1.7850**, **Test MAE = 1.0997**, and **Test $R^2$ = 0.8446**, matching the exact baseline from the GitHub repository.
- **Overfitting Check:** Full-feature Gradient Boosting achieved Train $R^2 = 0.9757$ but dropped to Test $R^2 = 0.8086$ (worse than the 4-feature model), showing overfitting due to many one-hot encoded features on only 316 training rows.
- **Data Leakage / Prior-Grade Dependency:** When `G1` and `G2` were removed, Test $R^2$ dropped sharply from **0.8446** to **0.2468–0.3100** (and RMSE more than doubled to ~3.76–4.20). This demonstrates that prior grades carry the vast majority of predictive signal.

### C. Binary Pass/Fail Classification Evaluation (`outputs/results/classification_results.csv`)
To also evaluate classification metrics (**TP, TN, FP, FN, Accuracy, Precision, Recall, F1 Score**), `G3` was converted into a binary target using the standard passing threshold (**Pass = 1 if `G3 >= 10`**, **Fail = 0 if `G3 < 10`**; 265 Pass / 130 Fail). Using an 80/20 stratified split (`random_state=42`, 79 test students) with the primary 4 features (`studytime`, `absences`, `G1`, `G2`):

| Model | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 46 | 23 | 3 | 7 | **0.8734** | **0.9388** | **0.8679** | **0.9020** |
| **Gradient Boosting Classifier** | 46 | 23 | 3 | 7 | **0.8734** | **0.9388** | **0.8679** | **0.9020** |
| **Random Forest Classifier** | 45 | 23 | 3 | 8 | 0.8608 | 0.9375 | 0.8491 | 0.8911 |

![Confusion Matrices](outputs/graphs/12_confusion_matrices.png)

![Classification Metrics Comparison](outputs/graphs/13_classification_comparison.png)

**Classification Interpretation:**
- **TP (True Positive = 46):** Students who actually passed and were correctly predicted as Pass.
- **TN (True Negative = 23):** Students who actually failed and were correctly predicted as Fail.
- **FP (False Positive = 3):** Students who actually failed but were wrongly predicted as Pass.
- **FN (False Negative = 7):** Students who actually passed but were wrongly predicted as Fail.
- **Precision (0.9388):** Out of all students predicted to pass, 93.88% actually passed.
- **Recall (0.8679):** Out of all students who actually passed, 86.79% were correctly identified.
- **Accuracy (0.8734) & F1 Score (0.9020):** Both Logistic Regression and Gradient Boosting Classifier achieved 87.34% accuracy and an F1 score of 0.9020 on the test set.

---

## 20. Feature Importance

![Feature Importance](outputs/graphs/11_feature_importance.png)

From `outputs/results/feature_importance.csv`:

| Feature | Random Forest Importance | Gradient Boosting Importance |
|---|---:|---:|
| `G2` | **0.8154** | **0.8308** |
| `absences` | 0.1270 | 0.1424 |
| `G1` | 0.0349 | 0.0198 |
| `studytime` | 0.0227 | 0.0070 |

`G2` accounts for over **81%** of feature importance in both tree-based models because the second-period grade is closest in time and content to the final grade `G3`. `absences` is second (~13–14%), helping capture non-linear cases where extreme absences or zero-grade patterns occur. Feature importance measures predictive contribution in the model, not causal effect.

---

## 21. Results and Observations
1. The dataset (`395 x 33`) has zero missing values and zero duplicates.
2. `G3` has a mean of **10.42**, median of **11.0**, standard deviation of **4.58**, and negative skewness (**-0.7327**) caused by zero-grade records.
3. `G2` ($r = 0.9049$) and `G1` ($r = 0.8015$) correlate strongly with `G3`, whereas `failures` ($r = -0.3604$) correlates negatively.
4. `absences` has 15 upper-tail outliers (> 20 absences, up to 75), heavily inflating its variance (64.05) and skewness (3.67).
5. **Gradient Boosting Regressor** (4 features) is the best-performing model (**Test RMSE = 1.7850**, **Test $R^2$ = 0.8446**).

---

## 22. Discussion
The experiment confirms that tree-based ensemble models (Gradient Boosting and Random Forest) outperform Linear Regression on this dataset because they capture non-linear thresholds (such as `G3 = 0` drop-offs). However, the sharp drop in $R^2$ when `G1` and `G2` are removed proves that early-semester prediction (before any term exams exist) is much harder than mid-semester prediction.

---

## 23. Limitations
1. **Small Sample Size:** 395 rows (316 training, 79 test) from two Portuguese schools limits generalizability and makes single-split metrics sensitive to `random_state`.
2. **Prior-Grade Dominance:** High $R^2$ relies heavily on `G1` and `G2`, which are only available later in the academic year.
3. **Zero-Grade Ambiguity:** `G3 = 0` could represent either failing performance or exam absence/dropout, which is not distinguished in the dataset.

---

## 24. Conclusion
Exploratory Data Analysis and regression modeling were successfully executed on the UCI Student Performance dataset. Descriptive statistics, histograms, boxplots, scatter plots, correlation heatmaps, and IQR outlier analysis revealed that prior grades (`G1`, `G2`) and past failures are the strongest indicators of final Mathematics performance (`G3`). Among the evaluated models from the GitHub source, **Gradient Boosting Regressor** achieved the best accuracy (**RMSE = 1.7850**, **$R^2$ = 0.8446**), while removing prior grades highlighted the challenge of early-stage student performance prediction.

---

## 25. References
1. Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance*. EUROSIS. UCI Machine Learning Repository.
2. Bakshi, V. *Student Performance Prediction System*. GitHub Repository: https://github.com/VanshBakshi/Student-Performance-Prediction-System
3. Scikit-learn Documentation: https://scikit-learn.org/stable/
4. Pandas & Seaborn Documentation: https://pandas.pydata.org/ , https://seaborn.pydata.org/
