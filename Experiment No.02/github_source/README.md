# Student Performance Prediction System

## 1. Objective
Build a supervised machine-learning regression system that predicts a student's final Mathematics grade (`G3`) using study time, attendance-related information, and previous grades.

## 2. Dataset
The UCI Student Performance dataset contains 395 Mathematics-student records and 33 variables in `student-mat.csv`.

For the main prediction task, the following predictors are used:
- `studytime` — weekly study-time category
- `absences` — number of school absences; used as an attendance proxy
- `G1` — first-period grade
- `G2` — second-period grade

Target:
- `G3` — final Mathematics grade

## 3. Preprocessing
- Loaded the semicolon-separated CSV with Pandas.
- Checked for missing values and duplicate rows.
- Missing numeric values are handled with median imputation.
- An optional full-feature pipeline handles categorical variables using most-frequent imputation followed by One-Hot Encoding.
- `train_test_split` is used with an 80/20 split and `random_state=42`.

## 4. Exploratory Data Analysis
The script produces:
- Final-grade distribution
- Study time vs final grade
- Absences vs final grade
- Correlation matrix
- Actual vs predicted grade plot

## 5. Models
Three regression algorithms are compared:
1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

## 6. Evaluation
Metrics:
- **RMSE (Root Mean Squared Error):** lower is better.
- **R² score:** closer to 1 is better.

On the supplied `student-mat.csv`, using the 80/20 split (`random_state=42`) and the four primary predictors, the results were:

| Model | RMSE | R² |
|---|---:|---:|
| Linear Regression | 2.0443 | 0.7962 |
| Random Forest | 1.8044 | 0.8412 |
| Gradient Boosting | 1.7850 | 0.8446 |

**Best model:** Gradient Boosting Regressor.

The model explains about **84.5% of the variance** in final grade on this particular test split, with an RMSE of about **1.79 grade points**.

## 7. Conclusion
The experiment shows that previous grades (`G1`, `G2`), study time, and absences can be useful for predicting final academic performance. Among the tested models, Gradient Boosting performed best on the supplied test split.

This system could help institutions identify students who may need academic support earlier. In a production setting, predictions should be validated across multiple splits/cross-validation and should be used to support—not replace—teacher judgment.

## 8. How to Run

Place these files in the same folder:
- `student_performance_prediction.py`
- `student-mat.csv`

Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Run:

```bash
python student_performance_prediction.py
```

The generated charts and `model_results.csv` will appear in an `outputs/` folder.
