# Exploratory Data Analysis of Student Performance

College Practical Project for **Educational Data Mining**, built on the UCI Student Performance Dataset (`student-mat.csv`) and the GitHub baseline [`VanshBakshi/Student-Performance-Prediction-System`](https://github.com/VanshBakshi/Student-Performance-Prediction-System).

## Project Structure

```text
.
├── dataset/
│   └── student-mat.csv              # Working copy of UCI Student Performance dataset (395 x 33)
├── github_source/                   # Preserved original GitHub repository (untouched)
├── src/
│   ├── eda.py                       # Dataset inspection & descriptive statistics
│   ├── visualization.py             # Histograms, boxplots, scatter plots & correlation heatmap
│   ├── outlier_analysis.py          # IQR outlier detection & impact comparison
│   ├── model_evaluation.py          # Regression models, metrics, feature importance & no-prior-grades test
│   └── classification_evaluation.py # Pass/Fail classification (TP, TN, FP, FN, Accuracy, Precision, Recall, F1)
├── outputs/
│   ├── graphs/                      # High-resolution PNG charts (11 graphs)
│   └── results/                     # CSV & text summaries of stats, outliers, and model metrics
├── REPORT.md                        # Complete academic practical report
├── VIVA_QUESTIONS.md                # 24 practical viva questions and answers
├── requirements.txt                 # Python dependencies
└── .gitignore
```

## How to Run (Windows 11 / VS Code)

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   *(Or if creating a fresh environment: `python -m venv .venv` then `pip install -r requirements.txt`.)*

2. Run the scripts in order:
   ```powershell
   python src\eda.py
   python src\visualization.py
   python src\outlier_analysis.py
   python src\model_evaluation.py
   python src\classification_evaluation.py
   ```

## Key Results Summary
- **Best Regression Model:** Gradient Boosting Regressor (`studytime`, `absences`, `G1`, `G2` → `G3`) — Test RMSE: `1.7850`, Test R²: `0.8446`
- **Classification (Pass `G3 >= 10` vs Fail):** Logistic Regression & Gradient Boosting — Accuracy: `0.8734`, Precision: `0.9388`, Recall: `0.8679`, F1: `0.9020` (`TP=46, TN=23, FP=3, FN=7`)
