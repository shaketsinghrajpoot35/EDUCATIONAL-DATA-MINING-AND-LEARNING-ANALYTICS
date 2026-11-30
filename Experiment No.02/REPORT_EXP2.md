# Experiment 2: Data Preprocessing for Missing Data and Outliers

**Course:** Educational Data Mining and Learning Analytics  
**Base Project:** Experiment 1 (`dataset/student-mat.csv`, 395 × 33) — kept completely unchanged  
**Experiment 2 Script:** [`src/experiment2_preprocessing.py`](src/experiment2_preprocessing.py)  
**Experimental Dataset Copy:** [`dataset/student_performance_exp2.csv`](dataset/student_performance_exp2.csv) (`random_state=42`)

---

## 1. Aim

To inspect a student performance dataset for missing data and outliers, apply and compare missing-value handling techniques (**mean imputation** and **linear interpolation**), detect and handle outliers using **Z-score** and **Modified Z-score (MAD)** analysis, and evaluate the impact of each preprocessing technique on dataset characteristics and subsequent analysis.

---

## 2. Dataset Inspection & Controlled Experimental Copy

- **Original Dataset (`dataset/student-mat.csv`):** 395 student records × 33 attributes.
- **Natural Missing Values:** **0 missing values (0.00%)** across all 33 columns.
- **Natural Outliers:** Present naturally in `absences` (max = 75; `|Z| > 3` = 6, `|MZ| > 3.5` = 9), `G2` (13 zero-grade observations with `|MZ| > 3.5`), `failures` (`|Z| > 3` = 16), `Dalc` (`|Z| > 3` = 9), `traveltime` (`|Z| > 3` = 8), `famrel` (`|Z| > 3` = 8), and `age` (`|Z| > 3` = 2).
- **Controlled Experimental Copy (`dataset/student_performance_exp2.csv`):** Because `student-mat.csv` has zero natural missing values, 8% controlled Missing Completely At Random (MCAR) values (32 cells per column, 160 cells total = 1.23% of all cells) were introduced into five selected numerical columns (`G1`, `G2`, `absences`, `studytime`, `age`) using `random_state=42`. The target variable `G3` was kept intact (0 missing values).
- *Note on Academic Integrity:* All missing values are explicitly artificial for preprocessing demonstration only; all outliers analyzed are naturally occurring student observations in `student-mat.csv`.

---

## 3. Missing Value Analysis & Handling

### A. Mean Imputation
Pre-imputation column means computed from the 363 valid observations per column:
- `G1`: **10.8678** | `G2`: **10.8182** | `absences`: **5.7080** | `studytime`: **2.0358** | `age`: **16.7328**

After replacing the 32 missing values in each column with its respective mean, total missingness dropped from 160 to **0**.

### B. Linear Interpolation (With Validity Justification)
- **Why Row-Wise Interpolation is Invalid:** Rows in `student-mat.csv` represent **independent students**, not a time series. Interpolating between Student $i-1$ and Student $i+1$ has no domain meaning.
- **Valid Sequential Demonstration (`G1 -> G2 -> G3`):** Each student has three chronologically ordered grading periods (`G1` → `G2` → `G3`). Linear interpolation across `axis=1` was applied to estimate missing `G2` from adjacent `G1` and `G3` scores. This successfully imputed **27 of 32** missing `G2` values; the remaining **5** students had both `G1` and `G2` missing simultaneously (cannot interpolate without an endpoint).

### C. Imputation Comparison (`outputs/experiment2/results/imputation_comparison.csv`)

| Variable | Stage | Valid | Missing | Mean | Median | Std Dev | Variance | Min | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1` | Original | 395 | 0 | 10.9089 | 11.0000 | 3.3192 | 11.0171 | 3.0 | 19.0 |
| `G1` | With Missing (8%) | 363 | 32 | 10.8678 | 11.0000 | 3.2695 | 10.6896 | 3.0 | 19.0 |
| `G1` | Mean Imputed | 395 | 0 | 10.8678 | 10.8678 | 3.1339 | 9.8215 | 3.0 | 19.0 |
| `G2` | Original | 395 | 0 | 10.7139 | 11.0000 | 3.7615 | 14.1489 | 0.0 | 19.0 |
| `G2` | With Missing (8%) | 363 | 32 | 10.8182 | 11.0000 | 3.7157 | 13.8066 | 0.0 | 19.0 |
| `G2` | Mean Imputed | 395 | 0 | 10.8182 | 10.8182 | 3.5616 | 12.6853 | 0.0 | 19.0 |
| `G2` | Sequential Interp (`G1->G2->G3`) | 390 | 5 | 10.7397 | 11.0000 | 3.7185 | 13.8273 | 0.0 | 19.0 |
| `absences` | Original | 395 | 0 | 5.7089 | 4.0000 | 8.0031 | 64.0495 | 0.0 | 75.0 |
| `absences` | With Missing (8%) | 363 | 32 | 5.7080 | 4.0000 | 8.1926 | 67.1189 | 0.0 | 75.0 |
| `absences` | Mean Imputed | 395 | 0 | 5.7080 | 4.0000 | 7.8529 | 61.6676 | 0.0 | 75.0 |

---

## 4. Outlier Detection: Z-Score vs. Modified Z-Score

- **Standard Z-Score (`|Z| > 3`):** $Z = (x - \bar{x}) / s$
  - Detected outliers in: `failures` (16, 4.05%), `Dalc` (9, 2.28%), `traveltime` (8, 2.03%), `famrel` (8, 2.03%), `absences` (6, 1.52%), `age` (2, 0.51%).
  - Detected **0 outliers** in `G2` because the 13 zero-grade values inflate `Std_Dev` (`3.7615`) and pull the mean down (`10.7139`), masking them (`Z = -2.85`).
- **Modified Z-Score (`|MZ| > 3.5`):** $\text{MZ} = 0.6745 \times (x - \text{median}) / \text{MAD}$
  - Detected outliers in: `G2` (**13**, 3.29%) and `absences` (**9**, 2.28%).
  - **Safe `MAD = 0` Handling:** Discrete/ordinal columns (`traveltime`, `studytime`, `failures`, `Dalc`) have `MAD = 0` because $\ge 50\%$ of values equal the median; the script safely flags `MAD_Zero = True` and assigns `MZ = 0.0` to avoid division by zero.

---

## 5. Outlier Handling (Winsorization vs. Removal)

Extreme values in educational data often represent genuine student behaviors (e.g., chronic absenteeism or course dropout). Rather than blindly deleting records, **Winsorization (percentile capping)** was demonstrated on the imputed experimental copy (`absences` capped at the 95th percentile = `18.0`; `G2` floored at the 5th percentile = `5.0`) and compared against Z-score row removal (`|Z| > 3` on `absences`):

- **`absences` Original:** Mean = `5.7089`, Std Dev = `8.0031`, Variance = `64.0495`, Max = `75.0`
- **`absences` Removed (`|Z| > 3`, n=389):** Mean = `5.0437`, Std Dev = `5.6969`, Variance = `32.4543`, Max = `28.0` (loses 6 real student records)
- **`absences` Winsorized (95th pct, n=395):** Mean = `5.0953`, Std Dev = `5.2461`, Variance = `27.5214`, Max = `18.0` (retains all 395 students, 0 outliers remaining)

---

## 6. Impact Analysis

### Full Before-and-After Comparison (`outputs/experiment2/results/preprocessing_impact_summary.csv`)

| Variable | Stage | Valid | Missing | Mean | Median | Std Dev | Variance | Min | Max | `|Z|>3` | `|MZ|>3.5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1` | Original | 395 | 0 | 10.9089 | 11.0000 | 3.3192 | 11.0171 | 3.0 | 19.0 | 0 | 0 |
| `G1` | Mean Imputed | 395 | 0 | 10.8678 | 10.8678 | 3.1339 | 9.8215 | 3.0 | 19.0 | 0 | 0 |
| `G2` | Original | 395 | 0 | 10.7139 | 11.0000 | 3.7615 | 14.1489 | 0.0 | 19.0 | 0 | 13 |
| `G2` | Mean Imputed | 395 | 0 | 10.8182 | 10.8182 | 3.5616 | 12.6853 | 0.0 | 19.0 | 10 | 0 |
| `G2` | Winsorized | 395 | 0 | 10.9473 | 10.8182 | 3.2443 | 10.5253 | 5.0 | 19.0 | 0 | 0 |
| `absences` | Original | 395 | 0 | 5.7089 | 4.0000 | 8.0031 | 64.0495 | 0.0 | 75.0 | 6 | 9 |
| `absences` | Mean Imputed | 395 | 0 | 5.7080 | 4.0000 | 7.8529 | 61.6676 | 0.0 | 75.0 | 6 | 9 |
| `absences` | Winsorized | 395 | 0 | 5.0953 | 4.0000 | 5.2461 | 27.5214 | 0.0 | 18.0 | 0 | 0 |

### Key Takeaways
1. **Missing Value Impact:** Missing values reduce effective sample size ($395 \to 363$), bias summary statistics if non-random, cause gaps in visualizations, and break standard `scikit-learn` estimators that require complete numeric matrices.
2. **Mean Imputation Impact:** Simple and preserves sample size ($n=395$), but **artificially reduces variance** (`G1`: $11.02 \to 9.82$; `G2`: $14.15 \to 12.69$), creates an artificial spike at the mean, and can even alter downstream Z-score outlier counts (`G2` `|Z|>3` jumped from 0 to 10 after mean imputation shrunk `Std_Dev`).
3. **Interpolation Impact:** Sequential `G1 -> G2 -> G3` interpolation preserved `G2` variance (`13.83` vs original `14.15`) and median (`11.0`) much better than mean imputation (`12.69`), but cannot impute edge missingness when `G1` is also missing.
4. **Outlier Impact:** Extreme values (`absences = 75`) inflate the mean (`5.71` vs median `4.00`) and more than double the variance (`64.05` vs `27.52` after Winsorization), distorting linear regression slopes and histograms.
5. **Z-Score vs. Modified Z-Score:** Standard Z-score is sensitive to extreme values inflating $\bar{x}$ and $s$ (masking `G2 = 0` outliers), whereas Modified Z-score uses median and MAD and reliably flags them — provided `MAD = 0` on discrete columns is handled safely.

---

## 7. Visualizations (`outputs/experiment2/graphs/`, White Background)

1. `01_missing_values_visualization.png` — Missingness bar chart & pattern matrix
2. `02_histogram_before_imputation.png` — `G1`, `G2`, `absences` before imputation
3. `03_histogram_after_mean_imputation.png` — `G1`, `G2`, `absences` after mean imputation
4. `04_histogram_after_interpolation.png` — `G2` after sequential interpolation + KDE comparison
5. `05_boxplot_before_outlier_treatment.png` — Boxplots before outlier treatment
6. `06_boxplot_after_outlier_treatment.png` — Boxplots after Winsorization
7. `07_comparison_original_vs_cleaned.png` — KDE comparison of Original, Imputed, and Winsorized distributions
8. `08_zscore_outlier_visualization.png` — Z-score scatter plot (`|Z| > 3`)
9. `09_modified_zscore_outlier_visualization.png` — Modified Z-score scatter plot (`|MZ| > 3.5`)
