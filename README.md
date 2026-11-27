# Predicting Student Exam Performance from Study Habits and AI Tool Usage

AIA project - a machine learning regression study on the Kaggle dataset **Student Study Habits & AI Impact** (5,000 students).

## Objective
Predict `Final_Exam_Score` from study hours, attendance, AI tool usage (hours and purpose), sleep and previous GPA.

## Workflow
1. Dataset selection (Kaggle) and model selection (7 regression models compared)
2. Cleaning: median imputation of 375 missing values (75 in each of 5 columns), duplicate check, IQR outlier check
3. Encoding: one-hot encoding of `AI_Usage_Purpose`; standardisation for linear models
4. Correlation analysis and EDA
5. 80/20 train-test split (seed 42)
6. Training with 5-fold cross-validation and grid-search tuning
7. Evaluation: MAE, RMSE, R2, residual analysis, permutation importance

## Results (test set, 1,000 students)
| Model | MAE | RMSE | R2 |
|---|---|---|---|
| **Linear Regression (selected)** | 3.80 | 4.78 | 0.840 |
| Ridge Regression | 3.80 | 4.78 | 0.840 |
| Tuned Gradient Boosting | 3.85 | 4.82 | 0.837 |
| Gradient Boosting | 3.90 | 4.86 | 0.834 |
| Tuned Random Forest | 4.10 | 5.12 | 0.816 |
| Random Forest | 4.14 | 5.17 | 0.813 |
| Decision Tree | 5.00 | 6.25 | 0.726 |

Key findings: study hours is the dominant predictor (r = 0.81); using AI to understand concepts is associated with the highest scores, using it to solve assignments directly with the lowest.

## How to run
```bash
pip install -r requirements.txt
python src/ml_pipeline.py
```
Charts are saved to `figures/`, tables and the trained model to `results/`.

## Structure
```
data/            original and cleaned CSV
src/             ml_pipeline.py (full source code)
figures/         all charts
results/         model_comparison.csv, feature_importance.csv, summary.json, best_model.joblib
Project_Report.docx / .pdf   full project report
```

## Limitations
Observational, possibly synthetic data: results show association, not causation.
