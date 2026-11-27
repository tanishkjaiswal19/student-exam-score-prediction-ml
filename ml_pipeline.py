"""
Student Study Habits & AI Impact - Machine Learning Pipeline
Goal: Predict Final_Exam_Score (regression) from study habits, AI usage and prior GPA.
Run:  python src/ml_pipeline.py
"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
SEED = 42
sns.set_theme(style="whitegrid")

# 1. LOAD ------------------------------------------------------------------
df = pd.read_csv(ROOT / "data" / "student_study_habits_ai_impact.csv")
info = {"raw_shape": list(df.shape)}
print("Raw shape:", df.shape)

# 2. CLEANING --------------------------------------------------------------
info["missing_before"] = df.isna().sum().to_dict()
info["duplicate_rows"] = int(df.drop(columns="Student_ID").duplicated().sum())
info["duplicate_ids"] = int(df["Student_ID"].duplicated().sum())
df = df.drop_duplicates(subset="Student_ID").drop(columns="Student_ID")  # ID is an identifier, not a feature
df = df.drop_duplicates()
num_cols = ["Study_Hours_Per_Day", "Attendance_Percentage", "AI_Tools_Usage_Hours",
            "Sleep_Hours_Per_Night", "Previous_GPA"]
target = "Final_Exam_Score"

# EDA figures before imputation
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, c in zip(axes.ravel(), num_cols + [target]):
    sns.histplot(df[c].dropna(), kde=True, ax=ax, color="#2f6db5"); ax.set_title(c)
plt.tight_layout(); plt.savefig(FIG / "01_distributions.png", dpi=130); plt.close()

plt.figure(figsize=(7, 4.5))
miss = df.isna().sum(); miss = miss[miss > 0]
sns.barplot(x=miss.index, y=miss.values, color="#c0504d"); plt.xticks(rotation=25, ha="right")
plt.ylabel("Missing values"); plt.title("Missing values per column")
plt.tight_layout(); plt.savefig(FIG / "02_missing.png", dpi=130); plt.close()

# Outliers (IQR) - report, clip only physically impossible values
iqr_counts = {}
for c in num_cols + [target]:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
    iqr_counts[c] = int(((df[c] < q1 - 1.5 * i) | (df[c] > q3 + 1.5 * i)).sum())
info["iqr_outliers"] = iqr_counts
plt.figure(figsize=(11, 4.5))
sns.boxplot(data=(df[num_cols + [target]] - df[num_cols + [target]].mean()) / df[num_cols + [target]].std(), color="#8fb8de")
plt.xticks(rotation=20); plt.title("Box plots (standardised) - outlier check")
plt.tight_layout(); plt.savefig(FIG / "03_boxplots.png", dpi=130); plt.close()

# 3. ENCODING --------------------------------------------------------------
info["purpose_counts"] = df["AI_Usage_Purpose"].value_counts().to_dict()
df_enc = pd.get_dummies(df, columns=["AI_Usage_Purpose"], drop_first=False, dtype=int)

# 4. CORRELATION -----------------------------------------------------------
corr = df_enc.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 8})
plt.title("Correlation matrix (after encoding)"); plt.tight_layout()
plt.savefig(FIG / "04_correlation.png", dpi=130); plt.close()
info["corr_with_target"] = corr[target].drop(target).round(3).to_dict()

plt.figure(figsize=(7, 4.5))
sns.boxplot(data=df, x="AI_Usage_Purpose", y=target, color="#8fb8de"); plt.xticks(rotation=15)
plt.title("Final exam score by AI usage purpose"); plt.tight_layout()
plt.savefig(FIG / "05_score_by_purpose.png", dpi=130); plt.close()
info["score_by_purpose"] = df.groupby("AI_Usage_Purpose")[target].mean().round(2).to_dict()

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, c in zip(axes, ["Previous_GPA", "Study_Hours_Per_Day", "Attendance_Percentage"]):
    sns.regplot(data=df.sample(1000, random_state=SEED), x=c, y=target, ax=ax,
                scatter_kws={"alpha": .3, "s": 12}, line_kws={"color": "red"})
plt.tight_layout(); plt.savefig(FIG / "06_scatter_key.png", dpi=130); plt.close()

# 5. SPLIT -----------------------------------------------------------------
X, y = df_enc.drop(columns=target), df_enc[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
info["train_size"], info["test_size"] = len(X_train), len(X_test)
print("Train/Test:", X_train.shape, X_test.shape)

# Imputation lives inside the Pipeline -> fitted on training data only (no leakage)
def pipe(model, scale=False):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale: steps.append(("sc", StandardScaler()))
    steps.append(("m", model)); return Pipeline(steps)

models = {
    "Linear Regression": pipe(LinearRegression(), True),
    "Ridge Regression": pipe(Ridge(alpha=1.0), True),
    "Decision Tree": pipe(DecisionTreeRegressor(max_depth=6, random_state=SEED)),
    "Random Forest": pipe(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)),
    "Gradient Boosting": pipe(GradientBoostingRegressor(random_state=SEED)),
}

# 6. TRAIN + CROSS-VALIDATE ---------------------------------------------------
kf = KFold(5, shuffle=True, random_state=SEED)
rows = []
for name, m in models.items():
    cv = cross_val_score(m, X_train, y_train, cv=kf, scoring="r2")
    m.fit(X_train, y_train); p = m.predict(X_test)
    rows.append({"Model": name, "CV R2 (mean)": cv.mean(), "CV R2 (std)": cv.std(),
                 "Test MAE": mean_absolute_error(y_test, p),
                 "Test RMSE": np.sqrt(mean_squared_error(y_test, p)),
                 "Test R2": r2_score(y_test, p)})
    print(f"{name:20s} CV R2={cv.mean():.3f}  Test R2={rows[-1]['Test R2']:.3f}  MAE={rows[-1]['Test MAE']:.2f}")
res = pd.DataFrame(rows).round(4).sort_values("Test R2", ascending=False)
res.to_csv(RES / "model_comparison.csv", index=False)

# 7. HYPERPARAMETER TUNING (best tree-based candidate vs linear baseline) ------
gb_grid = {"m__n_estimators": [100, 200, 300], "m__max_depth": [2, 3, 4], "m__learning_rate": [0.03, 0.05, 0.1]}
gs = GridSearchCV(pipe(GradientBoostingRegressor(random_state=SEED)), gb_grid, cv=kf, scoring="r2", n_jobs=-1)
gs.fit(X_train, y_train)
info["gb_best_params"] = gs.best_params_; info["gb_best_cv_r2"] = round(gs.best_score_, 4)
rf_grid = {"m__n_estimators": [200, 400], "m__max_depth": [6, 10, None], "m__min_samples_leaf": [1, 5, 10]}
gr = GridSearchCV(pipe(RandomForestRegressor(random_state=SEED, n_jobs=-1)), rf_grid, cv=kf, scoring="r2", n_jobs=1)
gr.fit(X_train, y_train)
info["rf_best_params"] = gr.best_params_; info["rf_best_cv_r2"] = round(gr.best_score_, 4)

tuned = {"Tuned Gradient Boosting": gs.best_estimator_, "Tuned Random Forest": gr.best_estimator_}
for n, m in tuned.items():
    p = m.predict(X_test)
    res.loc[len(res)] = [n, (gs if "Gradient" in n else gr).best_score_, np.nan, mean_absolute_error(y_test, p),
                         np.sqrt(mean_squared_error(y_test, p)), r2_score(y_test, p)]
res = res.round(4).sort_values("Test R2", ascending=False)
res.to_csv(RES / "model_comparison.csv", index=False)
print(res.to_string(index=False))

# Pick final model by cross-validated R2 on the training set (not by test set)
cands = {**models, **tuned}
cv_scores = {r["Model"]: r["CV R2 (mean)"] for _, r in res.iterrows()}
best_name = max(cv_scores, key=cv_scores.get)
best = cands[best_name]
info["final_model"] = best_name
pred = best.predict(X_test)
info["final_metrics"] = {"MAE": round(mean_absolute_error(y_test, pred), 3),
                         "RMSE": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
                         "R2": round(r2_score(y_test, pred), 4)}
print("FINAL:", best_name, info["final_metrics"])

# 8. EVALUATION PLOTS ---------------------------------------------------------
plt.figure(figsize=(6, 5.5))
plt.scatter(y_test, pred, alpha=.35, s=14, color="#2f6db5")
lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
plt.plot(lim, lim, "r--", label="Perfect prediction"); plt.legend()
plt.xlabel("Actual score"); plt.ylabel("Predicted score"); plt.title(f"Actual vs predicted - {best_name}")
plt.tight_layout(); plt.savefig(FIG / "07_actual_vs_pred.png", dpi=130); plt.close()

resid = y_test - pred
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
ax[0].scatter(pred, resid, alpha=.35, s=14, color="#2f6db5"); ax[0].axhline(0, color="r", ls="--")
ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("Residual"); ax[0].set_title("Residuals vs predicted")
sns.histplot(resid, kde=True, ax=ax[1], color="#2f6db5"); ax[1].set_title("Residual distribution")
plt.tight_layout(); plt.savefig(FIG / "08_residuals.png", dpi=130); plt.close()
info["residual_mean"], info["residual_std"] = round(float(resid.mean()), 3), round(float(resid.std()), 3)

plt.figure(figsize=(8, 4.5))
rp = res.sort_values("Test R2")
plt.barh(rp["Model"], rp["Test R2"], color="#2f6db5"); plt.xlabel("Test R2"); plt.title("Model comparison (test R2)")
plt.tight_layout(); plt.savefig(FIG / "09_model_comparison.png", dpi=130); plt.close()

pi = permutation_importance(best, X_test, y_test, n_repeats=15, random_state=SEED, scoring="r2")
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values()
imp.to_csv(RES / "feature_importance.csv", header=["importance"])
plt.figure(figsize=(8, 5)); imp.plot.barh(color="#2f6db5")
plt.xlabel("Drop in R2 when shuffled"); plt.title("Permutation feature importance")
plt.tight_layout(); plt.savefig(FIG / "10_feature_importance.png", dpi=130); plt.close()
info["importance"] = imp.sort_values(ascending=False).round(4).to_dict()

# Linear coefficients for interpretation
lr = models["Linear Regression"]; coefs = pd.Series(lr.named_steps["m"].coef_, index=X.columns).sort_values()
info["linear_coefs_standardised"] = coefs.round(3).to_dict()

# Save outputs
df.to_csv(ROOT / "data" / "cleaned_before_imputation.csv", index=False)
info["clean_shape"] = list(df.shape)
import joblib; joblib.dump(best, ROOT / "results" / "best_model.joblib")
json.dump(info, open(RES / "summary.json", "w"), indent=2, default=str)
print(json.dumps(info, indent=2, default=str))
