"""
train_model.py
Predictive Analytics for Project Cost & Delay Forecasting
----------------------------------------------------------
Models trained:
  - Linear Regression  (baseline)
  - Decision Tree      (baseline)
  - Random Forest      (advanced)
  - XGBoost            (best performance)

Run: python train_model.py
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.preprocessing     import LabelEncoder, StandardScaler
from sklearn.linear_model      import LinearRegression, LogisticRegression
from sklearn.tree              import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble          import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics           import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix, roc_auc_score
)

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────
DATA_PATH   = "data/project_data.csv"
MODEL_DIR   = "models"
OUTPUT_DIR  = "outputs"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────────
print("=" * 60)
print("  PREDICTIVE ANALYTICS — PROJECT COST & DELAY FORECASTING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Data loaded  : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"    Missing values : {df.isnull().sum().sum()}")

# ──────────────────────────────────────────────────
# 2. PREPROCESSING
# ──────────────────────────────────────────────────
le = LabelEncoder()
df["department_enc"]   = le.fit_transform(df["department"])
df["project_type_enc"] = le.fit_transform(df["project_type"])

FEATURES = [
    "planned_duration_days", "planned_budget", "team_size",
    "scope_change_count", "risk_count_open", "milestone_hit_rate",
    "budget_utilization_mid", "schedule_variance_mid",
    "department_enc", "project_type_enc"
]

X = df[FEATURES]
y_cost_pct   = df["cost_overrun_pct"]       # regression
y_delay_days = df["delay_days"]             # regression
y_budget_clf = df["will_exceed_budget"]     # classification
y_delay_clf  = df["will_be_delayed"]        # classification

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURES)
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

print(f"\n[2] Features     : {FEATURES}")

# ──────────────────────────────────────────────────
# HELPER: evaluate regression
# ──────────────────────────────────────────────────
def eval_reg(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    mae  = mean_absolute_error(y_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    r2   = r2_score(y_te, y_pred)
    print(f"    {name:<25}  MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")
    return model, y_pred, {"MAE": mae, "RMSE": rmse, "R2": r2}

# ──────────────────────────────────────────────────
# HELPER: evaluate classification
# ──────────────────────────────────────────────────
def eval_clf(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc  = accuracy_score(y_te, y_pred)
    auc  = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    print(f"    {name:<25}  Accuracy={acc*100:.2f}%  AUC={auc:.4f}")
    return model, y_pred, {"Accuracy": acc, "AUC": auc}

# ──────────────────────────────────────────────────
# 3. SPLIT
# ──────────────────────────────────────────────────
Xtr, Xte, ytr_cp, yte_cp = train_test_split(X_scaled, y_cost_pct,   test_size=0.2, random_state=42)
_,   _,  ytr_dd, yte_dd  = train_test_split(X_scaled, y_delay_days, test_size=0.2, random_state=42)
_,   _,  ytr_bc, yte_bc  = train_test_split(X_scaled, y_budget_clf, test_size=0.2, random_state=42)
_,   _,  ytr_dc, yte_dc  = train_test_split(X_scaled, y_delay_clf,  test_size=0.2, random_state=42)

# ──────────────────────────────────────────────────
# 4A. COST OVERRUN % REGRESSION
# ──────────────────────────────────────────────────
print("\n[3] COST OVERRUN % — REGRESSION")
_, _, m1 = eval_reg("Linear Regression",  LinearRegression(),                    Xtr, Xte, ytr_cp, yte_cp)
_, _, m2 = eval_reg("Decision Tree",      DecisionTreeRegressor(max_depth=5, random_state=42), Xtr, Xte, ytr_cp, yte_cp)
rf_cost, yp_rf_cost, m3 = eval_reg("Random Forest",
    RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42), Xtr, Xte, ytr_cp, yte_cp)

try:
    from xgboost import XGBRegressor
    xgb_cost, yp_xgb_cost, m4 = eval_reg("XGBoost",
        XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6,
                     subsample=0.8, random_state=42, verbosity=0), Xtr, Xte, ytr_cp, yte_cp)
    best_cost_model = xgb_cost
    best_cost_label = "XGBoost"
except ImportError:
    best_cost_model = rf_cost
    best_cost_label = "Random Forest"
    print("    (XGBoost not installed — using Random Forest as best)")

# ──────────────────────────────────────────────────
# 4B. DELAY DAYS REGRESSION
# ──────────────────────────────────────────────────
print("\n[4] DELAY DAYS — REGRESSION")
eval_reg("Linear Regression",  LinearRegression(),                    Xtr, Xte, ytr_dd, yte_dd)
eval_reg("Decision Tree",      DecisionTreeRegressor(max_depth=5, random_state=42), Xtr, Xte, ytr_dd, yte_dd)
rf_delay, _, _ = eval_reg("Random Forest",
    RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42), Xtr, Xte, ytr_dd, yte_dd)

try:
    from xgboost import XGBRegressor
    xgb_delay, yp_xgb_delay, _ = eval_reg("XGBoost",
        XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6,
                     subsample=0.8, random_state=42, verbosity=0), Xtr, Xte, ytr_dd, yte_dd)
    best_delay_model = xgb_delay
    best_delay_label = "XGBoost"
except ImportError:
    best_delay_model = rf_delay
    best_delay_label = "Random Forest"

# ──────────────────────────────────────────────────
# 4C. BUDGET OVERRUN CLASSIFICATION
# ──────────────────────────────────────────────────
print("\n[5] WILL EXCEED BUDGET? — CLASSIFICATION")
eval_clf("Logistic Regression", LogisticRegression(random_state=42),  Xtr, Xte, ytr_bc, yte_bc)
eval_clf("Decision Tree",       DecisionTreeClassifier(max_depth=5, random_state=42), Xtr, Xte, ytr_bc, yte_bc)
rf_bc, yp_rf_bc, _ = eval_clf("Random Forest",
    RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42), Xtr, Xte, ytr_bc, yte_bc)

try:
    from xgboost import XGBClassifier
    xgb_bc, yp_xgb_bc, _ = eval_clf("XGBoost",
        XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6,
                      subsample=0.8, random_state=42, verbosity=0, use_label_encoder=False,
                      eval_metric="logloss"), Xtr, Xte, ytr_bc, yte_bc)
    best_bc_model = xgb_bc
    best_bc_preds = yp_xgb_bc
except ImportError:
    best_bc_model = rf_bc
    best_bc_preds = yp_rf_bc

# ──────────────────────────────────────────────────
# 4D. DELAY CLASSIFICATION
# ──────────────────────────────────────────────────
print("\n[6] WILL BE DELAYED? — CLASSIFICATION")
eval_clf("Logistic Regression", LogisticRegression(random_state=42),  Xtr, Xte, ytr_dc, yte_dc)
eval_clf("Decision Tree",       DecisionTreeClassifier(max_depth=5, random_state=42), Xtr, Xte, ytr_dc, yte_dc)
rf_dc, yp_rf_dc, _ = eval_clf("Random Forest",
    RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42), Xtr, Xte, ytr_dc, yte_dc)

try:
    from xgboost import XGBClassifier
    xgb_dc, yp_xgb_dc, _ = eval_clf("XGBoost",
        XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6,
                      subsample=0.8, random_state=42, verbosity=0, use_label_encoder=False,
                      eval_metric="logloss"), Xtr, Xte, ytr_dc, yte_dc)
    best_dc_model = xgb_dc
    best_dc_preds = yp_xgb_dc
except ImportError:
    best_dc_model = rf_dc
    best_dc_preds = yp_rf_dc

# ──────────────────────────────────────────────────
# 5. SAVE BEST MODELS
# ──────────────────────────────────────────────────
joblib.dump(best_cost_model,  f"{MODEL_DIR}/cost_overrun_model.pkl")
joblib.dump(best_delay_model, f"{MODEL_DIR}/delay_days_model.pkl")
joblib.dump(best_bc_model,    f"{MODEL_DIR}/budget_exceed_clf.pkl")
joblib.dump(best_dc_model,    f"{MODEL_DIR}/delay_clf.pkl")
print(f"\n[7] Models saved to '{MODEL_DIR}/'")

# ──────────────────────────────────────────────────
# 6. FEATURE IMPORTANCE PLOT
# ──────────────────────────────────────────────────
fi = rf_cost.feature_importances_
fi_df = pd.DataFrame({"Feature": FEATURES, "Importance": fi}).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["#1A6DCC" if v < fi_df["Importance"].median() else "#00C9A7" for v in fi_df["Importance"]]
bars = ax.barh(fi_df["Feature"], fi_df["Importance"], color=colors, edgecolor="none", height=0.6)
ax.set_title("Feature Importance — Cost Overrun Prediction\n(Random Forest)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Importance Score", fontsize=10)
ax.tick_params(axis="y", labelsize=9)
for bar, val in zip(bars, fi_df["Importance"]):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2, f"{val:.3f}", va="center", fontsize=8)
ax.set_facecolor("#F8FAFF")
fig.patch.set_facecolor("white")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150)
plt.close()

# ──────────────────────────────────────────────────
# 7. CONFUSION MATRIX PLOT
# ──────────────────────────────────────────────────
cm = confusion_matrix(yte_bc, best_bc_preds)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["No Overrun","Overrun"], yticklabels=["No Overrun","Overrun"])
ax.set_title("Confusion Matrix — Budget Overrun Classifier", fontsize=11, fontweight="bold")
ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150)
plt.close()

# ──────────────────────────────────────────────────
# 8. ACTUAL vs PREDICTED PLOT
# ──────────────────────────────────────────────────
best_cost_model.fit(Xtr, ytr_cp)
yp_best = best_cost_model.predict(Xte)

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(yte_cp, yp_best, alpha=0.5, color="#1A6DCC", s=25, label="Predictions")
mn, mx = yte_cp.min(), yte_cp.max()
ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect Fit")
ax.set_title(f"Actual vs Predicted — Cost Overrun %\n({best_cost_label})", fontsize=11, fontweight="bold")
ax.set_xlabel("Actual Cost Overrun %"); ax.set_ylabel("Predicted Cost Overrun %")
ax.legend(); ax.set_facecolor("#F8FAFF")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/actual_vs_predicted.png", dpi=150)
plt.close()

print(f"[8] Plots saved to '{OUTPUT_DIR}/'")
print("\n✅ Training complete! Run predict.py to forecast new projects.\n")
