"""
Hyperparameter Optimization & Final Model Export
=================================================
Uses RandomizedSearchCV for both RandomForest and XGBoost,
exports tuned models + a structured JSON report for the Streamlit frontend.
"""

import os
import json
import pickle
import zipfile
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
from xgboost import XGBClassifier
from scipy.stats import randint, uniform

# ── paths ────────────────────────────────────────────────────────────────────
DATA_PATH   = "data/processed/credit-score.csv"
MODELS_DIR  = "models"
REPORTS_DIR = "reports"
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

RANDOM_STATE = 43
N_ITER       = 40        # number of random combos to try per model
CV_FOLDS     = 3         # cross-validation folds inside RandomizedSearchCV
SCORING      = "f1_weighted"

# ── 1. Load & preprocess ────────────────────────────────────────────────────
print("=" * 60)
print("1. Loading and preprocessing data …")
print("=" * 60)

df = pd.read_csv(DATA_PATH, index_col=["ID", "Customer_ID"])
drop_cols = [
    "Occupation", "Monthly_Inhand_Salary", "Interest_Rate", "Type_of_Loan",
    "Delay_from_due_date", "Changed_Credit_Limit", "Num_Credit_Inquiries",
    "Credit_Mix", "Amount_invested_monthly", "Monthly_Balance",
    "Num_of_Loan", "Outstanding_Debt", "Not_Specified", "Month",
]
df.drop(columns=drop_cols, inplace=True, errors="ignore")
df = pd.get_dummies(df, drop_first=True)

y = df["Credit_Score"]
x = df.drop(columns="Credit_Score")

FEATURE_NAMES = list(x.columns)

scaler = MinMaxScaler()
scaler.fit(x)
x.loc[:, :] = scaler.transform(x)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.30, shuffle=True, stratify=y, random_state=RANDOM_STATE
)

# XGBoost requires 0-indexed class labels.  Dataset uses {-1, 0, 1}.
# We create shifted copies for XGBoost only.
LABEL_SHIFT = 1                             # -1→0, 0→1, 1→2
y_train_xgb = y_train + LABEL_SHIFT
y_test_xgb  = y_test  + LABEL_SHIFT

print(f"   Train size : {len(x_train)}")
print(f"   Test  size : {len(x_test)}")
print(f"   Features   : {len(FEATURE_NAMES)}")
print(f"   Classes    : {sorted(y.unique().tolist())}")
print(f"   XGB labels : {sorted(y_train_xgb.unique().tolist())}")

# ── 2. Hyperparameter search spaces ─────────────────────────────────────────
rf_param_dist = {
    "n_estimators":      randint(100, 500),
    "max_depth":         [None, 10, 20, 30, 40],
    "min_samples_split": randint(2, 20),
    "min_samples_leaf":  randint(1, 10),
    "max_features":      ["sqrt", "log2", None],
    "bootstrap":         [True, False],
}

xgb_param_dist = {
    "n_estimators":      randint(100, 500),
    "max_depth":         randint(3, 12),
    "learning_rate":     uniform(0.01, 0.29),   # 0.01 – 0.30
    "subsample":         uniform(0.6, 0.4),      # 0.6 – 1.0
    "colsample_bytree":  uniform(0.6, 0.4),      # 0.6 – 1.0
    "min_child_weight":  randint(1, 10),
    "gamma":             uniform(0, 0.5),
    "reg_alpha":         uniform(0, 1.0),
    "reg_lambda":        uniform(0.5, 1.5),
}

# ── 3. Tune Random Forest ───────────────────────────────────────────────────
print()
print("=" * 60)
print("2. Tuning Random Forest …")
print("=" * 60)

rf_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=RANDOM_STATE),
    param_distributions=rf_param_dist,
    n_iter=N_ITER,
    scoring=SCORING,
    cv=CV_FOLDS,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)
rf_search.fit(x_train, y_train)

best_rf = rf_search.best_estimator_
print(f"\n   Best RF params : {rf_search.best_params_}")
print(f"   Best CV score  : {rf_search.best_score_:.4f}")

# ── 4. Tune XGBoost ─────────────────────────────────────────────────────────
print()
print("=" * 60)
print("3. Tuning XGBoost …")
print("=" * 60)

xgb_search = RandomizedSearchCV(
    estimator=XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=RANDOM_STATE,
    ),
    param_distributions=xgb_param_dist,
    n_iter=N_ITER,
    scoring=SCORING,
    cv=CV_FOLDS,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)
xgb_search.fit(x_train, y_train_xgb)

best_xgb = xgb_search.best_estimator_
print(f"\n   Best XGB params : {xgb_search.best_params_}")
print(f"   Best CV score   : {xgb_search.best_score_:.4f}")

# ── 5. Final evaluation on hold-out test set ─────────────────────────────────
print()
print("=" * 60)
print("4. Evaluating on test set …")
print("=" * 60)

def evaluate(model, x_test, y_true):
    preds = model.predict(x_test)
    return {
        "accuracy":  round(accuracy_score(y_true, preds), 4),
        "precision": round(precision_score(y_true, preds, average="weighted"), 4),
        "recall":    round(recall_score(y_true, preds, average="weighted"), 4),
        "f1_score":  round(f1_score(y_true, preds, average="weighted"), 4),
    }

rf_metrics  = evaluate(best_rf,  x_test, y_test)
xgb_metrics = evaluate(best_xgb, x_test, y_test_xgb)   # shifted labels

PRETTY_NAMES = [
    "Age", "Annual_Income", "Num_Bank_Accounts", "Num_Credit_Card",
    "Num_of_Delayed_Payment", "Credit_Utilization_Ratio",
    "Total_EMI_per_month", "Credit_History_Age_Formated",
    "Auto_Loan", "Credit-Builder_Loan", "Personal_Loan",
    "Home_Equity_Loan", "Mortgage_Loan", "Student_Loan",
    "Debt_Consolidation_Loan", "Payday_Loan",
    "Missed_Payment_Day", "Payment_of_Min_Amount_Yes",
]

def importance_dict(model):
    imp = model.feature_importances_
    return {name: round(float(val), 6) for name, val in zip(PRETTY_NAMES, imp)}

rf_importance  = importance_dict(best_rf)
xgb_importance = importance_dict(best_xgb)

for label, m in [("Random Forest", rf_metrics), ("XGBoost", xgb_metrics)]:
    print(f"\n   {label}:")
    for k, v in m.items():
        print(f"      {k:12s} = {v}")

# ── 6. Export models ─────────────────────────────────────────────────────────
print()
print("=" * 60)
print("5. Exporting tuned models …")
print("=" * 60)

# --- Random Forest → model.obj inside model.zip (Streamlit expects this) ---
rf_obj_path = os.path.join(MODELS_DIR, "model.obj")
rf_zip_path = os.path.join(MODELS_DIR, "model.zip")
pickle.dump(best_rf, open(rf_obj_path, "wb"))
with zipfile.ZipFile(rf_zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(rf_obj_path, arcname="model.obj")
print(f"   ✓ {rf_zip_path}")

# --- XGBoost → xgboost_model.pkl (Streamlit loads this directly) ---
xgb_pkl_path = os.path.join(MODELS_DIR, "xgboost_model.pkl")
pickle.dump(best_xgb, open(xgb_pkl_path, "wb"))
print(f"   ✓ {xgb_pkl_path}")

# --- Scaler → scaler.obj inside scaler.zip ---
scaler_obj_path = os.path.join(MODELS_DIR, "scaler.obj")
scaler_zip_path = os.path.join(MODELS_DIR, "scaler.zip")
pickle.dump(scaler, open(scaler_obj_path, "wb"))
with zipfile.ZipFile(scaler_zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(scaler_obj_path, arcname="scaler.obj")
print(f"   ✓ {scaler_zip_path}")

# ── 7. Build & export JSON report ────────────────────────────────────────────
print()
print("=" * 60)
print("6. Writing reports/model_metrics.json …")
print("=" * 60)

report = {
    "models": {
        "Random Forest": {
            "metrics": rf_metrics,
            "feature_importances": rf_importance,
            "best_params": {k: (v if not isinstance(v, (np.integer, np.floating))
                                else v.item())
                           for k, v in rf_search.best_params_.items()},
        },
        "XGBoost": {
            "metrics": xgb_metrics,
            "feature_importances": xgb_importance,
            "best_params": {k: (round(v, 6) if isinstance(v, float) else
                                (v.item() if isinstance(v, (np.integer, np.floating)) else v))
                           for k, v in xgb_search.best_params_.items()},
        },
    },
    "feature_names": PRETTY_NAMES,
    "dataset": {
        "total_samples":  len(df),
        "train_samples":  len(x_train),
        "test_samples":   len(x_test),
        "num_features":   len(FEATURE_NAMES),
        "class_labels":   sorted(y.unique().tolist()),
    },
}

json_path = os.path.join(REPORTS_DIR, "model_metrics.json")
with open(json_path, "w") as f:
    json.dump(report, f, indent=2)

print(f"   ✓ {json_path}")
print()
print("=" * 60)
print("Done!  All tuned models exported;  metrics saved to JSON.")
print("=" * 60)
