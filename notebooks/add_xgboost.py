"""
XGBoost Addition to Credit Score Classification Pipeline
=========================================================
This script assumes the existing notebook (3-machine-learning.ipynb) has already
been executed up to the point where:
  - x_train, x_test, y_train, y_test are defined (from cell 8)
  - The RandomForest `model` is trained and `prediction` is generated (from cell 10)
  - `labels`, `conf`, `conf_p` are computed (from cell 12)
  - pandas (pd), numpy (np), seaborn (sns), matplotlib.pyplot (plt) are imported
  - pickle is imported
  - The MinMaxScaler `scaler` is fitted and applied

Run this AFTER executing all existing cells in the notebook, OR paste these
cells into the notebook at the end.
"""

# ============================================================================
# Cell 1: Import XGBClassifier
# ============================================================================
from xgboost import XGBClassifier

# ============================================================================
# Cell 2: Initialize and Train XGBClassifier
# ============================================================================
# Credit_Score labels are encoded as integers (0, 1, 2) already in the dataset,
# so XGBClassifier can use them directly for multi-class classification.
# We use the same random_state=43 as the original RF model for reproducibility.

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    objective='multi:softprob',   # multi-class with probability outputs
    eval_metric='mlogloss',
    use_label_encoder=False,
    random_state=43
)

xgb_model.fit(x_train, y_train)
xgb_prediction = xgb_model.predict(x_test)

print("XGBoost model trained successfully!")

# ============================================================================
# Cell 3: Side-by-Side Performance Comparison
# ============================================================================
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --- Metrics for Random Forest (original model) ---
rf_accuracy  = accuracy_score(y_test, prediction)
rf_precision = precision_score(y_test, prediction, average='weighted')
rf_recall    = recall_score(y_test, prediction, average='weighted')
rf_f1        = f1_score(y_test, prediction, average='weighted')

# --- Metrics for XGBoost ---
xgb_accuracy  = accuracy_score(y_test, xgb_prediction)
xgb_precision = precision_score(y_test, xgb_prediction, average='weighted')
xgb_recall    = recall_score(y_test, xgb_prediction, average='weighted')
xgb_f1        = f1_score(y_test, xgb_prediction, average='weighted')

# --- Print comparison table ---
import pandas as pd

comparison_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision (weighted)', 'Recall (weighted)', 'F1-Score (weighted)'],
    'Random Forest': [rf_accuracy, rf_precision, rf_recall, rf_f1],
    'XGBoost':       [xgb_accuracy, xgb_precision, xgb_recall, xgb_f1]
})
comparison_df = comparison_df.set_index('Metric')

print("=" * 60)
print("PERFORMANCE COMPARISON: Random Forest vs XGBoost")
print("=" * 60)
print(comparison_df.to_string())
print()

# --- Detailed classification reports ---
print("\n--- Random Forest Classification Report ---")
print(classification_report(y_test, prediction))

print("\n--- XGBoost Classification Report ---")
print(classification_report(y_test, xgb_prediction))

# ============================================================================
# Cell 4: Side-by-Side Confusion Matrix Visualization
# ============================================================================
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

labels = np.unique(y_test)

# Random Forest confusion matrix
rf_conf = confusion_matrix(y_test, prediction)
rf_conf_df = pd.DataFrame(rf_conf, index=labels, columns=labels)

# XGBoost confusion matrix
xgb_conf = confusion_matrix(y_test, xgb_prediction)
xgb_conf_df = pd.DataFrame(xgb_conf, index=labels, columns=labels)

with sns.axes_style('white'):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(rf_conf_df, annot=True, fmt='.0f', cmap='Blues', ax=axes[0])
    axes[0].set_title('Random Forest — Confusion Matrix', fontsize=14)
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    sns.heatmap(xgb_conf_df, annot=True, fmt='.0f', cmap='Oranges', ax=axes[1])
    axes[1].set_title('XGBoost — Confusion Matrix', fontsize=14)
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')

    plt.tight_layout()
    plt.savefig('../reports/model_comparison_confusion_matrices.png', dpi=150, bbox_inches='tight')
    plt.show()

print("Confusion matrix comparison saved to ../reports/model_comparison_confusion_matrices.png")

# ============================================================================
# Cell 5: Export the trained XGBoost model as xgboost_model.pkl
# ============================================================================
import pickle

pickle.dump(xgb_model, open('../models/xgboost_model.pkl', 'wb'))

print("XGBoost model exported to ../models/xgboost_model.pkl")

# Verify the export by loading it back
with open('../models/xgboost_model.pkl', 'rb') as f:
    loaded_xgb = pickle.load(f)
    verify_pred = loaded_xgb.predict(x_test[:5])
    print(f"Verification — first 5 predictions from loaded model: {verify_pred}")
