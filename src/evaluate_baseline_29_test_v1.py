import os
import numpy as np
import joblib

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from temporal_data_loader_v3 import load_and_align_snapshots


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_DIR, "models", "histgradient_baseline_v3.pkl"
)

RESULT_DIR = os.path.join(
    PROJECT_DIR, "results", "metrics"
)

os.makedirs(RESULT_DIR, exist_ok=True)

RESULT_PATH = os.path.join(
    RESULT_DIR, "baseline_29_test_results.txt"
)

# Selected using validation snapshots 41-51 only.
THRESHOLD = 0.008575639824005755


print("29-FEATURE HISTGRADIENT BASELINE TEST EVALUATION")
print("------------------------------------------------")

model = joblib.load(MODEL_PATH)
snapshots = load_and_align_snapshots()

X_test = np.concatenate([
    snapshots[i]["edge_attr"].numpy()
    for i in range(52, 85)
], axis=0)

y_test = np.concatenate([
    snapshots[i]["edge_label"].numpy()
    for i in range(52, 85)
], axis=0)

print("Test feature shape:", X_test.shape)
print("Test records:", len(y_test))
print("Normal:", int((y_test == 0).sum()))
print("Attacks:", int((y_test == 1).sum()))

scores = model.predict_proba(X_test)[:, 1]
predictions = (scores >= THRESHOLD).astype(int)

pr_auc = average_precision_score(y_test, scores)
roc_auc = roc_auc_score(y_test, scores)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

matrix = confusion_matrix(
    y_test, predictions, labels=[0, 1]
)

results = f"""
29-FEATURE HISTGRADIENT BASELINE - FINAL TEST RESULTS
=====================================================

Model: HistGradientBoosting
Features: 29
Training snapshots: 4-40
Validation snapshots: 41-51
Test snapshots: 52-84

Threshold: {THRESHOLD:.12f}
Threshold selection: Maximum F1 on validation data

Test records: {len(y_test)}
Normal records: {(y_test == 0).sum()}
Attack records: {(y_test == 1).sum()}

PR-AUC: {pr_auc:.6f}
ROC-AUC: {roc_auc:.6f}

Precision: {precision:.6f}
Recall: {recall:.6f}
F1-score: {f1:.6f}

Confusion Matrix:
{matrix}
"""

print(results)

with open(RESULT_PATH, "w", encoding="utf-8") as file:
    file.write(results)

print("Results saved to:", RESULT_PATH)
print("TEST EVALUATION COMPLETED")
