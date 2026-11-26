
import os
import pickle
import joblib
import numpy as np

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
    PROJECT_DIR,
    "models",
    "ablation_Without_6_important_features.pkl"
)

FEATURE_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_feature_names_v3.pkl"
)

RESULT_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "baseline_test_results_v3.txt"
)

# Fixed before test evaluation
THRESHOLD = 0.05

REMOVED_FEATURES = [
    "SrcLoss",
    "Loss",
    "SrcRate",
    "SrcLoad",
    "Load",
    "SAppBytes"
]


# -------------------------------------------------
# LOAD MODEL AND FEATURE INFORMATION
# -------------------------------------------------

print("LOADING BASELINE MODEL")

model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "rb") as file:
    all_features = pickle.load(file)

selected_features = [
    feature
    for feature in all_features
    if feature not in REMOVED_FEATURES
]

selected_indices = [
    all_features.index(feature)
    for feature in selected_features
]

print("Selected features:", len(selected_features))


# -------------------------------------------------
# LOAD TEST SNAPSHOTS
# -------------------------------------------------

print("\nLOADING TEST DATA")

snapshots = load_and_align_snapshots()

X_test = np.concatenate([
    snapshots[i]["edge_attr"].numpy()[:, selected_indices]
    for i in range(52, 85)
], axis=0)

y_test = np.concatenate([
    snapshots[i]["edge_label"].numpy()
    for i in range(52, 85)
], axis=0)

print("Test feature shape:", X_test.shape)
print("Test label shape:", y_test.shape)

print("Normal:", int((y_test == 0).sum()))
print("Attacks:", int((y_test == 1).sum()))


# -------------------------------------------------
# PREDICT
# -------------------------------------------------

print("\nGENERATING TEST PREDICTIONS")

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# -------------------------------------------------
# EVALUATE
# -------------------------------------------------

pr_auc = average_precision_score(
    y_test,
    probabilities
)

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)


# -------------------------------------------------
# DISPLAY RESULTS
# -------------------------------------------------

results = f"""
FINAL BASELINE TEST RESULTS
===========================

Model: HistGradientBoosting
Features: 23
Test snapshots: 52-84
Threshold: {THRESHOLD}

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

with open(RESULT_PATH, "w") as file:
    file.write(results)

print("Results saved to:", RESULT_PATH)
print("\nTEST EVALUATION COMPLETED")
