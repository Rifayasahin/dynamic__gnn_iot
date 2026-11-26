
import os
import numpy as np
import joblib

from sklearn.metrics import (
    precision_recall_curve,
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
    "histgradient_baseline_v3.pkl"
)

model = joblib.load(MODEL_PATH)

snapshots = load_and_align_snapshots()

X_val = np.concatenate([
    snapshots[i]["edge_attr"].numpy()
    for i in range(41, 52)
], axis=0)

y_val = np.concatenate([
    snapshots[i]["edge_label"].numpy()
    for i in range(41, 52)
], axis=0)

scores = model.predict_proba(X_val)[:, 1]

print("BASELINE VALIDATION SCORE DIAGNOSTICS")
print("-------------------------------------")

print("Normal mean score:", scores[y_val == 0].mean())
print("Attack mean score:", scores[y_val == 1].mean())

print("Normal median score:", np.median(scores[y_val == 0]))
print("Attack median score:", np.median(scores[y_val == 1]))

print("\nTHRESHOLD COMPARISON")
print("--------------------")

thresholds_to_check = [
    0.50, 0.40, 0.30, 0.20, 0.10,
    0.05, 0.01, 0.001
]

for threshold in thresholds_to_check:

    predictions = (scores >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    matrix = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    )

    print(f"\nThreshold: {threshold}")
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("Confusion matrix:")
    print(matrix)


# Best F1 threshold on validation, for diagnosis only.
precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, scores)
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1] +
        recall_values[:-1] + 1e-12
    )
)

best_index = np.argmax(f1_values)

print("\nBEST VALIDATION F1 THRESHOLD")
print("----------------------------")
print("Threshold:", thresholds[best_index])
print("Precision:", precision_values[best_index])
print("Recall:", recall_values[best_index])
print("F1:", f1_values[best_index])

print("\nDIAGNOSTICS COMPLETED")
