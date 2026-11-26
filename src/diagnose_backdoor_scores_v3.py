
import os
import pickle
import joblib
import numpy as np

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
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

model = joblib.load(MODEL_PATH)

with open(FEATURE_PATH, "rb") as file:
    feature_names = pickle.load(file)

removed_features = [
    "SrcLoss",
    "Loss",
    "SrcRate",
    "SrcLoad",
    "Load",
    "SAppBytes"
]

selected_indices = [
    i for i, name in enumerate(feature_names)
    if name not in removed_features
]

snapshots = load_and_align_snapshots()

X_test = np.concatenate([
    snapshots[i]["edge_attr"].numpy()[:, selected_indices]
    for i in range(52, 85)
])

y_test = np.concatenate([
    snapshots[i]["edge_label"].numpy()
    for i in range(52, 85)
])

scores = model.predict_proba(X_test)[:, 1]

normal_scores = scores[y_test == 0]
attack_scores = scores[y_test == 1]

print("BACKDOOR SCORE DISTRIBUTION")
print("---------------------------")

for name, values in [
    ("Normal", normal_scores),
    ("Attack", attack_scores)
]:

    print(f"\n{name}")

    for percentile in [0, 25, 50, 75, 90, 95, 99, 100]:
        print(
            f"P{percentile}: "
            f"{np.percentile(values, percentile):.10f}"
        )

print("\nTHRESHOLD DIAGNOSTICS")
print("---------------------")

for threshold in [
    0.05, 0.01, 0.001, 0.0001,
    0.00001, 0.000001
]:

    predictions = (scores >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")

    print(
        "Precision:",
        precision_score(y_test, predictions, zero_division=0)
    )

    print(
        "Recall:",
        recall_score(y_test, predictions, zero_division=0)
    )

    print(
        "F1:",
        f1_score(y_test, predictions, zero_division=0)
    )

    print(
        "Confusion matrix:",
        confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
    )

print("\nOVERALL TEST RANKING")

print(
    "PR-AUC:",
    average_precision_score(y_test, scores)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_test, scores)
)

print("\nDIAGNOSTICS COMPLETED")
