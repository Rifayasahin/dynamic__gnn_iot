
import os
import pickle
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from temporal_data_loader_v3 import load_and_align_snapshots


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEATURE_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_feature_names_v3.pkl"
)

with open(FEATURE_PATH, "rb") as file:
    feature_names = pickle.load(file)

snapshots = load_and_align_snapshots()

# Training and validation snapshots used by the experiment
indices = range(4, 52)

X = np.concatenate([
    snapshots[i]["edge_attr"].numpy()
    for i in indices
], axis=0)

y = np.concatenate([
    snapshots[i]["edge_label"].numpy()
    for i in indices
], axis=0)

print("FEATURE AUDIT")
print("-------------")
print("Feature matrix:", X.shape)
print("Labels:", y.shape)
print("Number of feature names:", len(feature_names))

if X.shape[1] != len(feature_names):
    raise ValueError("Feature count does not match feature names.")

print("\nEXACT LABEL MATCH CHECK")
print("-----------------------")

for i, name in enumerate(feature_names):
    exact_matches = np.isclose(
        X[:, i],
        y,
        atol=1e-7
    ).sum()

    if exact_matches > 0:
        print(name, "matches:", exact_matches)

print("\nFEATURE-LEVEL SEPARABILITY")
print("--------------------------")

results = []

for i, name in enumerate(feature_names):

    values = X[:, i]

    if np.unique(values).size < 2:
        continue

    auc = roc_auc_score(y, values)

    separability = max(auc, 1.0 - auc)

    correlation = np.corrcoef(values, y)[0, 1]

    results.append((
        name,
        auc,
        separability,
        correlation
    ))

results.sort(
    key=lambda item: item[2],
    reverse=True
)

print(
    f"{'Feature':<15}"
    f"{'AUC':>12}"
    f"{'Separability':>16}"
    f"{'Correlation':>15}"
)

for name, auc, separability, correlation in results:
    print(
        f"{name:<15}"
        f"{auc:>12.6f}"
        f"{separability:>16.6f}"
        f"{correlation:>15.6f}"
    )

print("\nSNAPSHOT-WISE VALIDATION PERFORMANCE")
print("------------------------------------")

for i in range(41, 52):

    labels = snapshots[i]["edge_label"].numpy()

    if np.unique(labels).size < 2:
        print(f"Snapshot {i}: No attacks or only one class")
        continue

    features = snapshots[i]["edge_attr"].numpy()

    # Load the already trained baseline model
    import joblib

    model_path = os.path.join(
        PROJECT_DIR,
        "models",
        "histgradient_baseline_v3.pkl"
    )

    model = joblib.load(model_path)

    scores = model.predict_proba(features)[:, 1]

    ap = average_precision_score(labels, scores)
    auc = roc_auc_score(labels, scores)

    print(
        f"Snapshot {i}: "
        f"Attacks={(labels == 1).sum()}, "
        f"PR-AUC={ap:.6f}, "
        f"ROC-AUC={auc:.6f}"
    )

print("\nAUDIT COMPLETED")
