
import os
import joblib
import numpy as np
import pickle

from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from temporal_data_loader_v3 import load_and_align_snapshots


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "histgradient_baseline_v3.pkl"
)

FEATURE_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_feature_names_v3.pkl"
)

with open(FEATURE_PATH, "rb") as file:
    feature_names = pickle.load(file)

model = joblib.load(MODEL_PATH)

snapshots = load_and_align_snapshots()

X_val = np.concatenate([
    snapshots[i]["edge_attr"].numpy()
    for i in range(41, 52)
])

y_val = np.concatenate([
    snapshots[i]["edge_label"].numpy()
    for i in range(41, 52)
])

print("Calculating baseline validation PR-AUC...")

baseline_ap = average_precision_score(
    y_val,
    model.predict_proba(X_val)[:, 1]
)

print("Baseline PR-AUC:", baseline_ap)

print("\nCalculating permutation importance...")
print("This may take a few minutes.")

result = permutation_importance(
    model,
    X_val,
    y_val,
    scoring="average_precision",
    n_repeats=2,
    random_state=42,
    n_jobs=-1
)

importance = sorted(
    zip(
        feature_names,
        result.importances_mean,
        result.importances_std
    ),
    key=lambda item: item[1],
    reverse=True
)

print("\nFEATURE IMPORTANCE")
print("------------------")
print(
    f"{'Feature':<15}"
    f"{'AP decrease':>16}"
    f"{'Std deviation':>17}"
)

for name, mean, std in importance:
    print(
        f"{name:<15}"
        f"{mean:>16.6f}"
        f"{std:>17.6f}"
    )

print("\nPERMUTATION ANALYSIS COMPLETED")
