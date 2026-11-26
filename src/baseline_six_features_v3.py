
import os
import pickle
import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.utils.class_weight import compute_sample_weight

from temporal_data_loader_v3 import load_and_align_snapshots


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Six features selected using training-period analysis only
SELECTED_FEATURES = [
    "DstPkts",
    "DstBytes",
    "DIntPkt",
    "TcpRtt",
    "SynAck",
    "DAppBytes"
]

# Load feature names
feature_path = os.path.join(
    ROOT,
    "data",
    "processed",
    "log_feature_names_v3.pkl"
)

with open(feature_path, "rb") as f:
    all_features = pickle.load(f)

feature_indices = [
    all_features.index(name)
    for name in SELECTED_FEATURES
]

print("Selected features:", SELECTED_FEATURES)

# Load snapshots
snapshots = load_and_align_snapshots()


def collect_data(start, end):

    X_parts = []
    y_parts = []

    for i in range(start, end + 1):

        snapshot = snapshots[i]

        X = snapshot["edge_attr"].numpy()
        y = snapshot["edge_label"].numpy()

        X_parts.append(X[:, feature_indices])
        y_parts.append(y)

    return (
        np.concatenate(X_parts, axis=0),
        np.concatenate(y_parts, axis=0)
    )


# Same temporal sequence target ranges as the previous baseline
X_train, y_train = collect_data(4, 40)
X_val, y_val = collect_data(41, 51)

print("\nDATASET INFORMATION")
print("-------------------")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print(
    "Training normal:", np.sum(y_train == 0),
    "| Training attacks:", np.sum(y_train == 1)
)

print(
    "Validation normal:", np.sum(y_val == 0),
    "| Validation attacks:", np.sum(y_val == 1)
)

# Balanced sample weights
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# Same classifier settings as the previous baseline
model = HistGradientBoostingClassifier(
    learning_rate=0.1,
    max_iter=150,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)

print("\nTraining six-feature baseline...")

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

# Validation predictions
scores = model.predict_proba(X_val)[:, 1]
predictions = (scores >= 0.5).astype(int)

print("\nVALIDATION RESULTS")
print("------------------")

print(
    "PR-AUC:",
    average_precision_score(y_val, scores)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_val, scores)
)

print("\nAt threshold 0.5")

print(
    "Precision:",
    precision_score(y_val, predictions, zero_division=0)
)

print(
    "Recall:",
    recall_score(y_val, predictions, zero_division=0)
)

print(
    "F1:",
    f1_score(y_val, predictions, zero_division=0)
)

print(
    "Confusion matrix:\n",
    confusion_matrix(y_val, predictions)
)

# Best validation F1 is diagnostic only.
# It must not be treated as an independently tested deployment result.
thresholds = np.unique(
    np.quantile(scores, np.linspace(0, 1, 1001))
)

best_f1 = -1
best_threshold = None

for threshold in thresholds:

    pred = (scores >= threshold).astype(int)

    current_f1 = f1_score(
        y_val,
        pred,
        zero_division=0
    )

    if current_f1 > best_f1:
        best_f1 = current_f1
        best_threshold = threshold

print("\nVALIDATION-ONLY THRESHOLD DIAGNOSTIC")
print("-----------------------------------")
print("Diagnostic threshold:", best_threshold)
print("Diagnostic F1:", best_f1)

# Save model
model_path = os.path.join(
    ROOT,
    "models",
    "histgradient_six_features_v3.pkl"
)

with open(model_path, "wb") as f:
    pickle.dump(model, f)

print("\nModel saved:", model_path)
print("\nSIX-FEATURE EXPERIMENT COMPLETED")
