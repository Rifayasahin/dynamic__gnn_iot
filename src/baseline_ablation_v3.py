
import os
import numpy as np
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from temporal_data_loader_v3 import load_and_align_snapshots


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

snapshots = load_and_align_snapshots()

# Collect training data
X_train = np.concatenate([
    snapshots[i]["edge_attr"].numpy()
    for i in range(4, 41)
])

y_train = np.concatenate([
    snapshots[i]["edge_label"].numpy()
    for i in range(4, 41)
])

# Collect validation data
X_val = np.concatenate([
    snapshots[i]["edge_attr"].numpy()
    for i in range(41, 52)
])

y_val = np.concatenate([
    snapshots[i]["edge_label"].numpy()
    for i in range(41, 52)
])

# Feature indices in the 29-feature V3 representation
# SrcLoss=13, Loss=15, SrcRate=12, SrcLoad=7, Load=9,
# SAppBytes=23

experiments = {
    "Full_29_features": list(range(29)),

    "Without_6_important_features": [
        i for i in range(29)
        if i not in [13, 15, 12, 7, 9, 23]
    ],

    "Without_SrcLoss_and_Loss": [
        i for i in range(29)
        if i not in [13, 15]
    ]
}

class_counts = np.bincount(
    y_train,
    minlength=2
).astype(float)

class_weights = (
    len(y_train) / (2 * class_counts)
)

sample_weights = class_weights[y_train]

results = []

for experiment_name, feature_indices in experiments.items():

    print("\n" + "=" * 60)
    print("EXPERIMENT:", experiment_name)
    print("Number of features:", len(feature_indices))
    print("=" * 60)

    model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=150,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )

    model.fit(
        X_train[:, feature_indices],
        y_train,
        sample_weight=sample_weights
    )

    probabilities = model.predict_proba(
        X_val[:, feature_indices]
    )[:, 1]

    predictions = (
        probabilities >= 0.05
    ).astype(int)

    pr_auc = average_precision_score(
        y_val, probabilities
    )

    roc_auc = roc_auc_score(
        y_val, probabilities
    )

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print("PR-AUC:", pr_auc)
    print("ROC-AUC:", roc_auc)
    print("Precision at 0.05:", precision)
    print("Recall at 0.05:", recall)
    print("F1 at 0.05:", f1)

    model_path = os.path.join(
        MODEL_DIR,
        f"ablation_{experiment_name}.pkl"
    )

    joblib.dump(model, model_path)

    results.append({
        "Experiment": experiment_name,
        "Features": len(feature_indices),
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc,
        "Precision_0.05": precision,
        "Recall_0.05": recall,
        "F1_0.05": f1
    })


print("\nFINAL ABLATION COMPARISON")
print("-------------------------")

for result in results:
    print(result)

print("\nABLATION EXPERIMENTS COMPLETED")
