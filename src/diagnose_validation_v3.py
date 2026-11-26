
import os
import torch
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from temporal_gnn_model_v3 import TemporalGNN_GRU_V3

from temporal_data_loader_v3 import (
    load_and_align_snapshots,
    build_temporal_sequences
)


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CHECKPOINT_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "best_temporal_gnn_gru_v3.pt"
)

VAL_START = 41
VAL_END = 51

device = torch.device("cpu")


print("LOADING V3 MODEL")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

model = TemporalGNN_GRU_V3()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint validation PR-AUC:", checkpoint["val_pr_auc"])


print("\nLOADING VALIDATION DATA")

snapshots = load_and_align_snapshots()
sequences = build_temporal_sequences(snapshots)

validation_sequences = [
    item for item in sequences
    if VAL_START <= item["target_snapshot_index"] <= VAL_END
]

all_labels = []
all_scores = []

with torch.no_grad():

    for item in validation_sequences:

        logits = model(
            item["history"],
            item["target"]
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[:, 1]

        all_scores.extend(
            probabilities.cpu().numpy()
        )

        all_labels.extend(
            item["target"]["edge_label"].cpu().numpy()
        )


y_true = np.asarray(all_labels)
y_scores = np.asarray(all_scores)

normal_scores = y_scores[y_true == 0]
attack_scores = y_scores[y_true == 1]

print("\nVALIDATION DISTRIBUTION")
print("-----------------------")

print("Total flows:", len(y_true))
print("Normal flows:", len(normal_scores))
print("Attack flows:", len(attack_scores))
print("Attack prevalence:", y_true.mean())

print("\nNORMAL SCORES")
print("Mean:", normal_scores.mean())
print("Median:", np.median(normal_scores))
print("Maximum:", normal_scores.max())

print("\nATTACK SCORES")
print("Mean:", attack_scores.mean())
print("Median:", np.median(attack_scores))
print("Maximum:", attack_scores.max())

pr_auc = average_precision_score(
    y_true,
    y_scores
)

roc_auc = roc_auc_score(
    y_true,
    y_scores
)

print("\nVALIDATION METRICS")
print("------------------")
print("PR-AUC:", pr_auc)
print("ROC-AUC:", roc_auc)

# Diagnostic threshold only; not a final deployment threshold.
precision_values, recall_values, thresholds = (
    precision_recall_curve(y_true, y_scores)
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1] +
        recall_values[:-1] + 1e-12
    )
)

best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

predictions = (
    y_scores >= best_threshold
).astype(int)

print("\nBEST VALIDATION DIAGNOSTIC THRESHOLD")
print("------------------------------------")
print("Threshold:", best_threshold)
print("Precision:", precision_score(
    y_true, predictions, zero_division=0
))
print("Recall:", recall_score(
    y_true, predictions, zero_division=0
))
print("F1:", f1_score(
    y_true, predictions, zero_division=0
))

print("\nConfusion matrix:")
print(confusion_matrix(
    y_true,
    predictions,
    labels=[0, 1]
))

print("\nV3 VALIDATION DIAGNOSTICS COMPLETED")
