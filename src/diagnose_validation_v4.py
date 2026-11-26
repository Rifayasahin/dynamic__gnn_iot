
import os
import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

from temporal_gnn_model_v4 import TemporalGNN_GRU_V4

from temporal_data_loader_v3 import (
    load_and_align_snapshots,
    build_temporal_sequences
)


# Paths
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CHECKPOINT_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "best_temporal_gnn_gru_v4.pt"
)

# Same validation split
VAL_START = 41
VAL_END = 51

device = torch.device("cpu")

print("V4 VALIDATION DIAGNOSTICS")
print("-------------------------")

# Load data
snapshots = load_and_align_snapshots()
sequences = build_temporal_sequences(snapshots)

val_sequences = [
    item for item in sequences
    if VAL_START <= item["target_snapshot_index"] <= VAL_END
]

# Load model
model = TemporalGNN_GRU_V4(
    node_features=29,
    edge_features=29,
    gnn_hidden=64,
    gru_hidden=64,
    num_classes=2
).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint PR-AUC:", checkpoint["val_pr_auc"])

# Collect predictions
all_labels = []
all_scores = []

with torch.no_grad():

    for item in val_sequences:

        logits = model(
            item["history"],
            item["target"]
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[:, 1]

        all_labels.extend(
            item["target"]["edge_label"].cpu().numpy()
        )

        all_scores.extend(
            probabilities.cpu().numpy()
        )

y_true = np.asarray(all_labels)
y_score = np.asarray(all_scores)

# Basic metrics
pr_auc = average_precision_score(y_true, y_score)
roc_auc = roc_auc_score(y_true, y_score)

print("\nVALIDATION DISTRIBUTION")
print("-----------------------")
print("Total flows:", len(y_true))
print("Normal flows:", int((y_true == 0).sum()))
print("Attack flows:", int((y_true == 1).sum()))
print("Attack prevalence:", float(y_true.mean()))

print("\nRANKING METRICS")
print("---------------")
print("PR-AUC:", pr_auc)
print("ROC-AUC:", roc_auc)

# Score distributions
normal_scores = y_score[y_true == 0]
attack_scores = y_score[y_true == 1]

print("\nNORMAL SCORE DISTRIBUTION")
print("-------------------------")
print("Mean:", normal_scores.mean())
print("Median:", np.median(normal_scores))
print("Maximum:", normal_scores.max())

print("\nATTACK SCORE DISTRIBUTION")
print("-------------------------")
print("Mean:", attack_scores.mean())
print("Median:", np.median(attack_scores))
print("Maximum:", attack_scores.max())

print(
    "\nAttack scores above normal median:",
    float(np.mean(attack_scores > np.median(normal_scores)))
)

# Threshold 0.5
predictions = (y_score >= 0.5).astype(int)

print("\nRESULT AT THRESHOLD 0.5")
print("-----------------------")
print("Precision:", precision_score(
    y_true, predictions, zero_division=0
))
print("Recall:", recall_score(
    y_true, predictions, zero_division=0
))
print("F1:", f1_score(
    y_true, predictions, zero_division=0
))
print("Confusion matrix:")
print(confusion_matrix(y_true, predictions, labels=[0, 1]))

# Diagnostic threshold: maximum F1 on validation
precision_values, recall_values, thresholds = (
    precision_recall_curve(y_true, y_score)
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1] + recall_values[:-1] + 1e-12
    )
)

best_index = np.argmax(f1_values)
diagnostic_threshold = thresholds[best_index]

diagnostic_predictions = (
    y_score >= diagnostic_threshold
).astype(int)

print("\nVALIDATION-ONLY DIAGNOSTIC THRESHOLD")
print("-----------------------------------")
print("Threshold:", diagnostic_threshold)
print("Precision:", precision_score(
    y_true, diagnostic_predictions, zero_division=0
))
print("Recall:", recall_score(
    y_true, diagnostic_predictions, zero_division=0
))
print("F1:", f1_score(
    y_true, diagnostic_predictions, zero_division=0
))
print("Confusion matrix:")
print(confusion_matrix(
    y_true, diagnostic_predictions, labels=[0, 1]
))

print("\nDIAGNOSTICS COMPLETED")
