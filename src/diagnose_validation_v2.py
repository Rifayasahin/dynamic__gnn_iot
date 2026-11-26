
import os
import sys
import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from temporal_data_loader_v2 import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from temporal_gnn_model_v2 import TemporalGNN_GRU_V2


# Configuration
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_DIR)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = os.path.join(
    PROJECT_DIR,
    "models",
    "best_temporal_gnn_gru_v2.pt"
)

VAL_START = 41
VAL_END = 51

print("\nV2 VALIDATION DIAGNOSTICS")
print("-------------------------")
print("Device:", DEVICE)


# Load snapshots and sequences
print("\nLoading V2 temporal data...")

snapshots = load_and_align_snapshots()

sequences = build_temporal_sequences(snapshots)

print("Total snapshots:", len(snapshots))
print("Total sequences:", len(sequences))


# Initialize model
model = TemporalGNN_GRU_V2(
    node_features=32,
    edge_features=32,
    gnn_hidden=64,
    gru_hidden=64,
    num_classes=2
).to(DEVICE)


# Load best V2 checkpoint
print("\nLoading trained V2 checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Checkpoint epoach:", checkpoint["epoch"])
print("Checkpoint validation PR-AUC:", checkpoint["val_pr_auc"])
print("V2 checkpoint loaded successfully.")


# Collect validation predictions only
all_labels = []
all_scores = []

print("\nGenerating validation predictions...")

with torch.no_grad():

    for sequence in sequences:

        target_index = sequence["target_snapshot_index"]

        if not (VAL_START <= target_index <= VAL_END):
            continue

        history = sequence["history"]
        target = sequence["target"]

        history_device = []

        for snapshot in history:

            history_device.append({
                "node_features": snapshot[
                    "node_features"
                ].to(DEVICE),

                "edge_index": snapshot[
                    "edge_index"
                ].to(DEVICE)
            })

        target_device = {

            "edge_index": target[
                "edge_index"
            ].to(DEVICE),

            "edge_attr": target[
                "edge_attr"
            ].to(DEVICE)
        }

        logits = model(
            history_device,
            target_device
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[:, 1]

        all_scores.extend(
            probabilities.cpu().numpy()
        )

        all_labels.extend(
            target["edge_label"].cpu().numpy()
        )


# Convert predictions into NumPy arrays
y_true = np.asarray(all_labels).astype(int)

y_scores = np.asarray(all_scores)

if len(y_true) == 0:
    raise ValueError("No validation predictions were generated.")

if not np.isfinite(y_scores).all():
    raise ValueError("Non-finite prediction scores detected.")


# Validation information
print("\nVALIDATION DATA")
print("---------------")

print("Total flows:", len(y_true))

print(
    "Normal flows:",
    int(np.sum(y_true == 0))
)

print(
    "Attack flows:",
    int(np.sum(y_true == 1))
)

print(
    "Attack prevalence:",
    np.mean(y_true)
)


# Prediction score distribution
normal_scores = y_scores[y_true == 0]

attack_scores = y_scores[y_true == 1]

print("\nPREDICTION SCORE DISTRIBUTION")
print("-----------------------------")

print("\nNormal scores:")

print("Mean:", np.mean(normal_scores))
print("Median:", np.median(normal_scores))
print("Maximum:", np.max(normal_scores))

print("\nAttack scores:")

print("Mean:", np.mean(attack_scores))
print("Median:", np.median(attack_scores))
print("Maximum:", np.max(attack_scores))


# Ranking performance
print("\nRANKING PERFORMANCE")
print("-------------------")

pr_auc = average_precision_score(
    y_true,
    y_scores
)

print("Average Precision / PR-AUC:", pr_auc)

if len(np.unique(y_true)) == 2:

    print(
        "ROC-AUC:",
        roc_auc_score(y_true, y_scores)
    )


# Threshold diagnostics
precision, recall, thresholds = precision_recall_curve(
    y_true,
    y_scores
)

f1_scores = (
    2 * precision * recall /
    (precision + recall + 1e-12)
)

best_index = np.argmax(
    f1_scores[:-1]
)

best_threshold = thresholds[best_index]

best_precision = precision[best_index]

best_recall = recall[best_index]

best_f1 = f1_scores[best_index]


print("\nBEST VALIDATION THRESHOLD")
print("-------------------------")

print("Threshold:", best_threshold)
print("Precision:", best_precision)
print("Recall:", best_recall)
print("F1-score:", best_f1)


# Confusion matrix at diagnostic threshold
predictions = (
    y_scores >= best_threshold
).astype(int)

print("\nCONFUSION MATRIX AT BEST VALIDATION THRESHOLD")
print("----------------------------------------------")

print(
    confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )
)


# Classification report
print("\nCLASSIFICATION REPORT")
print("---------------------")

print(
    classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)


# Score separation
print("\nSCORE SEPARATION")
print("----------------")

print(
    "Attack scores greater than normal median:",
    np.mean(
        attack_scores > np.median(normal_scores)
    )
)

print("\nV2 VALIDATION DIAGNOSTICS COMPLETED")
