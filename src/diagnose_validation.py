
import os
import numpy as np
import torch

from temporal_gnn_model import TemporalGNN_GRU
from temporal_data_loader import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CHECKPOINT = os.path.join(
    PROJECT_DIR,
    "models",
    "best_temporal_gnn_gru.pt"
)

device = torch.device("cpu")

# Load data
snapshots = load_and_align_snapshots()
sequences = build_temporal_sequences(snapshots)

validation_sequences = [
    item for item in sequences
    if 41 <= item["target_snapshot_index"] <= 51
]

# Load trained model
model = TemporalGNN_GRU()
checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_labels = []
all_scores = []

# Generate validation anomaly scores
with torch.no_grad():
    for item in validation_sequences:

        logits = model(
            item["history"],
            item["target"]
        )

        scores = torch.softmax(logits, dim=1)[:, 1]

        all_scores.extend(scores.numpy())
        all_labels.extend(
            item["target"]["edge_label"].numpy()
        )

y_true = np.asarray(all_labels)
y_scores = np.asarray(all_scores)

normal_scores = y_scores[y_true == 0]
attack_scores = y_scores[y_true == 1]

print("VALIDATION PREDICTION DIAGNOSTICS")
print("--------------------------------")

print("Total samples:", len(y_true))
print("Normal samples:", len(normal_scores))
print("Attack samples:", len(attack_scores))

print("\nANOMALY SCORE DISTRIBUTION")

print("Normal mean:", normal_scores.mean())
print("Normal maximum:", normal_scores.max())

print("Attack mean:", attack_scores.mean())
print("Attack maximum:", attack_scores.max())

print("\nAverage Precision:", average_precision_score(
    y_true, y_scores
))

print("\nTHRESHOLD ANALYSIS")

for threshold in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5]:

    predictions = (y_scores >= threshold).astype(int)

    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    print(
        f"Threshold: {threshold:.3f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )

print("\nValidation diagnosis completed.")
