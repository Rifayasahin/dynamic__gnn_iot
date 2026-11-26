
import os
import numpy as np
import torch

from temporal_gnn_model import TemporalGNN_GRU
from temporal_data_loader import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from sklearn.metrics import average_precision_score

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CHECKPOINT = os.path.join(
    PROJECT_DIR,
    "models",
    "best_temporal_gnn_gru.pt"
)

snapshots = load_and_align_snapshots()
sequences = build_temporal_sequences(snapshots)

train_sequences = [
    item for item in sequences
    if 4 <= item["target_snapshot_index"] <= 40
]

val_sequences = [
    item for item in sequences
    if 41 <= item["target_snapshot_index"] <= 51
]

model = TemporalGNN_GRU()

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


def collect_scores(selected_sequences):

    labels = []
    scores = []

    with torch.no_grad():

        for item in selected_sequences:

            logits = model(
                item["history"],
                item["target"]
            )

            probabilities = torch.softmax(
                logits, dim=1
            )[:, 1]

            labels.extend(
                item["target"]["edge_label"].numpy()
            )

            scores.extend(probabilities.numpy())

    return np.asarray(labels), np.asarray(scores)


train_labels, train_scores = collect_scores(train_sequences)
val_labels, val_scores = collect_scores(val_sequences)


def report(name, labels, scores):

    normal = scores[labels == 0]
    attack = scores[labels == 1]

    print(f"\n{name}")
    print("-" * 35)

    print("Normal samples:", len(normal))
    print("Attack samples:", len(attack))

    print("Normal mean score:", normal.mean())
    print("Attack mean score:", attack.mean())

    print(
        "Average Precision:",
        average_precision_score(labels, scores)
    )


print("TRAINING VS VALIDATION COMPARISON")
print("=================================")

report("TRAINING RESULTS", train_labels, train_scores)
report("VALIDATION RESULTS", val_labels, val_scores)

print("\nComparison completed.")
