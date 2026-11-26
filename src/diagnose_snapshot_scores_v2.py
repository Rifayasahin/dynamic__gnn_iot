
import os
import numpy as np
import torch

from sklearn.metrics import average_precision_score, roc_auc_score

from temporal_data_loader_v2 import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from temporal_gnn_model_v2 import TemporalGNN_GRU_V2


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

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


print("\nV2 SNAPSHOT-WISE VALIDATION DIAGNOSTICS")
print("---------------------------------------")


# Load data
snapshots = load_and_align_snapshots()
sequences = build_temporal_sequences(snapshots)


# Initialize model
model = TemporalGNN_GRU_V2(
    node_features=32,
    edge_features=32,
    gnn_hidden=64,
    gru_hidden=64,
    num_classes=2
).to(DEVICE)


# Load checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print("\nSNAPSHOT-WISE RESULTS")
print("---------------------")


with torch.no_grad():

    for sequence in sequences:

        index = sequence["target_snapshot_index"]

        if not VAL_START <= index <= VAL_END:
            continue

        history = sequence["history"]
        target = sequence["target"]

        history_device = []

        for snapshot in history:

            history_device.append({
                "node_features": snapshot["node_features"].to(DEVICE),
                "edge_index": snapshot["edge_index"].to(DEVICE)
            })

        target_device = {
            "edge_index": target["edge_index"].to(DEVICE),
            "edge_attr": target["edge_attr"].to(DEVICE)
        }

        logits = model(history_device, target_device)

        scores = torch.softmax(
            logits, dim=1
        )[:, 1].cpu().numpy()

        labels = target["edge_label"].cpu().numpy()

        normal_scores = scores[labels == 0]
        attack_scores = scores[labels == 1]

        print(f"\nSnapshot {index}")
        print("-" * 25)

        print("Total flows:", len(labels))
        print("Normal flows:", len(normal_scores))
        print("Attack flows:", len(attack_scores))

        if len(normal_scores) > 0:
            print(
                "Mean normal score:",
                np.mean(normal_scores)
            )

        if len(attack_scores) > 0:
            print(
                "Mean attack score:",
                np.mean(attack_scores)
            )

            print(
                "Maximum attack score:",
                np.max(attack_scores)
            )

        if len(np.unique(labels)) == 2:

            print(
                "PR-AUC:",
                average_precision_score(labels, scores)
            )

            print(
                "ROC-AUC:",
                roc_auc_score(labels, scores)
            )

        else:
            print(
                "PR-AUC / ROC-AUC: Not calculated (only one class)"
            )


print("\nSNAPSHOT-WISE DIAGNOSTICS COMPLETED")

