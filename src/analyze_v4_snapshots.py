
import os
import numpy as np
import torch

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

from temporal_gnn_model_v4 import TemporalGNN_GRU_V4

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
    "best_temporal_gnn_gru_v4.pt"
)

device = torch.device("cpu")

snapshots = load_and_align_snapshots()
sequences = build_temporal_sequences(snapshots)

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

print("V4 SNAPSHOT-WISE VALIDATION ANALYSIS")
print("------------------------------------")
print("Checkpoint epoch:", checkpoint["epoch"])

with torch.no_grad():

    for item in sequences:

        index = item["target_snapshot_index"]

        if not 41 <= index <= 51:
            continue

        logits = model(
            item["history"],
            item["target"]
        )

        scores = torch.softmax(
            logits,
            dim=1
        )[:, 1].cpu().numpy()

        labels = (
            item["target"]["edge_label"].cpu().numpy()
        )

        attack_scores = scores[labels == 1]
        normal_scores = scores[labels == 0]

        print(f"\nSnapshot {index}")
        print("-" * 30)
        print("Total flows:", len(labels))
        print("Normal:", len(normal_scores))
        print("Attacks:", len(attack_scores))

        print("Normal median score:", np.median(normal_scores))
        print("Attack median score:",
              np.median(attack_scores) if len(attack_scores) else "N/A")

        if len(attack_scores) > 0:

            print(
                "Attack scores above normal median:",
                np.mean(
                    attack_scores > np.median(normal_scores)
                )
            )

            print(
                "PR-AUC:",
                average_precision_score(labels, scores)
            )

            print(
                "ROC-AUC:",
                roc_auc_score(labels, scores)
            )

print("\nSNAPSHOT ANALYSIS COMPLETED")
