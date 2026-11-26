
import numpy as np
import torch

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from temporal_data_loader_v5 import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from temporal_gnn_model_v5 import DirectionalTemporalGNN


PROJECT_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_DIR
    / "models"
    / "best_temporal_gnn_gru_v5.pt"
)

SEQUENCE_LENGTH = 5
TRAIN_END = 40
VAL_END = 51

THRESHOLD = 0.0007246800232678652
HIDDEN_DIM = 64


def main():

    print("V5 FINAL TEST EVALUATION")
    print("========================")

    device = torch.device("cpu")
    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    # Load data.
    snapshots, num_global_nodes = load_and_align_snapshots()

    sequences = build_temporal_sequences(
        snapshots,
        sequence_length=SEQUENCE_LENGTH
    )

    test_sequences = [
        sequence for sequence in sequences
        if sequence["target_snapshot_index"] > VAL_END
    ]

    print("\nTest sequences:", len(test_sequences))

    # Load checkpoint.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    print("Checkpoint epoch:", checkpoint["epoch"])
    print(
        "Best validation PR-AUC:",
        checkpoint["best_val_pr_auc"]
    )

    model = DirectionalTemporalGNN(
        node_features=58,
        edge_features=29,
        hidden_dim=HIDDEN_DIM,
        num_classes=2
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    all_labels = []
    all_scores = []
    snapshot_results = []

    print("\nEvaluating test snapshots...")

    with torch.no_grad():

        for sequence in test_sequences:

            history = sequence["history"]
            target = sequence["target"]

            for snapshot in history:

                for key in [
                    "node_features",
                    "edge_index",
                    "edge_attr",
                    "edge_label"
                ]:

                    snapshot[key] = snapshot[key].to(device)

            logits = model(
                history=history,
                target=target
            )

            scores = torch.softmax(
                logits,
                dim=1
            )[:, 1].cpu().numpy()

            labels = target["edge_label"].cpu().numpy()

            all_labels.append(labels)
            all_scores.append(scores)

            snapshot_index = sequence[
                "target_snapshot_index"
            ]

            attack_count = int(labels.sum())

            if attack_count > 0:

                snapshot_pr = average_precision_score(
                    labels,
                    scores
                )

                snapshot_roc = roc_auc_score(
                    labels,
                    scores
                )

            else:

                snapshot_pr = float("nan")
                snapshot_roc = float("nan")

            snapshot_results.append({
                "snapshot": snapshot_index,
                "flows": len(labels),
                "attacks": attack_count,
                "pr_auc": snapshot_pr,
                "roc_auc": snapshot_roc
            })

            print(
                f"Snapshot {snapshot_index}: "
                f"Flows={len(labels)}, "
                f"Attacks={attack_count}, "
                f"PR-AUC={snapshot_pr:.6f}, "
                f"ROC-AUC={snapshot_roc:.6f}"
            )

    # Combine predictions.
    y_true = np.concatenate(all_labels)
    y_scores = np.concatenate(all_scores)

    y_pred = (
        y_scores >= THRESHOLD
    ).astype(np.int64)

    # Overall metrics.
    pr_auc = average_precision_score(
        y_true,
        y_scores
    )

    roc_auc = roc_auc_score(
        y_true,
        y_scores
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    print("\nOVERALL TEST RESULTS")
    print("--------------------")

    print("Total flows:", len(y_true))
    print("Normal flows:", int((y_true == 0).sum()))
    print("Attack flows:", int((y_true == 1).sum()))
    print("Attack prevalence:", round(float(y_true.mean()), 6))

    print("PR-AUC:", pr_auc)
    print("ROC-AUC:", roc_auc)
    print("Threshold:", THRESHOLD)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-score:", f1)

    print("\nCONFUSION MATRIX")
    print("----------------")
    print(matrix)

    # Score distributions.
    normal_scores = y_scores[y_true == 0]
    attack_scores = y_scores[y_true == 1]

    print("\nSCORE DISTRIBUTION")
    print("------------------")

    for name, values in [
        ("Normal", normal_scores),
        ("Attack", attack_scores)
    ]:

        print(f"\n{name} scores:")
        print("Mean:", float(np.mean(values)))
        print("Median:", float(np.median(values)))
        print("Minimum:", float(np.min(values)))
        print("Maximum:", float(np.max(values)))
        print("90th percentile:", float(np.percentile(values, 90)))
        print("99th percentile:", float(np.percentile(values, 99)))

    print(
        "\nAttack scores above normal median:",
        float(np.mean(attack_scores > np.median(normal_scores)))
    )

    print("\nV5 FINAL TEST EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
