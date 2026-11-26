
import numpy as np
import torch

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


def main():

    print("V5 VALIDATION DIAGNOSTICS")
    print("=========================")

    device = torch.device("cpu")

    # Load data.
    snapshots, num_global_nodes = load_and_align_snapshots()

    sequences = build_temporal_sequences(
        snapshots,
        sequence_length=5
    )

    val_sequences = [
        s for s in sequences
        if 40 < s["target_snapshot_index"] <= 51
    ]

    # Load best checkpoint.
    checkpoint = torch.load(
        "models/best_temporal_gnn_gru_v5.pt",
        map_location=device,
        weights_only=True
    )

    model = DirectionalTemporalGNN(
        node_features=58,
        edge_features=29,
        hidden_dim=64,
        num_classes=2
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\nCheckpoint epoch:", checkpoint["epoch"])
    print("Checkpoint validation PR-AUC:",
          checkpoint["best_val_pr_auc"])

    all_labels = []
    all_scores = []
    snapshot_results = []

    # Generate validation scores.
    with torch.no_grad():

        for sequence in val_sequences:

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

            logits = model(history, target)

            scores = torch.softmax(
                logits,
                dim=1
            )[:, 1].cpu().numpy()

            labels = target["edge_label"].cpu().numpy()

            snapshot_index = sequence["target_snapshot_index"]

            all_labels.append(labels)
            all_scores.append(scores)

            snapshot_results.append(
                (snapshot_index, labels, scores)
            )

    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)

    normal_scores = scores[labels == 0]
    attack_scores = scores[labels == 1]

    print("\nOVERALL VALIDATION")
    print("------------------")
    print("Total flows:", len(labels))
    print("Normal flows:", len(normal_scores))
    print("Attack flows:", len(attack_scores))
    print("Attack prevalence:", round(labels.mean(), 6))

    print("PR-AUC:", average_precision_score(labels, scores))
    print("ROC-AUC:", roc_auc_score(labels, scores))

    print("\nSCORE DISTRIBUTION")
    print("------------------")

    for name, values in [
        ("Normal", normal_scores),
        ("Attack", attack_scores)
    ]:

        print(f"\n{name} scores:")
        print("Mean:", np.mean(values))
        print("Median:", np.median(values))
        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))
        print("90th percentile:", np.percentile(values, 90))
        print("99th percentile:", np.percentile(values, 99))

    print(
        "\nAttack scores above normal median:",
        np.mean(attack_scores > np.median(normal_scores))
    )

    # Standard threshold.
    predictions = (scores >= 0.5).astype(int)

    print("\nTHRESHOLD = 0.5")
    print("--------------")
    print("Precision:", precision_score(
        labels, predictions, zero_division=0
    ))
    print("Recall:", recall_score(
        labels, predictions, zero_division=0
    ))
    print("F1:", f1_score(
        labels, predictions, zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(labels, predictions))

    # Diagnostic threshold search on validation only.
    # This is for analysis, not final test evaluation.
    thresholds = np.unique(
        np.quantile(scores, np.linspace(0, 1, 1001))
    )

    best_f1 = -1
    best_threshold = None
    best_precision = 0
    best_recall = 0

    for threshold in thresholds:

        predictions = (scores >= threshold).astype(int)

        precision = precision_score(
            labels, predictions, zero_division=0
        )

        recall = recall_score(
            labels, predictions, zero_division=0
        )

        f1 = f1_score(
            labels, predictions, zero_division=0
        )

        if f1 > best_f1:

            best_f1 = f1
            best_threshold = threshold
            best_precision = precision
            best_recall = recall

    print("\nVALIDATION-ONLY DIAGNOSTIC THRESHOLD")
    print("------------------------------------")
    print("Threshold:", best_threshold)
    print("Precision:", best_precision)
    print("Recall:", best_recall)
    print("F1:", best_f1)

    predictions = (scores >= best_threshold).astype(int)

    print("Confusion matrix:")
    print(confusion_matrix(labels, predictions))

    # Per-snapshot results.
    print("\nPER-SNAPSHOT VALIDATION RESULTS")
    print("--------------------------------")

    for snapshot_index, snapshot_labels, snapshot_scores in snapshot_results:

        attack_count = int(snapshot_labels.sum())

        if attack_count == 0:

            print(
                f"Snapshot {snapshot_index}: "
                "No attacks"
            )

            continue

        pr_auc = average_precision_score(
            snapshot_labels,
            snapshot_scores
        )

        roc_auc = roc_auc_score(
            snapshot_labels,
            snapshot_scores
        )

        print(
            f"Snapshot {snapshot_index}: "
            f"Attacks={attack_count}, "
            f"PR-AUC={pr_auc:.6f}, "
            f"ROC-AUC={roc_auc:.6f}"
        )

    print("\nV5 VALIDATION DIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    main()
