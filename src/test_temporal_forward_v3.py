
import torch

from temporal_data_loader_v3 import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from temporal_gnn_model_v3 import TemporalGNN_GRU_V3


def main():

    print("Loading V3 snapshots...")

    snapshots = load_and_align_snapshots()

    sequences = build_temporal_sequences(snapshots)

    print("Snapshots loaded:", len(snapshots))
    print("Sequences created:", len(sequences))

    sample = sequences[0]

    history = sample["history"]
    target = sample["target"]

    print("History snapshots:", len(history))
    print("Target snapshot:", sample["target_snapshot_index"])

    print(
        "Node feature shape:",
        tuple(target["node_features"].shape)
    )

    print(
        "Edge index shape:",
        tuple(target["edge_index"].shape)
    )

    print(
        "Edge feature shape:",
        tuple(target["edge_attr"].shape)
    )

    model = TemporalGNN_GRU_V3()

    model.eval()

    with torch.no_grad():

        predictions = model(
            history,
            target
        )

    print(
        "Prediction shape:",
        tuple(predictions.shape)
    )

    print(
        "Label shape:",
        tuple(target["edge_label"].shape)
    )

    print(
        "Predictions are finite:",
        torch.isfinite(predictions).all().item()
    )

    assert predictions.shape == (
        target["edge_label"].shape[0],
        2
    )

    assert torch.isfinite(predictions).all()

    print("\nV3 MODEL FORWARD PASS SUCCESSFUL!")


if __name__ == "__main__":
    main()
