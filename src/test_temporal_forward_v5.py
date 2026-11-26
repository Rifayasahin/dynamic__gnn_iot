
import torch

from temporal_data_loader_v5 import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from temporal_gnn_model_v5 import DirectionalTemporalGNN


def main():

    print("V5 TEMPORAL GNN FORWARD TEST")
    print("----------------------------")

    # Device selection.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load graph snapshots.
    snapshots, num_global_nodes = (
        load_and_align_snapshots()
    )

    sequences = build_temporal_sequences(
        snapshots
    )

    # Use the first temporal sequence for testing.
    sequence = sequences[0]

    history = sequence["history"]
    target = sequence["target"]

    print("\nInput verification")
    print("------------------")
    print("History length:", len(history))
    print("Global nodes:", num_global_nodes)
    print(
        "Node feature shape:",
        history[-1]["node_features"].shape
    )
    print(
        "Edge feature shape:",
        target["edge_attr"].shape
    )
    print(
        "Edge index shape:",
        target["edge_index"].shape
    )
    print(
        "Target labels shape:",
        target["edge_label"].shape
    )

    # Move tensors to device.
    for snapshot in history:

        for key in [
            "node_features",
            "edge_index",
            "edge_attr",
            "edge_label"
        ]:

            snapshot[key] = snapshot[key].to(device)

    # Create model.
    model = DirectionalTemporalGNN(
        node_features=58,
        edge_features=29,
        hidden_dim=64,
        num_classes=2
    ).to(device)

    model.eval()

    print("\nRunning forward pass...")

    with torch.no_grad():

        logits = model(
            history=history,
            target=target
        )

    # Output verification.
    print("\nOUTPUT VERIFICATION")
    print("-------------------")

    print("Logits shape:", logits.shape)
    print("Expected shape:", (len(target["edge_label"]), 2))

    assert logits.shape == (
        len(target["edge_label"]),
        2
    )

    assert torch.isfinite(logits).all()

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    predictions = torch.argmax(
        probabilities,
        dim=1
    )

    print("Probability shape:", probabilities.shape)
    print("Prediction shape:", predictions.shape)

    print(
        "Predicted normal flows:",
        int((predictions == 0).sum())
    )

    print(
        "Predicted attack flows:",
        int((predictions == 1).sum())
    )

    print("\nV5 FORWARD TEST PASSED!")


if __name__ == "__main__":
    main()
