
import torch

from temporal_gnn_model_v4 import TemporalGNN_GRU_V4

from temporal_data_loader_v3 import (
    load_and_align_snapshots,
    build_temporal_sequences
)


# CPU execution
device = torch.device("cpu")

print("TEMPORAL GNN + GRU V4 FORWARD TEST")
print("----------------------------------")


# Load V3-normalized snapshots
snapshots = load_and_align_snapshots()

sequences = build_temporal_sequences(snapshots)

print("Total snapshots:", len(snapshots))
print("Total sequences:", len(sequences))


# Select the first temporal sequence
item = sequences[0]

history = item["history"]
target = item["target"]

print("\nINPUT INFORMATION")
print("-----------------")
print("History length:", len(history))
print("Node feature shape:", history[-1]["node_features"].shape)
print("Edge feature shape:", history[-1]["edge_attr"].shape)
print("Target edge index shape:", target["edge_index"].shape)
print("Target edge feature shape:", target["edge_attr"].shape)
print("Target label shape:", target["edge_label"].shape)


# Create V4 model
model = TemporalGNN_GRU_V4(
    node_features=29,
    edge_features=29,
    gnn_hidden=64,
    gru_hidden=64,
    num_classes=2
).to(device)

model.eval()


# Forward pass
with torch.no_grad():

    logits = model(
        history,
        target
    )


# Verify output
labels = target["edge_label"]

print("\nOUTPUT INFORMATION")
print("------------------")
print("Prediction shape:", logits.shape)
print("Label shape:", labels.shape)
print("Predictions finite:", torch.isfinite(logits).all().item())
print("Labels valid:", torch.all((labels == 0) | (labels == 1)).item())


# Assertions
assert logits.shape == (len(labels), 2), (
    "Prediction and label dimensions do not match."
)

assert torch.isfinite(logits).all(), (
    "Model produced NaN or infinite predictions."
)

assert torch.all((labels == 0) | (labels == 1)), (
    "Unexpected label values."
)

print("\nV4 FORWARD PASS SUCCESSFUL")
