
import torch

from temporal_data_loader_v2 import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from temporal_gnn_model_v2 import TemporalGNN_GRU_V2


print("Loading V2 temporal graph data...")

snapshots = load_and_align_snapshots()

sequences = build_temporal_sequences(snapshots)

print("Snapshots loaded:", len(snapshots))
print("Sequences created:", len(sequences))


print("\nInitializing V2 Temporal GNN + GRU model...")

model = TemporalGNN_GRU_V2(
    node_features=32,
    edge_features=32,
    gnn_hidden=64,
    gru_hidden=64,
    num_classes=2
)

model.eval()


print("\nTesting forward pass...")

sample = sequences[0]

history = sample["history"]
target = sample["target"]

with torch.no_grad():

    predictions = model(history, target)

labels = target["edge_label"]

print("\nFORWARD PASS RESULTS")
print("=" * 50)

print("History snapshots:", len(history))
print("Target snapshot:", sample["target_snapshot_index"])

print("Node feature shape:",
      tuple(target["node_features"].shape))

print("Edge index shape:",
      tuple(target["edge_index"].shape))

print("Edge feature shape:",
      tuple(target["edge_attr"].shape))

print("Prediction shape:",
      tuple(predictions.shape))

print("Label shape:",
      tuple(labels.shape))

print("Predictions are finite:",
      torch.isfinite(predictions).all().item())

assert predictions.shape == (len(labels), 2)

assert torch.isfinite(predictions).all()

print("\nV2 MODEL FORWARD PASS SUCCESSFUL!")
