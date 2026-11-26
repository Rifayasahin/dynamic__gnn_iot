
import torch

from temporal_gnn_model import TemporalGNN_GRU
from temporal_data_loader import (
    load_and_align_snapshots,
    build_temporal_sequences
)

print("TEMPORAL GNN + GRU FORWARD TEST")
print("--------------------------------")

# Load actual graph snapshots
snapshots = load_and_align_snapshots()
sequences = build_temporal_sequences(snapshots)

# Select the first temporal sequence
sample = sequences[0]

history = sample["history"]
target = sample["target"]

# Initialize model
model = TemporalGNN_GRU()

# Evaluation mode
model.eval()

# Perform forward pass
with torch.no_grad():
    predictions = model(history, target)

print("History snapshots:", len(history))
print("Target snapshot:", sample["target_snapshot_index"])

print("Prediction shape:", tuple(predictions.shape))
print("Expected shape:", tuple(target["edge_label"].shape))

print("Predicted classes:", predictions.argmax(dim=1).unique().tolist())

# Verify prediction dimensions
assert predictions.shape[0] == target["edge_label"].shape[0]
assert predictions.shape[1] == 2

print("\nSUCCESS: Temporal GNN + GRU forward pass completed!")
