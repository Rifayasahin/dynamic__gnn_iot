
import torch

from temporal_gnn_model import TemporalGNN_GRU

model = TemporalGNN_GRU()

print("TEMPORAL GNN + GRU MODEL")
print("------------------------")

print(model)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nTotal trainable parameters:", total_parameters)

print("\nModel initialization successful!")
