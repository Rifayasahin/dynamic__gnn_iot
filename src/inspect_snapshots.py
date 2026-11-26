
import numpy as np
from pathlib import Path

snapshot_folder = Path("data/processed/graph_snapshots")
files = sorted(snapshot_folder.glob("snapshot_*.npz"))

print("Total snapshots:", len(files))

data = np.load(files[0])

print("\nInspecting:", files[0].name)

for key in data.files:
    array = data[key]
    print(f"{key}: shape={array.shape}, dtype={array.dtype}")

print("\nFirst 10 edge labels:")
print(data["edge_label"][:10])

print("\nFirst 5 edge connections:")
print(data["edge_index"][:, :5])

print("\nFirst 5 edge feature rows:")
print(data["edge_attr"][:5])

