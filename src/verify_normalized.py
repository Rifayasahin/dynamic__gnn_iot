
import numpy as np
from pathlib import Path

folder = Path("data/processed/normalized_snapshots")
files = sorted(folder.glob("snapshot_*.npz"))

print("TOTAL NORMALIZED SNAPSHOTS:", len(files))

total_edges = 0
problems = 0

for file in files:
    with np.load(file) as data:

        edge_attr = data["edge_attr"]
        node_features = data["node_features"]

        total_edges += len(edge_attr)

        if not np.isfinite(edge_attr).all():
            print("Invalid edge features:", file.name)
            problems += 1

        if not np.isfinite(node_features).all():
            print("Invalid node features:", file.name)
            problems += 1

print("\nVERIFICATION RESULTS")
print("--------------------")
print("Total edges:", total_edges)
print("Problematic snapshots:", problems)

if problems == 0:
    print("SUCCESS: All normalized features are finite.")
else:
    print("WARNING: Please investigate invalid values.")
