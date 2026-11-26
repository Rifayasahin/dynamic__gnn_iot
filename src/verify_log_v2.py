
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_DIR / "data" / "processed" /
    "log_normalized_snapshots_v2"
)

SPLITS = {
    "TRAINING": range(0, 41),
    "VALIDATION": range(41, 52),
    "TESTING": range(52, 85)
}

for split_name, indices in SPLITS.items():

    edges = []
    nodes = []

    for index in indices:

        file = DATA_DIR / f"snapshot_{index:03d}.npz"

        with np.load(file) as data:
            edges.append(data["edge_attr"])
            nodes.append(data["node_features"])

    edge_values = np.concatenate(edges, axis=0)
    node_values = np.concatenate(nodes, axis=0)

    print("\n", split_name)
    print("=" * 60)

    for name, values in [
        ("EDGE FEATURES", edge_values),
        ("NODE FEATURES", node_values)
    ]:

        print("\n", name)
        print("Shape:", values.shape)
        print("Minimum:", np.min(values))
        print("Maximum:", np.max(values))
        print("Mean:", np.mean(values))
        print("Std:", np.std(values))
        print("Above +10:", np.sum(values > 10))
        print("Below -10:", np.sum(values < -10))
        print("NaN:", np.isnan(values).sum())
        print("Infinite:", np.isinf(values).sum())

print("\nV2 NORMALIZATION VERIFICATION COMPLETED")
