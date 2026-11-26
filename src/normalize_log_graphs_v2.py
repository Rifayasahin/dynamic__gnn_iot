
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_DIR / "data" / "processed" / "log_snapshots"
)

OUTPUT_DIR = (
    PROJECT_DIR / "data" / "processed" /
    "log_normalized_snapshots_v2"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_INDICES = range(0, 41)

edge_training = []
node_training = []

print("Loading training snapshots...")

for index in TRAIN_INDICES:

    file = INPUT_DIR / f"snapshot_{index:03d}.npz"

    with np.load(file) as data:

        edge_training.append(data["edge_attr"])
        node_training.append(data["node_features"])

edge_training = np.concatenate(edge_training, axis=0)
node_training = np.concatenate(node_training, axis=0)

print("Training edge shape:", edge_training.shape)
print("Training node shape:", node_training.shape)

print("\nFitting separate scalers...")

edge_scaler = StandardScaler()
node_scaler = StandardScaler()

edge_scaler.fit(edge_training)
node_scaler.fit(node_training)

print("Edge scaler fitted.")
print("Node scaler fitted.")

# Save both scalers separately
joblib.dump(
    edge_scaler,
    PROJECT_DIR / "data" / "processed" /
    "log_edge_scaler_v2.pkl"
)

joblib.dump(
    node_scaler,
    PROJECT_DIR / "data" / "processed" /
    "log_node_scaler_v2.pkl"
)

print("\nTransforming all snapshots...")

for index in range(85):

    file = INPUT_DIR / f"snapshot_{index:03d}.npz"

    with np.load(file) as data:

        edge_attr = data["edge_attr"]
        node_features = data["node_features"]

        normalized_edges = edge_scaler.transform(
            edge_attr
        ).astype(np.float32)

        normalized_nodes = node_scaler.transform(
            node_features
        ).astype(np.float32)

        output_file = (
            OUTPUT_DIR / f"snapshot_{index:03d}.npz"
        )

        np.savez_compressed(
            output_file,
            edge_index=data["edge_index"],
            edge_attr=normalized_edges,
            node_features=normalized_nodes,
            edge_label=data["edge_label"],
            active_global_node_ids=data["active_global_node_ids"]
        )

    print(f"Normalized snapshot {index:03d}")

print("\nSEPARATE NORMALIZATION COMPLETED")
print("Total snapshots:", 85)
print("Output:", OUTPUT_DIR)
