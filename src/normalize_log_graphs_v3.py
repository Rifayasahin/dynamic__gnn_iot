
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
    "log_normalized_snapshots_v3"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_INDICES = range(0, 41)

# Original feature order (32 features).
FEATURE_NAMES = [
    "Mean",
    "SrcPkts", "DstPkts", "TotPkts",
    "SrcBytes", "DstBytes", "TotBytes",
    "SrcLoad", "DstLoad", "Load",
    "SrcRate", "DstRate", "Rate",
    "SrcLoss", "DstLoss", "Loss",
    "SrcJitter", "DstJitter",
    "SIntPkt", "DIntPkt",
    "Dur", "TcpRtt",
    "Sum", "Min", "Max",
    "SAppBytes", "DAppBytes", "TotAppByte",
    "SynAck", "RunTime",
    "SrcJitAct", "DstJitAct"
]

# Remove exact duplicate columns.
REMOVE_FEATURES = [
    "Min",
    "Max",
    "RunTime"
]

KEEP_INDICES = [
    index
    for index, name in enumerate(FEATURE_NAMES)
    if name not in REMOVE_FEATURES
]

V3_FEATURE_NAMES = [
    FEATURE_NAMES[index]
    for index in KEEP_INDICES
]

NUM_FEATURES = len(V3_FEATURE_NAMES)

print("V3 FEATURE REDUCTION")
print("--------------------")

print("Original features:", len(FEATURE_NAMES))
print("Removed features:", REMOVE_FEATURES)
print("Remaining features:", NUM_FEATURES)

print("\nV3 feature order:")

for index, name in enumerate(V3_FEATURE_NAMES):
    print(index, name)


# Load training snapshots and reduce both representations.
edge_training = []
node_training = []

print("\nLoading training snapshots...")

for index in TRAIN_INDICES:

    file = INPUT_DIR / f"snapshot_{index:03d}.npz"

    with np.load(file) as data:

        edge_attr = data["edge_attr"]
        node_features = data["node_features"]

        if edge_attr.shape[1] != 32:
            raise ValueError(
                f"Unexpected edge features in snapshot {index}"
            )

        if node_features.shape[1] != 32:
            raise ValueError(
                f"Unexpected node features in snapshot {index}"
            )

        edge_training.append(
            edge_attr[:, KEEP_INDICES]
        )

        node_training.append(
            node_features[:, KEEP_INDICES]
        )


edge_training = np.concatenate(edge_training, axis=0)
node_training = np.concatenate(node_training, axis=0)

print("Training edge shape:", edge_training.shape)
print("Training node shape:", node_training.shape)

# Fit separate scalers using training data only.
print("\nFitting V3 scalers...")

edge_scaler = StandardScaler()
node_scaler = StandardScaler()

edge_scaler.fit(edge_training)
node_scaler.fit(node_training)

joblib.dump(
    edge_scaler,
    PROJECT_DIR / "data" / "processed" /
    "log_edge_scaler_v3.pkl"
)

joblib.dump(
    node_scaler,
    PROJECT_DIR / "data" / "processed" /
    "log_node_scaler_v3.pkl"
)

# Save feature metadata.
joblib.dump(
    V3_FEATURE_NAMES,
    PROJECT_DIR / "data" / "processed" /
    "log_feature_names_v3.pkl"
)

print("V3 scalers saved.")

# Normalize all 85 snapshots using training-fitted scalers.
print("\nTransforming all snapshots...")

for index in range(85):

    file = INPUT_DIR / f"snapshot_{index:03d}.npz"

    with np.load(file) as data:

        reduced_edges = data["edge_attr"][:, KEEP_INDICES]
        reduced_nodes = data["node_features"][:, KEEP_INDICES]

        normalized_edges = edge_scaler.transform(
            reduced_edges
        ).astype(np.float32)

        normalized_nodes = node_scaler.transform(
            reduced_nodes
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


print("\nV3 NORMALIZATION COMPLETED")
print("Features:", NUM_FEATURES)
print("Snapshots:", 85)
print("Output:", OUTPUT_DIR)
