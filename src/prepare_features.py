
import numpy as np
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_DIR / "data" / "processed" / "graph_snapshots"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "prepared_snapshots"

# Edge feature names in the same order as build_graphs.py
EDGE_FEATURES = [
    "Mean",
    "SrcPkts", "DstPkts", "TotPkts",
    "SrcBytes", "DstBytes", "TotBytes",
    "SrcLoad", "DstLoad", "Load",
    "SrcRate", "DstRate", "Rate",
    "SrcLoss", "DstLoss", "Loss",
    "SrcJitter", "DstJitter",
    "SIntPkt", "DIntPkt",
    "Dur", "TcpRtt", "IdleTime",
    "Sum", "Min", "Max",
    "SAppBytes", "DAppBytes", "TotAppByte",
    "SynAck", "RunTime",
    "SrcJitAct", "DstJitAct"
]

# Exclude suspicious timestamp-like feature
EXCLUDED_FEATURES = ["IdleTime"]

# Identify feature indices to retain
KEEP_INDICES = [
    i for i, feature in enumerate(EDGE_FEATURES)
    if feature not in EXCLUDED_FEATURES
]

REMAINING_FEATURES = [
    EDGE_FEATURES[i] for i in KEEP_INDICES
]


def main():

    print("Preparing temporal graph features...")

    files = sorted(INPUT_DIR.glob("snapshot_*.npz"))

    if len(files) != 85:
        raise ValueError(
            f"Expected 85 snapshots, found {len(files)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_edges = 0
    total_attacks = 0

    for file in files:

        data = np.load(file)

        edge_attr = data["edge_attr"]
        node_features = data["node_features"]

        # Verify feature dimensions
        if edge_attr.shape[1] != len(EDGE_FEATURES):
            raise ValueError(
                f"Feature mismatch in {file.name}: "
                f"expected {len(EDGE_FEATURES)}, "
                f"found {edge_attr.shape[1]}"
            )

        if node_features.shape[1] != len(EDGE_FEATURES):
            raise ValueError(
                f"Node feature mismatch in {file.name}"
            )

        # Remove excluded feature
        edge_attr = edge_attr[:, KEEP_INDICES]
        node_features = node_features[:, KEEP_INDICES]

        # Replace invalid numerical values safely
        edge_attr = np.nan_to_num(
            edge_attr, nan=0.0, posinf=0.0, neginf=0.0
        )

        node_features = np.nan_to_num(
            node_features, nan=0.0, posinf=0.0, neginf=0.0
        )

        edge_labels = data["edge_label"]

        total_edges += len(edge_labels)
        total_attacks += int(edge_labels.sum())

        # Preserve all other snapshot information
        output_data = {
            "window": data["window"],
            "edge_index": data["edge_index"],
            "edge_attr": edge_attr.astype(np.float32),
            "edge_label": edge_labels,
            "node_features": node_features.astype(np.float32),
            "active_global_node_ids": data["active_global_node_ids"]
        }

        output_file = OUTPUT_DIR / file.name
        np.savez_compressed(output_file, **output_data)

        data.close()

    print("\nFEATURE PREPARATION COMPLETED")
    print("--------------------------------")
    print("Snapshots processed:", len(files))
    print("Original edge features:", len(EDGE_FEATURES))
    print("Excluded features:", EXCLUDED_FEATURES)
    print("Remaining edge features:", len(REMAINING_FEATURES))
    print("Total edges:", total_edges)
    print("Total attack edges:", total_attacks)
    print("Total normal edges:", total_edges - total_attacks)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
