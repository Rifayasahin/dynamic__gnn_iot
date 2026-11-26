
import os
import json
import numpy as np
import torch

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SNAPSHOT_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_normalized_snapshots_v3"
)

MAPPING_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_snapshots",
    "node_mapping.json"
)

SEQUENCE_LENGTH = 5
NUM_GLOBAL_NODES = 140
NUM_FEATURES = 29


def load_global_mapping():

    with open(MAPPING_PATH, "r") as file:
        mapping = json.load(file)

    if len(mapping) != NUM_GLOBAL_NODES:
        raise ValueError(
            f"Expected 140 nodes, found {len(mapping)}"
        )

    return mapping


def load_and_align_snapshots():

    mapping = load_global_mapping()

    files = sorted(
        f for f in os.listdir(SNAPSHOT_DIR)
        if f.startswith("snapshot_") and f.endswith(".npz")
    )

    if len(files) != 85:
        raise ValueError(
            f"Expected 85 snapshots, found {len(files)}"
        )

    snapshots = []

    for filename in files:

        path = os.path.join(SNAPSHOT_DIR, filename)

        with np.load(path) as data:

            local_edges = data["edge_index"]
            edge_attr = data["edge_attr"]
            edge_label = data["edge_label"]
            node_features = data["node_features"]
            global_ids = data["active_global_node_ids"]

            if node_features.shape[1] != NUM_FEATURES:
                raise ValueError(
                    f"Unexpected node feature count in {filename}"
                )

            if edge_attr.shape[1] != NUM_FEATURES:
                raise ValueError(
                    f"Unexpected edge feature count in {filename}"
                )

            if node_features.shape[0] != len(global_ids):
                raise ValueError(
                    f"Node ID and feature count mismatch in {filename}"
                )

            if len(global_ids) > 0:
                if (
                    global_ids.min() < 0
                    or global_ids.max() >= NUM_GLOBAL_NODES
                ):
                    raise ValueError(
                        f"Invalid global node ID in {filename}"
                    )

            if local_edges.size and (
                local_edges.min() < 0
                or local_edges.max() >= len(global_ids)
            ):
                raise ValueError(
                    f"Invalid local edge index in {filename}"
                )

            if local_edges.shape[0] != 2:
                raise ValueError(
                    f"Unexpected edge index shape in {filename}"
                )

            if edge_attr.shape[0] != edge_label.shape[0]:
                raise ValueError(
                    f"Edge feature and label count mismatch in {filename}"
                )

            # Align node features to all 140 global nodes.
            global_node_features = np.zeros(
                (NUM_GLOBAL_NODES, NUM_FEATURES),
                dtype=np.float32
            )

            global_node_features[global_ids] = node_features

            # Convert local edge indices to global node IDs.
            global_edge_index = global_ids[local_edges]

            snapshots.append({
                "node_features": torch.tensor(
                    global_node_features,
                    dtype=torch.float32
                ),

                "edge_index": torch.tensor(
                    global_edge_index,
                    dtype=torch.long
                ),

                "edge_attr": torch.tensor(
                    edge_attr,
                    dtype=torch.float32
                ),

                "edge_label": torch.tensor(
                    edge_label,
                    dtype=torch.long
                ),

                "active_global_node_ids": torch.tensor(
                    global_ids,
                    dtype=torch.long
                )
            })

    return snapshots


def build_temporal_sequences(snapshots):

    sequences = []

    for target_index in range(
        SEQUENCE_LENGTH - 1,
        len(snapshots)
    ):

        start_index = (
            target_index - SEQUENCE_LENGTH + 1
        )

        sequences.append({
            "history": snapshots[
                start_index:target_index + 1
            ],

            "target": snapshots[target_index],

            "target_snapshot_index": target_index
        })

    return sequences


def verify_temporal_data():

    snapshots = load_and_align_snapshots()

    sequences = build_temporal_sequences(snapshots)

    print("V3 GLOBAL NODE ALIGNMENT VERIFICATION")
    print("--------------------------------------")

    print("Total snapshots:", len(snapshots))
    print("Global nodes:", NUM_GLOBAL_NODES)
    print("Node features:", NUM_FEATURES)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Total sequences:", len(sequences))

    sample = snapshots[0]

    print("\nFirst snapshot:")

    print(
        "Node feature shape:",
        tuple(sample["node_features"].shape)
    )

    print(
        "Global edge index shape:",
        tuple(sample["edge_index"].shape)
    )

    print(
        "Edge feature shape:",
        tuple(sample["edge_attr"].shape)
    )

    print(
        "Edge label shape:",
        tuple(sample["edge_label"].shape)
    )

    print(
        "\nFirst sequence target index:",
        sequences[0]["target_snapshot_index"]
    )

    print(
        "Last sequence target index:",
        sequences[-1]["target_snapshot_index"]
    )

    for snapshot in snapshots:

        if snapshot["edge_index"].numel() > 0:

            assert snapshot["edge_index"].min() >= 0

            assert (
                snapshot["edge_index"].max()
                < NUM_GLOBAL_NODES
            )

    print("\nAll global edge indices are valid.")

    print("V3 temporal data loading successful!")


if __name__ == "__main__":
    verify_temporal_data()
