
import json
import numpy as np
import torch
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

SNAPSHOT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "directional_normalized_snapshots_v5"
)

MAPPING_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "directional_log_snapshots_v5"
    / "node_mapping.json"
)

NUM_FEATURES = 58
NUM_EDGE_FEATURES = 29
SEQUENCE_LENGTH = 5


def load_global_mapping():

    with open(MAPPING_FILE, "r") as file:
        node_mapping = json.load(file)

    ids = sorted(node_mapping.values())

    if ids != list(range(len(ids))):
        raise ValueError(
            "Global node IDs must be contiguous from 0."
        )

    print("Global nodes loaded:", len(node_mapping))

    return node_mapping


def load_and_align_snapshots():

    node_mapping = load_global_mapping()
    num_global_nodes = len(node_mapping)

    snapshot_files = sorted(
        SNAPSHOT_DIR.glob("snapshot_*.npz")
    )

    if len(snapshot_files) != 85:
        raise ValueError(
            f"Expected 85 snapshots, found {len(snapshot_files)}"
        )

    snapshots = []

    print("\nLoading and aligning V5 snapshots...")

    for position, file in enumerate(snapshot_files):

        with np.load(file) as data:

            local_nodes = data["node_features"]
            local_edges = data["edge_index"]
            edge_attr = data["edge_attr"]
            edge_label = data["edge_label"]
            active_global_ids = data[
                "active_global_node_ids"
            ]

            if local_nodes.shape[1] != NUM_FEATURES:
                raise ValueError(
                    f"Incorrect node feature count in {file.name}"
                )

            if edge_attr.shape[1] != NUM_EDGE_FEATURES:
                raise ValueError(
                    f"Incorrect edge feature count in {file.name}"
                )

            if local_nodes.shape[0] != len(active_global_ids):
                raise ValueError(
                    f"Node alignment error in {file.name}"
                )

            if local_edges.shape[0] != 2:
                raise ValueError(
                    f"Invalid edge_index in {file.name}"
                )

            if local_edges.size:
                if (
                    local_edges.min() < 0
                    or local_edges.max() >= len(active_global_ids)
                ):
                    raise ValueError(
                        f"Invalid local node index in {file.name}"
                    )

            # Create a global node feature matrix.
            # Inactive nodes receive zero features.
            global_node_features = np.zeros(
                (num_global_nodes, NUM_FEATURES),
                dtype=np.float32
            )

            global_node_features[active_global_ids] = local_nodes

            # Convert local edge indices into global node IDs.
            global_edge_index = active_global_ids[
                local_edges
            ]

            snapshot = {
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
                    active_global_ids,
                    dtype=torch.long
                ),

                "window": str(data["window"].item())
            }

            snapshots.append(snapshot)

        print(
            f"Loaded snapshot {position + 1}/85"
        )

    print("\nSnapshot loading completed.")

    return snapshots, num_global_nodes


def build_temporal_sequences(
    snapshots,
    sequence_length=SEQUENCE_LENGTH
):

    sequences = []

    for target_index in range(
        sequence_length - 1,
        len(snapshots)
    ):

        history = snapshots[
            target_index - sequence_length + 1:
            target_index + 1
        ]

        sequence = {
            "history": history,
            "target": snapshots[target_index],
            "target_snapshot_index": target_index
        }

        sequences.append(sequence)

    print("\nTemporal sequences created:", len(sequences))

    return sequences


def verify_temporal_data(
    snapshots,
    sequences,
    num_global_nodes
):

    print("\nV5 TEMPORAL DATA VERIFICATION")
    print("--------------------------------")

    assert len(snapshots) == 85
    assert num_global_nodes == 140
    assert len(sequences) == 81

    total_edges = 0
    total_attacks = 0
    total_normal = 0

    for index, snapshot in enumerate(snapshots):

        nodes = snapshot["node_features"]
        edges = snapshot["edge_attr"]
        edge_index = snapshot["edge_index"]
        labels = snapshot["edge_label"]

        assert nodes.shape == (140, 58)
        assert edges.shape[1] == 29
        assert edge_index.shape == (2, len(labels))
        assert edges.shape[0] == len(labels)

        assert torch.isfinite(nodes).all()
        assert torch.isfinite(edges).all()

        if edge_index.numel() > 0:
            assert edge_index.min() >= 0
            assert edge_index.max() < num_global_nodes

        total_edges += len(labels)
        total_attacks += int((labels == 1).sum())
        total_normal += int((labels == 0).sum())

    assert total_edges == 1194464
    assert total_attacks == 87016
    assert total_normal == 1107448

    # Check the temporal sequence boundaries.
    assert sequences[0]["target_snapshot_index"] == 4
    assert sequences[-1]["target_snapshot_index"] == 84

    print("Snapshots:", len(snapshots))
    print("Global nodes:", num_global_nodes)
    print("Node features:", NUM_FEATURES)
    print("Edge features:", NUM_EDGE_FEATURES)
    print("Sequence length:", SEQUENCE_LENGTH)
    print("Temporal sequences:", len(sequences))
    print("Total edges:", total_edges)
    print("Normal flows:", total_normal)
    print("Attack flows:", total_attacks)

    print("\nAll temporal data checks passed!")


if __name__ == "__main__":

    snapshots, num_global_nodes = (
        load_and_align_snapshots()
    )

    sequences = build_temporal_sequences(
        snapshots
    )

    verify_temporal_data(
        snapshots,
        sequences,
        num_global_nodes
    )
