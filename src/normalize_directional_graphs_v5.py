
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "directional_log_snapshots_v5"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "directional_normalized_snapshots_v5"
)

SCALER_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_END = 40

NODE_FEATURES = 58
EDGE_FEATURES = 29


def main():

    print("V5 DIRECTIONAL GRAPH NORMALIZATION")
    print("-----------------------------------")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_files = sorted(
        INPUT_DIR.glob("snapshot_*.npz")
    )

    if len(snapshot_files) != 85:
        raise ValueError(
            f"Expected 85 snapshots, found {len(snapshot_files)}"
        )

    node_scaler = StandardScaler()
    edge_scaler = StandardScaler()

    # ---------------------------------
    # STEP 1: Collect training features
    # ---------------------------------

    print("\nFitting scalers on training snapshots 0-40...")

    training_nodes = []
    training_edges = []

    for file in snapshot_files:

        index = int(file.stem.split("_")[1])

        if index > TRAIN_END:
            continue

        with np.load(file) as data:

            node_features = data["node_features"]
            edge_features = data["edge_attr"]

            if node_features.shape[1] != NODE_FEATURES:
                raise ValueError(
                    f"Snapshot {index}: expected 58 node features, "
                    f"found {node_features.shape[1]}"
                )

            if edge_features.shape[1] != EDGE_FEATURES:
                raise ValueError(
                    f"Snapshot {index}: expected 29 edge features, "
                    f"found {edge_features.shape[1]}"
                )

            training_nodes.append(node_features)
            training_edges.append(edge_features)

    training_nodes = np.vstack(training_nodes)
    training_edges = np.vstack(training_edges)

    print("Training node shape:", training_nodes.shape)
    print("Training edge shape:", training_edges.shape)

    # ---------------------------------
    # STEP 2: Fit scalers
    # ---------------------------------

    node_scaler.fit(training_nodes)
    edge_scaler.fit(training_edges)

    with open(
        SCALER_DIR / "directional_node_scaler_v5.pkl",
        "wb"
    ) as file:
        pickle.dump(node_scaler, file)

    with open(
        SCALER_DIR / "directional_edge_scaler_v5.pkl",
        "wb"
    ) as file:
        pickle.dump(edge_scaler, file)

    print("\nNode scaler fitted:", node_scaler.n_features_in_)
    print("Edge scaler fitted:", edge_scaler.n_features_in_)

    # ---------------------------------
    # STEP 3: Normalize all snapshots
    # ---------------------------------

    print("\nNormalizing all snapshots...")

    for position, file in enumerate(snapshot_files):

        with np.load(file) as data:

            node_features = data["node_features"]
            edge_features = data["edge_attr"]

            # Normalize combined 58-dimensional node features.
            normalized_nodes = node_scaler.transform(
                node_features
            ).astype(np.float32)

            # Normalize 29-dimensional edge features.
            normalized_edges = edge_scaler.transform(
                edge_features
            ).astype(np.float32)

            # Split normalized node features into two directions.
            outgoing_features = normalized_nodes[:, :29]
            incoming_features = normalized_nodes[:, 29:]

            np.savez_compressed(
                OUTPUT_DIR / file.name,

                window=data["window"],

                edge_index=data["edge_index"],

                edge_attr=normalized_edges,

                edge_label=data["edge_label"],

                node_features=normalized_nodes,

                outgoing_node_features=outgoing_features,

                incoming_node_features=incoming_features,

                active_global_node_ids=data[
                    "active_global_node_ids"
                ]
            )

        print(
            f"Normalized snapshot {position + 1}/85"
        )

    # ---------------------------------
    # STEP 4: Completion summary
    # ---------------------------------

    print("\nV5 NORMALIZATION COMPLETED")
    print("--------------------------")

    print("Total snapshots:", len(snapshot_files))
    print("Node features:", NODE_FEATURES)
    print("Edge features:", EDGE_FEATURES)

    print(
        "Node scaler: directional_node_scaler_v5.pkl"
    )

    print(
        "Edge scaler: directional_edge_scaler_v5.pkl"
    )

    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

