
import pandas as pd
import numpy as np
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed" / "cleaned_data.csv.gz"
)

OUTPUT_DIR = (
    PROJECT_DIR / "data" / "processed" / "log_snapshots"
)

EDGE_FEATURES = [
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


def main():

    print("Loading cleaned dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("Dataset loaded:", df.shape)

    required = [
        "Window", "SrcAddr", "DstAddr", "Target"
    ] + EDGE_FEATURES

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df[EDGE_FEATURES] = df[EDGE_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    df[EDGE_FEATURES] = (
        df[EDGE_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    # All selected features were verified as non-negative.
    # Apply log1p to individual flow features.
    transformed_features = np.log1p(
        df[EDGE_FEATURES].to_numpy(dtype=np.float64)
    ).astype(np.float32)

    # Create consistent global node IDs.
    all_addresses = pd.concat([
        df["SrcAddr"].astype(str),
        df["DstAddr"].astype(str)
    ]).unique()

    node_mapping = {
        address: index
        for index, address in enumerate(all_addresses)
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_DIR / "node_mapping.json", "w") as file:
        json.dump(node_mapping, file, indent=2)

    windows = sorted(df["Window"].unique())

    print("Total unique nodes:", len(node_mapping))
    print("Total snapshots:", len(windows))

    summary = []

    for window_number, window in enumerate(windows):

        group_indices = np.flatnonzero(
            df["Window"].to_numpy() == window
        )

        group = df.iloc[group_indices]

        source_ids = (
            group["SrcAddr"].astype(str).map(node_mapping)
        )

        destination_ids = (
            group["DstAddr"].astype(str).map(node_mapping)
        )

        edge_index = np.vstack([
            source_ids.to_numpy(),
            destination_ids.to_numpy()
        ]).astype(np.int64)

        # Transformed edge features.
        edge_attr = transformed_features[group_indices]

        edge_label = group["Target"].to_numpy(
            dtype=np.int64
        )

        active_nodes = np.unique(edge_index)

        global_to_local = {
            int(global_id): local_id
            for local_id, global_id in enumerate(active_nodes)
        }

        local_edge_index = np.vectorize(
            global_to_local.get
        )(edge_index).astype(np.int64)

        # Aggregate transformed flow features into nodes.
        node_features = np.zeros(
            (len(active_nodes), len(EDGE_FEATURES)),
            dtype=np.float32
        )

        node_counts = np.zeros(
            len(active_nodes),
            dtype=np.int64
        )

        for edge_position in range(edge_index.shape[1]):

            source = local_edge_index[0, edge_position]
            destination = local_edge_index[1, edge_position]

            features = edge_attr[edge_position]

            node_features[source] += features
            node_features[destination] += features

            node_counts[source] += 1
            node_counts[destination] += 1

        node_features /= np.maximum(
            node_counts[:, None], 1
        )

        output_file = (
            OUTPUT_DIR / f"snapshot_{window_number:03d}.npz"
        )

        np.savez_compressed(
            output_file,
            window=str(window),
            edge_index=local_edge_index,
            edge_attr=edge_attr,
            edge_label=edge_label,
            node_features=node_features,
            active_global_node_ids=active_nodes
        )

        normal_count = int((edge_label == 0).sum())
        attack_count = int((edge_label == 1).sum())

        summary.append({
            "snapshot": window_number,
            "window": str(window),
            "nodes": len(active_nodes),
            "edges": len(edge_label),
            "normal_edges": normal_count,
            "attack_edges": attack_count
        })

        print(
            f"Snapshot {window_number + 1}/{len(windows)} | "
            f"Nodes: {len(active_nodes)} | "
            f"Edges: {len(edge_label)} | "
            f"Attacks: {attack_count}"
        )

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "snapshot_summary.csv",
        index=False
    )

    print("\nLOG GRAPH CONSTRUCTION COMPLETED")
    print("--------------------------------")
    print("Snapshots created:", len(summary_df))
    print("Total edges:", summary_df["edges"].sum())
    print("Total attack edges:", summary_df["attack_edges"].sum())
    print("Total normal edges:", summary_df["normal_edges"].sum())
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
