
import pandas as pd
import numpy as np
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed" / "cleaned_data.csv.gz"
)

OUTPUT_DIR = (
    PROJECT_DIR / "data" / "processed"
    / "directional_log_snapshots_v5"
)

# Keep the same 29 non-duplicate features used in V3/V4.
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
    "Sum",
    "SAppBytes", "DAppBytes", "TotAppByte",
    "SynAck",
    "SrcJitAct", "DstJitAct"
]


def main():

    print("DIRECTIONAL LOG GRAPH CONSTRUCTION V5")
    print("--------------------------------------")

    print("\nLoading cleaned dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("Dataset shape:", df.shape)

    required = [
        "Window", "SrcAddr", "DstAddr", "Target"
    ] + EDGE_FEATURES

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Prepare edge features.
    df[EDGE_FEATURES] = df[EDGE_FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df[EDGE_FEATURES] = (
        df[EDGE_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    raw_features = df[EDGE_FEATURES].to_numpy(
        dtype=np.float64
    )

    if np.any(raw_features < 0):
        raise ValueError(
            "Negative values found. Check features before log1p."
        )

    edge_features = np.log1p(
        raw_features
    ).astype(np.float32)

    # Create consistent global node IDs.
    all_addresses = pd.concat([
        df["SrcAddr"].astype(str),
        df["DstAddr"].astype(str)
    ]).unique()

     = {
        address: index
        for index, address in enumerate(all_addresses)
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_DIR / "node_mapping.json",
        "w"
    ) as file:

        json.dump(
            node_mapping,
            file,
            indent=2
        )

    node_feature_names = (
        [f"out_{name}" for name in EDGE_FEATURES]
        + [f"in_{name}" for name in EDGE_FEATURES]
    )

    with open(
        OUTPUT_DIR / "node_feature_names.json",
        "w"
    ) as file:

        json.dump(
            node_feature_names,
            file,
            indent=2
        )

    windows = sorted(df["Window"].unique())

    print("Unique global nodes:", len(node_mapping))
    print("Total snapshots:", len(windows))
    print("Edge features:", len(EDGE_FEATURES))
    print("Node features:", len(node_feature_names))

    summary = []

    for window_number, window in enumerate(windows):

        group_indices = np.flatnonzero(
            df["Window"].to_numpy() == window
        )

        group = df.iloc[group_indices]

        # Global source and destination IDs.
        source_global = (
            group["SrcAddr"]
            .astype(str)
            .map(node_mapping)
            .to_numpy(dtype=np.int64)
        )

        destination_global = (
            group["DstAddr"]
            node_mapping.astype(str)
            .map(node_mapping)
            .to_numpy(dtype=np.int64)
        )

        # Directed edges: source -> destination.
        active_nodes = np.unique(
            np.concatenate([
                source_global,
                destination_global
            ])
        )

        # Convert global IDs to local snapshot IDs.
        source_local = np.searchsorted(
            active_nodes,
            source_global
        )

        destination_local = np.searchsorted(
            active_nodes,
            destination_global
        )

        edge_index = np.vstack([
            source_local,
            destination_local
        ]).astype(np.int64)

        edge_attr = edge_features[group_indices]

        edge_label = group["Target"].to_numpy(
            dtype=np.int64
        )

        # Separate outgoing and incoming aggregation.
        number_of_nodes = len(active_nodes)
        number_of_features = len(EDGE_FEATURES)

        outgoing_sum = np.zeros(
            (number_of_nodes, number_of_features),
            dtype=np.float32
        )

        incoming_sum = np.zeros(
            (number_of_nodes, number_of_features),
            dtype=np.float32
        )

        outgoing_count = np.bincount(
            source_local,
            minlength=number_of_nodes
        )

        incoming_count = np.bincount(
            destination_local,
            minlength=number_of_nodes
        )

        # Source node receives outgoing flow features.
        np.add.at(
            outgoing_sum,
            source_local,
            edge_attr
        )

        # Destination node receives incoming flow features.
        np.add.at(
            incoming_sum,
            destination_local,
            edge_attr
        )

        # Calculate separate means.
        outgoing_mean = (
            outgoing_sum
            / np.maximum(outgoing_count[:, None], 1)
        )

        incoming_mean = (
            incoming_sum
            / np.maximum(incoming_count[:, None], 1)
        )

        # Final node representation: 29 outgoing + 29 incoming.
        node_features = np.concatenate(
            [
                outgoing_mean,
                incoming_mean
            ],
            axis=1
        ).astype(np.float32)

        output_file = (
            OUTPUT_DIR
            / f"snapshot_{window_number:03d}.npz"
        )

        np.savez_compressed(
            output_file,
            window=str(window),
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_label=edge_label,
            node_features=node_features,
            outgoing_node_features=outgoing_mean,
            incoming_node_features=incoming_mean,
            active_global_node_ids=active_nodes
        )

        normal_count = int(
            (edge_label == 0).sum()
        )

        attack_count = int(
            (edge_label == 1).sum()
        )

        summary.append({
            "snapshot": window_number,
            "window": str(window),
            "nodes": number_of_nodes,
            "edges": len(edge_label),
            "normal_edges": normal_count,
            "attack_edges": attack_count
        })

        print(
            f"Snapshot {window_number + 1}/{len(windows)} | "
            f"Nodes: {number_of_nodes} | "
            f"Edges: {len(edge_label)} | "
            f"Attacks: {attack_count}"
        )

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "snapshot_summary.csv",
        index=False
    )

    print("\nDIRECTIONAL GRAPH CONSTRUCTION COMPLETED")
    print("----------------------------------------")
    print("Snapshots:", len(summary_df))
    print("Total edges:", summary_df["edges"].sum())
    print("Total attacks:", summary_df["attack_edges"].sum())
    print("Total normal:", summary_df["normal_edges"].sum())
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
