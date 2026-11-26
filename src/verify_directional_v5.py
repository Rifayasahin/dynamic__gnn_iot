
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

SNAPSHOT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "directional_normalized_snapshots_v5"
)

def main():

    print("V5 NORMALIZED DATA VERIFICATION")
    print("--------------------------------")

    files = sorted(SNAPSHOT_DIR.glob("snapshot_*.npz"))

    assert len(files) == 85, (
        f"Expected 85 snapshots, found {len(files)}"
    )

    total_edges = 0
    total_attacks = 0
    total_normal = 0

    for index, file in enumerate(files):

        with np.load(file) as data:

            nodes = data["node_features"]
            edges = data["edge_attr"]
            edge_index = data["edge_index"]
            labels = data["edge_label"]
            active_nodes = data["active_global_node_ids"]

            outgoing = data["outgoing_node_features"]
            incoming = data["incoming_node_features"]

            assert nodes.shape[1] == 58
            assert edges.shape[1] == 29
            assert outgoing.shape[1] == 29
            assert incoming.shape[1] == 29

            assert nodes.shape[0] == len(active_nodes)
            assert edge_index.shape == (2, len(labels))
            assert edges.shape[0] == len(labels)

            assert np.isfinite(nodes).all()
            assert np.isfinite(edges).all()

            assert np.allclose(
                nodes,
                np.concatenate([outgoing, incoming], axis=1)
            )

            assert labels.min() >= 0
            assert labels.max() <= 1

            total_edges += len(labels)
            total_attacks += int((labels == 1).sum())
            total_normal += int((labels == 0).sum())

        print(f"Snapshot {index + 1}/85: OK")

    print("\nVERIFICATION COMPLETED")
    print("----------------------")
    print("Snapshots:", len(files))
    print("Total edges:", total_edges)
    print("Normal flows:", total_normal)
    print("Attack flows:", total_attacks)

    assert total_edges == 1194464
    assert total_attacks == 87016
    assert total_normal == 1107448

    print("\nAll verification checks passed!")


if __name__ == "__main__":
    main()
