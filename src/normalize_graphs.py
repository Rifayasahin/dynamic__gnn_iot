
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_DIR / "data" / "processed" / "prepared_snapshots"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "normalized_snapshots"

SCALER_FILE = PROJECT_DIR / "data" / "processed" / "feature_scaler.pkl"

# Chronological split
TRAIN_END = 41
VAL_END = 52

files = sorted(INPUT_DIR.glob("snapshot_*.npz"))

if len(files) != 85:
    raise ValueError(f"Expected 85 snapshots, found {len(files)}")

print("Fitting scaler using training snapshots only...")

scaler = StandardScaler()

# Fit using training edge features only
for file in files[:TRAIN_END]:
    with np.load(file) as data:
        scaler.partial_fit(data["edge_attr"])

print("Scaler fitted successfully.")

# Create output folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

split_counts = {
    "TRAINING": [0, TRAIN_END],
    "VALIDATION": [TRAIN_END, VAL_END],
    "TESTING": [VAL_END, len(files)]
}

print("\nNORMALIZING SNAPSHOTS")
print("=" * 45)

for split_name, (start, end) in split_counts.items():

    total_edges = 0
    total_attacks = 0

    for file in files[start:end]:

        with np.load(file) as data:

            edge_attr = scaler.transform(
                data["edge_attr"]
            ).astype(np.float32)

            # Use the same scaler for node features
            node_features = scaler.transform(
                data["node_features"]
            ).astype(np.float32)

            labels = data["edge_label"]

            total_edges += len(labels)
            total_attacks += int(labels.sum())

            np.savez_compressed(
                OUTPUT_DIR / file.name,
                window=data["window"],
                edge_index=data["edge_index"],
                edge_attr=edge_attr,
                edge_label=labels,
                node_features=node_features,
                active_global_node_ids=data["active_global_node_ids"]
            )

    print(f"\n{split_name}")
    print("Snapshots:", end - start)
    print("Edges:", total_edges)
    print("Attack edges:", total_attacks)
    print("Normal edges:", total_edges - total_attacks)

# Save fitted scaler
joblib.dump(scaler, SCALER_FILE)

print("\nFEATURE NORMALIZATION COMPLETED")
print("Normalized folder:", OUTPUT_DIR)
print("Saved scaler:", SCALER_FILE)
