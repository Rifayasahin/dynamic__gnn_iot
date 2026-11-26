
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_DIR / "data" / "processed" / "log_snapshots"
)

OUTPUT_DIR = (
    PROJECT_DIR / "data" / "processed" / "log_normalized_snapshots"
)

SCALER_FILE = (
    PROJECT_DIR / "data" / "processed" / "log_feature_scaler.pkl"
)

TRAIN_END = 41

files = sorted(INPUT_DIR.glob("snapshot_*.npz"))

if len(files) != 85:
    raise ValueError(
        f"Expected 85 snapshots, found {len(files)}"
    )

print("Fitting scaler using training snapshots only...")

scaler = StandardScaler()

for file in files[:TRAIN_END]:

    with np.load(file) as data:
        scaler.partial_fit(data["edge_attr"])

print("Scaler fitted.")
print("Number of features:", scaler.n_features_in_)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

split_counts = {
    "TRAINING": (0, 41),
    "VALIDATION": (41, 52),
    "TESTING": (52, 85)
}

for split_name, (start, end) in split_counts.items():

    print(f"\nNormalizing {split_name} snapshots...")

    for file in files[start:end]:

        with np.load(file) as data:

            edge_attr = scaler.transform(
                data["edge_attr"]
            ).astype(np.float32)

            node_features = scaler.transform(
                data["node_features"]
            ).astype(np.float32)

            np.savez_compressed(
                OUTPUT_DIR / file.name,
                window=data["window"],
                edge_index=data["edge_index"],
                edge_attr=edge_attr,
                edge_label=data["edge_label"],
                node_features=node_features,
                active_global_node_ids=data[
                    "active_global_node_ids"
                ]
            )

        print("Processed:", file.name)

joblib.dump(scaler, SCALER_FILE)

print("\nLOG GRAPH NORMALIZATION COMPLETED")
print("--------------------------------")
print("Snapshots normalized:", len(files))
print("Scaler saved:", SCALER_FILE)
print("Output folder:", OUTPUT_DIR)
