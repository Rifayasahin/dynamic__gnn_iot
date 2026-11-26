
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_DIR / "data" / "processed" /
    "log_normalized_snapshots"
)

SPLITS = {
    "TRAINING": range(0, 41),
    "VALIDATION": range(41, 52),
    "TESTING": range(52, 85)
}

for split_name, indices in SPLITS.items():

    arrays = []

    for index in indices:

        file = DATA_DIR / f"snapshot_{index:03d}.npz"

        with np.load(file) as data:
            arrays.append(data["edge_attr"])

    values = np.concatenate(arrays, axis=0)

    print("\n", split_name)
    print("=" * 65)

    print("Shape:", values.shape)
    print("Minimum:", np.min(values))
    print("Maximum:", np.max(values))
    print("Mean:", np.mean(values))
    print("Standard deviation:", np.std(values))
    print("Values above +10:", np.sum(values > 10))
    print("Values below -10:", np.sum(values < -10))
    print("NaN:", np.isnan(values).sum())
    print("Infinite:", np.isinf(values).sum())

print("\nLog normalization verification completed.")
