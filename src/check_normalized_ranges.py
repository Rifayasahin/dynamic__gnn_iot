
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_DIR / "data" / "processed" / "normalized_snapshots"
)

splits = {
    "TRAINING": range(0, 41),
    "VALIDATION": range(41, 52),
    "TESTING": range(52, 85)
}

print("NORMALIZED FEATURE RANGE ANALYSIS")
print("=" * 65)

for split_name, indices in splits.items():

    edge_values = []

    for index in indices:

        file = DATA_DIR / f"snapshot_{index:03d}.npz"

        with np.load(file) as data:
            edge_values.append(data["edge_attr"])

    features = np.concatenate(edge_values, axis=0)

    print(f"\n{split_name}")
    print("-" * 45)

    print("Shape:", features.shape)
    print("Minimum:", np.min(features))
    print("Maximum:", np.max(features))
    print("Mean:", np.mean(features))
    print("Standard deviation:", np.std(features))

    print(
        "Values above +10:",
        np.sum(features > 10)
    )

    print(
        "Values below -10:",
        np.sum(features < -10)
    )

    print("NaN values:", np.isnan(features).sum())
    print("Infinite values:", np.isinf(features).sum())

print("\nRange analysis completed.")
