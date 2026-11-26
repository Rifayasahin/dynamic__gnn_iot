
import os
import pickle
import numpy as np
import pandas as pd

from temporal_data_loader_v3 import load_and_align_snapshots


PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEATURE_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_feature_names_v3.pkl"
)

with open(FEATURE_PATH, "rb") as f:
    feature_names = pickle.load(f)

snapshots = load_and_align_snapshots()

important_features = [
    "SrcLoss",
    "Loss",
    "SrcRate",
    "SrcLoad",
    "Load",
    "SAppBytes"
]

feature_indices = {
    name: feature_names.index(name)
    for name in important_features
}


def collect_group(start, end, label):

    feature_parts = []

    for i in range(start, end + 1):

        snapshot = snapshots[i]

        labels = snapshot["edge_label"].numpy()
        features = snapshot["edge_attr"].numpy()

        mask = labels == label

        feature_parts.append(features[mask])

    return np.concatenate(feature_parts, axis=0)


groups = {
    "Train Normal": collect_group(4, 40, 0),
    "Train Attack": collect_group(4, 40, 1),
    "Validation Normal": collect_group(41, 51, 0),
    "Validation Attack": collect_group(41, 51, 1)
}


print("IMPORTANT FEATURE DISTRIBUTION ANALYSIS")
print("---------------------------------------")

rows = []

for feature, index in feature_indices.items():

    print(f"\nFEATURE: {feature}")
    print("-" * 55)

    for group_name, data in groups.items():

        values = data[:, index]

        q25, median, q75 = np.percentile(
            values,
            [25, 50, 75]
        )

        print(
            f"{group_name:<20} "
            f"Mean={np.mean(values):.5f} "
            f"Median={median:.5f} "
            f"P25={q25:.5f} "
            f"P75={q75:.5f}"
        )

        rows.append({
            "Feature": feature,
            "Group": group_name,
            "Mean": np.mean(values),
            "Median": median,
            "P25": q25,
            "P75": q75
        })


output_path = os.path.join(
    PROJECT_DIR,
    "models",
    "important_feature_distributions_v3.csv"
)

pd.DataFrame(rows).to_csv(
    output_path,
    index=False
)

print("\nResults saved to:")
print(output_path)

print("\nDISTRIBUTION ANALYSIS COMPLETED")
