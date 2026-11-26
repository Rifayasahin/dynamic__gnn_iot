
import os
import pickle
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from temporal_data_loader_v3 import load_and_align_snapshots

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(
    os.path.join(
        ROOT,
        "data",
        "processed",
        "log_feature_names_v3.pkl"
    ),
    "rb"
) as f:
    all_features = pickle.load(f)

removed = [
    "SrcLoss", "Loss", "SrcRate",
    "SrcLoad", "Load", "SAppBytes"
]

features = [f for f in all_features if f not in removed]
indices = [all_features.index(f) for f in features]

snapshots = load_and_align_snapshots()

periods = [
    ("Period_1", 4, 12),
    ("Period_2", 13, 21),
    ("Period_3", 22, 30),
    ("Period_4", 31, 40)
]

results = []

print("\nATTACK COUNTS PER PERIOD")
print("------------------------")

for name, start, end in periods:

    labels = np.concatenate([
        snapshots[i]["edge_label"].numpy()
        for i in range(start, end + 1)
    ])

    print(
        f"{name} ({start}-{end}): "
        f"Normal={np.sum(labels == 0)}, "
        f"Attack={np.sum(labels == 1)}"
    )

for feature_index, feature in enumerate(features):

    auc_values = []
    directions = []

    for name, start, end in periods:

        normal_parts = []
        attack_parts = []

        for i in range(start, end + 1):

            snap = snapshots[i]

            X = snap["edge_attr"].numpy()
            y = snap["edge_label"].numpy()

            normal_parts.append(
                X[y == 0, indices[feature_index]]
            )

            attack_parts.append(
                X[y == 1, indices[feature_index]]
            )

        normal = np.concatenate(normal_parts)
        attack = np.concatenate(attack_parts)

        if len(normal) == 0 or len(attack) == 0:
            auc_values.append(np.nan)
            directions.append("Not available")
            continue

        values = np.concatenate([normal, attack])

        labels = np.concatenate([
            np.zeros(len(normal)),
            np.ones(len(attack))
        ])

        auc = roc_auc_score(labels, values)

        auc_values.append(auc)

        if auc > 0.5:
            directions.append("Higher")
        elif auc < 0.5:
            directions.append("Lower")
        else:
            directions.append("No difference")

    valid_directions = [
        d for d in directions
        if d != "Not available"
    ]

    consistent = (
        len(valid_directions) >= 2
        and len(set(valid_directions)) == 1
    )

    valid_aucs = [
        x for x in auc_values
        if np.isfinite(x)
    ]

    variation = (
        np.std(valid_aucs)
        if len(valid_aucs) >= 2
        else np.nan
    )

    results.append({
        "Feature": feature,
        "Period_1_AUC": auc_values[0],
        "Period_2_AUC": auc_values[1],
        "Period_3_AUC": auc_values[2],
        "Period_4_AUC": auc_values[3],
        "Valid_Periods": len(valid_aucs),
        "Consistent_Direction": consistent,
        "Direction": (
            valid_directions[0]
            if valid_directions
            else "Not available"
        ),
        "AUC_Variation": variation
    })

df = pd.DataFrame(results)

df = df.sort_values(
    "AUC_Variation",
    na_position="last"
)

output = os.path.join(
    ROOT,
    "models",
    "training_feature_stability_v3.csv"
)

df.to_csv(output, index=False)

print("\nCORRECTED TRAINING FEATURE STABILITY")
print("------------------------------------")

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSaved:", output)

