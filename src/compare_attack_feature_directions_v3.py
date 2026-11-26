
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


def collect(start, end, label):

    result = []

    for i in range(start, end + 1):
        snap = snapshots[i]

        X = snap["edge_attr"].numpy()
        y = snap["edge_label"].numpy()

        result.append(X[y == label][:, indices])

    return np.concatenate(result, axis=0)


groups = {
    "Train_Normal": collect(4, 40, 0),
    "Train_Attack": collect(4, 40, 1),
    "Test_Normal": collect(52, 84, 0),
    "Test_Backdoor": collect(52, 84, 1)
}


results = []

for j, feature in enumerate(features):

    train_normal = groups["Train_Normal"][:, j]
    train_attack = groups["Train_Attack"][:, j]

    test_normal = groups["Test_Normal"][:, j]
    test_attack = groups["Test_Backdoor"][:, j]

    train_y = np.concatenate([
        np.zeros(len(train_normal)),
        np.ones(len(train_attack))
    ])

    test_y = np.concatenate([
        np.zeros(len(test_normal)),
        np.ones(len(test_attack))
    ])

    train_values = np.concatenate([
        train_normal,
        train_attack
    ])

    test_values = np.concatenate([
        test_normal,
        test_attack
    ])

    train_auc = roc_auc_score(train_y, train_values)
    test_auc = roc_auc_score(test_y, test_values)

    results.append({
        "Feature": feature,
        "Train_AUC": train_auc,
        "Test_Backdoor_AUC": test_auc,
        "Train_Direction": (
            "Higher attack values"
            if train_auc > 0.5
            else "Lower attack values"
        ),
        "Test_Direction": (
            "Higher attack values"
            if test_auc > 0.5
            else "Lower attack values"
        ),
        "Direction_Changed": (
            (train_auc > 0.5) != (test_auc > 0.5)
        )
    })


df = pd.DataFrame(results)

df["Direction_Difference"] = abs(
    df["Train_AUC"] - df["Test_Backdoor_AUC"]
)

df = df.sort_values(
    "Direction_Difference",
    ascending=False
)

output = os.path.join(
    ROOT,
    "models",
    "attack_direction_comparison_v3.csv"
)

df.to_csv(output, index=False)

print("\nATTACK FEATURE DIRECTION COMPARISON")
print("-----------------------------------")

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nFeatures with changed direction:")
print(
    df[df["Direction_Changed"]]["Feature"].tolist()
)

print("\nSaved:", output)
