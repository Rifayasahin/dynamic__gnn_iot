
import os
import pickle
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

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

with open(FEATURE_PATH, "rb") as file:
    all_features = pickle.load(file)

removed_features = [
    "SrcLoss",
    "Loss",
    "SrcRate",
    "SrcLoad",
    "Load",
    "SAppBytes"
]

selected_features = [
    f for f in all_features
    if f not in removed_features
]

selected_indices = [
    all_features.index(f)
    for f in selected_features
]

snapshots = load_and_align_snapshots()


def collect_group(start, end, label):

    arrays = []

    for i in range(start, end + 1):

        snapshot = snapshots[i]

        X = snapshot["edge_attr"].numpy()
        y = snapshot["edge_label"].numpy()

        arrays.append(
            X[y == label][:, selected_indices]
        )

    return np.concatenate(arrays, axis=0)


groups = {
    "Train_Normal": collect_group(4, 40, 0),
    "Train_Attack": collect_group(4, 40, 1),
    "Validation_Attack": collect_group(41, 51, 1),
    "Test_Normal": collect_group(52, 84, 0),
    "Test_Backdoor": collect_group(52, 84, 1)
}


print("BACKDOOR FEATURE DISTRIBUTION ANALYSIS")
print("--------------------------------------")

results = []

for j, feature in enumerate(selected_features):

    row = {"Feature": feature}

    for group_name, data in groups.items():

        values = data[:, j]

        row[group_name + "_Median"] = np.median(values)
        row[group_name + "_Mean"] = np.mean(values)
        row[group_name + "_P25"] = np.percentile(values, 25)
        row[group_name + "_P75"] = np.percentile(values, 75)

    # Individual separation of Backdoor from test normal
    normal_values = groups["Test_Normal"][:, j]
    attack_values = groups["Test_Backdoor"][:, j]

    combined = np.concatenate([
        normal_values,
        attack_values
    ])

    labels = np.concatenate([
        np.zeros(len(normal_values)),
        np.ones(len(attack_values))
    ])

    if np.unique(combined).size > 1:
        auc = roc_auc_score(labels, combined)
        row["Backdoor_AUC"] = auc
        row["Backdoor_Separability"] = max(auc, 1 - auc)
    else:
        row["Backdoor_AUC"] = np.nan
        row["Backdoor_Separability"] = np.nan

    results.append(row)


df = pd.DataFrame(results)

df = df.sort_values(
    "Backdoor_Separability",
    ascending=False
)

output_path = os.path.join(
    PROJECT_DIR,
    "models",
    "backdoor_feature_analysis_v3.csv"
)

df.to_csv(output_path, index=False)

display_columns = [
    "Feature",
    "Train_Attack_Median",
    "Validation_Attack_Median",
    "Test_Backdoor_Median",
    "Test_Normal_Median",
    "Backdoor_AUC",
    "Backdoor_Separability"
]

print("\nTOP 23 FEATURES")
print("----------------")

print(
    df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nResults saved to:")
print(output_path)

print("\nBACKDOOR FEATURE ANALYSIS COMPLETED")
