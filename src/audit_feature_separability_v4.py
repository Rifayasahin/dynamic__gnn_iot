
import os
import numpy as np
import pickle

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
    feature_names = pickle.load(file)

snapshots = load_and_align_snapshots()


def collect_data(start, end):

    X = np.concatenate([
        snapshots[i]["edge_attr"].numpy()
        for i in range(start, end + 1)
    ])

    y = np.concatenate([
        snapshots[i]["edge_label"].numpy()
        for i in range(start, end + 1)
    ])

    return X, y


X_train, y_train = collect_data(4, 40)
X_val, y_val = collect_data(41, 51)


def audit_split(name, X, y):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("Total records:", len(y))
    print("Normal:", int((y == 0).sum()))
    print("Attacks:", int((y == 1).sum()))

    results = []

    for i, feature in enumerate(feature_names):

        values = X[:, i]

        if np.unique(values).size < 2:
            continue

        auc = roc_auc_score(y, values)

        results.append((
            feature,
            auc,
            max(auc, 1 - auc)
        ))

    results.sort(
        key=lambda item: item[2],
        reverse=True
    )

    print("\nTop 15 individual features")
    print("-" * 65)

    for feature, auc, separation in results[:15]:

        print(
            f"{feature:<15} "
            f"AUC={auc:.6f} "
            f"Separability={separation:.6f}"
        )


audit_split("TRAINING DATA: Snapshots 4-40", X_train, y_train)

audit_split("VALIDATION DATA: Snapshots 41-51", X_val, y_val)

print("\nSEPARATE SPLIT AUDIT COMPLETED")
