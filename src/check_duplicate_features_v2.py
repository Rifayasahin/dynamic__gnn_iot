
import os
import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SNAPSHOT_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_snapshots"
)

FEATURE_NAMES = [
    "Mean",
    "SrcPkts", "DstPkts", "TotPkts",
    "SrcBytes", "DstBytes", "TotBytes",
    "SrcLoad", "DstLoad", "Load",
    "SrcRate", "DstRate", "Rate",
    "SrcLoss", "DstLoss", "Loss",
    "SrcJitter", "DstJitter",
    "SIntPkt", "DIntPkt",
    "Dur", "TcpRtt",
    "Sum", "Min", "Max",
    "SAppBytes", "DAppBytes", "TotAppByte",
    "SynAck", "RunTime",
    "SrcJitAct", "DstJitAct"
]

# Collect training edge features only.
all_features = []

for index in range(41):

    path = os.path.join(
        SNAPSHOT_DIR,
        f"snapshot_{index:03d}.npz"
    )

    with np.load(path) as data:
        all_features.append(data["edge_attr"])

X = np.concatenate(all_features, axis=0)

print("\nDUPLICATE FEATURE ANALYSIS")
print("--------------------------")

print("Training feature matrix:", X.shape)

print("\nChecking exact duplicate columns:")

found = False

for i in range(X.shape[1]):

    for j in range(i + 1, X.shape[1]):

        if np.array_equal(X[:, i], X[:, j]):

            print(
                f"{FEATURE_NAMES[i]} == "
                f"{FEATURE_NAMES[j]}"
            )

            found = True

if not found:
    print("No exactly identical feature columns found.")

print("\nChecking highly correlated columns:")

df = pd.DataFrame(X, columns=FEATURE_NAMES)

correlation = df.corr().abs()

for i in range(len(FEATURE_NAMES)):

    for j in range(i + 1, len(FEATURE_NAMES)):

        value = correlation.iloc[i, j]

        if value > 0.9999:

            print(
                f"{FEATURE_NAMES[i]} and "
                f"{FEATURE_NAMES[j]}: "
                f"correlation = {value:.6f}"
            )

print("\nDUPLICATE FEATURE ANALYSIS COMPLETED")
