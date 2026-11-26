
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
    "log_normalized_snapshots_v2"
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

TRAIN_START = 0
TRAIN_END = 40

VAL_START = 41
VAL_END = 51


def load_group(start, end, target_class):

    feature_parts = []

    for index in range(start, end + 1):

        path = os.path.join(
            SNAPSHOT_DIR,
            f"snapshot_{index:03d}.npz"
        )

        with np.load(path) as data:

            edge_attr = data["edge_attr"]
            labels = data["edge_label"]

            mask = labels == target_class

            if np.any(mask):
                feature_parts.append(edge_attr[mask])

    if not feature_parts:
        return np.empty((0, len(FEATURE_NAMES)))

    return np.concatenate(feature_parts, axis=0)


groups = {
    "Training normal": load_group(
        TRAIN_START, TRAIN_END, 0
    ),

    "Training attack": load_group(
        TRAIN_START, TRAIN_END, 1
    ),

    "Validation normal": load_group(
        VAL_START, VAL_END, 0
    ),

    "Validation attack": load_group(
        VAL_START, VAL_END, 1
    )
}


print("\nV2 TRAINING AND VALIDATION FEATURE COMPARISON")
print("---------------------------------------------")

for name, values in groups.items():

    print(f"\n{name}")
    print("Rows:", len(values))


# Calculate medians for each feature
median_table = pd.DataFrame(
    {
        name: np.median(values, axis=0)
        for name, values in groups.items()
        if len(values) > 0
    },
    index=FEATURE_NAMES
)

print("\nFEATURE MEDIAN COMPARISON")
print("-------------------------")

print(median_table.round(4).to_string())


# Compare training and validation attack medians
print("\nATTACK FEATURE SHIFT")
print("--------------------")

for feature in FEATURE_NAMES:

    train_attack = groups["Training attack"]
    val_attack = groups["Validation attack"]

    if len(train_attack) == 0 or len(val_attack) == 0:
        continue

    train_median = np.median(
        train_attack[:, FEATURE_NAMES.index(feature)]
    )

    val_median = np.median(
        val_attack[:, FEATURE_NAMES.index(feature)]
    )

    difference = val_median - train_median

    print(
        f"{feature:15s} "
        f"Train={train_median:12.4f} "
        f"Validation={val_median:12.4f} "
        f"Difference={difference:12.4f}"
    )


print("\nFEATURE COMPARISON COMPLETED")
