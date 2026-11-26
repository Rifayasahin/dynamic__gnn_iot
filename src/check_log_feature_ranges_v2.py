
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

TRAIN_START = 0
TRAIN_END = 40

VAL_START = 41
VAL_END = 51


def collect_features(start, end, target_class):

    parts = []

    for index in range(start, end + 1):

        path = os.path.join(
            SNAPSHOT_DIR,
            f"snapshot_{index:03d}.npz"
        )

        with np.load(path) as data:

            features = data["edge_attr"]
            labels = data["edge_label"]

            selected = features[labels == target_class]

            if len(selected) > 0:
                parts.append(selected)

    return np.concatenate(parts, axis=0)


groups = {
    "Training normal": collect_features(
        TRAIN_START, TRAIN_END, 0
    ),

    "Training attack": collect_features(
        TRAIN_START, TRAIN_END, 1
    ),

    "Validation normal": collect_features(
        VAL_START, VAL_END, 0
    ),

    "Validation attack": collect_features(
        VAL_START, VAL_END, 1
    )
}


print("\nLOG-TRANSFORMED FEATURE RANGE CHECK")
print("-----------------------------------")

for feature_index, feature_name in enumerate(FEATURE_NAMES):

    print(f"\n{feature_name}")

    for group_name, values in groups.items():

        column = values[:, feature_index]

        print(
            f"{group_name:20s} "
            f"min={np.min(column):10.4f} "
            f"median={np.median(column):10.4f} "
            f"p99={np.percentile(column, 99):10.4f} "
            f"max={np.max(column):10.4f}"
        )


print("\nLOG FEATURE RANGE CHECK COMPLETED")
