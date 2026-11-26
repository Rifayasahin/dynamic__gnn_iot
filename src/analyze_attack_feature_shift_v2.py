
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


def collect_attacks(start, end):

    parts = []

    for index in range(start, end + 1):

        path = os.path.join(
            SNAPSHOT_DIR,
            f"snapshot_{index:03d}.npz"
        )

        with np.load(path) as data:

            features = data["edge_attr"]
            labels = data["edge_label"]

            attack_features = features[labels == 1]

            if len(attack_features) > 0:
                parts.append(attack_features)

    return np.concatenate(parts, axis=0)


print("\nATTACK FEATURE EXTREME-VALUE ANALYSIS")
print("-------------------------------------")

train_attack = collect_attacks(0, 40)
validation_attack = collect_attacks(41, 51)

print("Training attack flows:", len(train_attack))
print("Validation attack flows:", len(validation_attack))


results = []

for i, feature in enumerate(FEATURE_NAMES):

    train_values = train_attack[:, i]
    val_values = validation_attack[:, i]

    train_p99 = np.percentile(train_values, 99)

    row = {
        "Feature": feature,
        "Train_P50": np.percentile(train_values, 50),
        "Train_P99": train_p99,
        "Val_P50": np.percentile(val_values, 50),
        "Val_P90": np.percentile(val_values, 90),
        "Val_P99": np.percentile(val_values, 99),
        "Val_Max": np.max(val_values),
        "Val_Above_Train_P99_%": (
            np.mean(val_values > train_p99) * 100
        )
    }

    results.append(row)


df = pd.DataFrame(results)

df["Val_Above_Train_P99_%"] = (
    df["Val_Above_Train_P99_%"].round(2)
)

print("\nFEATURE EXTREME-VALUE COMPARISON")
print("--------------------------------")

print(
    df.sort_values(
        "Val_Above_Train_P99_%",
        ascending=False
    ).round(4).to_string(index=False)
)

output_path = os.path.join(
    PROJECT_DIR,
    "models",
    "attack_feature_shift_v2.csv"
)

df.to_csv(output_path, index=False)

print("\nAnalysis saved to:", output_path)
print("\nFEATURE SHIFT ANALYSIS COMPLETED")
