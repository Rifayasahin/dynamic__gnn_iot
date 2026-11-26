
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    PROJECT_DIR / "data" / "processed" / "normalized_snapshots"
)

FEATURES = [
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

SPLITS = {
    "TRAIN": range(0, 41),
    "VALIDATION": range(41, 52),
    "TEST": range(52, 85)
}

results = {}

for split_name, indices in SPLITS.items():

    arrays = []

    for index in indices:

        file = DATA_DIR / f"snapshot_{index:03d}.npz"

        with np.load(file) as data:
            arrays.append(data["edge_attr"])

    values = np.concatenate(arrays, axis=0)

    results[split_name] = {
        "max": np.max(np.abs(values), axis=0),
        "above10": np.sum(np.abs(values) > 10, axis=0),
        "p99": np.quantile(np.abs(values), 0.99, axis=0)
    }

print("FEATURE-WISE DISTRIBUTION SHIFT")
print("=" * 100)

print(
    f"{'FEATURE':<15}"
    f"{'TRAIN MAX':>14}"
    f"{'VAL MAX':>14}"
    f"{'TEST MAX':>14}"
    f"{'VAL >10':>12}"
    f"{'TEST >10':>12}"
)

print("-" * 100)

for i, feature in enumerate(FEATURES):

    print(
        f"{feature:<15}"
        f"{results['TRAIN']['max'][i]:>14.2f}"
        f"{results['VALIDATION']['max'][i]:>14.2f}"
        f"{results['TEST']['max'][i]:>14.2f}"
        f"{results['VALIDATION']['above10'][i]:>12}"
        f"{results['TEST']['above10'][i]:>12}"
    )

print("\nTOP FEATURES BY VALIDATION 99TH PERCENTILE")
print("-" * 65)

top = np.argsort(
    results["VALIDATION"]["p99"]
)[::-1][:10]

for i in top:
    print(
        FEATURES[i],
        "| Validation P99:",
        round(results["VALIDATION"]["p99"][i], 2),
        "| Training P99:",
        round(results["TRAIN"]["p99"][i], 2)
    )

print("\nFeature shift analysis completed.")
