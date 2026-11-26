
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

FILE = PROJECT_DIR / "data" / "processed" / "cleaned_data.csv.gz"

FEATURES = [
    "Mean", "SrcPkts", "DstPkts", "TotPkts",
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

df = pd.read_csv(FILE)

print("FEATURE DISTRIBUTION ANALYSIS")
print("=" * 65)

for feature in FEATURES:

    if feature not in df.columns:
        print(f"\n{feature}: NOT FOUND")
        continue

    values = pd.to_numeric(df[feature], errors="coerce")
    normal = values[df["Target"] == 0]
    attack = values[df["Target"] == 1]

    print(f"\n{feature}")
    print("-" * 40)

    print("Normal median:", normal.median())
    print("Attack median:", attack.median())

    print("Normal 99th percentile:", normal.quantile(0.99))
    print("Attack 99th percentile:", attack.quantile(0.99))

    print("Missing values:", values.isna().sum())
    print("Infinite values:", np.isinf(values).sum())

print("\nAnalysis completed.")
