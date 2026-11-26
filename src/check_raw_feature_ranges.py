
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR / "data" / "processed" / "cleaned_data.csv.gz"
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

df = pd.read_csv(DATA_FILE)

print("RAW FEATURE RANGE ANALYSIS")
print("=" * 85)

print(
    f"{'FEATURE':<15}"
    f"{'MINIMUM':>18}"
    f"{'MAXIMUM':>18}"
    f"{'NEGATIVE COUNT':>20}"
    f"{'ZERO COUNT':>14}"
)

print("-" * 85)

for feature in FEATURES:

    values = pd.to_numeric(df[feature], errors="coerce")

    print(
        f"{feature:<15}"
        f"{values.min():>18.6g}"
        f"{values.max():>18.6g}"
        f"{(values < 0).sum():>20}"
        f"{(values == 0).sum():>14}"
    )

print("\nRaw feature range analysis completed.")
