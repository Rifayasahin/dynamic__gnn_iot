
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

FILE = (
    PROJECT_DIR / "data" / "raw" / "wustl_iiot_2021.csv"
)

FEATURES = [
    "SrcPkts", "DstPkts", "TotPkts",
    "SrcBytes", "DstBytes", "TotBytes",
    "SrcLoad", "DstLoad", "Load",
    "SrcRate", "DstRate", "Rate",
    "SrcJitter", "DstJitter",
    "SIntPkt", "DIntPkt",
    "Dur", "TcpRtt",
    "SAppBytes", "DAppBytes", "TotAppByte",
    "SrcJitAct"
]

df = pd.read_csv(FILE)

print("CATEGORY-WISE FEATURE ANALYSIS")
print("=" * 75)

print("\nTraffic category counts:")
print(df["Traffic"].value_counts())

print("\nMEDIAN FEATURE VALUES BY CATEGORY")
print("=" * 75)

for feature in FEATURES:

    if feature not in df.columns:
        continue

    df[feature] = pd.to_numeric(
        df[feature], errors="coerce"
    )

    print(f"\n{feature}")
    print("-" * 60)

    result = df.groupby("Traffic")[feature].median()

    print(result.to_string())

print("\nCategory analysis completed.")
