
import os
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "raw",
    "wustl_iiot_2021.csv"
)

# Read only the columns required for category analysis.
df = pd.read_csv(
    RAW_PATH,
    usecols=[
        "StartTime",
        "LastTime",
        "SrcAddr",
        "DstAddr",
        "Target",
        "Traffic"
    ]
)

# Match the essential-row filtering used during preprocessing.
df = df.dropna(
    subset=[
        "StartTime",
        "LastTime",
        "SrcAddr",
        "DstAddr",
        "Target"
    ]
).copy()

# Recreate the five-minute windows.
df["StartTime"] = pd.to_datetime(
    df["StartTime"],
    errors="coerce"
)

df = df.dropna(subset=["StartTime"])

df["Window"] = df["StartTime"].dt.floor("5min")

# Assign chronological snapshot indices.
window_times = sorted(df["Window"].unique())

if len(window_times) != 85:
    raise ValueError(
        f"Expected 85 windows, found {len(window_times)}"
    )

window_mapping = {
    timestamp: index
    for index, timestamp in enumerate(window_times)
}

df["WindowIndex"] = df["Window"].map(window_mapping)

splits = {
    "TRAINING": (0, 40),
    "VALIDATION": (41, 51),
    "TESTING": (52, 84)
}

print("ATTACK CATEGORY DISTRIBUTION")
print("============================")

for name, (start, end) in splits.items():

    subset = df[
        (df["WindowIndex"] >= start) &
        (df["WindowIndex"] <= end)
    ]

    print(f"\n{name}: Snapshots {start}-{end}")
    print("Total flows:", len(subset))
    print("Normal flows:", (subset["Target"] == 0).sum())
    print("Attack flows:", (subset["Target"] == 1).sum())

    print("\nTraffic categories:")
    print(
        subset["Traffic"]
        .value_counts(dropna=False)
        .to_string()
    )

print("\nCategory analysis completed.")
