
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "data" / "raw" / "wustl_iiot_2021.csv"
OUTPUT_FILE = PROJECT_DIR / "data" / "processed" / "cleaned_data.csv.gz"

# Network traffic features
FEATURES = [
    "Mean",
    "SrcPkts", "DstPkts", "TotPkts",
    "DstBytes", "SrcBytes", "TotBytes",
    "SrcLoad", "DstLoad", "Load",
    "SrcRate", "DstRate", "Rate",
    "SrcLoss", "DstLoss", "Loss", "pLoss",
    "SrcJitter", "DstJitter",
    "SIntPkt", "DIntPkt",
    "Dur", "TcpRtt", "IdleTime",
    "Sum", "Min", "Max",
    "SAppBytes", "DAppBytes", "TotAppByte",
    "SynAck", "RunTime",
    "SrcJitAct", "DstJitAct"
]


def main():
    print("Loading WUSTL-IIoT-2021 dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("Original dataset shape:", df.shape)

    # Check required columns
    required = [
        "StartTime", "LastTime",
        "SrcAddr", "DstAddr", "Target"
    ] + FEATURES

    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert timestamps
    df["StartTime"] = pd.to_datetime(
        df["StartTime"], errors="coerce"
    )

    df["LastTime"] = pd.to_datetime(
        df["LastTime"], errors="coerce"
    )

    # Convert labels
    df["Target"] = pd.to_numeric(
        df["Target"], errors="coerce"
    )

    # Remove records without essential graph information
    df = df.dropna(
        subset=["StartTime", "SrcAddr", "DstAddr", "Target"]
    ).copy()

    df["Target"] = df["Target"].astype(int)

    # Keep only valid binary labels
    df = df[df["Target"].isin([0, 1])].copy()

    # Create 5-minute temporal windows
    df["Window"] = df["StartTime"].dt.floor("5min")

    # Convert selected features to numeric values
    for column in FEATURES:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Replace infinite values with missing values
    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    # Keep addresses as graph identifiers, not model features
    output_columns = [
        "Window",
        "StartTime",
        "LastTime",
        "SrcAddr",
        "DstAddr"
    ] + FEATURES + ["Target"]

    cleaned = df[output_columns].copy()

    # Save compressed cleaned dataset
    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    cleaned.to_csv(
        OUTPUT_FILE,
        index=False,
        compression="gzip"
    )

    # Display summary
    print("\nPREPROCESSING COMPLETED")
    print("-----------------------")

    print("Cleaned dataset shape:", cleaned.shape)

    print("\nTarget distribution:")
    print(cleaned["Target"].value_counts().sort_index())

    print("\nNumber of 5-minute windows:",
          cleaned["Window"].nunique())

    print("\nWindows containing attacks:",
          cleaned.groupby("Window")["Target"].max().sum())

    print("\nMissing feature values:",
          cleaned[FEATURES].isna().sum().sum())

    print("\nSaved file:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()

