
import joblib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

SCALER_FILE = (
    PROJECT_DIR / "data" / "processed" / "feature_scaler.pkl"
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

scaler = joblib.load(SCALER_FILE)

print("SCALER FEATURE STATISTICS")
print("=" * 75)

print("Number of features:", len(scaler.mean_))
print("Scaler dimensions:", scaler.n_features_in_)

print(
    f"\n{'FEATURE':<15}"
    f"{'TRAIN MEAN':>16}"
    f"{'TRAIN SCALE':>16}"
    f"{'TRAIN VARIANCE':>20}"
)

print("-" * 75)

for i, feature in enumerate(FEATURES):

    print(
        f"{feature:<15}"
        f"{scaler.mean_[i]:>16.6g}"
        f"{scaler.scale_[i]:>16.6g}"
        f"{scaler.var_[i]:>20.6g}"
    )

print("\nFEATURES WITH THE SMALLEST TRAINING VARIANCE")
print("-" * 55)

for i in scaler.var_.argsort()[:8]:

    print(
        FEATURES[i],
        "| Variance:",
        scaler.var_[i],
        "| Scale:",
        scaler.scale_[i]
    )

print("\nScaler inspection completed.")
