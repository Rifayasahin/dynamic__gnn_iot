
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/processed/prepared_snapshots")

files = sorted(DATA_DIR.glob("snapshot_*.npz"))

# Chronological split
train_files = files[0:41]
val_files = files[41:52]
test_files = files[52:85]

splits = {
    "TRAINING": train_files,
    "VALIDATION": val_files,
    "TESTING": test_files
}

print("\nCHRONOLOGICAL DATA SPLIT")
print("=" * 45)

for name, split_files in splits.items():

    total_edges = 0
    total_attacks = 0

    for file in split_files:
        with np.load(file) as data:
            labels = data["edge_label"]

            total_edges += len(labels)
            total_attacks += int(labels.sum())

    total_normal = total_edges - total_attacks

    print(f"\n{name}")
    print("Snapshots:", len(split_files))
    print("Total edges:", total_edges)
    print("Normal edges:", total_normal)
    print("Attack edges:", total_attacks)

    if total_attacks == 0:
        print("WARNING: No attack samples in this split!")

print("\nSplit verification completed.")
