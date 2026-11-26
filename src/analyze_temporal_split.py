
import numpy as np
from pathlib import Path

folder = Path("data/processed/prepared_snapshots")
files = sorted(folder.glob("snapshot_*.npz"))

attack_windows = []
normal_windows = []
mixed_windows = []

for i, file in enumerate(files):
    with np.load(file) as data:
        labels = data["edge_label"]

        attacks = int(labels.sum())
        normal = len(labels) - attacks

        if attacks > 0:
            attack_windows.append(i)

        if attacks == 0:
            normal_windows.append(i)

        if attacks > 0 and normal > 0:
            mixed_windows.append(i)

print("TOTAL SNAPSHOTS:", len(files))
print("ATTACK SNAPSHOTS:", len(attack_windows))
print("NORMAL-ONLY SNAPSHOTS:", len(normal_windows))
print("MIXED SNAPSHOTS:", len(mixed_windows))

print("\nATTACK SNAPSHOT INDICES:")
print(attack_windows)

print("\nNORMAL-ONLY SNAPSHOT INDICES:")
print(normal_windows)

print("\nMIXED SNAPSHOT INDICES:")
print(mixed_windows)

