
import os
import numpy as np

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SNAPSHOT_DIR = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "log_snapshots"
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

PAIRS = [
    ("Sum", "Min"),
    ("Sum", "Max"),
    ("Sum", "RunTime"),
    ("TcpRtt", "SynAck")
]

feature_index = {
    name: index
    for index, name in enumerate(FEATURE_NAMES)
}

print("\nALL-SNAPSHOT DUPLICATE VERIFICATION")
print("-----------------------------------")

for first, second in PAIRS:

    i = feature_index[first]
    j = feature_index[second]

    total_rows = 0
    mismatch_count = 0

    for snapshot_index in range(85):

        path = os.path.join(
            SNAPSHOT_DIR,
            f"snapshot_{snapshot_index:03d}.npz"
        )

        with np.load(path) as data:

            features = data["edge_attr"]

            a = features[:, i]
            b = features[:, j]

            mismatch_count += np.count_nonzero(a != b)
            total_rows += len(a)

    print(f"\n{first} vs {second}")
    print("Total flows:", total_rows)
    print("Mismatches:", mismatch_count)

    if mismatch_count == 0:
        print("Result: EXACTLY IDENTICAL")
    else:
        print("Result: NOT IDENTICAL")


print("\nVERIFICATION COMPLETED")
