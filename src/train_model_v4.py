
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from temporal_gnn_model_v4 import TemporalGNN_GRU_V4

from temporal_data_loader_v3 import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

SEED = 42
EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 5

TRAIN_END = 40
VAL_START = 41
VAL_END = 51

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

CHECKPOINT_PATH = os.path.join(
    MODEL_DIR, "best_temporal_gnn_gru_v4.pt"
)

HISTORY_PATH = os.path.join(
    MODEL_DIR, "training_history_v4.csv"
)


# -------------------------------------------------
# REPRODUCIBILITY
# -------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")

print("TEMPORAL GINE-GRU V4 TRAINING")
print("-----------------------------")
print("Device:", device)


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

snapshots = load_and_align_snapshots()
sequences = build_temporal_sequences(snapshots)

train_sequences = [
    item for item in sequences
    if item["target_snapshot_index"] <= TRAIN_END
]

val_sequences = [
    item for item in sequences
    if VAL_START <= item["target_snapshot_index"] <= VAL_END
]

print("\nDATASET INFORMATION")
print("-------------------")
print("Total snapshots:", len(snapshots))
print("Total sequences:", len(sequences))
print("Training sequences:", len(train_sequences))
print("Validation sequences:", len(val_sequences))

print("Test sequences reserved:", sum(
    item["target_snapshot_index"] > VAL_END
    for item in sequences
))


# -------------------------------------------------
# CLASS WEIGHTS
# -------------------------------------------------

training_labels = torch.cat([
    item["target"]["edge_label"]
    for item in train_sequences
])

class_counts = torch.bincount(
    training_labels,
    minlength=2
).float()

if torch.any(class_counts == 0):
    raise ValueError(
        "Training data must contain both classes."
    )

class_weights = (
    class_counts.sum() / (2.0 * class_counts)
).to(device)

print("\nTRAINING CLASS DISTRIBUTION")
print("---------------------------")
print("Normal flows:", int(class_counts[0]))
print("Attack flows:", int(class_counts[1]))
print("Class weights:", class_weights.tolist())


# -------------------------------------------------
# MODEL AND OPTIMIZER
# -------------------------------------------------

model = TemporalGNN_GRU_V4(
    node_features=29,
    edge_features=29,
    gnn_hidden=64,
    gru_hidden=64,
    num_classes=2
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)


# -------------------------------------------------
# VALIDATION FUNCTION
# -------------------------------------------------

def evaluate_model(model, validation_sequences):

    model.eval()

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for item in validation_sequences:

            logits = model(
                item["history"],
                item["target"]
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(
                item["target"]["edge_label"].cpu().numpy()
            )

    y_true = np.asarray(all_labels)
    y_prob = np.asarray(all_probabilities)

    y_pred = (y_prob >= 0.5).astype(int)

    pr_auc = average_precision_score(
        y_true, y_prob
    )

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    matrix = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    return pr_auc, precision, recall, f1, matrix


# -------------------------------------------------
# TRAINING LOOP
# -------------------------------------------------

best_val_pr_auc = -1.0
epochs_without_improvement = 0
history_records = []

for epoch in range(1, EPOCHS + 1):

    model.train()

    total_loss = 0.0

    for item in train_sequences:

        optimizer.zero_grad()

        logits = model(
            item["history"],
            item["target"]
        )

        labels = item["target"]["edge_label"]

        loss = F.cross_entropy(
            logits,
            labels,
            weight=class_weights
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

    average_train_loss = (
        total_loss / len(train_sequences)
    )

    (
        val_pr_auc,
        precision,
        recall,
        f1,
        matrix
    ) = evaluate_model(model, val_sequences)

    print(f"\nEpoch {epoch}/{EPOCHS}")
    print(f"Training Loss: {average_train_loss:.6f}")
    print(f"Validation PR-AUC: {val_pr_auc:.6f}")
    print(f"Validation Precision: {precision:.6f}")
    print(f"Validation Recall: {recall:.6f}")
    print(f"Validation F1-score: {f1:.6f}")

    print("Validation Confusion Matrix:")
    print(matrix)

    history_records.append({
        "epoch": epoch,
        "train_loss": average_train_loss,
        "val_pr_auc": val_pr_auc,
        "val_precision": precision,
        "val_recall": recall,
        "val_f1": f1
    })

    # Save best model based on validation PR-AUC
    if val_pr_auc > best_val_pr_auc + 1e-6:

        best_val_pr_auc = val_pr_auc

        epochs_without_improvement = 0

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_pr_auc": best_val_pr_auc
        }, CHECKPOINT_PATH)

        print("Best V4 model checkpoint saved.")

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping activated.")
        break


# -------------------------------------------------
# SAVE TRAINING HISTORY
# -------------------------------------------------

pd.DataFrame(history_records).to_csv(
    HISTORY_PATH,
    index=False
)

print("\nV4 TRAINING COMPLETED")
print("---------------------")
print("Best validation PR-AUC:", best_val_pr_auc)
print("Model saved at:", CHECKPOINT_PATH)
print("Training history saved at:", HISTORY_PATH)
