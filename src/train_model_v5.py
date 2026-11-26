
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from temporal_data_loader_v5 import (
    load_and_align_snapshots,
    build_temporal_sequences
)

from temporal_gnn_model_v5 import DirectionalTemporalGNN


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "best_temporal_gnn_gru_v5.pt"
HISTORY_PATH = MODEL_DIR / "training_history_v5.csv"

SEQUENCE_LENGTH = 5

TRAIN_END = 40
VAL_END = 51

HIDDEN_DIM = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

MAX_EPOCHS = 20
PATIENCE = 5

SEED = 42


# -----------------------------------------
# REPRODUCIBILITY
# -----------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------------------
# DEVICE
# -----------------------------------------

def get_device():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    return device


# -----------------------------------------
# MOVE SNAPSHOTS TO DEVICE
# -----------------------------------------

def move_sequence_to_device(sequence, device):

    history = sequence["history"]
    target = sequence["target"]

    for snapshot in history:

        for key in [
            "node_features",
            "edge_index",
            "edge_attr",
            "edge_label"
        ]:

            snapshot[key] = snapshot[key].to(device)

    return history, target


# -----------------------------------------
# METRICS
# -----------------------------------------

def calculate_metrics(labels, probabilities):

    predictions = (
        probabilities >= 0.5
    ).astype(np.int64)

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    pr_auc = average_precision_score(
        labels,
        probabilities
    )

    if len(np.unique(labels)) == 2:

        roc_auc = roc_auc_score(
            labels,
            probabilities
        )

    else:

        roc_auc = float("nan")

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# -----------------------------------------
# EVALUATION
# -----------------------------------------

def evaluate_model(model, sequences, device):

    model.eval()

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for sequence in sequences:

            history, target = move_sequence_to_device(
                sequence,
                device
            )

            logits = model(
                history=history,
                target=target
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]

            all_labels.append(
                target["edge_label"].cpu().numpy()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    all_labels = np.concatenate(all_labels)
    all_probabilities = np.concatenate(all_probabilities)

    metrics = calculate_metrics(
        all_labels,
        all_probabilities
    )

    return metrics


# -----------------------------------------
# MAIN TRAINING
# -----------------------------------------

def main():

    set_seed(SEED)

    device = get_device()

    print("\nV5 DIRECTIONAL TEMPORAL GNN TRAINING")
    print("------------------------------------")

    # Load snapshots.
    snapshots, num_global_nodes = (
        load_and_align_snapshots()
    )

    sequences = build_temporal_sequences(
        snapshots,
        sequence_length=SEQUENCE_LENGTH
    )

    # Chronological split by target snapshot.
    train_sequences = [
        sequence for sequence in sequences
        if sequence["target_snapshot_index"] <= TRAIN_END
    ]

    val_sequences = [
        sequence for sequence in sequences
        if TRAIN_END < sequence["target_snapshot_index"] <= VAL_END
    ]

    test_sequences = [
        sequence for sequence in sequences
        if sequence["target_snapshot_index"] > VAL_END
    ]

    print("\nTEMPORAL DATA SPLIT")
    print("-------------------")
    print("Training sequences:", len(train_sequences))
    print("Validation sequences:", len(val_sequences))
    print("Test sequences:", len(test_sequences))

    assert len(train_sequences) == 37
    assert len(val_sequences) == 11
    assert len(test_sequences) == 33

    # Count training labels.
    train_labels = np.concatenate([
        sequence["target"]["edge_label"].numpy()
        for sequence in train_sequences
    ])

    class_counts = np.bincount(
        train_labels,
        minlength=2
    )

    if np.any(class_counts == 0):
        raise ValueError(
            "Both classes must be present in training data."
        )

    class_weights = (
        len(train_labels)
        / (2.0 * class_counts)
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    print("\nTRAINING CLASS DISTRIBUTION")
    print("---------------------------")
    print("Normal:", int(class_counts[0]))
    print("Attack:", int(class_counts[1]))
    print("Class weights:", class_weights.cpu().numpy())

    # Create model.
    model = DirectionalTemporalGNN(
        node_features=58,
        edge_features=29,
        hidden_dim=HIDDEN_DIM,
        num_classes=2
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    best_val_pr_auc = -1.0
    best_epoch = 0
    patience_counter = 0

    training_history = []

    # -------------------------------------
    # EPOCH LOOP
    # -------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        total_loss = 0.0
        total_train_edges = 0

        print(f"\nEpoch {epoch}/{MAX_EPOCHS}")

        for sequence_number, sequence in enumerate(
            train_sequences,
            start=1
        ):

            history, target = move_sequence_to_device(
                sequence,
                device
            )

            optimizer.zero_grad()

            logits = model(
                history=history,
                target=target
            )

            labels = target["edge_label"]

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            edge_count = len(labels)

            total_loss += loss.item() * edge_count
            total_train_edges += edge_count

            print(
                f"\rTraining sequence "
                f"{sequence_number}/{len(train_sequences)}",
                end=""
            )

        average_train_loss = (
            total_loss / total_train_edges
        )

        # Validation.
        val_metrics = evaluate_model(
            model,
            val_sequences,
            device
        )

        print("\nTrain loss:", round(average_train_loss, 6))

        print(
            "Validation PR-AUC:",
            round(val_metrics["pr_auc"], 6)
        )

        print(
            "Validation ROC-AUC:",
            round(val_metrics["roc_auc"], 6)
        )

        print(
            "Validation Precision:",
            round(val_metrics["precision"], 6)
        )

        print(
            "Validation Recall:",
            round(val_metrics["recall"], 6)
        )

        print(
            "Validation F1:",
            round(val_metrics["f1"], 6)
        )

        training_history.append({
            "epoch": epoch,
            "train_loss": average_train_loss,
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"]
        })

        # Save the best model using validation PR-AUC.
        if val_metrics["pr_auc"] > best_val_pr_auc:

            best_val_pr_auc = val_metrics["pr_auc"]
            best_epoch = epoch

            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_pr_auc": best_val_pr_auc,
                    "num_global_nodes": num_global_nodes,
                    "node_features": 58,
                    "edge_features": 29,
                    "hidden_dim": HIDDEN_DIM,
                    "sequence_length": SEQUENCE_LENGTH,
                    "seed": SEED
                },
                CHECKPOINT_PATH
            )

            print("Best V5 model checkpoint saved.")

        else:

            patience_counter += 1

            print(
                f"No improvement. Patience: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Save history after every epoch.
        pd.DataFrame(
            training_history
        ).to_csv(
            HISTORY_PATH,
            index=False
        )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # -------------------------------------
    # TRAINING COMPLETED
    # -------------------------------------

    print("\nV5 TRAINING COMPLETED")
    print("---------------------")

    print("Best epoch:", best_epoch)
    print("Best validation PR-AUC:", best_val_pr_auc)

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Training history:", HISTORY_PATH)

    print(
        "\nTest sequences were reserved and "
        "were NOT used for model selection."
    )


if __name__ == "__main__":
    main()
