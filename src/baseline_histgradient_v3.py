
import os
import numpy as np
import torch
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from temporal_data_loader_v3 import load_and_align_snapshots


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

SEED = 42

TRAIN_START = 4
TRAIN_END = 40

VAL_START = 41
VAL_END = 51

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "histgradient_baseline_v3.pkl"
)


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

print("HISTGRADIENT BOOSTING BASELINE")
print("------------------------------")

snapshots = load_and_align_snapshots()

print("Total snapshots:", len(snapshots))


# -------------------------------------------------
# PREPARE TRAINING DATA
# -------------------------------------------------

X_train_list = []
y_train_list = []

for index in range(TRAIN_START, TRAIN_END + 1):

    snapshot = snapshots[index]

    X_train_list.append(
        snapshot["edge_attr"].numpy()
    )

    y_train_list.append(
        snapshot["edge_label"].numpy()
    )


X_train = np.concatenate(X_train_list, axis=0)
y_train = np.concatenate(y_train_list, axis=0)


# -------------------------------------------------
# PREPARE VALIDATION DATA
# -------------------------------------------------

X_val_list = []
y_val_list = []

for index in range(VAL_START, VAL_END + 1):

    snapshot = snapshots[index]

    X_val_list.append(
        snapshot["edge_attr"].numpy()
    )

    y_val_list.append(
        snapshot["edge_label"].numpy()
    )


X_val = np.concatenate(X_val_list, axis=0)
y_val = np.concatenate(y_val_list, axis=0)


print("\nDATASET INFORMATION")
print("-------------------")

print("Training feature shape:", X_train.shape)
print("Training label shape:", y_train.shape)

print("Validation feature shape:", X_val.shape)
print("Validation label shape:", y_val.shape)

print("Training normal:", int((y_train == 0).sum()))
print("Training attacks:", int((y_train == 1).sum()))

print("Validation normal:", int((y_val == 0).sum()))
print("Validation attacks:", int((y_val == 1).sum()))


# -------------------------------------------------
# CLASS WEIGHTS
# -------------------------------------------------

class_counts = np.bincount(
    y_train,
    minlength=2
).astype(np.float64)

if np.any(class_counts == 0):
    raise ValueError(
        "Training data must contain both classes."
    )

class_weights = (
    len(y_train) / (2.0 * class_counts)
)

sample_weights = class_weights[y_train]

print("\nCLASS WEIGHTS")
print("-------------")
print("Normal weight:", class_weights[0])
print("Attack weight:", class_weights[1])


# -------------------------------------------------
# TRAIN HISTGRADIENT BOOSTING
# -------------------------------------------------

print("\nTRAINING BASELINE MODEL...")

model = HistGradientBoostingClassifier(
    learning_rate=0.1,
    max_iter=150,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED
)

model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

print("Baseline training completed.")


# -------------------------------------------------
# VALIDATION
# -------------------------------------------------

print("\nEVALUATING VALIDATION DATA...")

y_prob = model.predict_proba(X_val)[:, 1]

y_pred = (y_prob >= 0.5).astype(int)

pr_auc = average_precision_score(
    y_val,
    y_prob
)

roc_auc = roc_auc_score(
    y_val,
    y_prob
)

precision = precision_score(
    y_val,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_val,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_val,
    y_pred,
    zero_division=0
)

matrix = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
)


# -------------------------------------------------
# RESULTS
# -------------------------------------------------

print("\nBASELINE VALIDATION RESULTS")
print("---------------------------")

print("PR-AUC:", pr_auc)
print("ROC-AUC:", roc_auc)

print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)

print("\nConfusion Matrix:")
print(matrix)


# -------------------------------------------------
# SAVE MODEL
# -------------------------------------------------

joblib.dump(
    model,
    MODEL_PATH
)

print("\nBASELINE MODEL SAVED")
print("--------------------")
print("Model path:", MODEL_PATH)

print("\nHISTGRADIENT BASELINE COMPLETED")
