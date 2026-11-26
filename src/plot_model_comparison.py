
import os
import matplotlib.pyplot as plt
import numpy as np

# Create output directory
os.makedirs("results/figures", exist_ok=True)

models = ["Dynamic GNN + GRU (V5)", "HistGradientBoosting"]

# Test metrics
pr_auc = [0.007951, 0.451979]
roc_auc = [0.438100, 0.996211]
precision = [0.018968, 0.609137]
recall = [0.268868, 0.566038]
f1 = [0.035437, 0.586797]

# ------------------------------------------------
# GRAPH 1: Overall model performance
# ------------------------------------------------

metrics = ["PR-AUC", "ROC-AUC", "F1-score"]

gnn_values = [pr_auc[0], roc_auc[0], f1[0]]
baseline_values = [pr_auc[1], roc_auc[1], f1[1]]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(9, 6))

plt.bar(x - width/2, gnn_values, width, label=models[0])
plt.bar(x + width/2, baseline_values, width, label=models[1])

plt.xticks(x, metrics)
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.title("Overall Test Performance Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    "results/figures/overall_performance.png",
    dpi=300
)
plt.close()

# ------------------------------------------------
# GRAPH 2: Precision and Recall comparison
# ------------------------------------------------

x = np.arange(2)

plt.figure(figsize=(8, 6))

plt.bar(
    x - width/2,
    [precision[0], recall[0]],
    width,
    label=models[0]
)

plt.bar(
    x + width/2,
    [precision[1], recall[1]],
    width,
    label=models[1]
)

plt.xticks(x, ["Precision", "Recall"])
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.title("Precision and Recall Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    "results/figures/precision_recall_comparison.png",
    dpi=300
)
plt.close()

# ------------------------------------------------
# GRAPH 3: Confusion matrices
# ------------------------------------------------

confusion_matrices = [
    np.array([[463259, 2948], [155, 57]]),
    np.array([[466130, 77], [92, 120]])
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, matrix, model_name in zip(
    axes, confusion_matrices, models
):
    ax.imshow(matrix)

    ax.set_title(model_name)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticklabels(["Normal", "Attack"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{matrix[i, j]:,}",
                ha="center",
                va="center"
            )

fig.suptitle("Confusion Matrix Comparison")
plt.tight_layout()

plt.savefig(
    "results/figures/confusion_matrices.png",
    dpi=300
)
plt.close()

print("All evaluation graphs created successfully!")

print("Saved in results/figures/:")
print("1. overall_performance.png")
print("2. precision_recall_comparison.png")
print("3. confusion_matrices.png")
