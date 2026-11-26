# Dynamic GNN for IoT Anomaly Detection

## Project Overview

This project develops a temporal Graph Neural Network (GNN) combined with a Gated Recurrent Unit (GRU) to detect anomalous network traffic in IoT environments.

Network communication records are represented as directed graph snapshots. The GNN learns relationships between communicating hosts, while the GRU captures changes in network behaviour across consecutive time windows.

## Objectives

- Represent IoT network traffic as dynamic graphs.
- Learn communication patterns using an edge-aware Graph Neural Network.
- Capture temporal behaviour using a GRU.
- Classify network flows as normal or anomalous.
- Compare the proposed model against a traditional machine-learning baseline.

## Technology Stack

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Dataset

**Dataset:** WUSTL-IIoT-2021

- Original records: 1,194,464
- Network hosts: 140
- Time-based graph snapshots: 85
- Normal records: 1,107,448
- Attack records: 87,016

## Proposed Architecture

1. Data preprocessing
2. Directed graph construction
3. Feature transformation and normalization
4. GINE-based graph representation learning
5. GRU-based temporal learning
6. Edge-level anomaly classification
7. Model evaluation

The model uses five consecutive graph snapshots to classify network flows in the latest snapshot.

## Experimental Results

The proposed Dynamic GNN + GRU model was evaluated against a HistGradientBoosting baseline on the same held-out test set.

| Metric | Dynamic GNN + GRU | HistGradientBoosting |
|---|---:|---:|
| PR-AUC | 0.007951 | 0.451979 |
| ROC-AUC | 0.438100 | 0.996211 |
| Precision | 0.018968 | 0.609137 |
| Recall | 0.268868 | 0.566038 |
| F1-score | 0.035437 | 0.586797 |

The baseline achieved stronger test performance. This comparison highlights the challenges of temporal generalization to attack categories not represented in the training and validation periods.

## Repository Structure

```text
dynamic-gnn-iot/
├── data/
├── models/
├── results/
│   ├── metrics/
│   └── figures/
├── src/
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and enter the project directory:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd dynamic-gnn-iot
```

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Note: Install a compatible PyTorch build for your computer before installing the remaining dependencies if required.

## Execution

Run the scripts from the project root in this order:

```bash
python src/build_directional_log_graphs_v5.py
python src/normalize_directional_graphs_v5.py
python src/train_model_v5.py
python src/evaluate_test_v5.py
```

These commands rebuild the graph data and train the model. Existing trained checkpoints are available in the `models/` folder. Evaluation scripts may require the corresponding prepared data and checkpoint files.

## Results and Visualizations

The `results/figures/` directory contains:

- Overall performance comparison
- Precision-recall comparison
- Confusion matrices

The `results/metrics/` directory contains model evaluation results and training history.

## Limitations

- The test period contains a Backdoor attack category not represented in the training or validation periods.
- Generalization to previously unseen attack categories remains challenging.
- The traditional machine-learning baseline outperformed the proposed GNN on the current test split.
- Further experiments are needed to improve temporal generalization.

## Conclusion

This project implements a dynamic graph-based approach to IoT network anomaly detection using GINE and GRU. It demonstrates how network communication patterns can be represented and analyzed over time, while the comparative evaluation identifies important limitations and opportunities for future improvement.
