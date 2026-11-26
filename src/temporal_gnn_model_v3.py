
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class TemporalGNN_GRU_V3(nn.Module):

    def __init__(
        self,
        node_features=29,
        edge_features=29,
        gnn_hidden=64,
        gru_hidden=64,
        num_classes=2
    ):
        super().__init__()

        # Graph Neural Network
        self.gnn1 = SAGEConv(
            node_features,
            gnn_hidden
        )

        self.gnn2 = SAGEConv(
            gnn_hidden,
            gnn_hidden
        )

        # Temporal learning using GRU
        self.gru = nn.GRU(
            input_size=gnn_hidden,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True
        )

        # Edge-level anomaly classifier
        self.edge_classifier = nn.Sequential(
            nn.Linear(
                gru_hidden * 2 + edge_features,
                128
            ),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def encode_graph(self, node_features, edge_index):

        x = self.gnn1(
            node_features,
            edge_index
        )

        x = F.relu(x)

        x = self.gnn2(
            x,
            edge_index
        )

        x = F.relu(x)

        return x

    def forward(self, history, target):

        graph_embeddings = []

        # Encode every historical graph snapshot
        for snapshot in history:

            node_embeddings = self.encode_graph(
                snapshot["node_features"],
                snapshot["edge_index"]
            )

            graph_embeddings.append(
                node_embeddings
            )

        # Build node-level temporal sequences
        node_sequence = torch.stack(
            graph_embeddings,
            dim=1
        )

        # GRU learns temporal patterns
        temporal_output, _ = self.gru(
            node_sequence
        )

        # Latest temporal representation
        temporal_embeddings = temporal_output[:, -1, :]

        # Current target graph
        edge_index = target["edge_index"]
        edge_attr = target["edge_attr"]

        source_ids = edge_index[0]
        destination_ids = edge_index[1]

        source_embeddings = temporal_embeddings[source_ids]
        destination_embeddings = temporal_embeddings[destination_ids]

        # Combine source, destination and edge features
        combined = torch.cat(
            [
                source_embeddings,
                destination_embeddings,
                edge_attr
            ],
            dim=1
        )

        # Binary classification logits
        output = self.edge_classifier(combined)

        return output
