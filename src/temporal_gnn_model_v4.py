
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GINEConv


class TemporalGNN_GRU_V4(nn.Module):

    def __init__(
        self,
        node_features=29,
        edge_features=29,
        gnn_hidden=64,
        gru_hidden=64,
        num_classes=2
    ):
        super().__init__()

        # First edge-aware GNN layer
        self.gnn1_mlp = nn.Sequential(
            nn.Linear(gnn_hidden, gnn_hidden),
            nn.ReLU(),
            nn.Linear(gnn_hidden, gnn_hidden)
        )

        self.gnn1 = GINEConv(
            self.gnn1_mlp,
            edge_dim=edge_features
        )

        # Project original node features to hidden dimension
        self.node_projection = nn.Linear(
            node_features,
            gnn_hidden
        )

        # Second edge-aware GNN layer
        self.gnn2_mlp = nn.Sequential(
            nn.Linear(gnn_hidden, gnn_hidden),
            nn.ReLU(),
            nn.Linear(gnn_hidden, gnn_hidden)
        )

        self.gnn2 = GINEConv(
            self.gnn2_mlp,
            edge_dim=edge_features
        )

        # Temporal learning
        self.gru = nn.GRU(
            input_size=gnn_hidden,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True
        )

        # Edge-level classifier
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

    def encode_graph(
        self,
        node_features,
        edge_index,
        edge_attr
    ):

        # Initial node projection
        x = self.node_projection(node_features)

        # First edge-aware message passing
        x = self.gnn1(
            x,
            edge_index,
            edge_attr
        )

        x = F.relu(x)

        # Second edge-aware message passing
        x = self.gnn2(
            x,
            edge_index,
            edge_attr
        )

        x = F.relu(x)

        return x

    def forward(self, history, target):

        graph_embeddings = []

        # Encode each historical graph snapshot
        for snapshot in history:

            node_embeddings = self.encode_graph(
                snapshot["node_features"],
                snapshot["edge_index"],
                snapshot["edge_attr"]
            )

            graph_embeddings.append(node_embeddings)

        # Shape: [nodes, time_steps, hidden_features]
        node_sequence = torch.stack(
            graph_embeddings,
            dim=1
        )

        # Learn temporal patterns
        temporal_output, _ = self.gru(
            node_sequence
        )

        # Latest temporal representation
        temporal_embeddings = temporal_output[:, -1, :]

        # Target snapshot edges
        edge_index = target["edge_index"]
        edge_attr = target["edge_attr"]

        source_ids = edge_index[0]
        destination_ids = edge_index[1]

        source_embeddings = temporal_embeddings[source_ids]
        destination_embeddings = temporal_embeddings[destination_ids]

        # Combine node and edge representations
        combined = torch.cat(
            [
                source_embeddings,
                destination_embeddings,
                edge_attr
            ],
            dim=1
        )

        # Binary classification
        output = self.edge_classifier(combined)

        return output
