
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GINEConv


class DirectionalTemporalGNN(nn.Module):

    def __init__(
        self,
        node_features=58,
        edge_features=29,
        hidden_dim=64,
        num_classes=2
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Project directional node features into hidden space.
        self.node_projection = nn.Linear(
            node_features,
            hidden_dim
        )

        # First edge-aware GINE layer.
        gine_mlp1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.gine1 = GINEConv(
            nn=gine_mlp1,
            edge_dim=edge_features
        )

        # Second edge-aware GINE layer.
        gine_mlp2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.gine2 = GINEConv(
            nn=gine_mlp2,
            edge_dim=edge_features
        )

        # Temporal learning across graph snapshots.
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        # Edge-level classification.
        self.edge_classifier = nn.Sequential(
            nn.Linear(
                hidden_dim * 2 + edge_features,
                128
            ),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def encode_snapshot(
        self,
        node_features,
        edge_index,
        edge_attr
    ):

        x = self.node_projection(node_features)
        x = F.relu(x)

        x = self.gine1(
            x,
            edge_index,
            edge_attr
        )

        x = F.relu(x)

        x = self.gine2(
            x,
            edge_index,
            edge_attr
        )

        x = F.relu(x)

        return x

    def forward(self, history, target):

        if len(history) == 0:
            raise ValueError("History cannot be empty.")

        if history[-1] is not target:
            raise ValueError(
                "Target must be the final snapshot in history."
            )

        # Encode each graph snapshot.
        snapshot_embeddings = []

        for snapshot in history:

            embedding = self.encode_snapshot(
                snapshot["node_features"],
                snapshot["edge_index"],
                snapshot["edge_attr"]
            )

            snapshot_embeddings.append(embedding)

        # Shape:
        # [num_nodes, sequence_length, hidden_dim]
        temporal_input = torch.stack(
            snapshot_embeddings,
            dim=1
        )

        # GRU processes the sequence for every global node.
        _, hidden_state = self.gru(temporal_input)

        # Final temporal representation of every node.
        node_temporal_embedding = hidden_state[-1]

        # Obtain source and destination embeddings
        # for each target-window edge.
        target_edge_index = target["edge_index"]

        source_embedding = node_temporal_embedding[
            target_edge_index[0]
        ]

        destination_embedding = node_temporal_embedding[
            target_edge_index[1]
        ]

        target_edge_features = target["edge_attr"]

        # Combine source, destination and edge information.
        edge_representation = torch.cat(
            [
                source_embedding,
                destination_embedding,
                target_edge_features
            ],
            dim=1
        )

        logits = self.edge_classifier(
            edge_representation
        )

        return logits
