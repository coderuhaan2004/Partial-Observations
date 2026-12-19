import torch.nn as nn


class ConcatMLP(nn.Module):
    """Concatenate all SU features and predict global channel occupancy."""

    def __init__(self, input_dim=32, n_su=3, n_ch=10):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim * n_su, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_ch),
        )

    def forward(self, node_feats, edge_weights):
        del edge_weights
        batch_size = node_feats.shape[0]
        return self.classifier(node_feats.reshape(batch_size, -1))
