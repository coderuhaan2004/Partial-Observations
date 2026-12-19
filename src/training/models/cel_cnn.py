"""Grouped multi-task CNN adapted from the paper's SU architecture."""

import torch
import torch.nn as nn


class DecoupledCNN(nn.Module):
    """One local SU model with a shared stem and channel-specific branches."""

    def __init__(self, n_ch=10, filters_per_channel=8):
        super().__init__()
        if n_ch < 1 or filters_per_channel < 1:
            raise ValueError("n_ch and filters_per_channel must be positive")
        if 40 % n_ch:
            raise ValueError("n_ch must divide the shared 40-channel layer")

        grouped_channels = n_ch * filters_per_channel
        self.n_ch = n_ch
        self.filters_per_channel = filters_per_channel
        self.shared_conv = nn.Conv2d(1, 40, kernel_size=3, padding=1)
        self.shared_bn = nn.BatchNorm2d(40)
        self.conv2 = nn.Conv2d(
            40,
            grouped_channels,
            kernel_size=3,
            padding=1,
            groups=n_ch,
        )
        self.bn2 = nn.BatchNorm2d(grouped_channels)
        self.conv3 = nn.Conv2d(
            grouped_channels,
            grouped_channels,
            kernel_size=3,
            padding=1,
            groups=n_ch,
        )
        self.bn3 = nn.BatchNorm2d(grouped_channels)
        self.conv4 = nn.Conv2d(
            grouped_channels,
            grouped_channels,
            kernel_size=3,
            padding=1,
            groups=n_ch,
        )
        self.bn4 = nn.BatchNorm2d(grouped_channels)
        self.max_pool = nn.MaxPool2d(kernel_size=(4, 1))
        self.avg_pool = nn.AvgPool2d(kernel_size=(4, 5))
        self.heads = nn.ModuleList(
            nn.Linear(filters_per_channel * 2 * 2, 1) for _ in range(n_ch)
        )

    def forward(self, inputs):
        if inputs.ndim == 3:
            inputs = inputs.unsqueeze(1)
        if inputs.ndim != 4 or inputs.shape[1:] != (1, 32, 10):
            raise ValueError(
                "CNN input must have shape (batch, 1, 32, 10) "
                "or (batch, 32, 10)"
            )

        features = torch.relu(self.shared_bn(self.shared_conv(inputs)))
        features = torch.relu(self.bn2(self.conv2(features)))
        features = self.max_pool(features)
        features = torch.relu(self.bn3(self.conv3(features)))
        features = torch.relu(self.bn4(self.conv4(features)))
        features = self.avg_pool(features)

        batch_size = features.shape[0]
        features = features.reshape(
            batch_size,
            self.n_ch,
            self.filters_per_channel * 2 * 2,
        )
        return torch.cat(
            [
                head(features[:, channel])
                for channel, head in enumerate(self.heads)
            ],
            dim=1,
        )


def decouple_cnn_mod(nch=10, filters_per_channel=8):
    """Notebook-style factory for the paper's grouped, per-channel CNN."""
    return DecoupledCNN(n_ch=nch, filters_per_channel=filters_per_channel)
