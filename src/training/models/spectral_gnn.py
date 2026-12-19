"""Spectral graph fusion network for collaborative wideband sensing.

SpectralGNN combines the two ideas that work in this repository:

1. From CEL-CNN: every SU runs the same convolutional encoder on its own
   PSD grid, so each (SU, channel) pair gets a spectral embedding ("token")
   and a local occupancy logit.
2. From STGNN: SUs exchange information over a graph whose edges carry the
   physical SU distances.

Unlike CEL's probability averaging, fusion is learned per channel. For every
channel, SU tokens attend to each other (one graph-attention round with a
distance prior), then a reliability score decides how much each SU
contributes to the global decision. An SU that cannot see a PU therefore
does not dilute the evidence of an SU that can. Missing SUs are removed with
``su_mask``, so the same weights work when an SU fails.

Input: ``spectra`` with shape (batch, n_su, 32, n_ch), the PSD grid cached by
SpectrumDataset(include_cnn_features=True). The code is kept compatible with
Python 3.6 / PyTorch 1.10 so that it can be benchmarked on a Jetson Nano.
"""

import math

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


PSD_SCALE_DB = 10.0


def reference_to_noise_floor(psd_grid):
    """Express each SU frame in units of 10 dB above its median PSD bin.

    psd_grid: (..., bins, n_ch) in dB. Tones occupy a few bins, so the median
    bin of a frame estimates its noise floor. This removes receiver-gain drift
    without hiding absolute signal levels across channels (unlike per-frame
    z-scoring of channel means).
    """
    floor = psd_grid.flatten(start_dim=-2).median(dim=-1).values
    return (psd_grid - floor[..., None, None]) / PSD_SCALE_DB


class SpectralTokenEncoder(nn.Module):
    """Shared per-SU encoder: PSD grid (32 bins x n_ch) -> one token per channel.

    Kernels span three neighbouring channels, so adjacent-band leakage is
    visible to every token. Max-pooling over frequency bins mirrors the
    max-bin tone detector used by the SU hardware.
    """

    def __init__(self, n_ch=10, token_dim=32, filters=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, filters, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(filters),
            nn.ReLU(),
            nn.Conv2d(filters, 2 * filters, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(2 * filters),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(4, 1)),
            nn.Conv2d(2 * filters, 2 * filters, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(2 * filters),
            nn.ReLU(),
        )
        self.project = nn.Linear(4 * filters, token_dim)
        # Band-specific bias, the lightweight analogue of CEL's channel branches.
        self.channel_embedding = nn.Parameter(torch.zeros(n_ch, token_dim))

    def forward(self, psd_grid):
        """psd_grid: (batch, 32, n_ch) -> tokens (batch, n_ch, token_dim)."""
        features = self.features(psd_grid.unsqueeze(1))
        pooled = torch.cat(
            [features.max(dim=2).values, features.mean(dim=2)], dim=1
        )
        tokens = self.project(pooled.transpose(1, 2))
        return F.relu(tokens + self.channel_embedding)


class DistanceAwareSUAttention(nn.Module):
    """One graph-attention round among the SUs observing the same channel."""

    def __init__(self, token_dim=32, hidden_dim=64):
        super().__init__()
        self.query = nn.Linear(token_dim, token_dim)
        self.key = nn.Linear(token_dim, token_dim)
        self.value = nn.Linear(token_dim, token_dim)
        self.output = nn.Linear(token_dim, token_dim)
        # Learned strength of the "closer SUs matter more" prior.
        self.distance_scale = nn.Parameter(torch.tensor(1.0))
        self.norm1 = nn.LayerNorm(token_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, token_dim),
        )
        self.norm2 = nn.LayerNorm(token_dim)

    def forward(self, tokens, log_edge_weights, su_mask):
        """
        tokens:           (batch, n_ch, n_su, token_dim)
        log_edge_weights: (n_su, n_su) log of row-normalised inverse distances
        su_mask:          (batch, n_su) True where the SU reported a frame
        """
        scale = 1.0 / math.sqrt(tokens.shape[-1])
        scores = torch.matmul(
            self.query(tokens), self.key(tokens).transpose(-1, -2)
        ) * scale
        scores = scores + self.distance_scale * log_edge_weights
        scores = scores.masked_fill(~su_mask[:, None, None, :], float("-inf"))
        attention = torch.softmax(scores, dim=-1)
        messages = self.output(torch.matmul(attention, self.value(tokens)))
        tokens = self.norm1(tokens + messages)
        return self.norm2(tokens + self.feed_forward(tokens))


class SpectralGNN(nn.Module):
    """Per-SU spectral encoders with learned, mask-aware cross-SU fusion.

    fusion="attention" uses graph attention and reliability pooling;
    fusion="mean" averages available SU tokens (ablation of learned fusion).
    """

    def __init__(
        self,
        su_locations,
        n_ch=10,
        token_dim=32,
        filters=16,
        fusion="attention",
    ):
        super().__init__()
        if fusion not in ("attention", "mean"):
            raise ValueError("fusion must be 'attention' or 'mean'")
        locations = torch.as_tensor(np.asarray(su_locations, dtype=np.float32))
        distances = torch.cdist(locations, locations)
        inverse = 1.0 / (distances + 1e-3)
        inverse.fill_diagonal_(0.0)
        edge_weights = inverse / inverse.sum(dim=1, keepdim=True)
        # Self-edges get the largest neighbour weight so an SU never ignores itself.
        edge_weights = edge_weights + torch.diag(edge_weights.max(dim=1).values)
        self.register_buffer("log_edge_weights", torch.log(edge_weights))
        centred = locations - locations.mean(dim=0)
        self.register_buffer(
            "normalised_locations", centred / (centred.abs().max() + 1e-6)
        )

        self.n_su = locations.shape[0]
        self.n_ch = n_ch
        self.fusion = fusion
        self.encoder = SpectralTokenEncoder(n_ch, token_dim, filters)
        self.local_head = nn.Linear(token_dim, 1)
        self.location_embedding = nn.Linear(2, token_dim)
        self.su_attention = DistanceAwareSUAttention(token_dim)
        self.reliability = nn.Linear(token_dim, 1)
        # Mixes neighbouring channels after fusion (leakage, PU channel pairs).
        self.channel_mixer = nn.Conv1d(token_dim, token_dim, kernel_size=3, padding=1)
        self.global_head = nn.Linear(token_dim, 1)

    def encode_su(self, psd_grid):
        """Run on one SU: (batch, 32, n_ch) dB grid -> (batch, n_ch, token_dim)."""
        return self.encoder(reference_to_noise_floor(psd_grid))

    def local_logits(self, tokens):
        """Per-SU occupancy logits from tokens shaped (..., n_ch, token_dim)."""
        return self.local_head(tokens).squeeze(-1)

    def fuse(self, tokens, su_mask):
        """Fusion-centre step: tokens (batch, n_su, n_ch, d) -> logits (batch, n_ch)."""
        available = su_mask[:, :, None, None].to(tokens.dtype)
        if self.fusion == "mean":
            fused = (tokens * available).sum(dim=1) / available.sum(dim=1).clamp(min=1)
        else:
            tokens = tokens + self.location_embedding(self.normalised_locations)[
                None, :, None, :
            ]
            tokens = self.su_attention(
                tokens.transpose(1, 2), self.log_edge_weights, su_mask
            )
            reliability = self.reliability(tokens).squeeze(-1)
            reliability = reliability.masked_fill(~su_mask[:, None, :], float("-inf"))
            weights = torch.softmax(reliability, dim=-1)
            fused = (weights.unsqueeze(-1) * tokens).sum(dim=2)
        fused = fused + F.relu(self.channel_mixer(fused.transpose(1, 2))).transpose(1, 2)
        return self.global_head(fused).squeeze(-1)

    def forward(self, spectra, su_mask=None, return_local=False):
        """
        spectra: (batch, n_su, 32, n_ch) PSD grids in dB
        su_mask: optional (batch, n_su) bool, True where an SU is available
        Returns global logits (batch, n_ch), plus local logits
        (batch, n_su, n_ch) when return_local is True.
        """
        batch, n_su, bins, n_ch = spectra.shape
        if n_su != self.n_su or n_ch != self.n_ch:
            raise ValueError(
                "Expected {} SUs and {} channels, got {} and {}".format(
                    self.n_su, self.n_ch, n_su, n_ch
                )
            )
        if su_mask is None:
            su_mask = torch.ones(batch, n_su, dtype=torch.bool, device=spectra.device)
        tokens = self.encode_su(spectra.reshape(batch * n_su, bins, n_ch))
        tokens = tokens.reshape(batch, n_su, n_ch, -1)
        logits = self.fuse(tokens, su_mask)
        if return_local:
            return logits, self.local_logits(tokens)
        return logits
