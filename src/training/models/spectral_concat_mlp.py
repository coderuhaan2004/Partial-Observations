"""Centralised concatenation baseline on per-channel PSD windows.

The original ConcatMLP flattens 32 handcrafted features per SU, in which the
PSD of each channel is reduced to its mean and z-scored within the frame.
That discards the narrow-band peak that identifies a PU tone. This variant
keeps the concatenation idea (the fusion centre sees every SU's raw
measurement) but changes the input and the weight sharing:

* input is the same 32-bin PSD grid used by CEL-CNN and SpectralGNN,
  referenced to each frame's noise floor;
* one MLP is shared by all channels: channel c is classified from the PSD
  of channels c-1, c, c+1 at all SUs, plus a learned channel bias.

Missing SUs are zero-filled after noise-floor referencing (i.e. "no power
above the floor"), because a concatenation model has no masking mechanism.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.models.spectral_gnn import reference_to_noise_floor


class SpectralConcatMLP(nn.Module):
    def __init__(self, n_su=3, n_ch=10, bins=32, hidden_dim=64, context=1):
        super().__init__()
        self.n_su = n_su
        self.n_ch = n_ch
        self.context = context
        window_width = 2 * context + 1
        self.classifier = nn.Sequential(
            nn.Linear(n_su * bins * window_width, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.channel_bias = nn.Parameter(torch.zeros(n_ch))

    def forward(self, spectra, su_mask=None):
        """spectra: (batch, n_su, bins, n_ch) dB -> logits (batch, n_ch)."""
        batch, n_su, bins, n_ch = spectra.shape
        if n_su != self.n_su or n_ch != self.n_ch:
            raise ValueError(
                "Expected {} SUs and {} channels, got {} and {}".format(
                    self.n_su, self.n_ch, n_su, n_ch
                )
            )
        normalised = reference_to_noise_floor(spectra)
        if su_mask is not None:
            normalised = normalised * su_mask[:, :, None, None].to(normalised.dtype)
        padded = F.pad(normalised, (self.context, self.context))
        # (batch, n_su, bins, n_ch, window) -> (batch, n_ch, n_su * bins * window)
        windows = padded.unfold(dimension=3, size=2 * self.context + 1, step=1)
        windows = windows.permute(0, 3, 1, 2, 4).reshape(batch, n_ch, -1)
        return self.classifier(windows).squeeze(-1) + self.channel_bias
