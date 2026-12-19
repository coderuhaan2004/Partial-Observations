"""Inference-ready wrappers for every sensing model in the repository.

Each benchmark entry exposes:
* ``build()`` -> a torch.nn.Module returning occupancy probabilities;
* ``example_inputs(batch_size)`` -> the tuple of tensors it consumes;
* optional ``components``: the parts that run on an SU device and on the
  fusion centre in a distributed deployment;
* the number of bytes each SU must report per sensing decision.

Kept compatible with Python 3.6 and PyTorch 1.10 (Jetson Nano, JetPack 4.6).
"""

import os

import torch
import torch.nn as nn

from training.models.cel_cnn import DecoupledCNN
from training.models.concat_mlp import ConcatMLP
from training.models.spectral_concat_mlp import SpectralConcatMLP
from training.config import CFG, SU_LOCATIONS
from training.models.stgnn import STGNN, compute_edge_weights
from training.models.spectral_gnn import SpectralGNN


N_SU = CFG["n_su"]
N_CH = CFG["n_ch"]
PSD_BINS = 32
FLOAT_BYTES = 4
LOCATIONS = [SU_LOCATIONS[name] for name in ("su1", "su2", "su3")]


class ProbabilityOutput(nn.Module):
    """Apply a sigmoid so that every benchmarked model returns probabilities."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *inputs):
        return torch.sigmoid(self.model(*inputs))


class CELEnsemble(nn.Module):
    """The three CEL-CNN SU models with probability-mean fusion."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, spectra):
        probabilities = [
            torch.sigmoid(model(spectra[:, node].unsqueeze(1)))
            for node, model in enumerate(self.models)
        ]
        return torch.stack(probabilities, dim=1).mean(dim=1)


class SpectralGNNSUEncoder(nn.Module):
    """The part of SpectralGNN that runs on one SU: PSD grid -> tokens."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, psd_grid):
        return self.model.encode_su(psd_grid)


class SpectralGNNFusion(nn.Module):
    """The part of SpectralGNN that runs at the fusion centre."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, su_mask):
        return torch.sigmoid(self.model.fuse(tokens, su_mask))


def _node_features(batch_size):
    return torch.randn(batch_size, N_SU, CFG["input_dim"])


def _edge_weights():
    return torch.tensor(compute_edge_weights(LOCATIONS))


def _psd_grids(batch_size):
    return 54.0 + 3.0 * torch.randn(batch_size, N_SU, PSD_BINS, N_CH)


def _load_state(module, checkpoint_dir, filename):
    """Load saved weights when available; latency does not depend on them."""
    if checkpoint_dir is None:
        return False
    path = os.path.join(checkpoint_dir, filename)
    if not os.path.isfile(path):
        return False
    state = torch.load(path, map_location="cpu")
    if isinstance(state, list):
        for model, model_state in zip(module.models, state):
            model.load_state_dict(model_state)
    else:
        module.load_state_dict(state)
    return True


def _stgnn():
    return STGNN(
        input_dim=CFG["input_dim"],
        latent_dim=CFG["latent_dim"],
        n_su=N_SU,
        n_ch=N_CH,
        n_rounds=CFG["n_rounds"],
    )


def _spectral_gnn_components(model):
    return {
        "per-SU encoder": {
            "module": SpectralGNNSUEncoder(model),
            "inputs": lambda b: (_psd_grids(b)[:, 0],),
        },
        "fusion centre": {
            "module": SpectralGNNFusion(model),
            "inputs": lambda b: (
                torch.randn(b, N_SU, N_CH, model.encoder.project.out_features),
                torch.ones(b, N_SU, dtype=torch.bool),
            ),
        },
    }


def _model_entries():
    """Return name -> entry; builders are lazy so unused models cost nothing."""
    return {
        "STGNN": {
            "build": lambda: ProbabilityOutput(_stgnn()),
            "checkpoint": "stgnn_best.pt",
            "inputs": lambda b: (_node_features(b), _edge_weights()),
            "report": "32 handcrafted features (float32) per SU",
            "report_bytes_per_su": CFG["input_dim"] * FLOAT_BYTES,
        },
        "ConcatMLP": {
            "build": lambda: ProbabilityOutput(
                ConcatMLP(input_dim=CFG["input_dim"], n_su=N_SU, n_ch=N_CH)
            ),
            "checkpoint": "concat_mlp_best.pt",
            "inputs": lambda b: (_node_features(b), _edge_weights()),
            "report": "32 handcrafted features (float32) per SU",
            "report_bytes_per_su": CFG["input_dim"] * FLOAT_BYTES,
        },
        "CEL-CNN": {
            "build": lambda: CELEnsemble([DecoupledCNN(n_ch=N_CH) for _ in range(N_SU)]),
            "checkpoint": "cel_cnn_best.pt",
            "inputs": lambda b: (_psd_grids(b),),
            "report": "10 occupancy probabilities (float32) per SU",
            "report_bytes_per_su": N_CH * FLOAT_BYTES,
            "components": lambda module: {
                "per-SU model": {
                    "module": ProbabilityOutput(module.models[0]),
                    "inputs": lambda b: (_psd_grids(b)[:, :1],),
                },
            },
        },
        "SpectralGNN": {
            "build": lambda: ProbabilityOutput(SpectralGNN(LOCATIONS, n_ch=N_CH)),
            "checkpoint": "spectral_gnn_best.pt",
            "inputs": lambda b: (_psd_grids(b),),
            "report": "10 x 32 channel tokens (float32) per SU",
            "report_bytes_per_su": N_CH * 32 * FLOAT_BYTES,
            "components": lambda module: _spectral_gnn_components(module.model),
        },
        "SpectralGNN-MeanFusion": {
            "build": lambda: ProbabilityOutput(
                SpectralGNN(LOCATIONS, n_ch=N_CH, fusion="mean")
            ),
            "checkpoint": "spectral_gnn_mean_fusion_best.pt",
            "inputs": lambda b: (_psd_grids(b),),
            "report": "10 x 32 channel tokens (float32) per SU",
            "report_bytes_per_su": N_CH * 32 * FLOAT_BYTES,
        },
        "SpectralConcatMLP": {
            "build": lambda: ProbabilityOutput(SpectralConcatMLP(n_su=N_SU, n_ch=N_CH)),
            "checkpoint": "spectral_concat_mlp_best.pt",
            "inputs": lambda b: (_psd_grids(b),),
            "report": "32 x 10 PSD grid (float32) per SU",
            "report_bytes_per_su": PSD_BINS * N_CH * FLOAT_BYTES,
        },
    }


MODEL_NAMES = tuple(_model_entries())


def build_benchmark_models(names, checkpoint_dir=None):
    """Return name -> dict(module, inputs, components, metadata) in eval mode."""
    entries = _model_entries()
    models = {}
    for name in names:
        entry = entries[name]
        module = entry["build"]()
        loaded = _load_state(
            module if name == "CEL-CNN" else module.model,
            checkpoint_dir,
            entry["checkpoint"],
        )
        module.eval()
        components = entry["components"](module) if "components" in entry else {}
        for component in components.values():
            component["module"].eval()
        models[name] = {
            "module": module,
            "inputs": entry["inputs"],
            "components": components,
            "weights": "checkpoint" if loaded else "random initialisation",
            "report": entry["report"],
            "report_bytes_per_su": entry["report_bytes_per_su"],
        }
    return models
