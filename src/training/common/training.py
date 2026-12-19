"""Training, prediction and checkpoint loading for every model.

One module for both scenarios. All models share the same protocol: BCE
weighted by the training-label class balance, one pass over the training
loader per epoch, and the weights with the best validation F1 at the 0.5
confidence threshold are kept (``_train_with_selection``). What differs is
one epoch of training:

* CEL-CNN (paper baseline): one DecoupledCNN per SU trained with SGD, local
  weights collaborated (averaged) after every epoch, probability-mean fusion.
* PSD-grid models (SpectralGNN, SpectralConcatMLP and the two SpectralGNN
  ablations): AdamW with cosine decay, random single-SU dropout, and for
  SpectralGNN an auxiliary loss on every SU's local head.
* Handcrafted-feature models (STGNN, ConcatMLP, scenario 1 only): AdamW on
  the 32 per-SU features.

Loaders yield ``(inputs, labels)`` or ``(inputs, labels, available)``, where
``available`` is a (batch, n_su) mask of the SUs that observed each sample
(scenario 2: one moving SU). Without it every SU is treated as available.
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from training.metrics.classification import f1_at_threshold, sigmoid
from training.models.cel_cnn import DecoupledCNN
from training.models.concat_mlp import ConcatMLP
from training.models.spectral_concat_mlp import SpectralConcatMLP
from training.models.spectral_gnn import SpectralGNN
from training.models.stgnn import STGNN


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

# name -> how to build and train it. The two ablations isolate learned fusion
# and SU-dropout training; everything else is shared with SpectralGNN.
SPECTRAL_MODEL_VARIANTS = {
    "SpectralGNN": {
        "architecture": "gnn",
        "fusion": "attention",
        "su_dropout": 0.15,
        "aux_weight": 0.3,
        "checkpoint": "spectral_gnn_best.pt",
    },
    "SpectralGNN-MeanFusion": {
        "architecture": "gnn",
        "fusion": "mean",
        "su_dropout": 0.15,
        "aux_weight": 0.3,
        "checkpoint": "spectral_gnn_mean_fusion_best.pt",
    },
    "SpectralGNN-NoSUDropout": {
        "architecture": "gnn",
        "fusion": "attention",
        "su_dropout": 0.0,
        "aux_weight": 0.3,
        "checkpoint": "spectral_gnn_no_su_dropout_best.pt",
    },
    "SpectralConcatMLP": {
        "architecture": "concat",
        "su_dropout": 0.15,
        "aux_weight": 0.0,
        "checkpoint": "spectral_concat_mlp_best.pt",
    },
}

FEATURE_MODELS = ("STGNN", "ConcatMLP")

CHECKPOINT_FILES = {
    "STGNN": "stgnn_best.pt",
    "ConcatMLP": "concat_mlp_best.pt",
    "CEL-CNN": "cel_cnn_best.pt",
    **{
        name: variant["checkpoint"]
        for name, variant in SPECTRAL_MODEL_VARIANTS.items()
    },
}


def build_spectral_model(name, su_locations, n_ch=10):
    variant = SPECTRAL_MODEL_VARIANTS[name]
    if variant["architecture"] == "gnn":
        return SpectralGNN(su_locations, n_ch=n_ch, fusion=variant["fusion"])
    return SpectralConcatMLP(n_su=len(su_locations), n_ch=n_ch)


def build_feature_model(name, cfg):
    if name == "STGNN":
        return STGNN(
            input_dim=cfg["input_dim"],
            latent_dim=cfg["latent_dim"],
            n_su=cfg["n_su"],
            n_ch=cfg["n_ch"],
            n_rounds=cfg["n_rounds"],
        )
    if name == "ConcatMLP":
        return ConcatMLP(
            input_dim=cfg["input_dim"], n_su=cfg["n_su"], n_ch=cfg["n_ch"]
        )
    raise ValueError(f"Unknown feature model: {name}")


def count_parameters(*models):
    return sum(p.numel() for model in models for p in model.parameters())


# ---------------------------------------------------------------------------
# Run setup: device, PU logs, splits and loaders
# ---------------------------------------------------------------------------

def resolve_device(cfg):
    """Check the requested device and print it."""
    device = cfg["device"]
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Enable a GPU or use "
                "--device cpu."
            )
        print(f"Training device: cuda ({torch.cuda.get_device_name(0)})")
    elif device == "cpu":
        print("Training device: cpu")
    else:
        raise ValueError(f"Unsupported training device: {device}")
    return device


def load_pu_log(path):
    """Read a PU event log stored as a JSON list or as JSON lines."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        records = json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError(f"PU log must contain a list of event objects: {path}")
    return records


def chronological_splits(count, cfg):
    """Train/val/test index arrays: the first 70 %, next 15 %, last 15 %."""
    test_count = int(count * cfg["test_split"])
    val_count = int(count * cfg["val_split"])
    train_count = count - val_count - test_count
    if min(train_count, val_count, test_count) < 1:
        raise ValueError("The aligned dataset is too small for train/val/test")
    indices = np.arange(count)
    return {
        "train": indices[:train_count],
        "val": indices[train_count:train_count + val_count],
        "test": indices[train_count + val_count:],
    }


def make_loaders(dataset, splits, cfg):
    """Shuffled training loader and ordered validation / test loaders."""
    kwargs = {
        "batch_size": cfg["batch_size"],
        "num_workers": cfg.get("num_workers", 0),
        "pin_memory": cfg["device"] == "cuda",
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(
        Subset(dataset, splits["train"].tolist()),
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.get("seed", 42)),
        **kwargs,
    )
    val_loader = DataLoader(
        Subset(dataset, splits["val"].tolist()), shuffle=False, **kwargs
    )
    test_loader = DataLoader(
        Subset(dataset, splits["test"].tolist()), shuffle=False, **kwargs
    )
    return train_loader, val_loader, test_loader


def psd_grid_dataset(dataset):
    """(PSD grids, labels) of a SpectrumDataset built with CNN features."""
    if dataset.cnn_features is None:
        raise ValueError(
            "SpectrumDataset must be created with include_cnn_features=True"
        )
    return TensorDataset(dataset.cnn_features, dataset.labels)


# ---------------------------------------------------------------------------
# Shared loss and best-validation-F1 loop
# ---------------------------------------------------------------------------

def pos_weighted_bce(train_labels, device, reduction="mean"):
    """BCE with each channel's positives weighted by negatives / positives."""
    positives = train_labels.sum(dim=0).clamp(min=1)
    negatives = (1 - train_labels).sum(dim=0).clamp(min=1)
    return nn.BCEWithLogitsLoss(
        pos_weight=(negatives / positives).to(device), reduction=reduction
    )


def _train_with_selection(name, cfg, train_epoch, validate, snapshot):
    """Run the epochs and return (history, best snapshot by validation F1).

    train_epoch(epoch) -> mean training loss
    validate()         -> (scores, labels, mean validation loss)
    snapshot()         -> copy of the current weights
    """
    history = []
    best_f1 = -1.0
    best = snapshot()
    for epoch in range(1, cfg["n_epochs"] + 1):
        train_loss = train_epoch(epoch)
        scores, labels, val_loss = validate()
        val_f1 = f1_at_threshold(scores, labels)
        history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_f1": val_f1,
        })
        if val_f1 > best_f1:
            best_f1 = val_f1
            best = snapshot()
        if epoch == 1 or epoch % cfg["log_every"] == 0:
            print(
                f"[{name}] epoch {epoch}/{cfg['n_epochs']} "
                f"val loss={val_loss:.4f} val F1={val_f1:.4f}"
            )
    return history, best


def _available_mask(batch, shape, device):
    """The optional (batch, n_su) availability mask, all True if absent."""
    if len(batch) > 2:
        return batch[2].to(device)
    return torch.ones(shape, dtype=torch.bool, device=device)


# ---------------------------------------------------------------------------
# CEL-CNN: one CNN per SU with weight collaboration
# ---------------------------------------------------------------------------

_GROUPED_MODULES = ("conv2.", "bn2.", "conv3.", "bn3.", "conv4.", "bn4.")


def aggregate_cel_models(models):
    """Average shared weights and matching channel branches across SUs."""
    if not models:
        raise ValueError("At least one local model is required")
    reference = models[0]
    if any(
        model.n_ch != reference.n_ch
        or model.filters_per_channel != reference.filters_per_channel
        for model in models[1:]
    ):
        raise ValueError("Collaborating CNNs must have matching architectures")
    states = [model.state_dict() for model in models]
    merged = copy.deepcopy(states[0])

    for name, reference_value in merged.items():
        values = [state[name] for state in states]
        if name.startswith(_GROUPED_MODULES):
            if reference_value.ndim == 0:
                merged[name] = torch.stack(values).max(dim=0).values
            else:
                n_ch = reference.n_ch
                branch_width = reference_value.shape[0] // n_ch
                grouped = torch.stack(values).reshape(
                    len(models),
                    n_ch,
                    branch_width,
                    *reference_value.shape[1:],
                )
                merged[name] = grouped.mean(dim=0).reshape_as(reference_value)
        else:
            if reference_value.is_floating_point():
                merged[name] = torch.stack(values).mean(dim=0)
            else:
                merged[name] = torch.stack(values).max(dim=0).values

    for model in models:
        model.load_state_dict(merged)


@torch.no_grad()
def _collect_predictions(models, loader, device, criterion=None, per_su=False):
    """Fused probabilities, majority votes, labels and mean loss.

    Only available SUs contribute to the loss and to the fused decision. With
    per_su=True the first item is instead every SU model's probabilities,
    shaped (N, n_su, n_ch).
    """
    probabilities = []
    majority_votes = []
    labels = []
    loss_total = 0.0
    loss_batches = 0
    for batch in loader:
        spectra, targets = batch[0], batch[1]
        if spectra.shape[1] != len(models):
            raise ValueError(
                "The number of local CNNs must match the SU dimension"
            )
        spectra = spectra.to(device=device, dtype=torch.float32)
        targets_device = targets.to(device)
        available = _available_mask(batch, spectra.shape[:2], device)
        logits = torch.stack(
            [
                model(spectra[:, node].unsqueeze(1))
                for node, model in enumerate(models)
            ],
            dim=1,
        )
        if criterion is not None:
            loss_total += criterion(
                logits[available],
                targets_device[:, None, :].expand_as(logits)[available],
            ).item()
            loss_batches += 1
        if per_su:
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
        else:
            weights = available[:, :, None].to(logits.dtype)
            probabilities.append(
                ((torch.sigmoid(logits) * weights).sum(dim=1) / weights.sum(dim=1))
                .cpu().numpy()
            )
        majority_votes.append(
            ((logits >= 0) & available[:, :, None]).sum(dim=1)
            .gt(available.sum(dim=1, keepdim=True) / 2).cpu().numpy()
        )
        labels.append(targets.numpy())

    return (
        np.concatenate(probabilities),
        np.concatenate(majority_votes),
        np.concatenate(labels),
        loss_total / loss_batches if loss_batches else None,
    )


def train_cel_models(train_loader, val_loader, train_labels, cfg):
    """Train one CNN per SU and collaborate after each full local epoch.

    A local model trains only on the samples its SU observed.
    """
    device = cfg["device"]
    criterion = pos_weighted_bce(train_labels, device)
    models = [
        DecoupledCNN(n_ch=train_labels.shape[1]).to(device)
        for _ in range(cfg["n_su"])
    ]
    optimizers = [
        torch.optim.SGD(
            model.parameters(),
            lr=0.05,
            momentum=0.9,
            weight_decay=cfg["weight_decay"],
        )
        for model in models
    ]

    def train_epoch(epoch):
        learning_rate = 0.05 * 0.2 ** (epoch // 20)
        for optimizer in optimizers:
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate
        for model in models:
            model.train()
        total_loss = 0.0
        loss_count = 0
        for batch in train_loader:
            spectra = batch[0].to(device=device, dtype=torch.float32)
            targets = batch[1].to(device)
            available = batch[2].to(device) if len(batch) > 2 else None
            for node, (model, optimizer) in enumerate(zip(models, optimizers)):
                rows = slice(None) if available is None else available[:, node]
                # BatchNorm needs at least two samples in training mode.
                if available is not None and int(rows.sum()) < 2:
                    continue
                optimizer.zero_grad()
                loss = criterion(
                    model(spectra[rows, node].unsqueeze(1)), targets[rows]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
                loss_count += 1
        aggregate_cel_models(models)
        for model in models:
            model.eval()
        return total_loss / max(1, loss_count)

    def validate():
        scores, _, labels, val_loss = _collect_predictions(
            models, val_loader, device, criterion
        )
        return scores, labels, val_loss

    history, best_states = _train_with_selection(
        "CEL-CNN",
        cfg,
        train_epoch,
        validate,
        lambda: [copy.deepcopy(model.state_dict()) for model in models],
    )
    for model, state in zip(models, best_states):
        model.load_state_dict(state)
    return models, history, best_states


@torch.no_grad()
def evaluate_cel_models(models, loader, device):
    """Return soft probability fusion, paper-style majority vote, and labels."""
    for model in models:
        model.eval()
    scores, majority_vote, labels, _ = _collect_predictions(
        models, loader, device
    )
    return scores, majority_vote.astype(np.int32), labels


@torch.no_grad()
def cel_probabilities_per_su(models, loader, device):
    """Each SU model's probabilities, shaped (N, n_su, n_ch)."""
    for model in models:
        model.eval()
    return _collect_predictions(models, loader, device, per_su=True)[0]


# ---------------------------------------------------------------------------
# PSD-grid models: SpectralGNN, SpectralConcatMLP and ablations
# ---------------------------------------------------------------------------

def sample_su_mask(batch_size, n_su, drop_probability, generator=None):
    """Return (batch, n_su) availability; each row loses at most one SU."""
    mask = torch.ones(batch_size, n_su, dtype=torch.bool)
    if drop_probability <= 0 or n_su < 2:
        return mask
    dropped_rows = torch.rand(batch_size, generator=generator) < drop_probability
    dropped_su = torch.randint(n_su, (batch_size,), generator=generator)
    mask[dropped_rows, dropped_su[dropped_rows]] = False
    return mask


def fit_spectral_model(
    model,
    train_loader,
    val_loader,
    train_labels,
    cfg,
    name,
    su_dropout=0.0,
    aux_weight=0.0,
):
    """Train a PSD-grid model and keep the best validation-F1 weights.

    su_dropout: probability that a training sample loses one random SU, so
    fusion learns to cope with an SU that fails or is blind. It never removes
    a sample's last available SU.
    aux_weight: weight of the auxiliary loss that trains every SU's local
    head on the global labels (SpectralGNN only).
    """
    device = cfg["device"]
    model = model.to(device)
    criterion = pos_weighted_bce(train_labels, device)
    local_criterion = pos_weighted_bce(train_labels, device, reduction="none")
    with_local = aux_weight > 0
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["n_epochs"]
    )
    generator = torch.Generator().manual_seed(cfg.get("seed", 42))

    def train_epoch(epoch):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            spectra, targets = batch[0], batch[1]
            su_mask = sample_su_mask(
                spectra.shape[0], spectra.shape[1], su_dropout, generator
            )
            if len(batch) > 2:
                available = batch[2]
                kept = su_mask & available
                su_mask = torch.where(kept.any(dim=1, keepdim=True), kept, available)
            su_mask = su_mask.to(device)
            spectra = spectra.to(device=device, dtype=torch.float32)
            targets = targets.to(device)
            optimizer.zero_grad()
            if with_local:
                logits, local_logits = model(
                    spectra, su_mask=su_mask, return_local=True
                )
            else:
                logits = model(spectra, su_mask=su_mask)
            loss = criterion(logits, targets)
            if with_local:
                local_loss = local_criterion(
                    local_logits, targets[:, None, :].expand_as(local_logits)
                ).mean(dim=-1)
                weights = su_mask.to(local_loss.dtype)
                loss = loss + aux_weight * (local_loss * weights).sum() / weights.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            batch_count += 1
        scheduler.step()
        return total_loss / batch_count

    history, best_state = _train_with_selection(
        name,
        cfg,
        train_epoch,
        lambda: predict_spectral_scores(model, val_loader, device, criterion=criterion),
        lambda: copy.deepcopy(model.state_dict()),
    )
    model.load_state_dict(best_state)
    return model, history, best_state


@torch.no_grad()
def predict_spectral_scores(
    model, loader, device, su_available=None, criterion=None, local=False
):
    """Return sigmoid scores, labels, and mean loss for a PSD-grid model.

    su_available: optional sequence of n_su booleans applied to every sample,
    used to evaluate SU-failure scenarios; combined with the loader's own
    availability mask when it has one. With local=True the scores are the
    per-SU local-head probabilities, shaped (N, n_su, n_ch).
    """
    model.eval()
    scores = []
    labels = []
    loss_total = 0.0
    batch_count = 0
    for batch in loader:
        spectra, targets = batch[0], batch[1]
        spectra = spectra.to(device=device, dtype=torch.float32)
        su_mask = None
        if su_available is not None:
            su_mask = torch.as_tensor(
                su_available, dtype=torch.bool, device=device
            ).expand(spectra.shape[0], -1)
        if len(batch) > 2:
            available = batch[2].to(device)
            su_mask = available if su_mask is None else su_mask & available
        if local:
            _, logits = model(spectra, su_mask=su_mask, return_local=True)
        else:
            logits = model(spectra, su_mask=su_mask)
        if criterion is not None:
            loss_total += criterion(logits, targets.to(device)).item()
            batch_count += 1
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(targets.numpy())
    return (
        np.concatenate(scores),
        np.concatenate(labels),
        loss_total / batch_count if batch_count else None,
    )


# ---------------------------------------------------------------------------
# Handcrafted-feature models: STGNN and ConcatMLP (scenario 1)
# ---------------------------------------------------------------------------

def feature_forward(model, su_available=None):
    """forward(features, edge_weights); a missing SU reports zero features,
    because these models have no masking mechanism."""
    keep = (
        None if su_available is None
        else torch.tensor(su_available, dtype=torch.float32)
    )

    def forward(features, edge_weights):
        if keep is not None:
            features = features * keep.to(features.device)[None, :, None]
        return model(features, edge_weights[0])

    return forward


@torch.no_grad()
def predict_feature_scores(loader, forward, device, criterion=None):
    """Sigmoid scores, labels and mean loss over (features, labels, edges)."""
    logits = []
    labels = []
    total_loss = 0.0
    batch_count = 0
    for features, target, edge_weights in loader:
        batch_logits = forward(features.to(device), edge_weights.to(device))
        if criterion is not None:
            total_loss += criterion(batch_logits, target.to(device)).item()
            batch_count += 1
        logits.append(batch_logits.cpu().numpy())
        labels.append(target.numpy())
    return (
        sigmoid(np.concatenate(logits)),
        np.concatenate(labels),
        total_loss / batch_count if batch_count else None,
    )


def fit_feature_model(model, train_loader, val_loader, train_labels, cfg, name):
    """Train STGNN or ConcatMLP and keep the best validation-F1 weights."""
    device = cfg["device"]
    model = model.to(device)
    criterion = pos_weighted_bce(train_labels, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )

    def train_epoch(epoch):
        model.train()
        loss_total = 0.0
        batches = 0
        for features, labels, edge_weights in train_loader:
            optimizer.zero_grad()
            loss = criterion(
                model(features.to(device), edge_weights[0].to(device)),
                labels.to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_total += loss.item()
            batches += 1
        # Validate in inference mode: both models use Dropout/BatchNorm.
        model.eval()
        return loss_total / batches

    history, best_state = _train_with_selection(
        name,
        cfg,
        train_epoch,
        lambda: predict_feature_scores(
            val_loader, feature_forward(model), device, criterion
        ),
        lambda: copy.deepcopy(model.state_dict()),
    )
    model.load_state_dict(best_state)
    return model, history, best_state


# ---------------------------------------------------------------------------
# Train, or load saved weights instead
# ---------------------------------------------------------------------------

def load_checkpoint(pretrained_dir, name):
    """Return saved best weights for a model, or None when it must be trained."""
    if pretrained_dir is None:
        return None
    path = Path(pretrained_dir) / CHECKPOINT_FILES[name]
    if not path.is_file():
        return None
    print(f"[{name}] loading {path}; training skipped")
    return torch.load(path, map_location="cpu")


def fit_or_load_cel(train_loader, val_loader, train_labels, cfg, pretrained_dir):
    """(models, history, states); history is [] when weights were loaded."""
    states = load_checkpoint(pretrained_dir, "CEL-CNN")
    if states is None:
        return train_cel_models(train_loader, val_loader, train_labels, cfg)
    models = [DecoupledCNN(n_ch=cfg["n_ch"]).to(cfg["device"]) for _ in states]
    for model, state in zip(models, states):
        model.load_state_dict(state)
    return models, [], states


def fit_or_load_spectral(
    name, su_locations, train_loader, val_loader, train_labels, cfg, pretrained_dir
):
    """(model, history, state); history is [] when weights were loaded."""
    variant = SPECTRAL_MODEL_VARIANTS[name]
    model = build_spectral_model(name, su_locations, cfg["n_ch"])
    state = load_checkpoint(pretrained_dir, name)
    if state is None:
        return fit_spectral_model(
            model,
            train_loader,
            val_loader,
            train_labels,
            cfg,
            name,
            su_dropout=variant["su_dropout"],
            aux_weight=variant["aux_weight"],
        )
    model.load_state_dict(state)
    return model.to(cfg["device"]), [], state


def fit_or_load_feature(
    name, train_loader, val_loader, train_labels, cfg, pretrained_dir
):
    """(model, history, state); history is [] when weights were loaded."""
    model = build_feature_model(name, cfg)
    state = load_checkpoint(pretrained_dir, name)
    if state is None:
        return fit_feature_model(
            model, train_loader, val_loader, train_labels, cfg, name
        )
    model.load_state_dict(state)
    return model.to(cfg["device"]), [], state
