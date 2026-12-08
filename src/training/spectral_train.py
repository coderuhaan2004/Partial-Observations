"""Training and prediction for models that consume the cached PSD grids.

SpectralGNN and SpectralConcatMLP use the same (batch, n_su, 32, n_ch) input
and chronological loaders as CEL-CNN (training.CEL.make_cel_loaders), so all
three are compared on identical samples. The protocol also matches the other
runners: pos-weighted BCE from the training labels, checkpoint selection by
validation F1 at a 0.5 threshold.

Two additions are specific to these models:

* SU dropout: with probability ``su_dropout`` a training sample loses one
  random SU. This teaches fusion to cope with an SU that fails or is blind.
* Auxiliary local loss (SpectralGNN only): every SU's local head is also
  trained on the global labels, so each SU remains a usable detector on its
  own and its token stays interpretable as local occupancy evidence.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from training.ConcatMLP.spectral_concat_mlp import SpectralConcatMLP
from training.GNN.spectral_gnn import SpectralGNN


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


def build_spectral_model(name, su_locations, n_ch=10):
    variant = SPECTRAL_MODEL_VARIANTS[name]
    if variant["architecture"] == "gnn":
        return SpectralGNN(su_locations, n_ch=n_ch, fusion=variant["fusion"])
    return SpectralConcatMLP(n_su=len(su_locations), n_ch=n_ch)


def sample_su_mask(batch_size, n_su, drop_probability, generator=None):
    """Return (batch, n_su) availability; each row loses at most one SU."""
    mask = torch.ones(batch_size, n_su, dtype=torch.bool)
    if drop_probability <= 0 or n_su < 2:
        return mask
    dropped_rows = torch.rand(batch_size, generator=generator) < drop_probability
    dropped_su = torch.randint(n_su, (batch_size,), generator=generator)
    mask[dropped_rows, dropped_su[dropped_rows]] = False
    return mask


def _forward(model, spectra, su_mask, with_local):
    if with_local:
        return model(spectra, su_mask=su_mask, return_local=True)
    return model(spectra, su_mask=su_mask), None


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
    """Train a PSD-grid model and keep the best validation-F1 weights."""
    device = cfg["device"]
    model = model.to(device)
    positives = train_labels.sum(dim=0).clamp(min=1)
    negatives = (1 - train_labels).sum(dim=0).clamp(min=1)
    pos_weight = (negatives / positives).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    local_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    with_local = aux_weight > 0
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["n_epochs"]
    )
    generator = torch.Generator().manual_seed(cfg.get("seed", 42))

    history = []
    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, cfg["n_epochs"] + 1):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for spectra, targets in train_loader:
            su_mask = sample_su_mask(
                spectra.shape[0], spectra.shape[1], su_dropout, generator
            ).to(device)
            spectra = spectra.to(device=device, dtype=torch.float32)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits, local_logits = _forward(model, spectra, su_mask, with_local)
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

        scores, labels, val_loss = predict_spectral_scores(
            model, val_loader, device, criterion=criterion
        )
        val_f1 = f1_score(
            labels.reshape(-1),
            (scores >= 0.5).astype(np.int32).reshape(-1),
            zero_division=0,
        )
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / batch_count,
            "val_loss": val_loss,
            "val_f1": float(val_f1),
        })
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % cfg["log_every"] == 0:
            print(
                f"[{name}] epoch {epoch}/{cfg['n_epochs']} "
                f"val loss={val_loss:.4f} val F1={val_f1:.4f}"
            )
    model.load_state_dict(best_state)
    return model, history, best_state


@torch.no_grad()
def predict_spectral_scores(
    model, loader, device, su_available=None, criterion=None, local=False
):
    """Return sigmoid scores, labels, and mean loss for a PSD-grid model.

    su_available: optional sequence of n_su booleans applied to every sample,
    used to evaluate SU-failure scenarios. With local=True the scores are
    the per-SU local-head probabilities, shaped (N, n_su, n_ch).
    """
    model.eval()
    scores = []
    labels = []
    loss_total = 0.0
    batch_count = 0
    for spectra, targets in loader:
        spectra = spectra.to(device=device, dtype=torch.float32)
        su_mask = None
        if su_available is not None:
            su_mask = torch.as_tensor(
                su_available, dtype=torch.bool, device=device
            ).expand(spectra.shape[0], -1)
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
