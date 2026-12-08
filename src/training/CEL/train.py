"""Local training and weight collaboration for the paper-style grouped CNN."""

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Subset, TensorDataset

from training.CEL.cnn_models import DecoupledCNN


_GROUPED_MODULES = ("conv2.", "bn2.", "conv3.", "bn3.", "conv4.", "bn4.")


def make_cel_loaders(dataset, cfg):
    """Create chronological CNN loaders from a SpectrumDataset's cached PSDs."""
    if dataset.cnn_features is None:
        raise ValueError(
            "SpectrumDataset must be created with include_cnn_features=True"
        )
    count = len(dataset)
    test_count = int(count * cfg["test_split"])
    val_count = int(count * cfg["val_split"])
    train_count = count - val_count - test_count
    if min(train_count, val_count, test_count) < 1:
        raise ValueError("The aligned dataset is too small for train/val/test")

    cnn_dataset = TensorDataset(dataset.cnn_features, dataset.labels)
    kwargs = {
        "batch_size": cfg["batch_size"],
        "num_workers": cfg.get("num_workers", 0),
        "pin_memory": cfg["device"] == "cuda",
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(
        Subset(cnn_dataset, range(train_count)),
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.get("seed", 42)),
        **kwargs,
    )
    val_loader = DataLoader(
        Subset(cnn_dataset, range(train_count, train_count + val_count)),
        shuffle=False,
        **kwargs,
    )
    test_loader = DataLoader(
        Subset(cnn_dataset, range(train_count + val_count, count)),
        shuffle=False,
        **kwargs,
    )
    return train_loader, val_loader, test_loader, train_count, val_count, test_count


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
def _collect_predictions(models, loader, device, criterion=None):
    probabilities = []
    majority_votes = []
    labels = []
    loss_total = 0.0
    loss_batches = 0
    for spectra, targets in loader:
        if spectra.shape[1] != len(models):
            raise ValueError(
                "The number of local CNNs must match the SU dimension"
            )
        spectra = spectra.to(device=device, dtype=torch.float32)
        targets_device = targets.to(device)
        logits = torch.stack(
            [
                model(spectra[:, node].unsqueeze(1))
                for node, model in enumerate(models)
            ],
            dim=1,
        )
        if criterion is not None:
            loss_total += sum(
                criterion(logits[:, node], targets_device).item()
                for node in range(len(models))
            ) / len(models)
            loss_batches += 1
        probabilities.append(torch.sigmoid(logits).mean(dim=1).cpu().numpy())
        majority_votes.append(
            (logits >= 0).sum(dim=1).gt(len(models) / 2).cpu().numpy()
        )
        labels.append(targets.numpy())

    return (
        np.concatenate(probabilities),
        np.concatenate(majority_votes),
        np.concatenate(labels),
        loss_total / loss_batches if loss_batches else None,
    )


def train_cel_models(train_loader, val_loader, train_labels, cfg):
    """Train one CNN per SU and collaborate after each full local epoch."""
    device = cfg["device"]
    n_ch = train_labels.shape[1]
    positives = train_labels.sum(dim=0).clamp(min=1)
    negatives = (1 - train_labels).sum(dim=0).clamp(min=1)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=(negatives / positives).to(device)
    )

    # Local DecoupledCNN model for each SU
    models = [
        DecoupledCNN(n_ch=n_ch).to(device)
        for _ in range(cfg["n_su"])
    ]

    # Optimizer for each SU
    optimizers = [
        torch.optim.SGD(
            model.parameters(),
            lr=0.05,
            momentum=0.9,
            weight_decay=cfg["weight_decay"],
        )
        for model in models
    ]

    best_f1 = -1.0
    best_states = None
    history = []
    for epoch in range(1, cfg["n_epochs"] + 1):
        learning_rate = 0.05 * 0.2 ** (epoch // 20)
        for optimizer in optimizers:
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = learning_rate

        ## Sequentially Train each local model
        for model in models:
            model.train()
        total_loss = 0.0
        batch_count = 0
        for spectra, targets in train_loader:
            spectra = spectra.to(device=device, dtype=torch.float32)
            targets = targets.to(device)
            for node, (model, optimizer) in enumerate(zip(models, optimizers)):
                optimizer.zero_grad()
                logits = model(spectra[:, node].unsqueeze(1))
                loss = criterion(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
            batch_count += 1

        ## Aggregate weights after each epoch
        aggregate_cel_models(models)
        for model in models:
            model.eval()
        scores, _, labels, val_loss = _collect_predictions(
            models, val_loader, device, criterion
        )
        val_f1 = f1_score(
            labels.reshape(-1),
            (scores >= 0.5).astype(np.int32).reshape(-1),
            zero_division=0,
        )
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / (batch_count * len(models)),
            "val_loss": val_loss,
            "val_f1": float(val_f1),
        })
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_states = [
                copy.deepcopy(model.state_dict()) for model in models
            ]
        if epoch == 1 or epoch % cfg["log_every"] == 0:
            print(
                f"[CEL-CNN] epoch {epoch}/{cfg['n_epochs']} "
                f"val loss={val_loss:.4f} val F1={val_f1:.4f}"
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
