"""Train sensing baselines and write paper-style result figures."""

import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import auc, f1_score, precision_score, recall_score, roc_curve
from torch.utils.data import DataLoader, Subset

from training.CEL.cnn_models import DecoupledCNN
from training.CEL.train import (
    evaluate_cel_models,
    make_cel_loaders,
    train_cel_models,
)
from training.ConcatMLP.model import ConcatMLP
from training.config import CFG, SU_LOCATIONS
from training.dataloaders import JsonlFrameIndex, SpectrumDataset
from training.evaluation import evaluate_prediction_file, fuse_local_decisions
from training.GNN.graph import STGNN
from training.spectral_train import (
    SPECTRAL_MODEL_VARIANTS,
    build_spectral_model,
    fit_spectral_model,
    predict_spectral_scores,
)


MODEL_NAMES = ("STGNN", "ConcatMLP", "CEL-CNN") + tuple(SPECTRAL_MODEL_VARIANTS)

METHOD_COLORS = {
    "STGNN": "red",
    "ConcatMLP": "deepskyblue",
    "CEL-CNN": "darkorange",
    "SpectralGNN": "forestgreen",
    "SpectralGNN-MeanFusion": "mediumpurple",
    "SpectralGNN-NoSUDropout": "olive",
    "SpectralConcatMLP": "teal",
    "ED-OR": "dimgray",
    "ED-Majority": "silver",
}

CHECKPOINT_FILES = {
    "STGNN": "stgnn_best.pt",
    "ConcatMLP": "concat_mlp_best.pt",
    "CEL-CNN": "cel_cnn_best.pt",
    **{
        name: variant["checkpoint"]
        for name, variant in SPECTRAL_MODEL_VARIANTS.items()
    },
}

# Which SUs report in each robustness scenario (SU1, SU2, SU3).
SU_SCENARIOS = (
    ("all SUs", (True, True, True)),
    ("without SU1", (False, True, True)),
    ("without SU2", (True, False, True)),
    ("without SU3", (True, True, False)),
    ("only SU1", (True, False, False)),
    ("only SU2", (False, True, False)),
    ("only SU3", (False, False, True)),
)

# Columns of the handcrafted node features holding the SU detector decisions.
LOCAL_DETECTION_FEATURES = slice(20, 30)


def _resolve_files(data_dir, prefix, supplied_files, suffixes):
    if supplied_files:
        paths = [
            Path(path) if Path(path).is_absolute() else data_dir / path
            for path in supplied_files
        ]
    else:
        paths = []
        for index in range(1, 4):
            matches = sorted(
                path
                for suffix in suffixes
                for path in data_dir.glob(f"{prefix}-{index:03d}*.{suffix}")
            )
            if not matches:
                raise FileNotFoundError(
                    f"No {prefix}-{index:03d} dataset found in {data_dir}"
                )
            if len(matches) != 1:
                raise ValueError(
                    f"Found multiple {prefix}-{index:03d} datasets in {data_dir}; "
                    f"select one with --{prefix}-files"
                )
            paths.append(matches[0])
    if len(paths) != 3:
        raise ValueError(f"Exactly three {prefix} dataset files are required")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Dataset file(s) not found: {', '.join(missing)}")
    return paths


def _load_pu_log(path):
    text = path.read_text(encoding="utf-8")
    try:
        records = json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError(f"PU log must contain a list of event objects: {path}")
    return records


def _make_loaders(dataset, cfg):
    count = len(dataset)
    test_count = int(count * cfg["test_split"])
    val_count = int(count * cfg["val_split"])
    train_count = count - val_count - test_count
    if min(train_count, val_count, test_count) < 1:
        raise ValueError("The aligned dataset is too small for train/val/test splits")

    kwargs = {
        "batch_size": cfg["batch_size"],
        "num_workers": cfg.get("num_workers", 0),
        "pin_memory": cfg["device"] == "cuda",
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(
        Subset(dataset, range(train_count)),
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        **kwargs,
    )
    val_loader = DataLoader(
        Subset(dataset, range(train_count, train_count + val_count)),
        shuffle=False,
        **kwargs,
    )
    test_loader = DataLoader(
        Subset(dataset, range(train_count + val_count, count)),
        shuffle=False,
        **kwargs,
    )
    return train_loader, val_loader, test_loader, train_count, val_count, test_count


def _loss_for(train_labels, device):
    positives = train_labels.sum(dim=0).clamp(min=1)
    negatives = (1 - train_labels).sum(dim=0).clamp(min=1)
    return nn.BCEWithLogitsLoss(pos_weight=(negatives / positives).to(device))


def _train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    loss_total = 0.0
    batches = 0
    for features, labels, edge_weights in loader:
        features = features.to(device)
        labels = labels.to(device)
        edge_weights = edge_weights[0].to(device)
        optimizer.zero_grad()
        loss = criterion(model(features, edge_weights), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        loss_total += loss.item()
        batches += 1
    return loss_total / batches


@torch.no_grad()
def _collect_logits(loader, forward, device, criterion=None):
    logits = []
    labels = []
    total_loss = 0.0
    batch_count = 0
    for features, target, edge_weights in loader:
        features = features.to(device)
        target_device = target.to(device)
        batch_logits = forward(features, edge_weights.to(device))
        if criterion is not None:
            total_loss += criterion(batch_logits, target_device).item()
            batch_count += 1
        logits.append(batch_logits.cpu().numpy())
        labels.append(target.numpy())
    mean_loss = total_loss / batch_count if batch_count else None
    return np.concatenate(logits), np.concatenate(labels), mean_loss


def _model_forward(model, features, edge_weights):
    return model(features, edge_weights[0])


def _classification_metrics(scores, labels):
    labels = labels.astype(np.int32)
    predictions = (scores >= 0.5).astype(np.int32)
    truth = labels.reshape(-1)
    predicted = predictions.reshape(-1)
    per_channel_pd = []
    per_channel_pfa = []
    for channel in range(labels.shape[1]):
        channel_truth = labels[:, channel]
        channel_predictions = predictions[:, channel]
        positives = int(np.sum(channel_truth == 1))
        negatives = int(np.sum(channel_truth == 0))
        detected = int(np.sum((channel_predictions == 1) & (channel_truth == 1)))
        false_alarms = int(
            np.sum((channel_predictions == 1) & (channel_truth == 0))
        )
        per_channel_pd.append(detected / positives if positives else None)
        per_channel_pfa.append(false_alarms / negatives if negatives else None)

    valid_pd = [value for value in per_channel_pd if value is not None]
    valid_pfa = [value for value in per_channel_pfa if value is not None]
    return {
        "accuracy": float(np.mean(predicted == truth)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "pd": float(np.mean(valid_pd)) if valid_pd else None,
        "pfa": float(np.mean(valid_pfa)) if valid_pfa else None,
        "per_channel_pd": per_channel_pd,
        "per_channel_pfa": per_channel_pfa,
    }


def _record_validation(history, epoch, train_loss, val_loss, logits, labels):
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
    metrics = _classification_metrics(scores, labels)
    history.append({
        "epoch": epoch,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "val_accuracy": metrics["accuracy"],
        "val_f1": metrics["f1"],
        "val_pd": metrics["pd"],
        "val_pfa": metrics["pfa"],
    })
    return metrics


def _fit_model(model, train_loader, val_loader, train_labels, cfg, name):
    device = cfg["device"]
    model = model.to(device)
    criterion = _loss_for(train_labels, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    history = []
    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, cfg["n_epochs"] + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, criterion, device)
        # Validate in inference mode: STGNN and ConcatMLP use Dropout/BatchNorm.
        model.eval()
        logits, labels, val_loss = _collect_logits(
            val_loader,
            lambda x, e: _model_forward(model, x, e),
            device,
            criterion,
        )
        metrics = _record_validation(
            history, epoch, train_loss, val_loss, logits, labels
        )
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % cfg["log_every"] == 0:
            print(
                f"[{name}] epoch {epoch}/{cfg['n_epochs']} "
                f"val accuracy={metrics['accuracy']:.4f} "
                f"val F1={metrics['f1']:.4f}"
            )
    model.load_state_dict(best_state)
    return model, history, best_state


def _plot_convergence(histories, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for method, history in histories.items():
        epochs = [row["epoch"] for row in history]
        axes[0].plot(
            epochs,
            [row["train_loss"] for row in history],
            color=METHOD_COLORS[method],
            linestyle="-",
            label=f"{method} train",
        )
        axes[0].plot(
            epochs,
            [row["val_loss"] for row in history],
            color=METHOD_COLORS[method],
            linestyle="--",
            label=f"{method} validation",
        )
        axes[1].plot(
            epochs,
            [100 * row["val_f1"] for row in history],
            color=METHOD_COLORS[method],
            label=method,
        )
    axes[0].set_xlabel("Training epoch")
    axes[0].set_ylabel("Weighted BCE loss")
    axes[0].set_title("Training and validation loss")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()
    axes[1].set_xlabel("Training epoch")
    axes[1].set_ylabel("Validation F1 (%)")
    axes[1].set_title("Validation F1")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_test_metrics_comparison(test_metrics, parameter_counts, output_path):
    metric_names = (
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("accuracy", "Accuracy"),
        ("pd", "Mean PD"),
        ("pfa", "Mean PFA"),
    )
    methods = tuple(test_metrics)
    positions = np.arange(len(metric_names))
    width = 0.8 / len(methods)
    fig, axis = plt.subplots(figsize=(11, 5.5))
    for model_index, method in enumerate(methods):
        values = [
            test_metrics[method][key] or 0.0
            for key, _ in metric_names
        ]
        bars = axis.bar(
            positions + (model_index - (len(methods) - 1) / 2) * width,
            values,
            width,
            label=f"{method} ({parameter_counts[method]:,} params)",
            color=METHOD_COLORS[method],
        )
        for bar, value in zip(bars, values):
            axis.annotate(
                f"{value:.4f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=45,
            )
    axis.set_xticks(positions, [label for _, label in metric_names])
    axis.set_ylabel("Score")
    axis.set_title(
        "Test-set performance"
        if len(methods) == 1
        else "Test-set performance comparison"
    )
    axis.set_ylim(0, 1.12)
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_per_channel_rate(test_metrics, rate_name, title, output_path):
    methods = tuple(test_metrics)
    channel_count = len(test_metrics[methods[0]][rate_name])
    channels = np.arange(channel_count)
    width = 0.8 / len(methods)
    fig, axis = plt.subplots(figsize=(11, 5.5))
    for model_index, method in enumerate(methods):
        raw_values = test_metrics[method][rate_name]
        values = np.asarray(
            [np.nan if value is None else value for value in raw_values],
            dtype=float,
        )
        offsets = channels + (model_index - (len(methods) - 1) / 2) * width
        bars = axis.bar(
            offsets,
            np.nan_to_num(values, nan=0.0),
            width,
            label=method,
            color=METHOD_COLORS[method],
        )
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                axis.annotate(
                    f"{value:.3f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=90,
                )
    axis.set_xticks(channels, [f"Ch {channel}" for channel in channels])
    axis.set_ylabel(title)
    axis.set_title(f"Per-channel {title} — Test Set")
    axis.set_ylim(0, 1.12)
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_roc(scores_by_method, labels, output_path):
    truth = labels.astype(np.int32).reshape(-1)
    if np.unique(truth).size != 2:
        raise ValueError(
            "The chronological test split must contain both occupied and "
            "vacant channel labels to compute an ROC curve"
        )
    fig, axis = plt.subplots(figsize=(6, 5))
    for method, scores in scores_by_method.items():
        false_alarm, detection, _ = roc_curve(
            truth, scores.reshape(-1), drop_intermediate=False
        )
        area = auc(false_alarm, detection)
        axis.plot(
            100 * false_alarm,
            100 * detection,
            color=METHOD_COLORS[method],
            label=f"{method} (AUC={area:.3f})",
        )
    axis.set_xlabel("Probability of false alarm (%)")
    axis.set_ylabel("Probability of detection (%)")
    axis.set_title("Test-set ROC")
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 100)
    axis.grid(True, alpha=0.35)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _snr_conditioned_roc(snr_db, labels, scores_by_method, output_path):
    finite = np.isfinite(snr_db)
    channel_snr = np.max(np.where(finite, snr_db, -np.inf), axis=1)
    channel_snr[~finite.any(axis=1)] = np.nan

    truth = labels.astype(np.int32).reshape(-1)
    measured_snr = channel_snr.reshape(-1)
    eligible = np.isfinite(measured_snr)
    measured_snr = measured_snr[eligible]
    truth = truth[eligible]
    scores = {
        method: values.reshape(-1)[eligible]
        for method, values in scores_by_method.items()
    }
    if measured_snr.size == 0:
        print("No finite test SNR values; skipping SNR-conditioned ROC plot.")
        return {
            "eligible_test_channels": 0,
            "all_test_channels": int(labels.size),
            "groups": [],
            "skipped_reason": "No finite SNR measurements in the test split.",
        }

    edges = np.unique(np.quantile(measured_snr, [0, 1 / 3, 2 / 3, 1]))
    if edges.size < 2:
        group_indices = np.zeros(measured_snr.shape, dtype=np.int64)
        group_count = 1
    else:
        group_indices = np.searchsorted(edges[1:-1], measured_snr, side="right")
        group_count = edges.size - 1

    colors = plt.colormaps["viridis"](
        np.linspace(0.12, 0.88, max(group_count, 1))
    )
    line_styles = ("-", "--")
    fig, axes = plt.subplots(
        1,
        len(scores_by_method),
        figsize=(6 * len(scores_by_method), 5),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    groups = []
    for group_index in range(group_count):
        selected = group_indices == group_index
        group_truth = truth[selected]
        group_snr = measured_snr[selected]
        group = {
            "snr_min_db": float(group_snr.min()),
            "snr_max_db": float(group_snr.max()),
            "test_channels": int(selected.sum()),
            "positive_channels": int(group_truth.sum()),
            "negative_channels": int((group_truth == 0).sum()),
            "models": {},
        }
        has_both_classes = np.unique(group_truth).size == 2
        for model_index, (method, method_scores) in enumerate(scores.items()):
            axis = axes[0, model_index]
            if not has_both_classes:
                group["models"][method] = {
                    "auc": None,
                    "skipped_reason": (
                        "SNR group does not contain both occupied and vacant "
                        "test channels."
                    ),
                }
                continue
            false_alarm, detection, _ = roc_curve(
                group_truth,
                method_scores[selected],
                drop_intermediate=False,
            )
            area = float(auc(false_alarm, detection))
            label = (
                f"{group['snr_min_db']:.1f} to {group['snr_max_db']:.1f} dB "
                f"(AUC={area:.3f}, n={group['test_channels']})"
            )
            axis.plot(
                100 * false_alarm,
                100 * detection,
                color=colors[group_index],
                linestyle=line_styles[model_index % len(line_styles)],
                label=label,
            )
            group["models"][method] = {"auc": area}
        groups.append(group)

    for model_index, method in enumerate(scores_by_method):
        axis = axes[0, model_index]
        axis.set_title(method)
        axis.set_xlabel("Probability of false alarm (%)")
        axis.set_xlim(0, 100)
        axis.set_ylim(0, 100)
        axis.grid(True, alpha=0.35)
        if axis.lines:
            axis.legend(fontsize="small")
        else:
            axis.text(
                0.5,
                0.5,
                "No SNR group contains both classes",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    axes[0, 0].set_ylabel("Probability of detection (%)")
    fig.suptitle("Test ROC by measured SNR")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    return {
        "eligible_test_channels": int(measured_snr.size),
        "all_test_channels": int(labels.size),
        "coverage": float(measured_snr.size / max(1, labels.size)),
        "snr_aggregation": "maximum finite per-channel SNR across the three SUs",
        "grouping": "three quantile bins over finite test SNR measurements",
        "groups": groups,
        "interpretation": (
            "ROC is conditional on channels with finite logged SNR. If the "
            "hardware logger records SNR only after local detection, these "
            "curves are censored and must not be interpreted as an uncensored "
            "SNR sweep."
        ),
    }


def _snr_trend(snr_db, labels, scores_by_method, output_path):
    finite = np.isfinite(snr_db)
    channel_snr = np.max(
        np.where(finite, snr_db, -np.inf), axis=1
    )
    channel_snr[~finite.any(axis=1)] = np.nan
    positive = labels.astype(bool) & np.isfinite(channel_snr)
    values = channel_snr[positive]
    if values.size == 0:
        print(
            "No occupied test channels have finite logged SNR; "
            "skipping detection-vs-SNR plot."
        )
        return None

    edges = np.unique(np.quantile(values, np.linspace(0, 1, 9)))
    if edges.size < 2:
        bin_indices = np.zeros(values.shape, dtype=np.int64)
        bin_count = 1
    else:
        bin_indices = np.searchsorted(edges[1:-1], values, side="right")
        bin_count = edges.size - 1

    bin_centers = []
    bin_counts = []
    method_pd = {method: [] for method in scores_by_method}
    for index in range(bin_count):
        selected = positive.copy()
        selected[positive] = bin_indices == index
        snr_values = channel_snr[selected]
        bin_centers.append(float(np.median(snr_values)))
        bin_counts.append(int(selected.sum()))
        for method, scores in scores_by_method.items():
            method_pd[method].append(
                float(np.mean(scores[selected] >= 0.5))
            )

    fig, axis = plt.subplots(figsize=(7, 5))
    for method, detections in method_pd.items():
        axis.plot(
            bin_centers,
            100 * np.asarray(detections),
            marker="o",
            color=METHOD_COLORS[method],
            label=method,
        )
    axis.set_xlabel("Maximum finite logged SNR across SUs (dB)")
    axis.set_ylabel("Probability of detection (%)")
    axis.set_title("Detection trend by logged SNR")
    axis.set_ylim(0, 100)
    axis.grid(True, alpha=0.35)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return {
        "finite_snr_positive_test_channels": int(values.size),
        "all_positive_test_channels": int(labels.astype(bool).sum()),
        "coverage": float(values.size / max(1, labels.astype(bool).sum())),
        "aggregation": "maximum finite per-channel SNR across the three SUs",
        "bin_centers_db": bin_centers,
        "positive_counts": bin_counts,
        "pd": method_pd,
        "interpretation": (
            "Conditional trend over occupied channels with finite logged SNR. "
            "The hardware logger may omit SNR for channels below its detector "
            "threshold, so this is not a controlled or uncensored SNR sweep."
        ),
    }


def _sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def _load_checkpoint(pretrained_dir, name):
    """Return saved best weights for a model, or None when it must be trained."""
    if pretrained_dir is None:
        return None
    path = Path(pretrained_dir) / CHECKPOINT_FILES[name]
    if not path.is_file():
        return None
    print(f"[{name}] loading {path}; training skipped")
    return torch.load(path, map_location="cpu")


def _fit_or_load(name, model, fit, pretrained_dir, device):
    """Train with fit(model), or load the checkpoint found in pretrained_dir."""
    state = _load_checkpoint(pretrained_dir, name)
    if state is None:
        return fit(model)
    model.load_state_dict(state)
    return model.to(device), [], state


def _masked_feature_forward(model, su_available):
    """STGNN/ConcatMLP cannot mask nodes, so a missing SU reports zero features."""
    keep = torch.tensor(su_available, dtype=torch.float32)
    return lambda features, edge_weights: _model_forward(
        model, features * keep.to(features.device)[None, :, None], edge_weights
    )


@torch.no_grad()
def _cel_probabilities_per_su(models, loader, device):
    """Return each SU model's probabilities, shaped (N, n_su, n_ch)."""
    for model in models:
        model.eval()
    probabilities = []
    for spectra, _ in loader:
        spectra = spectra.to(device=device, dtype=torch.float32)
        probabilities.append(torch.stack(
            [
                torch.sigmoid(model(spectra[:, node].unsqueeze(1)))
                for node, model in enumerate(models)
            ],
            dim=1,
        ).cpu().numpy())
    return np.concatenate(probabilities)


def _rates(scores, labels):
    metrics = _classification_metrics(scores, labels)
    return {key: metrics[key] for key in ("f1", "pd", "pfa")}


def _plot_su_scenarios(scenario_metrics, output_path):
    methods = list(next(iter(scenario_metrics.values())))
    scenarios = list(scenario_metrics)
    positions = np.arange(len(scenarios))
    width = 0.8 / len(methods)
    fig, axis = plt.subplots(figsize=(max(11, 1.8 * len(scenarios)), 5.5))
    for model_index, method in enumerate(methods):
        values = [
            scenario_metrics[scenario][method]["f1"] or 0.0
            for scenario in scenarios
        ]
        axis.bar(
            positions + (model_index - (len(methods) - 1) / 2) * width,
            values,
            width,
            label=method,
            color=METHOD_COLORS.get(method, "gray"),
        )
    axis.set_xticks(positions, scenarios)
    axis.set_ylabel("Test F1")
    axis.set_title("Sensing with failed or isolated SUs")
    axis.set_ylim(0, 1.05)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _plot_pd_at_fixed_pfa(extended_metrics, output_path):
    models = extended_metrics["models"]
    names = list(models)
    targets = list(next(iter(models.values()))["pd_at_pfa_from_test_roc"])
    positions = np.arange(len(targets))
    width = 0.8 / len(names)
    fig, axis = plt.subplots(figsize=(9, 5))
    for model_index, name in enumerate(names):
        values = [models[name]["pd_at_pfa_from_test_roc"][key] for key in targets]
        axis.bar(
            positions + (model_index - (len(names) - 1) / 2) * width,
            values,
            width,
            label=name,
            color=METHOD_COLORS.get(name, "gray"),
        )
    axis.set_xticks(
        positions,
        [f"PFA = {float(key.rsplit('_', 1)[1]):.0%}" for key in targets],
    )
    axis.set_ylabel("Probability of detection")
    axis.set_title("Test PD at a fixed false-alarm rate")
    axis.set_ylim(0, 1.05)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_comparison(
    data_dir,
    output_dir,
    su_files=None,
    pu_files=None,
    overrides=None,
    models=None,
    pretrained_dir=None,
):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    selected_models = tuple(MODEL_NAMES if models is None else models)
    if not selected_models:
        raise ValueError("Select at least one model to train")
    if len(set(selected_models)) != len(selected_models):
        raise ValueError("Model selections must not contain duplicates")
    unknown_models = set(selected_models) - set(MODEL_NAMES)
    if unknown_models:
        raise ValueError(
            f"Unknown model(s): {', '.join(sorted(unknown_models))}"
        )
    cfg = {"seed": 42, **CFG, **(overrides or {})}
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
    if cfg["n_su"] != 3 or cfg["n_ch"] != 10:
        raise ValueError("This comparison expects exactly 3 SUs and 10 channels")

    output_dir.mkdir(parents=True, exist_ok=True)

    su_paths = _resolve_files(data_dir, "su", su_files, ("jsonl",))
    pu_paths = _resolve_files(data_dir, "pu", pu_files, ("json", "jsonl"))

    su_indexes = [JsonlFrameIndex(path) for path in su_paths]
    pu_logs = [_load_pu_log(path) for path in pu_paths]
    spectral_models = [
        name for name in selected_models if name in SPECTRAL_MODEL_VARIANTS
    ]
    uses_psd_grid = "CEL-CNN" in selected_models or bool(spectral_models)
    dataset = SpectrumDataset(
        su_indexes,
        pu_logs,
        SU_LOCATIONS,
        include_cnn_features=uses_psd_grid,
    )
    print(f"Aligned dataset: {len(dataset):,} samples")
    print(
        "Finite SNR entries: "
        f"{int(torch.isfinite(dataset.snr_db).sum()):,}/"
        f"{dataset.snr_db.numel():,}"
    )

    sample_count = len(dataset)
    n_test = int(sample_count * cfg["test_split"])
    n_val = int(sample_count * cfg["val_split"])
    n_train = sample_count - n_val - n_test
    if min(n_train, n_val, n_test) < 1:
        raise ValueError("The aligned dataset is too small for train/val/test")
    train_labels = dataset.labels[:n_train]
    # Copy: DataLoader workers started with spawn/forkserver move the dataset
    # tensors to shared memory, which would invalidate a NumPy view.
    test_labels = dataset.labels[n_train + n_val:].numpy().copy()
    su_locations = [SU_LOCATIONS[name] for name in ("su1", "su2", "su3")]

    histories = {}
    states = {}
    parameter_counts = {}
    scores_by_method = {}
    val_scores_by_method = {}
    # scenario name -> model name -> test scores with some SUs unavailable
    scenario_scores = {scenario: {} for scenario, _ in SU_SCENARIOS}
    baseline_models = {"STGNN", "ConcatMLP"}
    if baseline_models.intersection(selected_models):
        (
            train_loader,
            val_loader,
            test_loader,
            baseline_train_count,
            baseline_val_count,
            baseline_test_count,
        ) = _make_loaders(dataset, cfg)
        if (baseline_train_count, baseline_val_count, baseline_test_count) != (
            n_train,
            n_val,
            n_test,
        ):
            raise RuntimeError("Baseline data split does not match configured split")

        baseline_builders = {
            "STGNN": lambda: STGNN(
                input_dim=cfg["input_dim"],
                latent_dim=cfg["latent_dim"],
                n_su=cfg["n_su"],
                n_ch=cfg["n_ch"],
                n_rounds=cfg["n_rounds"],
            ),
            "ConcatMLP": lambda: ConcatMLP(
                input_dim=cfg["input_dim"],
                n_su=cfg["n_su"],
                n_ch=cfg["n_ch"],
            ),
        }
        for seed_offset, name in enumerate(("STGNN", "ConcatMLP")):
            if name not in selected_models:
                continue
            torch.manual_seed(cfg["seed"] + seed_offset)
            model, history, state = _fit_or_load(
                name,
                baseline_builders[name](),
                lambda model, name=name: _fit_model(
                    model, train_loader, val_loader, train_labels, cfg, name
                ),
                pretrained_dir,
                device,
            )
            model.eval()
            logits, labels, _ = _collect_logits(
                test_loader, lambda x, e: _model_forward(model, x, e), device
            )
            if not np.array_equal(labels, test_labels):
                raise RuntimeError("Selected model test samples do not match")
            val_logits, _, _ = _collect_logits(
                val_loader, lambda x, e: _model_forward(model, x, e), device
            )
            scores_by_method[name] = _sigmoid(logits)
            val_scores_by_method[name] = _sigmoid(val_logits)
            for scenario, su_available in SU_SCENARIOS:
                scenario_logits, _, _ = _collect_logits(
                    test_loader, _masked_feature_forward(model, su_available), device
                )
                scenario_scores[scenario][name] = _sigmoid(scenario_logits)
            histories[name] = history
            states[CHECKPOINT_FILES[name]] = state
            parameter_counts[name] = sum(
                parameter.numel() for parameter in model.parameters()
            )

    cel_majority_vote_metrics = None
    if uses_psd_grid:
        (
            cnn_train_loader,
            cnn_val_loader,
            cnn_test_loader,
            cnn_train_count,
            cnn_val_count,
            cnn_test_count,
        ) = make_cel_loaders(dataset, cfg)
        if (cnn_train_count, cnn_val_count, cnn_test_count) != (
            n_train,
            n_val,
            n_test,
        ):
            raise RuntimeError("PSD-grid data split does not match configured split")

    if "CEL-CNN" in selected_models:
        torch.manual_seed(cfg["seed"] + 2)
        cel_states = _load_checkpoint(pretrained_dir, "CEL-CNN")
        if cel_states is None:
            cel_models, cel_history, cel_states = train_cel_models(
                cnn_train_loader,
                cnn_val_loader,
                train_labels,
                cfg,
            )
        else:
            cel_models = [
                DecoupledCNN(n_ch=cfg["n_ch"]).to(device) for _ in cel_states
            ]
            for model, state in zip(cel_models, cel_states):
                model.load_state_dict(state)
            cel_history = []
        cel_scores, cel_majority_vote, cel_labels = evaluate_cel_models(
            cel_models, cnn_test_loader, device
        )
        if not np.array_equal(test_labels, cel_labels):
            raise RuntimeError("Selected model test samples do not match")
        scores_by_method["CEL-CNN"] = cel_scores
        val_scores_by_method["CEL-CNN"] = evaluate_cel_models(
            cel_models, cnn_val_loader, device
        )[0]
        per_su_probabilities = _cel_probabilities_per_su(
            cel_models, cnn_test_loader, device
        )
        for scenario, su_available in SU_SCENARIOS:
            scenario_scores[scenario]["CEL-CNN"] = per_su_probabilities[
                :, list(su_available)
            ].mean(axis=1)
        histories["CEL-CNN"] = cel_history
        states[CHECKPOINT_FILES["CEL-CNN"]] = cel_states
        parameter_counts["CEL-CNN"] = sum(
            parameter.numel()
            for model in cel_models
            for parameter in model.parameters()
        )
        cel_majority_vote_metrics = _classification_metrics(
            cel_majority_vote.astype(float),
            test_labels,
        )

    for seed_offset, name in enumerate(spectral_models, start=3):
        variant = SPECTRAL_MODEL_VARIANTS[name]
        torch.manual_seed(cfg["seed"] + seed_offset)
        model, history, state = _fit_or_load(
            name,
            build_spectral_model(name, su_locations, cfg["n_ch"]),
            lambda model, name=name, variant=variant: fit_spectral_model(
                model,
                cnn_train_loader,
                cnn_val_loader,
                train_labels,
                cfg,
                name,
                su_dropout=variant["su_dropout"],
                aux_weight=variant["aux_weight"],
            ),
            pretrained_dir,
            device,
        )
        scores, labels, _ = predict_spectral_scores(model, cnn_test_loader, device)
        if not np.array_equal(labels, test_labels):
            raise RuntimeError("Selected model test samples do not match")
        scores_by_method[name] = scores
        val_scores_by_method[name] = predict_spectral_scores(
            model, cnn_val_loader, device
        )[0]
        for scenario, su_available in SU_SCENARIOS:
            scenario_scores[scenario][name] = predict_spectral_scores(
                model, cnn_test_loader, device, su_available=su_available
            )[0]
        histories[name] = history
        states[variant["checkpoint"]] = state
        parameter_counts[name] = sum(
            parameter.numel() for parameter in model.parameters()
        )

    test_metrics = {
        method: _classification_metrics(scores, test_labels)
        for method, scores in scores_by_method.items()
    }

    # Conventional baseline: the SU hardware energy detectors with hard fusion.
    local_detections = (
        dataset.features[n_train + n_val:, :, LOCAL_DETECTION_FEATURES].numpy() > 0.5
    )
    su_scenario_metrics = {}
    for scenario, su_available in SU_SCENARIOS:
        kept = local_detections[:, list(su_available)]
        su_scenario_metrics[scenario] = {
            **{
                name: _rates(scores, test_labels)
                for name, scores in scenario_scores[scenario].items()
            },
            "ED-OR": _rates(fuse_local_decisions(kept, "or").astype(float), test_labels),
            "ED-Majority": _rates(
                fuse_local_decisions(kept, "majority").astype(float), test_labels
            ),
        }

    _plot_convergence(histories, output_dir / "training_convergence.png")
    _plot_test_metrics_comparison(
        test_metrics,
        parameter_counts,
        output_dir / "test_metrics_comparison.png",
    )
    _plot_per_channel_rate(
        test_metrics,
        "per_channel_pd",
        "Probability of Detection (PD)",
        output_dir / "test_per_channel_pd.png",
    )
    _plot_per_channel_rate(
        test_metrics,
        "per_channel_pfa",
        "Probability of False Alarm (PFA)",
        output_dir / "test_per_channel_pfa.png",
    )
    _plot_roc(scores_by_method, test_labels, output_dir / "test_roc.png")
    snr_roc_report = _snr_conditioned_roc(
        dataset.snr_db[n_train + n_val:].numpy(),
        test_labels,
        scores_by_method,
        output_dir / "snr_conditioned_roc.png",
    )
    snr_report = _snr_trend(
        dataset.snr_db[n_train + n_val:].numpy(),
        test_labels,
        scores_by_method,
        output_dir / "detection_vs_snr.png",
    )
    _plot_su_scenarios(su_scenario_metrics, output_dir / "su_failure_robustness.png")

    predictions_path = output_dir / "test_predictions.npz"
    np.savez_compressed(
        predictions_path,
        labels=test_labels,
        val_labels=dataset.labels[n_train:n_train + n_val].numpy().copy(),
        timestamps_s=np.array(
            [timestamp.timestamp() for _, timestamp in dataset.samples[n_train + n_val:]]
        ),
        local_detections=local_detections,
        **{f"scores__{name}": scores for name, scores in scores_by_method.items()},
        **{
            f"val_scores__{name}": scores
            for name, scores in val_scores_by_method.items()
        },
    )
    extended_metrics = evaluate_prediction_file(predictions_path)
    (output_dir / "extended_metrics.json").write_text(
        json.dumps(extended_metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _plot_pd_at_fixed_pfa(extended_metrics, output_dir / "pd_at_fixed_pfa.png")

    assumptions = [
        "The three SU streams describe the same experiment and can be "
        "timestamp-aligned; PU event logs provide ground-truth labels.",
        "The experiment has three SUs and ten channels, with SU locations "
        "taken from training.config.SU_LOCATIONS.",
        "Checkpoints are selected by validation F1; final metrics use the "
        "held-out test split.",
        "The existing feature adapter substitutes -30 dB for null SNR "
        "input features before normalization; this sentinel is not a "
        "measured SNR and is excluded from the SNR plot.",
        "The SNR trend aggregates by maximum finite logged per-channel "
        "SNR across SUs and excludes channels with no finite SNR value.",
        "SU-failure scenarios: CEL-CNN averages the remaining SU models, "
        "PSD-grid models mask the missing SU, and STGNN/ConcatMLP receive "
        "all-zero features for it because they have no masking mechanism.",
        "ED-OR and ED-Majority fuse the hardware SU detector decisions "
        "(local_channels) and need no training.",
    ]
    if "CEL-CNN" in selected_models:
        assumptions.extend([
            "CEL-CNN uses one local model per SU, global PU labels, "
            "channel-aligned grouped branches, shared-stem averaging, "
            "channel-branch averaging, and probability-mean fusion. "
            "Paper-style majority-vote metrics are reported separately.",
            "CNN input is a 32-by-10 grid obtained by averaging adjacent "
            "Welch PSD bins; cached CNN grids use float16 to limit memory.",
        ])
    if spectral_models:
        assumptions.append(
            "SpectralGNN and SpectralConcatMLP use the same PSD grids and "
            "loaders as CEL-CNN, referenced to each frame's median bin, and "
            "are trained with AdamW, cosine learning-rate decay, and random "
            "single-SU dropout (see training/spectral_train.py)."
        )

    metrics = {
        "result_source": (
            "Selected-model metrics and plots are computed from the supplied "
            "SU/PU dataset files; no generated samples or hard-coded result values "
            "are used."
        ),
        "selected_models": selected_models,
        "loaded_from_checkpoint": [
            name for name in selected_models if histories.get(name) == []
        ],
        "input_files": {
            "su": [str(path.resolve()) for path in su_paths],
            "pu": [str(path.resolve()) for path in pu_paths],
        },
        "split": {
            "train_samples": n_train,
            "validation_samples": n_val,
            "test_samples": n_test,
            "order": "chronological",
        },
        "training_history": histories,
        "parameter_counts": parameter_counts,
        "test_metrics": test_metrics,
        "su_failure_robustness": su_scenario_metrics,
        "extended_metrics_file": "extended_metrics.json",
        "snr_trend": snr_report,
        "snr_conditioned_roc": snr_roc_report,
        "settings": {
            "epochs": cfg["n_epochs"],
            "batch_size": cfg["batch_size"],
            "seed": cfg["seed"],
            "assumptions": assumptions,
            "snr_binning": (
                "Up to eight quantile bins over eligible positive test examples; "
                "each x-value is the bin median and counts are in snr_trend."
            ),
            "snr_roc_binning": (
                "Three quantile groups from all finite test-channel SNR values; "
                "an ROC/AUC is emitted for a group only if it includes positive "
                "and negative ground-truth channels."
            ),
            "snr_plot": (
                "finite logged values only; not an uncensored controlled SNR sweep"
            ),
        },
    }
    if cel_majority_vote_metrics is not None:
        metrics["cel_majority_vote_metrics"] = cel_majority_vote_metrics
    (output_dir / "comparison_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for filename, state in states.items():
        torch.save(state, output_dir / filename)
    print(f"Selected-model figures and metrics saved to {output_dir}")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train and compare selected models on three-SU data."
        )
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="./paper-results")
    parser.add_argument(
        "--su-files",
        nargs=3,
        help="Optional explicit SU JSONL paths (relative to --data-dir or absolute)",
    )
    parser.add_argument(
        "--pu-files",
        nargs=3,
        help="Optional explicit PU JSON/JSONL paths (relative to --data-dir or absolute)",
    )
    parser.add_argument("--epochs", type=int, default=CFG["n_epochs"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Training device (default: cuda; fails if CUDA is unavailable)",
    )
    parser.add_argument(
        "--pretrained-dir",
        help=(
            "Directory with saved *_best.pt weights (e.g. results_CEL). "
            "Models with a checkpoint there are evaluated without training."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES),
        metavar="MODEL",
        help=(
            "Models to train and compare "
            f"(default: {' '.join(MODEL_NAMES)})"
        ),
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    overrides = {
        "n_epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": args.device,
    }
    run_comparison(
        args.data_dir,
        args.output_dir,
        su_files=args.su_files,
        pu_files=args.pu_files,
        overrides=overrides,
        models=args.models,
        pretrained_dir=args.pretrained_dir,
    )


if __name__ == "__main__":
    main()
