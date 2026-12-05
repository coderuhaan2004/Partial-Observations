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

from training.CEL.train import (
    evaluate_cel_models,
    make_cel_loaders,
    train_cel_models,
)
from training.ConcatMLP.model import ConcatMLP
from training.config import CFG, SU_LOCATIONS
from training.dataloaders import JsonlFrameIndex, SpectrumDataset
from training.GNN.graph import STGNN


MODEL_NAMES = ("STGNN", "ConcatMLP", "CEL-CNN")

METHOD_COLORS = {
    "STGNN": "red",
    "ConcatMLP": "deepskyblue",
    "CEL-CNN": "darkorange",
}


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
    width = 0.36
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
    width = 0.36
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


def run_comparison(
    data_dir,
    output_dir,
    su_files=None,
    pu_files=None,
    overrides=None,
    models=None,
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
    dataset = SpectrumDataset(
        su_indexes,
        pu_logs,
        SU_LOCATIONS,
        include_cnn_features=True,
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

    histories = {}
    states = {}
    parameter_counts = {}
    scores_by_method = {}
    test_labels = None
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

        if "STGNN" in selected_models:
            torch.manual_seed(cfg["seed"])
            stgnn, stgnn_history, stgnn_state = _fit_model(
                STGNN(
                    input_dim=cfg["input_dim"],
                    latent_dim=cfg["latent_dim"],
                    n_su=cfg["n_su"],
                    n_ch=cfg["n_ch"],
                    n_rounds=cfg["n_rounds"],
                ),
                train_loader,
                val_loader,
                train_labels,
                cfg,
                "STGNN",
            )
            stgnn_logits, test_labels, _ = _collect_logits(
                test_loader, lambda x, e: _model_forward(stgnn, x, e), device
            )
            scores_by_method["STGNN"] = 1.0 / (
                1.0 + np.exp(-np.clip(stgnn_logits, -80, 80))
            )
            histories["STGNN"] = stgnn_history
            states["stgnn_best.pt"] = stgnn_state
            parameter_counts["STGNN"] = sum(
                parameter.numel() for parameter in stgnn.parameters()
            )

        if "ConcatMLP" in selected_models:
            torch.manual_seed(cfg["seed"] + 1)
            concat_mlp, concat_history, concat_state = _fit_model(
                ConcatMLP(
                    input_dim=cfg["input_dim"],
                    n_su=cfg["n_su"],
                    n_ch=cfg["n_ch"],
                ),
                train_loader,
                val_loader,
                train_labels,
                cfg,
                "ConcatMLP",
            )
            concat_logits, concat_labels, _ = _collect_logits(
                test_loader,
                lambda x, e: _model_forward(concat_mlp, x, e),
                device,
            )
            if test_labels is None:
                test_labels = concat_labels
            elif not np.array_equal(test_labels, concat_labels):
                raise RuntimeError("Selected model test samples do not match")
            scores_by_method["ConcatMLP"] = 1.0 / (
                1.0 + np.exp(-np.clip(concat_logits, -80, 80))
            )
            histories["ConcatMLP"] = concat_history
            states["concat_mlp_best.pt"] = concat_state
            parameter_counts["ConcatMLP"] = sum(
                parameter.numel() for parameter in concat_mlp.parameters()
            )

    cel_majority_vote_metrics = None
    if "CEL-CNN" in selected_models:
        (
            cel_train_loader,
            cel_val_loader,
            cel_test_loader,
            cel_train_count,
            cel_val_count,
            cel_test_count,
        ) = make_cel_loaders(dataset, cfg)
        if (cel_train_count, cel_val_count, cel_test_count) != (
            n_train,
            n_val,
            n_test,
        ):
            raise RuntimeError("CEL data split does not match configured split")
        torch.manual_seed(cfg["seed"] + 2)
        cel_models, cel_history, cel_states = train_cel_models(
            cel_train_loader,
            cel_val_loader,
            train_labels,
            cfg,
        )
        cel_scores, cel_majority_vote, cel_labels = evaluate_cel_models(
            cel_models, cel_test_loader, device
        )
        if test_labels is None:
            test_labels = cel_labels
        elif not np.array_equal(test_labels, cel_labels):
            raise RuntimeError("Selected model test samples do not match")
        scores_by_method["CEL-CNN"] = cel_scores
        histories["CEL-CNN"] = cel_history
        states["cel_cnn_best.pt"] = cel_states
        parameter_counts["CEL-CNN"] = sum(
            parameter.numel()
            for model in cel_models
            for parameter in model.parameters()
        )
        cel_majority_vote_metrics = _classification_metrics(
            cel_majority_vote.astype(float),
            test_labels,
        )

    if test_labels is None:
        raise RuntimeError("No selected model produced test labels")
    test_metrics = {
        method: _classification_metrics(scores, test_labels)
        for method, scores in scores_by_method.items()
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

    metrics = {
        "result_source": (
            "Selected-model metrics and plots are computed from the supplied "
            "SU/PU dataset files; no generated samples or hard-coded result values "
            "are used."
        ),
        "selected_models": selected_models,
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
    )


if __name__ == "__main__":
    main()
