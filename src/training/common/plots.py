"""Result figures shared by the scenario-1 and scenario-2 runners."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from training.metrics.classification import sigmoid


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


def plot_convergence(histories, output_path):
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


def plot_test_metrics_comparison(test_metrics, parameter_counts, output_path):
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


def plot_per_channel_rate(test_metrics, rate_name, title, output_path):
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


def plot_roc(scores_by_method, labels, output_path):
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


def snr_conditioned_roc(snr_db, labels, scores_by_method, output_path):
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


def snr_trend(snr_db, labels, scores_by_method, output_path):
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


def plot_su_scenarios(scenario_metrics, output_path):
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


def plot_pd_at_fixed_pfa(extended_metrics, output_path):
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


def plot_per_position(per_position, output_path):
    methods = list(per_position)
    positions = list(next(iter(per_position.values())))
    metric_names = (("f1", "F1"), ("pd", "Mean PD"), ("pfa", "Mean PFA"))
    x = np.arange(len(positions))
    width = 0.8 / len(methods)
    fig, axes = plt.subplots(1, len(metric_names), figsize=(15, 4.8))
    for axis, (key, label) in zip(axes, metric_names):
        for index, method in enumerate(methods):
            values = [per_position[method][p][key] or 0.0 for p in positions]
            bars = axis.bar(
                x + (index - (len(methods) - 1) / 2) * width,
                values,
                width,
                label=method,
                color=METHOD_COLORS.get(method, "gray"),
            )
            for bar, value in zip(bars, values):
                axis.annotate(
                    f"{value:.3f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    rotation=90,
                )
        axis.set_xticks(x, positions)
        axis.set_title(f"Test {label} by SU position")
        top = max(
            (per_position[m][p][key] or 0.0) for m in methods for p in positions
        )
        axis.set_ylim(0, 1.15 if key != "pfa" else 1.25 * top)
        axis.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
