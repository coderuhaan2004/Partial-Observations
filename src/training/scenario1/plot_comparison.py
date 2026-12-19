"""Three-model comparison figures for the seed-42 run.

Compares SpectralGNN, SpectralConcatMLP and CEL-CNN (the paper's model) using
only results saved by training/scenario1/run.py in results/scenario1/seed42/:

* comparison_metrics.json  training history, test metrics, SNR-group AUCs
* extended_metrics.json    PD at fixed PFA
* test_predictions.npz     test scores and labels (for the test ROC curves)
* snr_conditioned_roc.png  per-SNR-group ROC curves; the run did not save the
                           curve points or per-channel SNR, so the three
                           models' panels are cut out of this saved figure.

Plot style follows training/common/plots.py. Figures are written to
results/scenario1/comparison_seed42/.

Usage:
    PYTHONPATH=src python -m training.scenario1.plot_comparison
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


_SCENARIO1 = Path(__file__).resolve().parents[1] / "results" / "scenario1"
RESULTS = _SCENARIO1 / "seed42"  # read
HERE = _SCENARIO1 / "comparison_seed42"  # written

MODELS = ("CEL-CNN", "SpectralGNN", "SpectralConcatMLP")

# Same colours as training/common/plots.py.
METHOD_COLORS = {
    "CEL-CNN": "darkorange",
    "SpectralGNN": "forestgreen",
    "SpectralConcatMLP": "teal",
}

# Panel order in results/scenario1/seed42/snr_conditioned_roc.png (one per model).
SNR_ROC_PANEL_ORDER = (
    "STGNN",
    "ConcatMLP",
    "CEL-CNN",
    "SpectralGNN",
    "SpectralGNN-MeanFusion",
    "SpectralGNN-NoSUDropout",
    "SpectralConcatMLP",
)


def _roc_curve(labels, scores):
    """Micro-averaged ROC over all (sample, channel) pairs; numpy only."""
    truth = labels.reshape(-1).astype(bool)
    scores = scores.reshape(-1).astype(np.float64)
    order = np.argsort(-scores, kind="mergesort")
    scores, truth = scores[order], truth[order]
    last_of_threshold = np.r_[np.diff(scores) != 0, True]
    detection = np.r_[0.0, np.cumsum(truth)[last_of_threshold] / truth.sum()]
    false_alarm = np.r_[0.0, np.cumsum(~truth)[last_of_threshold] / (~truth).sum()]
    return false_alarm, detection, float(np.trapezoid(detection, false_alarm))


def plot_convergence(histories, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for method, history in histories.items():
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["train_loss"] for row in history],
                     color=METHOD_COLORS[method], linestyle="-",
                     label=f"{method} train")
        axes[0].plot(epochs, [row["val_loss"] for row in history],
                     color=METHOD_COLORS[method], linestyle="--",
                     label=f"{method} validation")
        axes[1].plot(epochs, [100 * row["val_f1"] for row in history],
                     color=METHOD_COLORS[method], label=method)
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
        values = [test_metrics[method][key] for key, _ in metric_names]
        bars = axis.bar(
            positions + (model_index - (len(methods) - 1) / 2) * width,
            values, width,
            label=f"{method} ({parameter_counts[method]:,} params)",
            color=METHOD_COLORS[method],
        )
        for bar, value in zip(bars, values):
            axis.annotate(f"{value:.4f}",
                          (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8, rotation=45)
    axis.set_xticks(positions, [label for _, label in metric_names])
    axis.set_ylabel("Score")
    axis.set_title("Test-set performance comparison")
    axis.set_ylim(0, 1.12)
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_per_channel_rate(test_metrics, rate_name, title, output_path):
    methods = tuple(test_metrics)
    channels = np.arange(len(test_metrics[methods[0]][rate_name]))
    width = 0.8 / len(methods)
    fig, axis = plt.subplots(figsize=(11, 5.5))
    for model_index, method in enumerate(methods):
        values = np.asarray(test_metrics[method][rate_name], dtype=float)
        bars = axis.bar(
            channels + (model_index - (len(methods) - 1) / 2) * width,
            values, width, label=method, color=METHOD_COLORS[method],
        )
        for bar, value in zip(bars, values):
            axis.annotate(f"{value:.3f}",
                          (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8, rotation=90)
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
    fig, (axis, zoom) = plt.subplots(1, 2, figsize=(12, 5))
    for method, scores in scores_by_method.items():
        false_alarm, detection, area = _roc_curve(labels, scores)
        for target in (axis, zoom):
            target.plot(100 * false_alarm, 100 * detection,
                        color=METHOD_COLORS[method],
                        label=f"{method} (AUC={area:.3f})")
    axis.set_title("Test-set ROC")
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 100)
    zoom.set_title("Test-set ROC (zoomed)")
    zoom.set_xlim(0, 10)
    zoom.set_ylim(85, 100)
    for target in (axis, zoom):
        target.set_xlabel("Probability of false alarm (%)")
        target.set_ylabel("Probability of detection (%)")
        target.grid(True, alpha=0.35)
        target.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_snr_conditioned_auc(snr_report, output_path):
    groups = snr_report["groups"]
    positions = np.arange(len(groups))
    width = 0.8 / len(MODELS)
    fig, axis = plt.subplots(figsize=(9, 5))
    for model_index, method in enumerate(MODELS):
        values = [group["models"][method]["auc"] for group in groups]
        bars = axis.bar(
            positions + (model_index - (len(MODELS) - 1) / 2) * width,
            values, width, label=method, color=METHOD_COLORS[method],
        )
        for bar, value in zip(bars, values):
            axis.annotate(f"{value:.3f}",
                          (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          xytext=(0, 3), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8)
    axis.set_xticks(positions, [
        f"{g['snr_min_db']:.1f} to {g['snr_max_db']:.1f} dB\n(n={g['test_channels']})"
        for g in groups
    ])
    axis.set_xlabel("Measured SNR group")
    axis.set_ylabel("ROC AUC")
    axis.set_title("Test ROC AUC by measured SNR")
    axis.set_ylim(0, 1.05)
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _axes_spans(spine_columns):
    """Return (left, right) pixel columns of each panel's axes frame."""
    columns = np.flatnonzero(spine_columns)
    # Spines are drawn 2 px wide; keep the first column of each run.
    starts = columns[np.r_[True, np.diff(columns) > 1]]
    return list(zip(starts[0::2], starts[1::2]))


def plot_snr_conditioned_roc_curves(source_path, output_path):
    """Cut the three models' panels out of the saved 7-panel figure."""
    image = plt.imread(source_path)[..., :3]
    height = image.shape[0]
    dark = image.mean(axis=-1) < 0.3
    band = dark[height // 10: 9 * height // 10]
    spans = _axes_spans(band.sum(axis=0) > 0.6 * band.shape[0])
    if len(spans) != len(SNR_ROC_PANEL_ORDER):
        raise ValueError(
            f"Expected {len(SNR_ROC_PANEL_ORDER)} panels in {source_path}, "
            f"found {len(spans)}"
        )
    gap = spans[1][0] - spans[0][1]
    top = int(0.065 * height)  # drop the original suptitle
    # The first panel's left margin holds the y-axis label and tick labels.
    pieces = [image[top:, :spans[0][0]]]
    for index, method in enumerate(MODELS):
        left, right = spans[SNR_ROC_PANEL_ORDER.index(method)]
        # Keep half the inter-panel gap on each side for the edge tick labels.
        start = left if index == 0 else left - gap // 2
        pieces.append(image[top:, start:right + gap // 2])
    composite = np.concatenate(pieces, axis=1)

    dpi = 200
    title_px = 60
    fig = plt.figure(figsize=(composite.shape[1] / dpi,
                              (composite.shape[0] + title_px) / dpi))
    axis = fig.add_axes((0, 0, 1, composite.shape[0] / (composite.shape[0] + title_px)))
    axis.imshow(composite)
    axis.axis("off")
    fig.suptitle("Test ROC by measured SNR")
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_pd_at_fixed_pfa(extended_metrics, output_path):
    models = extended_metrics["models"]
    targets = list(models[MODELS[0]]["pd_at_pfa_from_test_roc"])
    positions = np.arange(len(targets))
    width = 0.8 / len(MODELS)
    fig, axis = plt.subplots(figsize=(9, 5))
    for model_index, name in enumerate(MODELS):
        values = [models[name]["pd_at_pfa_from_test_roc"][key] for key in targets]
        axis.bar(positions + (model_index - (len(MODELS) - 1) / 2) * width,
                 values, width, label=name, color=METHOD_COLORS[name])
    axis.set_xticks(positions, [
        f"PFA = {float(key.rsplit('_', 1)[1]):.0%}" for key in targets
    ])
    axis.set_ylabel("Probability of detection")
    axis.set_title("Test PD at a fixed false-alarm rate")
    axis.set_ylim(0, 1.05)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main():
    comparison = json.loads((RESULTS / "comparison_metrics.json").read_text())
    extended = json.loads((RESULTS / "extended_metrics.json").read_text())
    predictions = np.load(RESULTS / "test_predictions.npz")

    test_metrics = {m: comparison["test_metrics"][m] for m in MODELS}
    histories = {m: comparison["training_history"][m] for m in MODELS}

    plot_roc({m: predictions[f"scores__{m}"] for m in MODELS},
             predictions["labels"], HERE / "test_roc.png")
    plot_snr_conditioned_roc_curves(RESULTS / "snr_conditioned_roc.png",
                                    HERE / "snr_conditioned_roc.png")
    plot_snr_conditioned_auc(comparison["snr_conditioned_roc"],
                             HERE / "snr_conditioned_auc_roc.png")
    plot_pd_at_fixed_pfa(extended, HERE / "pd_at_fixed_pfa.png")
    plot_test_metrics_comparison(test_metrics, comparison["parameter_counts"],
                                 HERE / "test_metrics_comparison.png")
    plot_per_channel_rate(test_metrics, "per_channel_pd", "PD",
                          HERE / "test_per_channel_pd.png")
    plot_per_channel_rate(test_metrics, "per_channel_pfa", "PFA",
                          HERE / "test_per_channel_pfa.png")
    plot_convergence(histories, HERE / "training_convergence.png")
    print(f"Wrote figures to {HERE}")


if __name__ == "__main__":
    main()
