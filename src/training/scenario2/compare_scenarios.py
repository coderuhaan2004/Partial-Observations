"""Compare scenario 1 (three static SUs) with scenario 2 (one moving SU).

Each --run is a label and a results folder written by training.scenario1.run
(scenario 1) or training.scenario2.run (scenario 2). Writes
``scenario_comparison.md`` (one table of overall test metrics) and
``scenario_comparison.png`` (test F1 overall and per SU position) for
CEL-CNN, SpectralGNN and SpectralConcatMLP. Per position, scenario-1 runs
show the "only SUk" robustness result for the SU at the same location
(trained with three SUs, the other two failed).

    PYTHONPATH=src python -m training.scenario2.compare_scenarios \
        --run "S1: 3 static SUs" src/training/results/scenario1/seed42 \
        --run "S2: trained" src/training/results/scenario2/trained \
        --output-dir src/training/results/comparisons
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_ORDER = ("CEL-CNN", "SpectralGNN", "SpectralConcatMLP")


def _load(directory):
    directory = Path(directory)
    metrics = json.loads((directory / "comparison_metrics.json").read_text())
    extended = json.loads((directory / "extended_metrics.json").read_text())
    return metrics, extended


def _overall(extended):
    """model -> {f1, pd, pfa, roc_auc, mcc}."""
    rows = {}
    for name, report in extended["models"].items():
        at = report["at_threshold_0_5"]
        rows[name] = {
            "f1": at["f1"], "pd": at["pd"], "pfa": at["pfa"], "mcc": at["mcc"],
            "roc_auc": report["ranking"]["roc_auc"],
        }
    return rows


def _per_position(metrics, position_slots):
    """position -> model -> {f1, pd, pfa}, or None if not available."""
    if "per_position_test_metrics" in metrics:
        result = {}
        for model, positions in metrics["per_position_test_metrics"].items():
            for position, values in positions.items():
                result.setdefault(position, {})[model] = values
        return result
    robustness = metrics.get("su_failure_robustness")
    if not robustness or not position_slots:
        return None
    result = {}
    for position, slot in position_slots.items():
        scenario = robustness.get(f"only SU{slot[-1]}", {})
        result[position] = dict(scenario)
    return result


def _fmt(value, digits=4):
    return "–" if value is None else f"{value:.{digits}f}"


def _models(tables):
    """The compared models (MODEL_ORDER) that appear in any table."""
    present = {model for table in tables for model in table}
    return [m for m in MODEL_ORDER if m in present]


def compare(runs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded = [(label, *_load(directory)) for label, directory in runs]
    position_slots = next(
        (m["position_slots"] for _, m, _ in loaded if "position_slots" in m), None
    )

    overall = {label: _overall(extended) for label, _, extended in loaded}
    per_position = {
        label: _per_position(metrics, position_slots)
        for label, metrics, _ in loaded
    }

    lines = ["# Scenario comparison (test set)", ""]
    for label, metrics, _ in loaded:
        split = metrics.get("split", {})
        source = (
            f"weights loaded from checkpoints: {', '.join(metrics['loaded_from_checkpoint'])}"
            if metrics.get("loaded_from_checkpoint")
            else "trained on this data"
        )
        test_samples = split.get("test_samples")
        lines.append(
            f"* **{label}**: {metrics.get('scenario', 'three static SUs')}; "
            f"{test_samples:,} test samples; {source}."
            if isinstance(test_samples, int)
            else f"* **{label}**: {source}."
        )
    lines += ["", "## Overall test metrics (confidence threshold 0.5; AUC threshold-free)", ""]
    header = "| Model | " + " | ".join(
        f"{label} F1 | PD | PFA | AUC | MCC" for label, _, _ in loaded
    ) + " |"
    lines += [header, "|" + "---|" * (1 + 5 * len(loaded))]
    for model in _models(overall.values()):
        cells = []
        for label, _, _ in loaded:
            row = overall[label].get(model)
            cells += (
                [_fmt(row[k]) for k in ("f1", "pd", "pfa", "roc_auc", "mcc")]
                if row else ["–"] * 5
            )
        lines.append(f"| {model} | " + " | ".join(cells) + " |")

    position_runs = [label for label, _, _ in loaded if per_position[label]]
    text = "\n".join(lines) + "\n"
    (output_dir / "scenario_comparison.md").write_text(text, encoding="utf-8")
    _plot(overall, per_position, position_slots, position_runs,
          output_dir / "scenario_comparison.png")
    print(text)
    return text


def _plot(overall, per_position, position_slots, position_runs, path):
    models = _models(overall.values())
    panels = [("Overall", {label: overall[label] for label in overall})]
    if position_slots:
        for position, slot in position_slots.items():
            panels.append((
                f"{position} ({slot})",
                {label: per_position[label].get(position, {})
                 for label in position_runs},
            ))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(5 * len(panels), 4.8), sharey=True, squeeze=False
    )
    colors = plt.colormaps["tab10"](np.arange(10))
    for axis, (title, tables) in zip(axes[0], panels):
        labels = list(tables)
        width = 0.8 / max(1, len(labels))
        x = np.arange(len(models))
        for index, label in enumerate(labels):
            values = [
                (tables[label].get(m) or {}).get("f1") or 0.0 for m in models
            ]
            axis.bar(
                x + (index - (len(labels) - 1) / 2) * width, values, width,
                label=label, color=colors[index % 10],
            )
        axis.set_xticks(x, models, rotation=30, ha="right")
        axis.set_title(title)
        axis.set_ylim(0, 1.05)
        axis.grid(axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("Test F1")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=len(legend_labels))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run", nargs=2, action="append", required=True,
        metavar=("LABEL", "DIR"), help="Run label and results folder",
    )
    parser.add_argument("--output-dir", default="src/training/results/comparisons")
    args = parser.parse_args()
    compare(args.run, args.output_dir)


if __name__ == "__main__":
    main()
