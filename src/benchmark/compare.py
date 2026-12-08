"""Merge benchmark JSON files from several devices into tables and figures.

    PYTHONPATH=src python -m benchmark.compare benchmark_results/*.json \
        --output-dir benchmark_results/comparison
"""

import argparse
import glob
import json
import os


def load_reports(paths):
    files = []
    for path in paths:
        files.extend(sorted(glob.glob(os.path.join(path, "*.json"))) if os.path.isdir(path) else [path])
    reports = []
    for path in files:
        with open(path) as file:
            report = json.load(file)
        if "results" in report and "system" in report:
            reports.append(report)
    if not reports:
        raise SystemExit("No benchmark reports found in {}".format(paths))
    return reports


def _rows(report, component="full model", runtime="eager"):
    return [
        row
        for row in report["results"]
        if row.get("component") == component
        and row.get("runtime") == runtime
        and row.get("model") != "preprocessing"
    ]


def _lookup(report, model, component, batch_size, runtime="eager"):
    for row in report["results"]:
        if (
            row.get("model") == model
            and row.get("component") == component
            and row.get("runtime") == runtime
            and row.get("batch_size") == batch_size
        ):
            return row
    return None


def _format(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, float):
        return "{:.{}f}".format(value, digits)
    return str(value)


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(_format(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _model_names(reports):
    names = []
    for report in reports:
        for name in report["models"]:
            if name not in names:
                names.append(name)
    return names


def markdown_summary(reports, batch_size):
    labels = [report["label"] for report in reports]
    models = _model_names(reports)
    reference = reports[0]["models"]
    sections = ["# Inference benchmark comparison", ""]
    sections.append("Devices: " + ", ".join(
        "{} ({}, torch {}, {})".format(
            report["label"],
            report["system"].get("gpu_name") or report["system"]["cpu_model"],
            report["system"]["torch"],
            report["settings"]["precision"],
        )
        for report in reports
    ))
    sections += ["", "## Complexity (device independent)", "", _table(
        ["Model", "Parameters", "MACs / decision", "Size (KB)", "Report per SU (bytes)"],
        [
            [
                name,
                reference[name]["parameters"],
                int(reference[name]["macs_per_sample"]),
                reference[name]["serialized_size_kb"],
                reference[name]["report_bytes_per_su"],
            ]
            for name in models
            if name in reference
        ],
    )]

    def latency_rows(component, runtime="eager"):
        rows = []
        for name in models:
            row = [name]
            for report in reports:
                result = _lookup(report, name, component, batch_size, runtime)
                row += [
                    result["median_ms"] if result else None,
                    result["p99_ms"] if result else None,
                ]
            if any(value is not None for value in row[1:]):
                rows.append(row)
        return rows

    header = ["Model"] + [
        "{} {}".format(label, stat) for label in labels for stat in ("median ms", "p99 ms")
    ]
    sections += [
        "",
        "## Latency of one fusion decision (batch {}, eager)".format(batch_size),
        "",
        _table(header, latency_rows("full model")),
    ]
    if any("torchscript" in report["settings"]["runtimes"] for report in reports):
        sections += [
            "",
            "## Latency with TorchScript (batch {})".format(batch_size),
            "",
            _table(header, latency_rows("full model", "torchscript")),
        ]

    component_rows = []
    for report in reports:
        for row in report["results"]:
            if row.get("batch_size") == batch_size and row.get("component") not in (
                None,
                "full model",
            ):
                component_rows.append(
                    [report["label"], row["model"], row["component"], row["median_ms"], row["p99_ms"]]
                )
    if component_rows:
        sections += [
            "",
            "## Distributed deployment parts and preprocessing (batch {})".format(batch_size),
            "",
            _table(["Device", "Model", "Part", "median ms", "p99 ms"], component_rows),
        ]

    throughput_rows = []
    for name in models:
        row = [name]
        for report in reports:
            values = [
                result["throughput_samples_per_s"]
                for result in _rows(report)
                if result["model"] == name
            ]
            row.append(max(values) if values else None)
        throughput_rows.append(row)
    sections += [
        "",
        "## Peak throughput over batch sizes (decisions / s, eager)",
        "",
        _table(["Model"] + labels, throughput_rows),
    ]

    energy_rows = []
    for report in reports:
        for result in _rows(report):
            power = result.get("power")
            if power and result["batch_size"] == batch_size:
                energy_rows.append([
                    report["label"],
                    result["model"],
                    power["idle_w"],
                    power["busy_w"],
                    power["energy_per_sample_mj"],
                    power["dynamic_energy_per_sample_mj"],
                ])
    if energy_rows:
        sections += [
            "",
            "## Energy (batch {})".format(batch_size),
            "",
            _table(
                ["Device", "Model", "Idle W", "Busy W", "mJ / decision", "Dynamic mJ / decision"],
                energy_rows,
            ),
        ]
    return "\n".join(sections) + "\n"


def plot_comparison(reports, output_dir, batch_size):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    models = _model_names(reports)
    fig, axes = plt.subplots(
        1, len(reports), figsize=(6 * len(reports), 4.5), squeeze=False, sharey=True
    )
    for axis, report in zip(axes[0], reports):
        for name in models:
            rows = sorted(
                (row for row in _rows(report) if row["model"] == name),
                key=lambda row: row["batch_size"],
            )
            if rows:
                axis.plot(
                    [row["batch_size"] for row in rows],
                    [row["per_sample_median_ms"] for row in rows],
                    marker="o",
                    label=name,
                )
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xlabel("Batch size")
        axis.set_title(report["label"])
        axis.grid(True, which="both", alpha=0.3)
    axes[0, 0].set_ylabel("Median latency per decision (ms)")
    axes[0, -1].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "latency_vs_batch.png"), dpi=200)
    plt.close(fig)

    positions = np.arange(len(models))
    width = 0.8 / len(reports)
    fig, axis = plt.subplots(figsize=(max(8, 1.6 * len(models)), 4.5))
    for index, report in enumerate(reports):
        values = []
        for name in models:
            row = _lookup(report, name, "full model", batch_size)
            values.append(row["median_ms"] if row else np.nan)
        axis.bar(
            positions + (index - (len(reports) - 1) / 2) * width,
            values,
            width,
            label=report["label"],
        )
    axis.set_xticks(positions)
    axis.set_xticklabels(models, rotation=20, ha="right")
    axis.set_ylabel("Median latency (ms)")
    axis.set_title("Latency of one fusion decision (batch {})".format(batch_size))
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "latency_by_device.png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+", help="Benchmark JSON files or directories")
    parser.add_argument("--output-dir", default="benchmark_results/comparison")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    reports = load_reports(args.inputs)
    os.makedirs(args.output_dir, exist_ok=True)
    summary = markdown_summary(reports, args.batch_size)
    with open(os.path.join(args.output_dir, "comparison.md"), "w") as file:
        file.write(summary)
    if not args.no_plots:
        plot_comparison(reports, args.output_dir, args.batch_size)
    print(summary)
    print("Written to {}".format(args.output_dir))


if __name__ == "__main__":
    main()
