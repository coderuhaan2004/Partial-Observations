"""Measure inference latency, throughput, memory, and energy of sensing models.

Run on each device with the same arguments, then merge the JSON files with
``python -m benchmark.compare``. Examples (from the repository root):

    PYTHONPATH=src python -m benchmark --device cpu --label laptop-cpu
    PYTHONPATH=src python -m benchmark --device cuda --precision fp16 --torchscript
"""

import argparse
import csv
import json
import os
import platform
import re
import resource
import time
import warnings

import numpy as np
import torch

from benchmark.complexity import describe_complexity
from benchmark.models import LOCATIONS, MODEL_NAMES, build_benchmark_models
from benchmark.power import PowerSampler, find_power_source, measure_idle_power
from benchmark.timing import latency_summary, run_for_duration, time_callable


DEFAULT_BATCH_SIZES = (1, 8, 32, 128, 512)


def _read_first_line(path):
    try:
        with open(path) as file:
            return file.read().strip("\x00\n ")
    except OSError:
        return None


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as file:
            for line in file:
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def system_info(device):
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "jetson_model": _read_first_line("/proc/device-tree/model"),
        "jetson_power_mode": None,
        "device": device,
    }
    if device.startswith("cuda"):
        properties = torch.cuda.get_device_properties(0)
        info["gpu_name"] = properties.name
        info["gpu_memory_mb"] = properties.total_memory / 2**20
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
    if info["jetson_model"]:
        try:
            import subprocess

            info["jetson_power_mode"] = (
                subprocess.check_output(["nvpmodel", "-q"]).decode().strip()
            )
        except (OSError, subprocess.CalledProcessError):
            pass
    return info


def default_label(info):
    name = info.get("jetson_model") or info.get("gpu_name") or info["cpu_model"]
    return re.sub(r"[^A-Za-z0-9]+", "-", "{}-{}".format(name, info["device"])).strip("-")


def _to_device(inputs, device, precision):
    converted = []
    for tensor in inputs:
        tensor = tensor.to(device)
        if precision == "fp16" and tensor.is_floating_point():
            tensor = tensor.half()
        converted.append(tensor)
    return tuple(converted)


def _prepare_module(module, inputs, device, precision, runtime):
    module = module.to(device)
    if precision == "fp16":
        module = module.half()
    if runtime == "torchscript":
        # Each batch size is traced separately, so tracer warnings about
        # shape checks becoming constants are expected and silenced.
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            module = torch.jit.trace(module, inputs, check_trace=False)
            try:
                module = torch.jit.freeze(module)
            except (AttributeError, RuntimeError):
                pass
    return module


def benchmark_module(module, make_inputs, args, runtime, power_reader):
    """Return one result row per batch size."""
    rows = []
    for batch_size in args.batch_sizes:
        inputs = _to_device(make_inputs(batch_size), args.device, args.precision)
        prepared = _prepare_module(module, inputs, args.device, args.precision, runtime)

        def call():
            with torch.no_grad():
                prepared(*inputs)

        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        first_call, timings = time_callable(call, args.device, args.warmup, args.repeats)
        row = {
            "runtime": runtime,
            "precision": args.precision,
            "batch_size": batch_size,
            "first_call_ms": first_call * 1e3,
            "repeats": args.repeats,
        }
        row.update(latency_summary(timings, batch_size))
        if args.device.startswith("cuda"):
            row["cuda_peak_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
        if power_reader is not None:
            idle_watts = measure_idle_power(power_reader)
            with PowerSampler(power_reader) as sampler:
                calls, elapsed = run_for_duration(call, args.device, args.power_seconds)
            busy_watts = sampler.mean_watts()
            samples = calls * batch_size
            row["power"] = {
                "idle_w": idle_watts,
                "busy_w": busy_watts,
                "energy_per_sample_mj": (
                    1e3 * busy_watts * elapsed / samples if busy_watts else None
                ),
                "dynamic_energy_per_sample_mj": (
                    1e3 * (busy_watts - idle_watts) * elapsed / samples
                    if busy_watts and idle_watts
                    else None
                ),
            }
        rows.append(row)
        print(
            "  {:<12} bs={:<4} median={:8.3f} ms  p99={:8.3f} ms  {:10.1f} samples/s".format(
                runtime,
                batch_size,
                row["median_ms"],
                row["p99_ms"],
                row["throughput_samples_per_s"],
            ),
            flush=True,
        )
    return rows


def preprocessing_rows(args):
    """Time the repository's IQ -> model-input feature extraction (CPU, numpy)."""
    try:
        from training.dataloaders.spectrum import extract_channel_psd, extract_node_features
    except ImportError as error:
        print("Skipping preprocessing timing ({})".format(error))
        return []
    rng = np.random.RandomState(0)
    frames = [
        {
            "iq": (31 * rng.randn(1024, 2)).round().tolist(),
            "snr_db": [None] * 10,
            "local_channels": [False] * 10,
        }
        for _ in LOCATIONS
    ]

    def psd_grids():
        for frame in frames:
            extract_channel_psd(frame).reshape(10, 32, 2).mean(axis=2).T

    def node_features():
        for location, frame in zip(LOCATIONS, frames):
            extract_node_features(frame, location)

    rows = []
    for name, function in (
        ("PSD grids for CEL-CNN / Spectral models", psd_grids),
        ("handcrafted node features for STGNN / ConcatMLP", node_features),
    ):
        _, timings = time_callable(function, "cpu", args.warmup, args.repeats)
        row = {
            "model": "preprocessing",
            "component": name + " (3 SU frames, JSON IQ lists)",
            "runtime": "numpy/scipy",
            "precision": "fp64",
            "batch_size": 1,
            "repeats": args.repeats,
        }
        row.update(latency_summary(timings, 1))
        rows.append(row)
        print("  {:<55} median={:8.3f} ms".format(name, row["median_ms"]))
    return rows


def export_onnx(models, directory):
    os.makedirs(directory, exist_ok=True)
    for name, model in models.items():
        path = os.path.join(directory, re.sub(r"[^A-Za-z0-9]+", "_", name) + ".onnx")
        inputs = model["inputs"](1)
        try:
            torch.onnx.export(
                model["module"],
                inputs,
                path,
                opset_version=13,
                input_names=["input_{}".format(index) for index in range(len(inputs))],
                output_names=["probabilities"],
                dynamic_axes={"input_0": {0: "batch"}, "probabilities": {0: "batch"}},
            )
            print("Exported {}".format(path))
        except Exception as error:  # export support differs across versions
            print("ONNX export failed for {}: {}".format(name, error))


def _flatten(row):
    flat = {}
    for key, value in row.items():
        if isinstance(value, dict):
            for inner_key, inner_value in value.items():
                flat["{}_{}".format(key, inner_key)] = inner_value
        else:
            flat[key] = value
    return flat


def write_results(report, output_dir, label):
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.join(output_dir, label)
    with open(stem + ".json", "w") as file:
        json.dump(report, file, indent=2)
    rows = [_flatten(row) for row in report["results"]]
    fields = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with open(stem + ".csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Results written to {0}.json and {0}.csv".format(stem))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument(
        "--batch-sizes", nargs="+", type=int, default=list(DEFAULT_BATCH_SIZES)
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--threads", type=int, help="CPU threads for PyTorch")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument(
        "--torchscript",
        action="store_true",
        help="Also time traced TorchScript modules (removes Python overhead)",
    )
    parser.add_argument(
        "--torchscript-only",
        action="store_true",
        help="Time only traced TorchScript modules (full models and components)",
    )
    parser.add_argument(
        "--no-components",
        action="store_true",
        help="Skip the per-SU / fusion-centre component timings",
    )
    parser.add_argument(
        "--no-preprocessing",
        action="store_true",
        help="Skip timing of IQ-to-feature extraction",
    )
    parser.add_argument(
        "--checkpoint-dir",
        help="Directory with trained *_best.pt files (optional; latency is weight-independent)",
    )
    parser.add_argument(
        "--power",
        choices=("auto", "none", "jetson", "nvidia-smi", "rapl"),
        default="auto",
    )
    parser.add_argument("--power-seconds", type=float, default=3.0)
    parser.add_argument("--label", help="Device label used in output file names")
    parser.add_argument("--output-dir", default="benchmark_results")
    parser.add_argument("--export-onnx", metavar="DIR", help="Also export ONNX models")
    args = parser.parse_args(argv)
    if args.precision == "fp16" and not args.device.startswith("cuda"):
        parser.error("--precision fp16 is only supported with a CUDA device")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    if min(args.batch_sizes) < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("Batch sizes and repeats must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    info = system_info(args.device)
    label = args.label or default_label(info)
    power_source, power_reader = find_power_source(args.power, args.device)
    print("Benchmarking on {} (power source: {})".format(label, power_source or "none"))

    models = build_benchmark_models(args.models, args.checkpoint_dir)
    if args.export_onnx:
        export_onnx(models, args.export_onnx)
    if args.torchscript_only:
        runtimes = ["torchscript"]
    else:
        runtimes = ["eager"] + (["torchscript"] if args.torchscript else [])
    component_runtimes = runtimes if args.torchscript_only else ["eager"]
    model_info = {}
    results = []
    for name, model in models.items():
        complexity_batch = 8
        model_info[name] = describe_complexity(
            model["module"], model["inputs"](complexity_batch), complexity_batch
        )
        model_info[name].update({
            "weights": model["weights"],
            "report_per_su": model["report"],
            "report_bytes_per_su": model["report_bytes_per_su"],
        })
        parts = [("full model", model["module"], model["inputs"], runtimes)]
        if not args.no_components:
            parts.extend(
                (component, part["module"], part["inputs"], component_runtimes)
                for component, part in model["components"].items()
            )
        for component, module, make_inputs, part_runtimes in parts:
            print("{} [{}]".format(name, component), flush=True)
            for runtime in part_runtimes:
                for row in benchmark_module(
                    module, make_inputs, args, runtime, power_reader
                ):
                    row["model"] = name
                    row["component"] = component
                    results.append(row)
    if not args.no_preprocessing:
        print("Preprocessing")
        results.extend(preprocessing_rows(args))

    info["peak_process_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    report = {
        "label": label,
        "created_unix_s": time.time(),
        "system": info,
        "settings": {
            "batch_sizes": args.batch_sizes,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "precision": args.precision,
            "runtimes": runtimes,
            "power_source": power_source,
            "power_seconds": args.power_seconds if power_reader else None,
        },
        "models": model_info,
        "results": results,
        "definitions": {
            "median_ms": "Median wall-clock time of one forward call for the whole batch.",
            "per_sample_median_ms": "median_ms divided by the batch size.",
            "first_call_ms": "Cold first call, including one-off initialisation.",
            "report_bytes_per_su": "Bytes one SU sends to the fusion centre per decision.",
            "energy_per_sample_mj": "Mean board/device power while busy x time / samples.",
        },
    }
    write_results(report, args.output_dir, label)


if __name__ == "__main__":
    main()