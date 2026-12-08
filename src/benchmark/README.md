# Inference benchmark

Measures how fast each sensing model makes a fusion decision on the machine
it runs on: CPU laptops, NVIDIA GPUs, and Jetson boards. Run it on every
device with the same settings, then merge the reports into one comparison.

Models: `STGNN`, `ConcatMLP`, `CEL-CNN`, `SpectralGNN`,
`SpectralGNN-MeanFusion`, `SpectralConcatMLP`.

## Quick start

From the repository root:

```bash
python -m pip install torch numpy scipy scikit-learn   # matplotlib only for compare
src/benchmark/run_benchmark.sh laptop                  # CPU, plus CUDA if present
```

This writes `benchmark_results/<label>-cpu.json` and `.csv` (and
`-cuda-fp32` / `-cuda-fp16` files on a GPU machine). Collect the JSON files
from all devices in one folder and run:

```bash
PYTHONPATH=src python -m benchmark.compare all_devices/ --output-dir all_devices/comparison
```

`comparison.md` contains the tables; `latency_vs_batch.png` and
`latency_by_device.png` are the figures.

To benchmark trained weights (latency does not depend on them, but the
report records which were used), add
`--checkpoint-dir src/training/results_CEL`.

## What is measured

| Quantity | Meaning |
|---|---|
| `median_ms`, `p90/p95/p99_ms`, `std_ms` | Wall-clock time of one forward call for a whole batch, after warm-up. GPU work is synchronised before the clock stops. |
| `per_sample_median_ms` | `median_ms / batch_size`; latency per sensing decision when decisions are batched. |
| `throughput_samples_per_s` | Decisions per second at that batch size. |
| `first_call_ms` | Cold first call (CUDA context, cuDNN autotuning, allocator growth). |
| `cuda_peak_memory_mb` | Peak memory allocated by PyTorch on the GPU. |
| `parameters`, `macs_per_sample`, `serialized_size_kb` | Device-independent complexity. |
| `report_bytes_per_su` | Bytes each SU sends to the fusion centre per decision (reporting overhead). |
| `power.*`, `energy_per_sample_mj` | Board or device power while busy, idle power, and energy per decision (only when a power source is readable). |

Rows are produced for:

* the **full model** (centralised fusion), in eager mode and, with
  `--torchscript`, as a traced and frozen TorchScript module;
* **deployment parts**: `CEL-CNN [per-SU model]`, and
  `SpectralGNN [per-SU encoder]` / `SpectralGNN [fusion centre]`. In a
  distributed deployment the per-SU parts run in parallel on the SUs, so the
  decision latency is roughly *per-SU part + network transfer + fusion part*;
* **preprocessing**: the repository's IQ-to-feature code for three SU
  frames (Welch PSD). It uses the JSON list representation of IQ, so it is
  an upper bound for a live SDR pipeline that keeps IQ in NumPy.

Options worth knowing: `--batch-sizes 1 8 32 128 512`, `--repeats 200`,
`--warmup 20`, `--threads N` (CPU), `--precision fp16` (CUDA only),
`--power auto|none|jetson|nvidia-smi|rapl`, `--export-onnx DIR` (for
TensorRT's `trtexec`).

## Fair-comparison checklist

* Close other workloads; plug laptops into mains power.
* Use the same `--repeats`, `--warmup`, and batch sizes on every device.
* Report the PyTorch version, power mode, and precision (stored in each JSON).
* Use batch size 1 for "latency of one decision" and the largest batch for
  throughput.
* Treat `energy_per_sample_mj` as board-level energy; compare the dynamic
  value (busy minus idle) between devices.

## Jetson Nano

The original Jetson Nano supports JetPack 4.6 at most (Ubuntu 18.04,
Python 3.6). The benchmark code is kept compatible with Python 3.6 and
PyTorch 1.10 for this reason.

```bash
# 1. PyTorch: install NVIDIA's wheel for JetPack 4.6 (PyTorch 1.10, Python 3.6)
#    from the "PyTorch for Jetson" page on the NVIDIA developer forums, e.g.
sudo apt-get install -y python3-pip libopenblas-base libopenmpi-dev
pip3 install numpy torch-1.10.0-cp36-cp36m-linux_aarch64.whl
# 2. Remaining dependencies (apt is much faster than building from pip)
sudo apt-get install -y python3-scipy python3-sklearn
# 3. Fix clocks and run
sudo nvpmodel -m 0 && sudo jetson_clocks
src/benchmark/run_benchmark.sh jetson-nano
```

Power is read from the on-board INA3221 monitor automatically
(`--power jetson`). For newer boards (Xavier, Orin) the same commands work
with the PyTorch wheel matching their JetPack release.

For TensorRT numbers, export ONNX models and time them with `trtexec`:

```bash
PYTHONPATH=src python3 -m benchmark --export-onnx onnx_models --repeats 1 --batch-sizes 1
/usr/src/tensorrt/bin/trtexec --onnx=onnx_models/SpectralGNN.onnx --fp16
```

## Files

* `run.py` – command-line benchmark (`python -m benchmark`).
* `models.py` – wrappers that make every model return probabilities, and
  the per-SU / fusion-centre parts.
* `complexity.py` – parameters, MACs, and serialised size.
* `timing.py`, `power.py` – latency and power measurement.
* `compare.py` – merges reports from several devices.
* `run_benchmark.sh` – one command per device.
