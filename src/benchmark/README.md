# Inference benchmark

Measures how fast the trained fusion models run on the devices used in the
[hardware experiment](../experiment/README.md) setup: CPU laptops, NVIDIA
GPUs and Jetson boards. It reports latency, throughput, model size, and
energy per decision where power can be read.

Models: `STGNN`, `ConcatMLP`, `CEL-CNN`, `SpectralGNN`,
`SpectralGNN-MeanFusion`, `SpectralConcatMLP`.

## Files

```
benchmark/
├── run_benchmark.sh   # one command per device
├── run.py             # benchmark CLI (`python -m benchmark`)
├── models.py          # model wrappers and per-SU / fusion-centre parts
├── timing.py          # latency measurement
├── power.py           # power readings (Jetson, nvidia-smi, RAPL)
├── complexity.py      # parameters, MACs, model size
├── compare.py         # merges reports from several devices
└── test_benchmark.py  # unit tests
```

## Run

1. On each device, from the repository root:

   ```bash
   pip install torch numpy scipy scikit-learn matplotlib
   src/benchmark/run_benchmark.sh laptop        # label for this device
   ```

   This writes `benchmark_results/<label>-cpu.json` (and `-cuda-fp32` /
   `-cuda-fp16` on a GPU). To record which trained weights were used, add
   `--checkpoint-dir src/training/results/scenario1/seed42`.

2. Copy the JSON files from all devices into one folder and compare:

   ```bash
   PYTHONPATH=src python -m benchmark.compare all_devices/ \
     --output-dir all_devices/comparison
   ```

   This writes `comparison.md` plus latency plots.

Useful options: `--batch-sizes 1 8 32`, `--repeats 200`, `--warmup 20`,
`--threads N`, `--power auto|none|jetson|nvidia-smi|rapl`.

## Jetson Nano

Uses JetPack 4.6 (Python 3.6, PyTorch 1.10); the code is kept compatible.

```bash
sudo apt-get install -y python3-pip libopenblas-base libopenmpi-dev python3-scipy python3-sklearn
pip3 install numpy torch-1.10.0-cp36-cp36m-linux_aarch64.whl   # NVIDIA's Jetson wheel
sudo nvpmodel -m 0 && sudo jetson_clocks
src/benchmark/run_benchmark.sh jetson-nano
```

For a fair comparison, use the same options on every device, close other
programs, and keep laptops on mains power.
