# Inference benchmark tables: CEL-CNN vs SpectralGNN vs SpectralConcatMLP

Tables for the paper, built from the raw benchmark files in this folder. CEL-CNN is the reference model from the paper being compared against; SpectralGNN and SpectralConcatMLP are ours. All timings are for **TorchScript** (traced and frozen) modules in the precision shown, median of 200 timed calls after 20 warm-up calls. One sample is one fusion decision covering 3 SUs x 10 channels. In each column, the best value is in **bold**. Latency and energy do not depend on the trained weights, so the models use random weights.

## Table 1. Evaluation platforms

| Platform | Hardware | Execution | Precision | Framework | Power sensor |
|---|---|---|---|---|---|
| Laptop CPU | Intel Core i5-1035G1 (laptop) | 4 threads | fp32 | PyTorch 2.15.0 | RAPL CPU package |
| Colab CPU | Intel Xeon @ 2.0 GHz (Colab) | 1 thread | fp32 | PyTorch 2.14.1 | – |
| T4 fp32 | NVIDIA Tesla T4 (Colab) | CUDA | fp32 | PyTorch 2.14.1 | nvidia-smi GPU board |
| T4 fp16 | NVIDIA Tesla T4 (Colab) | CUDA | fp16 | PyTorch 2.14.1 | nvidia-smi GPU board |
| Nano CPU | Jetson Nano, 4x Cortex-A57 | 4 threads, MAXN | fp32 | PyTorch 1.10.0 | INA3221 module input (POM_5V_IN) |
| Nano GPU fp32 | Jetson Nano, 128-core Maxwell GPU | CUDA, MAXN | fp32 | PyTorch 1.10.0 | INA3221 module input (POM_5V_IN) |
| Nano GPU fp16 | Jetson Nano, 128-core Maxwell GPU | CUDA, MAXN | fp16 | PyTorch 1.10.0 | INA3221 module input (POM_5V_IN) |

Jetson Nano: JetPack 4.6.6 (L4T R32.7.6), CUDA 10.2, cuDNN 8.2, `nvpmodel -m 0` + `jetson_clocks`. Colab CPU has no power sensor, and its T4 runs read GPU board power only.

## Table 2. Model size and compute

| Model | Parameters | Size (KB) | MACs / sample (M) | Bytes sent per SU per decision |
|---|---:|---:|---:|---:|
| CEL-CNN [ref] | 47,790 | 236 | 5.88 | 40 |
| SpectralGNN (ours) | 22,404 | 105 | 5.73 | 1,280 |
| SpectralConcatMLP (ours) | 20,747 | 84 | 0.21 | 1,280 |

MACs are counted with module hooks on Conv, Linear and GRUCell layers. Size is the serialized fp32 TorchScript file.

## Table 3. Latency per decision (batch 1, median ms, lower is better)

| Model | Laptop CPU | Colab CPU | T4 fp32 | T4 fp16 | Nano CPU | Nano GPU fp32 | Nano GPU fp16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CEL-CNN [ref] | 3.46 | 3.02 | 1.70 | 2.12 | 11.9 | 11.3 | 11.5 |
| SpectralGNN (ours) | 1.66 | 1.61 | 1.36 | 1.66 | 31.1 | 5.89 | 7.80 |
| SpectralConcatMLP (ours) | **0.11** | **0.35** | **0.31** | **0.54** | **0.57** | **1.28** | **1.29** |

**Table 3b. Tail latency on the Jetson Nano (batch 1, p99 ms)**

| Model | Nano CPU | Nano GPU fp32 | Nano GPU fp16 |
|---|---:|---:|---:|
| CEL-CNN [ref] | 12.1 | 11.6 | 11.8 |
| SpectralGNN (ours) | 114 | 6.03 | 8.02 |
| SpectralConcatMLP (ours) | 4.93 | 1.35 | 1.34 |

## Table 4. Throughput (batch 512, samples/s, higher is better)

| Model | Laptop CPU | Colab CPU | T4 fp32 | T4 fp16 | Nano CPU | Nano GPU fp32 | Nano GPU fp16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CEL-CNN [ref] | 723 | 646 | 35,657 | 44,081 | 306 | 1,254 | 938 |
| SpectralGNN (ours) | 1,773 | 1,229 | 74,220 | 101,089 | 418 | 2,962 | 2,707 |
| SpectralConcatMLP (ours) | **69,715** | **34,099** | **1,047,476** | **1,235,702** | **7,357** | **26,570** | **27,746** |

## Table 5. Energy per decision (batch 512, mJ per sample, lower is better)

**(a) Total energy** (all power drawn during the run, idle included)

| Model | Laptop CPU | T4 fp32 | T4 fp16 | Nano CPU | Nano GPU fp32 | Nano GPU fp16 |
|---|---:|---:|---:|---:|---:|---:|
| CEL-CNN [ref] | 13.5 ± 1.03 | 1.91 | 1.52 | 17.2 | 5.00 | 6.70 |
| SpectralGNN (ours) | 5.81 ± 0.46 | 0.91 | 0.65 | 11.9 | 1.66 | 1.65 |
| SpectralConcatMLP (ours) | **0.25 ± 0.02** | **0.06** | **0.06** | **0.73** | **0.19** | **0.17** |

**(b) Dynamic energy** (idle power measured just before the run is subtracted)

| Model | Laptop CPU | T4 fp32 | T4 fp16 | Nano CPU | Nano GPU fp32 | Nano GPU fp16 |
|---|---:|---:|---:|---:|---:|---:|
| CEL-CNN [ref] | 10.9 ± 1.02 | 0.77 | 0.48 | 9.60 | 3.17 | 4.18 |
| SpectralGNN (ours) | 4.16 ± 0.65 | 0.32 | 0.23 | 6.38 | 0.87 | 0.83 |
| SpectralConcatMLP (ours) | **0.20 ± 0.05** | **0.02** | **0.03** | **0.37** | **0.10** | **0.09** |

**(c) Average power on the Jetson Nano (W, module input)**

| Model (idle / busy W) | Nano CPU | Nano GPU fp32 | Nano GPU fp16 |
|---|---:|---:|---:|
| CEL-CNN [ref] | 2.25 / 5.10 | 2.30 / 6.28 | 2.36 / 6.29 |
| SpectralGNN (ours) | 2.31 / 4.96 | 2.35 / 4.93 | 2.21 / 4.46 |
| SpectralConcatMLP (ours) | 2.65 / 5.33 | 2.34 / 4.98 | 2.23 / 4.72 |

Energy = mean busy power x run time / samples processed, with the model running back to back for at least 3 s (10 s for the laptop). Laptop CPU: mean ± sample standard deviation over 5 runs with the model order rotated. All other columns are one run each. The power sensors measure different things: CPU package (laptop), GPU board (T4) and the whole module input (Jetson). So compare models **within a column**, not absolute energy across platforms.

## Table 6. SpectralGNN and SpectralConcatMLP relative to CEL-CNN

Latency speed-up = L(CEL-CNN) / L(model) at batch 1. Throughput gain = X(model) / X(CEL-CNN) at batch 512. Energy saving = 1 − E(model) / E(CEL-CNN), total energy at batch 512. Values above 1x and positive savings favour our model.

| Model | Platform | Latency speed-up (bs 1) | Throughput gain (bs 512) | Energy saving |
|---|---|---:|---:|---:|
| SpectralGNN (ours) | Laptop CPU | 2.09x | 2.45x | +57 % |
| SpectralGNN (ours) | Colab CPU | 1.88x | 1.90x | – |
| SpectralGNN (ours) | T4 fp32 | 1.25x | 2.08x | +53 % |
| SpectralGNN (ours) | T4 fp16 | 1.27x | 2.29x | +57 % |
| SpectralGNN (ours) | Nano CPU | 0.38x | 1.37x | +31 % |
| SpectralGNN (ours) | Nano GPU fp32 | 1.93x | 2.36x | +67 % |
| SpectralGNN (ours) | Nano GPU fp16 | 1.47x | 2.89x | +75 % |
| SpectralConcatMLP (ours) | Laptop CPU | 32.15x | 96.46x | +98 % |
| SpectralConcatMLP (ours) | Colab CPU | 8.57x | 52.78x | – |
| SpectralConcatMLP (ours) | T4 fp32 | 5.41x | 29.38x | +97 % |
| SpectralConcatMLP (ours) | T4 fp16 | 3.91x | 28.03x | +96 % |
| SpectralConcatMLP (ours) | Nano CPU | 20.99x | 24.07x | +96 % |
| SpectralConcatMLP (ours) | Nano GPU fp32 | 8.88x | 21.19x | +96 % |
| SpectralConcatMLP (ours) | Nano GPU fp16 | 8.91x | 29.58x | +97 % |

A negative energy saving means the model used more energy than CEL-CNN.

## Table 7. Jetson Nano: latency vs batch size (median ms per batch)

**Nano CPU**

| Model | bs 1 | bs 8 | bs 32 | bs 128 | bs 512 |
|---|---:|---:|---:|---:|---:|
| CEL-CNN [ref] | 11.9 | 33.4 | 110 | 608 | 1,675 |
| SpectralGNN (ours) | 31.1 | 303 | 350 | 563 | 1,224 |
| SpectralConcatMLP (ours) | 0.57 | 2.37 | 14.4 | 36.0 | 69.6 |

**Nano GPU fp32**

| Model | bs 1 | bs 8 | bs 32 | bs 128 | bs 512 |
|---|---:|---:|---:|---:|---:|
| CEL-CNN [ref] | 11.3 | 11.4 | 31.2 | 116 | 408 |
| SpectralGNN (ours) | 5.89 | 6.22 | 11.5 | 44.1 | 173 |
| SpectralConcatMLP (ours) | 1.28 | 1.26 | 1.49 | 5.02 | 19.3 |

**Nano GPU fp16**

| Model | bs 1 | bs 8 | bs 32 | bs 128 | bs 512 |
|---|---:|---:|---:|---:|---:|
| CEL-CNN [ref] | 11.5 | 11.5 | 35.6 | 138 | 546 |
| SpectralGNN (ours) | 7.80 | 6.40 | 12.5 | 47.5 | 189 |
| SpectralConcatMLP (ours) | 1.29 | 1.30 | 1.42 | 4.83 | 18.5 |

## Table 8. Jetson Nano: split deployment (per-SU part and fusion centre, median ms)

In a cooperative-sensing deployment, each SU runs its own part of the model, and the fusion centre combines what the SUs send. SpectralConcatMLP has no separate parts, because its SUs send their features straight to the fusion MLP.

| Part | CPU bs 1 | CPU bs 512 | GPU fp32 bs 1 | GPU fp32 bs 512 | GPU fp16 bs 1 | GPU fp16 bs 512 |
|---|---:|---:|---:|---:|---:|---:|
| CEL-CNN [ref] – per-SU model | 3.85 | 557 | 3.81 | 134 | 5.22 | 182 |
| SpectralGNN (ours) – per-SU encoder | 16.9 | 524 | 1.91 | 39.0 | 1.91 | 44.7 |
| SpectralGNN (ours) – fusion centre | 1.25 | 412 | 3.86 | 56.8 | 5.12 | 55.6 |

## Table 9. Peak GPU memory (batch 512, MB) and end-to-end latency on the Jetson Nano

| Model | T4 fp32 | T4 fp16 | Nano GPU fp32 | Nano GPU fp16 |
|---|---:|---:|---:|---:|
| CEL-CNN [ref] | 113 | 68.8 | 104 | 58.1 |
| SpectralGNN (ours) | 133 | 103 | 122 | 136 |
| SpectralConcatMLP (ours) | 21.4 | 14.9 | 10.3 | 5.2 |

Turning the raw IQ of 3 SU frames into model input (PSD grids, NumPy/SciPy on the Nano CPU) takes **6.24 ms** (median). Adding it to the model latency gives the end-to-end time for one decision on the Nano:

| Model (ms) | Nano CPU | Nano GPU fp32 | Nano GPU fp16 |
|---|---:|---:|---:|
| CEL-CNN [ref] | 18.12 | 17.59 | 17.74 |
| SpectralGNN (ours) | 37.30 | 12.13 | 14.05 |
| SpectralConcatMLP (ours) | 6.81 | 7.52 | 7.53 |

## Key observations

* **Jetson Nano GPU:** SpectralGNN answers one decision in 5.89 ms against 11.35 ms for CEL-CNN (1.9x faster). At batch 512 it is 2.4x faster and uses 67 % less energy per decision.
* **Jetson Nano CPU (Cortex-A57):** the order flips at small batches. SpectralGNN takes 31.1 ms against 11.9 ms for CEL-CNN at batch 1. SpectralGNN's per-channel GRU and graph layers run as many small, sequential operations, and the A57 runs these slowly. On x86 CPUs, SpectralGNN is faster than CEL-CNN (Table 3).
* **SpectralConcatMLP** is the lightest model everywhere except on the GPUs at batch 1, where kernel-launch overhead dominates. It takes 0.57 ms on the Nano CPU and 1.28 ms on the Nano GPU, and needs the least energy per decision on every platform.
* **fp16 on the Nano** brings no speed-up at batch 1 (Maxwell has no tensor cores) and is slower for CEL-CNN at batch 512 (546 vs 408 ms), so fp32 is the better deployment choice on this device.
* **Real-time budget:** all three models plus preprocessing finish within 18 ms per decision on the Nano GPU.

## Source files

* Laptop CPU: `benchmark_results/Intel-R-Core-TM-i5-1035G1-CPU-1-00GHz-cpu/Intel-R-Core-TM-i5-1035G1-CPU-1-00GHz-cpu.json`
* Colab CPU: `benchmark_results/colab-t4/colab-t4-cpu/colab-t4-cpu.json`
* T4 fp32: `benchmark_results/colab-t4/colab-t4-cuda/colab-t4-cuda-fp32.json`
* T4 fp16: `benchmark_results/colab-t4/colab-t4-cuda/colab-t4-cuda-fp16.json`
* Nano CPU: `benchmark_results/jetson-nano/jetson-nano-cpu.json`
* Nano GPU fp32: `benchmark_results/jetson-nano/jetson-nano-cuda-fp32.json`
* Nano GPU fp16: `benchmark_results/jetson-nano/jetson-nano-cuda-fp16.json`
* Laptop CPU energy (5 runs): `benchmark_results/laptop-cpu-energy-reruns/run1–5.json`
