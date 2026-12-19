# Research context: collaborative spectrum sensing under partial observations

Summary of the project state, findings, and next steps (last updated
2026-12-08). Detailed assumptions are in `assumptions.md`.

## 1. Setup

* **Hardware experiment:** 3 PlutoSDR PUs and 3 PlutoSDR SUs, 10 x 1 MHz
  channels around 2593.1 MHz, 10 MHz SU capture, 1024-sample frames at about
  9 frames/s. Each PU transmits unmodulated tones on 0–2 random channels for
  10–60 s. SUs log IQ, a max-bin energy-detector decision (70 dB threshold),
  and SNR. Ground truth comes from PU event logs.
* **Datasets:** Experiment_1 (three SUs, about 10 h, 335k aligned samples;
  trained on Colab, not stored locally). Experiment_2 (only SU-001 locally,
  used for RF calibration). Simulated data from `src/python-sim`.
* **Models before this work** (`src/training`): CEL-CNN (paper baseline,
  Zhang et al., IEEE TCCN 2024), STGNN, ConcatMLP. Runner:
  `python -m training.scenario1.run`.

## 2. Existing Experiment_1 results (chronological 70/15/15 split)

| Model | Params | F1 | PD | PFA | AUC (SNR groups) |
|---|---|---|---|---|---|
| CEL-CNN | 47,790 | 0.959 | 0.945 | 0.010 | 0.60 / 0.63 / 0.84 |
| STGNN | 98,124 | 0.912 | 0.895 | 0.024 | 0.58 / 0.56 / 0.66 |
| ConcatMLP | 67,402 | 0.410 | 0.448 | 0.294 | 0.25 / 0.26 / 0.21 |

## 3. Why CEL-CNN wins, and what was wrong (diagnosis)

1. **Evaluation bug (fixed):** `paper_results` never called `model.eval()`
   for STGNN/ConcatMLP, so they were validated and tested with Dropout
   active and BatchNorm using per-batch statistics of chronological test
   batches. That plausibly explains ConcatMLP's validation loss of about
   1.9 from epoch 1 and its AUC below 0.5. CEL-CNN's test evaluation used
   eval mode, so the comparison was biased against our models.
   **Rerun STGNN/ConcatMLP before drawing conclusions.**
2. **Input features:** STGNN/ConcatMLP read the *mean* of each channel's
   64 PSD bins, z-scored within the frame. Narrow PU tones are diluted and
   the absolute level is removed. CEL-CNN reads the 32 x 10 PSD grid, which
   keeps the tone peak. This, not the fusion idea, is the main architectural
   gap.
3. **Label noise caps every model:** PU logs are written at whole-second
   resolution before the SDR starts transmitting, and SU timestamps lag the
   RF. Measured on hardware, a PU turn-on is first detected a median 1.48 s
   after its logged time. With about 35 s events, roughly 4 % of occupied
   frames per event are mislabeled, which likely explains most of CEL-CNN's
   remaining 5.5 % missed detections. Report steady-state metrics alongside
   all-frame metrics.

## 4. What was added

### Architectural changes (`src/training`)

* `models/spectral_gnn.py` – **SpectralGNN**: CEL-style shared per-SU CNN
  encoder producing one token per (SU, channel); per-channel graph attention
  among SUs with a learned distance prior and location embedding;
  reliability-weighted readout (a blind SU does not dilute a sighted one,
  unlike CEL's equal probability average); cross-channel mixing; explicit
  `su_mask` for missing SUs; auxiliary local heads. 22,404 parameters
  (47 % of CEL-CNN's 47,790) at similar MACs.
* `models/spectral_concat_mlp.py` – **SpectralConcatMLP**: centralised
  concatenation baseline on the PSD grid with one MLP shared across
  channels (20,747 parameters).
* `common/training.py` – training with SU-dropout augmentation and
  auxiliary loss; ablations `SpectralGNN-MeanFusion` and
  `SpectralGNN-NoSUDropout`.
* `scenario1/run.py` – trains all 7 models; `--pretrained-dir` evaluates
  saved checkpoints without training; energy-detector OR/majority baselines;
  SU-failure and single-SU scenarios; saves `test_predictions.npz`.

### Metrics (`src/training/metrics/extended.py`, `docs/evaluation-metrics.md`)

From the literature: PD at fixed PFA (1/5/10 %), ROC-AUC, convergence,
per-band PD/PFA, ED + majority-vote baseline, parameters/MACs, runtime vs
batch size, robustness to missing sensors, reporting overhead, energy.
Added for this work: collaboration gain (single-SU vs fused), MCC,
balanced accuracy, average precision, exact-match ratio, Hamming loss,
frame-interference and idle-capture rates (DSA outcome), CFAR-style
validation threshold, Brier/ECE calibration, steady-state vs transition
metrics with onset/release delays, block-bootstrap 95 % CIs, and a paired
bootstrap test of the F1 difference to CEL-CNN.

### Inference benchmark (`src/benchmark`)

`src/benchmark/run_benchmark.sh <label>` on each device (CPU laptop, NVIDIA
GPU, Jetson Nano/Orin), then `python -m benchmark.compare <folder>`.
Measures median/p90/p95/p99 latency, throughput vs batch size, cold-start
time, eager vs TorchScript, fp16 on GPU, GPU memory, per-SU vs
fusion-centre latency, preprocessing cost, reporting bytes per SU, and
energy (Jetson INA3221, nvidia-smi, RAPL). Compatible with Python 3.6 /
PyTorch 1.10 for JetPack 4.6.

### Simulation (`src/python-sim`) and calibration (`src/dataset_analysis/rf_calibration.py`)

Calibrated against hardware: noise 31 counts RMS, DC residual, 12-bit ADC,
70 dB threshold, per-device kHz oscillator offsets, per-SU frame rates with
jitter, SU timestamp lag, PU whole-second logging plus TX start latency,
slow Rician fading, 3.65 dB shadowing, and obstruction loss for the
hidden-PU links. Simulated noise floor, idle peaks, DC level, and
detector switch latencies now match Experiment_2 within about 0.1–0.2 dB and
0.1–0.15 s; occupied-channel SNR is about 3.5 dB lower at the median.
Records keep the hardware format and add a sim-only `true_channels`.

## 5. Smoke test on 1 h of simulated data (CPU, 3 epochs)

Purpose: check that the full pipeline runs end to end. **Not a result for
the paper**: 3 epochs, 1 h of simulated data (33,746 aligned samples,
chronological 70/15/15 split), one seed, CEL-CNN clearly under-trained.
Outputs in `~/.cache/po-e2e-results`.

| Model | F1 | PD | PFA | ROC-AUC | PD @ 5 % PFA | Steady-state F1 | Transition F1 | Interference rate |
|---|---|---|---|---|---|---|---|---|
| CEL-CNN | 0.865 | 0.783 | 0.010 | 0.975 | 0.930 | 0.889 | 0.602 | 0.509 |
| STGNN (eval-mode fixed) | 0.883 | 0.904 | 0.055 | 0.947 | 0.901 | 0.902 | 0.659 | 0.230 |
| ConcatMLP (eval-mode fixed) | 0.942 | 0.921 | 0.013 | 0.973 | 0.937 | 0.968 | 0.666 | 0.190 |
| SpectralGNN | 0.974 | 0.968 | 0.008 | 0.983 | 0.970 | 0.999 | 0.700 | 0.070 |
| SpectralGNN-MeanFusion | 0.974 | 0.968 | 0.008 | 0.983 | 0.970 | 0.999 | 0.700 | 0.072 |
| SpectralGNN-NoSUDropout | 0.974 | 0.968 | 0.008 | 0.984 | 0.971 | 0.999 | 0.700 | 0.070 |
| SpectralConcatMLP | 0.973 | 0.968 | 0.008 | 0.981 | 0.970 | 0.998 | 0.699 | 0.071 |
| ED-OR (no learning) | 0.973 | 0.967 | 0.008 | – | – | 0.998 | 0.700 | 0.074 |
| ED-Majority | 0.935 | 0.894 | 0.007 | – | – | 0.959 | 0.663 | 0.241 |

SU-failure robustness (test F1; masked SUs are removed from the input):

| Scenario | STGNN | ConcatMLP | CEL-CNN | SpectralGNN | SpectralConcatMLP | ED-OR |
|---|---|---|---|---|---|---|
| all SUs | 0.883 | 0.942 | 0.865 | 0.974 | 0.973 | 0.973 |
| without SU1 | 0.868 | 0.843 | 0.859 | 0.970 | 0.965 | 0.970 |
| without SU2 | 0.841 | 0.835 | 0.824 | 0.964 | 0.956 | 0.943 |
| without SU3 | 0.829 | 0.895 | 0.881 | 0.972 | 0.970 | 0.969 |
| only SU1 | 0.807 | 0.824 | 0.846 | 0.956 | 0.950 | 0.918 |
| only SU2 | 0.723 | 0.792 | 0.796 | 0.848 | 0.840 | 0.846 |
| only SU3 | 0.655 | 0.395 | 0.681 | 0.756 | 0.738 | 0.747 |

What this does and does not show:

* The pipeline works: all 7 models train, the checkpoints reload, and the
  extended metrics, bootstrap CIs, paired tests, and plots are written.
* **The simulated task is too easy to rank models.** The OR of the SUs'
  own energy-detector decisions already reaches F1 0.973 (steady-state
  0.998). With 25 dB SNR tones and every PU visible to at least one SU, the
  spectral models only match ED-OR, and their ablations do not differ.
  Remaining errors sit in the transition windows (label lag, about 1.4 s
  median onset delay for every method), which no model can fix.
* Small gains over ED-OR appear only with a failed SU (without SU2:
  0.964 vs 0.943; only SU1: 0.956 vs 0.918), where the learned models use
  sub-threshold energy that the 70 dB detector discards.
* Consequence for the paper: always report ED-OR beside the learned
  models; on Experiment_1 check that CEL-CNN and SpectralGNN beat it. To
  separate the fusion methods in simulation, sweep harder settings (lower
  PU power or higher obstruction loss so that some PUs are below threshold
  at every SU, and more SUs). The simulator config supports both.

## 6. Suggested paper story

1. **Problem:** hidden PUs make single-SU sensing incomplete; CEL fuses by
   averaging, which treats a blind SU like a sighted one.
2. **Method:** SpectralGNN – spectral tokens + distance-aware attention +
   reliability pooling, trained with SU dropout; fewer parameters than CEL.
3. **Evidence on hardware:** F1/PD/PFA, PD at 5 % PFA, ROC, with bootstrap
   CIs and the paired test against CEL; steady-state metrics to separate
   model error from label lag; ablations (mean fusion, no SU dropout).
4. **Robustness:** SU-failure and single-SU scenarios (collaboration gain).
5. **Deployability:** latency/throughput/energy on laptop CPU, GPU, Jetson;
   per-SU vs fusion-centre latency; reporting bytes per SU (here CEL-CNN is
   cheaper: 40 B vs 1,280 B per SU – report this honestly, or reduce the
   token size / quantise it).
6. **Simulation:** hardware-calibrated simulator for controlled sweeps the
   hardware cannot give (SNR, number of SUs, obstruction).

## 7. Next steps

1. On Colab with Experiment_1: retrain all models
   (`--models STGNN ConcatMLP CEL-CNN SpectralGNN SpectralGNN-MeanFusion
   SpectralGNN-NoSUDropout SpectralConcatMLP --epochs 30`).
2. Run several seeds (`--seed`) for the main models; report mean ± std.
3. Run `src/benchmark/run_benchmark.sh` on the laptop, a GPU machine, and
   the Jetson; merge with `benchmark.compare`.
4. If SpectralGNN's F1 gain over CEL is not significant, tune token size
   and SU-dropout rate on validation data only, and emphasise robustness,
   parameter count, and per-SU latency.
5. Consider a label-alignment study using the simulator's `true_channels`
   (how much of the remaining error is label lag).
6. Build a harder simulated benchmark where ED-OR fails, for example lower
   `tx_hardware_gain_db` or higher `obstructed_links_db` loss so some PUs are below the 70 dB
   threshold at every SU, and 5–10 SUs. On the current default settings
   ED-OR already matches the learned models (section 5).

## 8. Local environment notes

* Project `.venv` (Python 3.14) has no PyTorch. A throw-away CPU PyTorch
  environment for tests is in `~/.cache/po-test-venv`; a 1 h simulated
  dataset is in `~/.cache/po-sim-1h`; smoke-test outputs in
  `~/.cache/po-e2e-results`. All can be deleted.
* Tests: `PYTHONPATH=src python -m unittest src/training/tests/test_*.py`,
  `cd src && PYTHONPATH=. python -m unittest benchmark.test_benchmark
  dataset_analysis.test_analysis`, and in `src/python-sim`:
  `PYTHONPATH=src python -m unittest discover -s tests`.
