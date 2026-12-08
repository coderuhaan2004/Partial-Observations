# Partial-observation training guide

## Reference implementation

The notebooks in `PartialObservation` generate one wideband PSD-like tensor per
example. Its shape is `[batch, 1, frequency_points, channels]`; the matching
label is `[batch, channels]` with binary occupancy values.

`standalone_cnn` has ordinary convolutional layers and predicts all channels at
one node. `decouple_cnn` shares the early convolutional layers, then uses
grouped convolutions and a per-channel output mask so channel-specific paths
can be exchanged independently. `decouple_cnn_mod` expresses the final
per-channel paths as a `ModuleList`.

For collaborative training, `class_dir` assigns a fixed subset of channels to
each SU. Each SU receives only its local slice of the training tensor and
label. Local models train with `BCEWithLogitsLoss`; their shared and
band-specific weights are exchanged during the collaboration rounds. At
evaluation, each SU's logits are placed back into the global channel positions
and combined by the notebook's decision-fusion rule. The notebooks use logits,
not thresholded probabilities, during loss calculation.

## Collected hardware data

The hardware dataset differs from the notebook data in two important ways:

1. SU files contain complex IQ frames and local detector decisions, not PSD
   tensors.
2. PU files contain timestamped activity intervals and occupancy vectors, not
   labels attached to each SU frame.

`src/training/data_preprocessor.py` handles this conversion. For every SU
frame it computes a Hann-windowed, centered FFT, converts power to dB, bins the
10 MHz capture into the configured 10 channels, and interpolates each channel
to 64 frequency points. It labels a frame by OR-ing the occupancy vectors of
all PU intervals containing that frame timestamp. No nearest-event label is
invented, and the original SU id, timestamp, and local detector decision are
retained for auditing.

Run preprocessing only with:

```bash
python src/training/data_preprocessor.py \
  dataset/fusion/JSON data/partial_observation.npz
```

The output contains `data` with shape `[N, 1, 64, 10]`, `labels` with shape
`[N, 10]`, plus `local_detections`, `su_ids`, and `timestamps`. CSV input is
also supported by pointing the command at `dataset/fusion/CSV`.

## Our training design

### Experiment 1 GNN input

The three stationary streams in `src/data/secondary/Experiment_1` are JSONL
files with asynchronous timestamps. The GNN loader indexes byte offsets and
reads IQ frames lazily, aligns SU frames to the nearest timestamp within
0.25 seconds, and ORs the three PU state timelines into the ten-channel
target. Samples before the first or after the last common PU-covered interval
are excluded.

The training split is chronological: 70% train, then 15% validation, then 15%
test. This avoids putting adjacent, highly correlated IQ frames in different
partitions. To train on Experiment 1 from the repository root:

```bash
PYTHONPATH=src python3 -m training.GNN.train \
  --data-dir src/data/secondary/Experiment_1
```

Our partial observation is dynamic and sample-dependent. A PU can use any
channel, and an SU can miss a nearby transmission because of distance and
received SNR. Therefore, a fixed `class_dir` is the wrong abstraction. The
training sample should instead be represented as:

```text
x[sample]       [1, 64, 10]   measured PSD features
y[sample]       [10]          global PU ground truth
o[su, sample]   [10]          observability/reliability mask
```

`y` is the target and `o` is not the SU's occupancy decision. A false local
detection can mean either an empty channel or a missed PU, so
`local_detections` must not be used directly as `o`. The mask should be
estimated from the experiment's geometry/calibration or from a training-only
reliability rule. It must be created without using the validation or test
labels. If no defensible mask is available, use `o = 1` for every channel and
describe the experiment as multi-SU learning, not partial-observation
learning.

### Minimal model change

Keep the existing CNN geometry and use `nch=10` for every SU. Do not create a
different model width for each SU and do not remap channels into local indices.
The model always returns ten logits in the global channel order.

The PSD conversion remains the input adapter; the CNN does not need to know
whether a `[64, 10]` feature matrix came from a synthetic PSD or a measured
periodogram. Normalize the measured features using statistics computed on the
training split only. Initially keep one input channel. If the model needs to
know which columns are unreliable, the smallest architectural extension is to
concatenate `o` expanded from `[10]` to `[64, 10]` and change the first
convolution from `Conv2d(1, ...)` to `Conv2d(2, ...)`. This should be an
experiment, not the default: zeroing an unobserved band without an explicit
mask can be confused with a genuinely quiet band.

### Local objective

Each SU trains on its own frames, but contributes loss only for observable
channels:

```text
loss_s = sum(o[s,c] * BCEWithLogitsLoss(logit[s,c], y[s,c]))
         / max(sum(o[s,c]), 1)
```

The model still predicts all ten channels. Masking the loss prevents a missed
or unavailable observation from being treated as a trustworthy negative label.
The global PU labels remain the supervision; SU detector outputs are not
replacements for them.

### Weight sharing and aggregation

Use one local `decouple_cnn` (or `decouple_cnn_mod`) instance per SU, with all
instances configured identically as `nch=10`:

1. Aggregate the early/shared layers with ordinary sample-weighted FedAvg.
2. Aggregate each channel-specific grouped-convolution and output-head slice
   using only the number of valid observations for that channel:
   `weight[c] = sum(o[:, c])`.
3. Leave a channel-specific slice unchanged in a round when its valid count is
   zero.
4. Evaluate by producing ten global logits per SU and applying the same
   channel-wise masked metrics. A majority-vote fusion is optional and should
   be reported separately from the neural model's per-channel results.

This preserves the paper's shared-versus-band-specific idea without assuming
that a band permanently belongs to one SU. The random PU channel assignment
is handled by `y`; it does not require changing the convolutional channel
layout.

### What changes in the implementation

The next training implementation should add only these pieces around the
existing model:

1. A dataset loader for the `.npz` arrays, with a train/validation/test split
   performed by time or event, not by randomly duplicating adjacent frames.
2. A reliable `observation_mask` field and a masked BCE loss.
3. A local-training loop that returns model weights and per-channel valid
   counts.
4. A merger that applies ordinary FedAvg to shared parameters and weighted
   aggregation to channel-specific parameters.

No change to the PSD tensor dimensions or the core convolutional blocks is
needed for the first experiment. This is the smallest implementation that is
directly analogous to the paper while matching our moving PU bands and
distance-dependent SU observations.

## Three-SU comparison figures

For a three-SU dataset in the hardware JSONL format, run the comparison from
the repository root:

```bash
python -m pip install -r src/training/requirements.txt
PYTHONPATH=src python -m training.paper_results \
  --data-dir path/to/experiment \
  --output-dir path/to/results \
  --epochs 50 \
  --models CEL-CNN \
  --device cuda
```

By default, the runner finds one `su-001..003*.jsonl` stream and one
`pu-001..003*.json` or `.jsonl` log per device. Use `--su-files` and
`--pu-files` followed by three paths each if a directory contains multiple
experiments or differently named files. The split is chronological. `--models`
accepts one or more of `STGNN`, `ConcatMLP`, and `CEL-CNN`; by default, all
three are trained and compared. The example selects only CEL-CNN, so the other
models are neither trained nor included in its results.
Training defaults to CUDA and reports the GPU name; it fails clearly if CUDA
is unavailable. Pass `--device cpu` to opt into CPU training.

The CNN derives a `[32, 10]` grid from each SU's IQ frame by averaging adjacent
Welch PSD bins. It trains one ten-channel CNN per SU against the shared PU
ground-truth labels. The initial convolution is averaged across SUs, while
each channel's grouped-convolution and output-head weights are averaged across
matching channel branches. The best checkpoint is selected using validation
F1 from mean-probability fusion. `cel_majority_vote_metrics` separately
records the paper-style thresholded majority-vote result. This adapts the
collaboration to dynamic, all-channel observations instead of assigning each
SU a fixed `class_dir`.

The CNN PSD grids are cached as float16 when CEL-CNN is selected, adding about
`N * 3 * 32 * 10 * 2` bytes for `N` aligned samples. Other `SpectrumDataset`
uses retain their existing memory footprint unless `include_cnn_features=True`
is requested.

The runner writes `training_convergence.png`, `test_roc.png`,
`snr_conditioned_roc.png`, `detection_vs_snr.png` (when finite SNR values are
available), `comparison_metrics.json`, and best weights for the selected
models to the output directory.
`snr_conditioned_roc.png` shows a separate ROC panel for each model, with up to
three ROC curves per panel for low-, middle-, and high-SNR quantile groups.
Quantiles are computed from finite held-out test SNR observations. A group is
plotted only when it contains both occupied and vacant ground-truth channels;
its sample counts and AUC are recorded in the metrics JSON.
The SNR plot uses the maximum finite logged per-channel SNR across the three
SUs and reports how many positive test examples had such a value. Hardware
writers that emit SNR only after a local detection produce a censored SNR
sample; in that case the curve is a conditional trend over the available
measurements, not a controlled or unbiased probability-of-detection sweep.
Up to eight quantile bins are formed from eligible positive test examples; the
x-coordinate is each bin's median SNR. Interpret it over the measured x-axis
range only; the runner does not invent or extrapolate values to the paper's
SNR range. Null SNR is replaced by a `-30 dB` sentinel only in the existing
normalized model input; it is never plotted as a measured value.

The comparison assumes that the three SU streams belong to the same run, the
PU event logs are ground truth, timestamps are trustworthy, and the configured
`SU_LOCATIONS` are suitable for the graph edges. It uses a single
chronological 70/15/15 split and one random seed. Result JSON records the input
file paths and assumptions so generated figures can be traced to the supplied
dataset.
## Spectral models (SpectralGNN, SpectralConcatMLP)

The original STGNN and ConcatMLP read 32 handcrafted features per SU. The
PSD part of those features is the *mean* of each channel's 64 Welch bins,
z-scored across the ten channels of the same frame. A PU tone occupies only
one or two bins, so the mean dilutes it, and the per-frame z-score removes
the absolute level that separates "one strong tone" from "noise only".
CEL-CNN instead reads the 32 x 10 PSD grid, which keeps the tone peak.
The new models use the same grid as CEL-CNN, so differences come from the
architecture and fusion, not the input.

`SpectralGNN` (`training/GNN/spectral_gnn.py`):

1. Every SU runs a shared CNN encoder on its own PSD grid, referenced to the
   frame's median bin (noise floor). Kernels span three channels (adjacent
   leakage); bins are max- and mean-pooled (the hardware detector also uses
   the maximum bin). The result is one 32-value token per SU and channel,
   plus a local occupancy logit per channel.
2. For every channel, the SU tokens exchange messages in one graph-attention
   round. The attention score adds a learned multiple of the log
   inverse-distance edge weight (the STGNN graph) and an SU location
   embedding.
3. A reliability score per SU and channel weights the readout, so an SU
   that cannot see a PU does not dilute an SU that can. CEL-CNN, in
   contrast, averages all SU probabilities equally.
4. A 3-tap convolution across channels mixes neighbouring channels before
   the per-channel output.

Training (`training/spectral_train.py`) uses the CEL loaders and split,
pos-weighted BCE, AdamW with cosine decay, checkpoint selection by
validation F1, random single-SU dropout (15 % of samples), and an auxiliary
loss on the local heads (weight 0.3). Missing SUs are excluded through
`su_mask`, so the trained model also works when an SU fails.

Ablations: `SpectralGNN-MeanFusion` replaces attention and reliability
pooling with a mean over SUs; `SpectralGNN-NoSUDropout` trains without SU
dropout.

`SpectralConcatMLP` (`training/ConcatMLP/spectral_concat_mlp.py`) is the
improved centralised baseline. It keeps concatenation fusion, but classifies
channel *c* from the noise-referenced PSD of channels *c−1, c, c+1* at all
SUs with one MLP shared by all channels.

Train everything, or only the new models:

```bash
PYTHONPATH=src python -m training.paper_results \
  --data-dir path/to/Experiment_1 --output-dir results_all --epochs 30 \
  --models CEL-CNN SpectralGNN SpectralGNN-MeanFusion SpectralGNN-NoSUDropout SpectralConcatMLP
```

Re-evaluate saved checkpoints with the new metrics without retraining:

```bash
mkdir all_checkpoints && cp src/training/results_CEL/*.pt src/training/results_our_models/*.pt all_checkpoints/
PYTHONPATH=src python -m training.paper_results \
  --data-dir path/to/Experiment_1 --output-dir results_reevaluated \
  --models STGNN ConcatMLP CEL-CNN --pretrained-dir all_checkpoints
```

Note that the STGNN and ConcatMLP checkpoints in `results_our_models` were
*selected* while validation ran in training mode (see below), so retraining
them gives the fair comparison.

### Additional outputs

* `test_predictions.npz` – test labels, timestamps, SU detector decisions,
  and every model's validation and test scores.
* `extended_metrics.json` – metrics from `training/evaluation.py` (see
  `docs/evaluation-metrics.md`); recompute with
  `python -m training.evaluation --predictions .../test_predictions.npz`.
* `su_failure_robustness.png` and `comparison_metrics.json →
  su_failure_robustness` – F1/PD/PFA with one SU missing and with a single SU.
* `pd_at_fixed_pfa.png` – test PD at 1, 5, and 10 % PFA.

### Evaluation fixes

* `paper_results._fit_model` now switches the model to `eval()` before
  validation and testing. Previously STGNN (Dropout) and ConcatMLP
  (BatchNorm, Dropout) were validated and tested in training mode, which
  made BatchNorm normalise each chronological test batch with its own
  statistics. CEL-CNN's test evaluation was already in eval mode, so the
  earlier comparison was biased against STGNN and ConcatMLP.
* CEL-CNN validation during training also runs in `eval()` mode now; this
  affects only checkpoint selection.
* `JsonlFrameIndex` can be pickled, so DataLoader workers start under
  Python 3.14's default `forkserver` method.
