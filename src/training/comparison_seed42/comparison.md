# Model comparison: detection results and inference benchmarks

Sources:

* Detection: `src/training/results_all_seed42/`. Experiment_1 (3 SUs,
  3 PUs, 10 channels), chronological split 234,254 / 50,196 / 50,196,
  30 epochs, seed 42, checkpoint chosen by validation F1. All numbers are
  on the held-out test set and come from `extended_metrics.json`.
* Inference: `benchmark_results/`. Laptop Intel i5-1035G1 CPU (4 threads),
  Colab Tesla T4 GPU (fp32 and fp16), and the Colab Xeon CPU (1 thread).

Better-than-CEL values are in **bold**.

## Detection results (test set, all SUs working)

| Model | Params | F1 | PD | PFA | ROC-AUC | PD @ 5 % PFA | MCC |
|---|---|---|---|---|---|---|---|
| CEL-CNN (paper) | 47,790 | 0.9594 | 0.9438 | 0.0092 | 0.9819 | 0.9689 | 0.9442 |
| **SpectralGNN** (ours) | **22,404** | **0.9664** | **0.9552** | **0.0084** | 0.9811 | **0.9691** | **0.9537** |
| **SpectralConcatMLP** (ours) | **20,747** | **0.9667** | **0.9570** | **0.0089** | 0.9790 | 0.9650 | **0.9541** |
| SpectralGNN-MeanFusion (ablation) | 22,404 | 0.9656 | 0.9541 | 0.0086 | 0.9812 | 0.9689 | 0.9525 |
| SpectralGNN-NoSUDropout (ablation) | 22,404 | 0.9656 | 0.9538 | 0.0084 | 0.9802 | 0.9678 | 0.9527 |
| ConcatMLP (old) | 67,402 | 0.9235 | 0.8948 | 0.0168 | 0.9582 | 0.9115 | 0.8959 |
| STGNN (old) | 98,124 | 0.9135 | 0.8912 | 0.0233 | 0.9515 | 0.9033 | 0.8816 |

Is the gain real? A paired block-bootstrap of the F1 difference to CEL-CNN,
on the same test frames, gives:

| Model | F1 gain over CEL-CNN | 95 % CI | Resamples where not better |
|---|---|---|---|
| SpectralGNN | +0.0070 | [+0.0043, +0.0104] | 0 % |
| SpectralConcatMLP | +0.0073 | [+0.0040, +0.0110] | 0 % |
| ConcatMLP (old) | −0.0359 | [−0.0461, −0.0266] | 100 % |
| STGNN (old) | −0.0459 | [−0.0554, −0.0362] | 100 % |

The gain is small but significant: the CI excludes zero. This is one seed;
confirm it with 2–3 more seeds.

## SpectralGNN vs CEL-CNN, metric by metric

| Metric | CEL-CNN | SpectralGNN | Better |
|---|---|---|---|
| F1 | 0.9594 | 0.9664 | **SpectralGNN** |
| Missed detections (1 − PD) | 5.6 % | 4.5 % | **SpectralGNN** (20 % fewer misses) |
| False alarms (PFA) | 0.92 % | 0.84 % | **SpectralGNN** |
| Exact-match ratio (all 10 channels right) | 0.866 | 0.890 | **SpectralGNN** |
| Worst channel PD (channel 6) | 0.891 | 0.927 | **SpectralGNN** |
| Frames where an SU would interfere with a PU | 11.6 % | 9.1 % | **SpectralGNN** |
| Steady-state F1 (more than 2 s from a PU switch) | 0.9876 | 0.9948 | **SpectralGNN** |
| Steady-state PFA | 0.15 % | 0.04 % | **SpectralGNN** |
| Calibration error (ECE, lower is better) | 0.0465 | 0.0178 | **SpectralGNN** |
| Brier score (lower is better) | 0.0252 | 0.0182 | **SpectralGNN** |
| SU-failure scenarios won (section 4) | 0 of 6 | 6 of 6 | **SpectralGNN** |
| Parameters | 47,790 | 22,404 | **SpectralGNN** (−53 %) |
| ROC-AUC | 0.9819 | 0.9811 | tie |
| PD @ 5 % PFA | 0.9689 | 0.9691 | tie |
| PD @ 10 % PFA | 0.9725 | 0.9716 | tie (CEL +0.001) |
| Transition-window F1 (within 2 s of a switch) | 0.660 | 0.667 | tie (label lag limits both) |
| Hitting a 5 % PFA target set on validation data | test PFA 4.0 % | test PFA 5.5 % | CEL-CNN |
| Bytes each SU sends per decision | 40 | 1,280 | CEL-CNN |

Summary: SpectralGNN wins at the operating point a deployed system uses
(threshold 0.5), in calibration, and under SU failure. Ranking metrics
(AUC, PD at fixed PFA) are a tie. CEL-CNN keeps the lower per-SU
communication cost; state this in the paper.

## Robustness when SUs fail (test F1)

A failed SU is removed from the input; no retraining.

| Scenario | CEL-CNN | SpectralGNN | SpectralConcatMLP | ED-OR |
|---|---|---|---|---|
| All SUs | 0.959 | **0.966** | **0.967** | 0.924 |
| Without SU1 | 0.947 | **0.962** | **0.961** | 0.802 |
| Without SU2 | 0.965 | **0.966** | **0.966** | 0.925 |
| Without SU3 | 0.951 | **0.963** | **0.958** | 0.841 |
| Only SU1 | 0.956 | **0.960** | 0.947 | 0.841 |
| Only SU2 | 0.866 | **0.887** | 0.337 | 0.609 |
| Only SU3 | 0.958 | **0.961** | 0.883 | 0.785 |

* SpectralGNN beats CEL-CNN in every scenario. The largest gains are
  without SU1 (+1.5 points) and with only SU2 (+2.1 points).
* SpectralConcatMLP is as good as SpectralGNN with 2–3 SUs, but fails with
  a single SU. That is the argument for graph fusion with SU masking.
* Ablations: attention fusion and SU-dropout training help only under
  failure. Only SU2: SpectralGNN 0.887, MeanFusion 0.874, NoSUDropout
  0.872. Without SU3: 0.963, 0.958, 0.956. With all SUs the three are
  equal.

## Model size and compute

| Model | Params | Model file | MACs per sample | Bytes per SU per decision |
|---|---|---|---|---|
| CEL-CNN | 47,790 | 237 KB | 5.88 M | 40 |
| SpectralGNN | **22,404** | **105 KB** | **5.74 M** | 1,280 |
| SpectralConcatMLP | **20,747** | **85 KB** | **0.21 M** | 1,280 |
| STGNN (old) | 98,124 | 392 KB | 0.25 M | 128 |
| ConcatMLP (old) | 67,402 | 272 KB | 0.07 M | 128 |

## Inference speed

TorchScript, median of 200 runs. Latency is for one decision covering all
3 SUs and 10 channels (batch 1). Throughput is at batch 512.

### Latency per decision (ms, lower is better)

| Model | Laptop CPU | Colab CPU | T4 GPU fp32 | T4 GPU fp16 |
|---|---|---|---|---|
| CEL-CNN | 3.46 | 3.02 | 1.70 | 2.12 |
| SpectralGNN | **1.66** | **1.61** | **1.36** | **1.66** |
| SpectralConcatMLP | **0.11** | **0.35** | **0.31** | **0.54** |
| STGNN (old) | 1.24 | 1.09 | 2.11 | 2.94 |
| ConcatMLP (old) | 0.08 | 0.09 | 0.22 | 0.19 |

### Throughput (samples per second, higher is better)

| Model | Laptop CPU | Colab CPU | T4 GPU fp32 | T4 GPU fp16 |
|---|---|---|---|---|
| CEL-CNN | 723 | 646 | 35,657 | 44,081 |
| SpectralGNN | **1,773** | **1,229** | **74,220** | **101,089** |
| SpectralConcatMLP | **69,715** | **34,099** | **1,047,476** | **1,235,702** |
| STGNN (old) | 62,900 | 77,790 | 237,971 | 172,613 |
| ConcatMLP (old) | 538,762 | 596,977 | 2,695,283 | 2,572,593 |

### Energy per sample (mJ, batch 512, lower is better)

| Model | Laptop CPU total | Laptop CPU dynamic | T4 GPU total | T4 GPU dynamic |
|---|---|---|---|---|
| CEL-CNN | 13.5 ± 1.0 | 10.9 ± 1.0 | 1.91 | 0.77 |
| SpectralGNN | **5.8 ± 0.5** | **4.2 ± 0.7** | **0.91** | **0.32** |
| SpectralConcatMLP | **0.25 ± 0.02** | **0.20 ± 0.05** | **0.06** | **0.02** |

*Total* is all the power drawn while the model runs, idle draw included
(laptop: RAPL CPU package; T4: board power from nvidia-smi). *Dynamic*
subtracts the idle power measured just before the run (section 7.9).

The laptop CPU values are the mean ± sample standard deviation of 5
separate runs (TorchScript, batch 512, 4 threads, 10 s power window,
model order rotated between runs). Raw files are in
`benchmark_results/laptop-cpu-energy-reruns/`. The T4 values are from a
single run.

SpectralGNN uses less energy than CEL-CNN on both devices and both
measures:

| | Total | Dynamic |
|---|---|---|
| Laptop CPU | 57 % less | 62 % less |
| T4 GPU | 52 % less | 58 % less |

On the CPU, SpectralGNN's dynamic energy was lower in all 5 runs
(3.3–5.0 mJ vs 9.6–12.1 mJ). All three models draw about the same
power while running (19–21 W), so energy per sample tracks run time.

The first CPU run is superseded. It gave 19.9 / 9.6 mJ total and
2.2 / 3.2 mJ dynamic (CEL-CNN / SpectralGNN), which made SpectralGNN's
dynamic energy look 45 % higher. That run's "idle" power read 9–13 W,
against 3–5 W in the reruns, and its model calls took about twice as
long. Something else was probably loading the CPU, which made the
idle-subtracted values unreliable.

### Peak GPU memory (T4 fp32, TorchScript, batch 512)

CEL-CNN 113 MB, SpectralGNN 133 MB, SpectralConcatMLP 21 MB. SpectralGNN
needs about 18 % more GPU memory than CEL-CNN; all are small.

### Speed summary, SpectralGNN vs CEL-CNN

* **2.1x** lower latency and **2.5x** higher throughput on the laptop CPU.
* **1.25x** lower latency and **2.1x** (fp32) to **2.3x** (fp16) higher
  throughput on the T4 GPU.
* **57 % less** total and **62 % less** dynamic energy per sample on the
  laptop CPU (mean of 5 runs); **52 %** and **58 %** less on the T4 GPU.
* SpectralConcatMLP on the laptop CPU: 32x lower latency and 96x higher
  throughput than CEL-CNN.

Turning the raw IQ of 3 frames into model input takes about 1.8 ms on the
laptop for every model. Add it to the model latency for end-to-end time.

## Improvement points from the training plots (seed 42)

These come from the plots in `src/training/comparison_seed42/`. Exact
numbers are from `src/training/old_results/results_all_seed42/`
(`comparison_metrics.json`, `extended_metrics.json`). Values marked
*(read from plot)* are estimates taken from the images.

### What the plots show

* **Where the gain over CEL-CNN comes from** (`test_metrics_comparison.png`).
  SpectralGNN improves on CEL-CNN through recall, not precision:
  * Recall is 0.944 / 0.955 / 0.957 for CEL-CNN / SpectralGNN / SpectralConcatMLP.
  * Precision is about the same for all three: 0.975 / 0.978 / 0.977.
  * SpectralConcatMLP is slightly ahead of SpectralGNN on recall and mean PD
    (0.9562 vs 0.9542).
* **Per-channel PD** (`test_per_channel_pd.png`). SpectralGNN's PD varies
  from 0.927 to 0.966 across channels, a spread of 0.039. CEL-CNN's spread is
  0.073 (0.891–0.964) and SpectralConcatMLP's is 0.029 (0.937–0.966).
  * Ch 5 is the weakest channel for every model. The plot counts channels
    from 0, so this is the channel called "channel 6" in the detection
    section above.
  * On Ch 5 SpectralGNN is 0.010 below SpectralConcatMLP (0.927 vs 0.937).
  * It is also slightly behind on Ch 7 (0.949 vs 0.955) and Ch 9 (0.949 vs 0.953).
* **Per-channel PFA** (`test_per_channel_pfa.png`). SpectralGNN's PFA ranges
  from 0.0062 (Ch 3) to 0.0106 (Ch 0), a 1.7x spread; CEL-CNN's ranges from
  0.0071 to 0.0124. Ch 0 is SpectralGNN's worst channel, and it is no better
  than CEL-CNN there (0.0106 vs 0.0104). With a 0–1 y-axis every bar sits
  near zero, so these differences are invisible in the figure.
* **ROC and PD at fixed PFA** (`test_roc.png`, `pd_at_fixed_pfa.png`).
  * **1 % PFA:** our models lead clearly here (PD 0.948 / 0.957 / 0.958 for
    CEL-CNN / SpectralGNN / SpectralConcatMLP). The detection section
    reports only 5 % and 10 %.
  * **Above 1 % PFA:** every curve flattens at about 96 % PD *(read from plot)*.
    From 1 % to 10 % PFA, SpectralGNN gains only 0.015 PD (0.957 → 0.972).
    About 3 % of positives stay missed even at 10 % PFA.
* **PU-off channels by SNR group** (`snr_conditioned_auc_roc.png`,
  `snr_conditioned_roc.png`). These plots measure how well the models rank
  channels where the PU is off but an SNR is still logged.
  * **ROC-AUC by SNR group (low / mid / high):**
    * CEL-CNN: 0.620 / 0.615 / 0.829
    * SpectralGNN: 0.613 / 0.640 / 0.825
    * SpectralConcatMLP: 0.598 / 0.597 / 0.828
  * **Who wins where:** SpectralGNN wins only the mid group (19.6–28.8 dB):
    +0.025 over CEL-CNN and +0.043 over SpectralConcatMLP. It is slightly
    behind CEL-CNN in the lowest group (−0.007). In the two lower groups
    all models are close to chance.
  * **The groups are very unbalanced:**
    * Negatives make up only 2.6 %, 2.5 % and 5.5 % of each group.
    * Only 25.7 % of test channels have a logged SNR.
    * So these curves are censored, not a clean SNR sweep.
* **Training convergence** (`training_convergence.png`).
  * **SpectralGNN overfits mildly after epoch 5.** Its validation loss is
    lowest at epoch 5 (0.1465; best validation F1 0.9705 at epochs 4–5) and
    rises steadily to 0.1520 by epoch 30 (+3.8 %). Train loss keeps falling
    over the same epochs (0.2117 → 0.2013), and validation F1 slips to 0.9684.
  * **SpectralConcatMLP does the same.** Its validation loss is lowest at
    epoch 5 (0.1529) and rises to 0.1571.
  * **CEL-CNN's validation loss is noisy and higher**, about 0.29–0.31, with
    the lowest value (0.2858) at epoch 23.
  * **SpectralGNN's train loss sits above its validation loss** (about 0.20 vs
    0.15). This is expected, because SU dropout is active only during
    training. So train loss can't be read as a measure of fit.

### Improvement points

1. **Stop training earlier.** Epochs 6–30 add nothing for SpectralGNN or
   SpectralConcatMLP (`training_convergence.png`). Options:
   * early stopping on validation loss with a patience of about 3;
   * a shorter cosine schedule of 8–10 epochs;
   * more weight decay or dropout.

   This gives the same checkpoint at about a third of the training cost,
   and may generalise slightly better.
2. **Close the Ch 5 gap for SpectralGNN.** It is 0.010 PD behind
   SpectralConcatMLP on everyone's weakest channel (`test_per_channel_pd.png`).
   * Try per-channel positive weights in the BCE loss.
   * Check whether the graph mixing pulls noise from neighbouring channels
     into Ch 5, by looking at its edge weights.
   * Check whether Ch 5 has more PU switches or lower SNR in the dataset.
3. **Use one threshold per channel instead of a single 0.5.** PD
   (0.927–0.966) and PFA (0.0062–0.0106) vary widely across channels, so a
   single threshold leaves performance on the table. Fit the per-channel
   thresholds on the validation set, for example to equalise PFA at about
   1 %. The global CFAR threshold already misses its target (5 % target,
   5.5 % on test), so calibration is a known weak spot.
4. **Reduce the missed-detection floor.** About 3 % of positives score below
   most negatives (`test_roc.png`, `pd_at_fixed_pfa.png`). That points to
   labelling or PU-switch transitions rather than the threshold.
   * Check whether these misses fall in the 2 s transition windows. That
     fits the steady-state vs transition gap in the detection section.
   * Try temporal context, such as stacking frames or a small GRU across
     frames.
   * Try label smoothing or shifting labels around PU switch events.
5. **Improve ranking at low and mid SNR, which is close to chance.**
   SpectralGNN's AUC is 0.613 and 0.640 in the two lower groups
   (`snr_conditioned_auc_roc.png`). Oversample or hard-mine the rare
   "SNR logged but PU off" frames. Also check whether they are mislabelled
   transitions or real interference.
6. **Match CEL-CNN in the lowest SNR group.** SpectralGNN trails by 0.007
   there. Each SU in CEL-CNN has its own local model. A per-SU local head or
   auxiliary loss, where each SU node also predicts on its own, could
   strengthen the weak-signal node features before fusion.
7. **Keep SpectralConcatMLP as the ablation and don't tune it further.** It
   is last in both lower SNR groups (0.598 / 0.597), and its ROC drops
   fastest above about 3 % PFA *(read from plot)*. The case for SpectralGNN
   rests on low-SNR results and SU failure (section 4), so those are the
   results to strengthen.
8. **Report low-PFA operating points in the paper.** At 1 % PFA SpectralGNN
   beats CEL-CNN by +0.008 PD, a clearer margin than the near-ties at 5 %
   and 10 %. Add PD at 0.5 % and 1 % PFA and a log-x ROC.
9. **Make the plots and their claims more reliable.**
   * Use a 0–0.015 y-axis in `test_per_channel_pfa.png`.
   * Show the negative count for each group in the SNR plots, and add
     bootstrap confidence intervals. A 0.025 AUC gap on about 1,100
     negatives may not be significant.
   * Use one channel-numbering convention throughout.
   * Point `RESULTS` in `plot_comparison.py` to
     `old_results/results_all_seed42`; the current path no longer exists.
   * Repeat with 2–3 more seeds.

## How each metric is calculated

Code: `src/training/evaluation.py` (sections 2–3), `src/training/paper_results.py`
(per-channel metrics and section 4), and `src/benchmark/` (sections 5–6).

**Notation.** The test set has $N = 50{,}196$ frames and $C = 10$ channels,
so $N C = 501{,}960$ channel decisions.

* $y_{n,c} \in \{0,1\}$ is the label for frame $n$, channel $c$ (1 = PU present).
* $p_{n,c} \in [0,1]$ is the model's output probability.
* $\hat y_{n,c} = \mathbb 1[p_{n,c} \ge 0.5]$ is the decision.

Unless stated otherwise, counts are **pooled over all $N C$ decisions**
(micro-averaged):

$$
TP = \sum_{n,c} \hat y\, y,\quad
FP = \sum_{n,c} \hat y\,(1-y),\quad
FN = \sum_{n,c} (1-\hat y)\, y,\quad
TN = \sum_{n,c} (1-\hat y)(1-y)
$$

### Detection at threshold 0.5 (sections 2, 3, 4)

| Metric | Formula |
|---|---|
| F1 | $\dfrac{2\,TP}{2\,TP + FP + FN}$ |
| PD | $\dfrac{TP}{TP + FN}$ |
| Missed detections | $1 - PD$ |
| PFA | $\dfrac{FP}{FP + TN}$ |
| MCC | $\dfrac{TP\cdot TN - FP\cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$ |
| Exact-match ratio | $\dfrac1N \sum_n \mathbb 1\big[\hat y_{n,c} = y_{n,c}\ \ \forall c\big]$ |
| Per-channel PD | $PD_c = \dfrac{TP_c}{TP_c + FN_c}$, counting only channel $c$ |
| Worst-channel PD | $\min_c PD_c$. Channel 6 is index 5 of `per_channel_pd` in `comparison_metrics.json`. |
| Frame interference rate | $\dfrac1N \sum_n \mathbb 1\big[\exists c:\ y_{n,c}=1,\ \hat y_{n,c}=0\big]$: frames where at least one occupied channel is called idle |

"20 % fewer misses" in section 3 is $(0.0562 - 0.0448)/0.0562$.

PD and PFA in this document are pooled. The `pd`/`pfa` fields in
`comparison_metrics.json` are a different quantity: the mean of the
per-channel values, $\frac1C\sum_c PD_c$. They differ slightly (CEL-CNN PD
0.9425 per-channel mean vs 0.9438 pooled). F1 is pooled in both files.

### Ranking and operating-point metrics

* **ROC-AUC.** Area under the ROC curve built from all $N C$ pairs
  $(p_{n,c}, y_{n,c})$ (`sklearn.roc_auc_score` on the flattened arrays).
  It is the probability that a random occupied decision gets a higher
  $p$ than a random idle one.
* **PD @ α PFA** (α = 5 %, 10 %). Sweep the threshold $t$ over the test
  ROC curve and keep the best PD whose PFA meets the target:
  $PD@\alpha = \max_t \{ PD(t) : PFA(t) \le \alpha \}$. The threshold is
  picked with test labels, as in the CEL paper's Fig. 8. This is a ranking
  metric, not a setting a deployed system could reach.
* **Hitting a 5 % PFA target set on validation data** (deployable
  version). Take the probabilities of all idle validation decisions and
  set $\tau$ to their $(1-\alpha)$ quantile, with $\alpha = 0.05$. On the
  test set, decide $\hat y = \mathbb 1[p > \tau]$ and report test PFA.
  Here $\tau_{CEL} = 0.158$ and $\tau_{SpectralGNN} = 0.042$.

### Calibration

* **Brier score:** $\dfrac{1}{NC}\sum_{n,c}(p_{n,c} - y_{n,c})^2$.
* **ECE:** split $[0,1]$ into $K = 15$ equal-width bins and let $B_k$ be the
  decisions whose $p$ falls in bin $k$. Then
  $$ECE = \sum_{k=1}^{K} \frac{|B_k|}{NC}\,\Big|\,\overline{p}_{B_k} - \overline{y}_{B_k}\Big|$$
  where $\overline{p}_{B_k}$ is the mean probability in the bin and
  $\overline{y}_{B_k}$ the fraction of occupied decisions in it.

### Steady state vs transition window

For each channel $c$, find the frames where the label changes. Let
$d_{n,c}$ be the time in seconds (from frame timestamps) between frame $n$
and the nearest label change on channel $c$.

* Steady-state set: $S = \{(n,c) : d_{n,c} > 2\text{ s}\}$.
* Transition window: every other decision.

Steady-state F1 and PFA use the formulas of 7.1, with counts pooled only
over the decisions in $S$. The transition-window values do the same over
the decisions outside $S$.

### Significance: paired block bootstrap (section 2)

Neighbouring frames are strongly correlated, so the bootstrap resamples
blocks of $L = 600$ consecutive frames (about one minute) instead of
single frames. One resample $b$:

1. Draw $\lceil N/L \rceil$ start indices uniformly from $\{0,\dots,N-L\}$.
2. Join the blocks and cut the result to $N$ rows. Call this row set $R_b$.
3. Compute both models' F1 on the **same** rows:
   $\Delta_b = F1_{model}(R_b) - F1_{CEL}(R_b)$.

With $B = 500$ resamples:

* **F1 gain** = $F1_{model} - F1_{CEL}$ on the full test set (not the
  bootstrap mean).
* **95 % CI** = the 2.5th and 97.5th percentiles of $\{\Delta_b\}$.
* **Resamples where not better** = $\frac1B\sum_b \mathbb 1[\Delta_b \le 0]$.

### Energy-detector baselines (ED-OR, ED-Majority)

$e_{n,s,c} \in \{0,1\}$ is SU $s$'s own hardware energy-detector decision
for channel $c$: node features 20–29, thresholded at 0.5. Over the set of
working SUs $A$:

* ED-OR: $\hat y_{n,c} = \mathbb 1\big[\sum_{s\in A} e_{n,s,c} \ge 1\big]$
* ED-Majority: $\hat y_{n,c} = \mathbb 1\big[\sum_{s\in A} e_{n,s,c} > |A|/2\big]$
  (2 of 3 when all SUs work)

The metrics of 7.1 are then computed from these decisions.

### SU-failure scenarios (section 4)

$A \subseteq \{SU1, SU2, SU3\}$ is the set of working SUs. Every scenario
uses the same trained weights and the same test frames, with no retraining.

| Model | How a failed SU is removed |
|---|---|
| CEL-CNN | Average only the remaining per-SU CNN probabilities: $p_{n,c} = \frac{1}{|A|}\sum_{s\in A} p^{(s)}_{n,c}$ |
| SpectralGNN and its ablations | `su_mask` marks the failed SU as missing. Attention gives it $-\infty$ score (MeanFusion averages only the available SUs). |
| SpectralConcatMLP | `su_mask` sets the failed SU's normalised PSD grid to zero before concatenation |
| STGNN, ConcatMLP (old) | The failed SU's input features are set to zero |
| ED-OR, ED-Majority | Fusion rule applied over $A$ only (7.6) |

The table reports pooled F1 (7.1). "+1.5 points" means
$100 \times (F1_{SpectralGNN} - F1_{CEL})$.

### Model size and compute (section 5)

* **Parameters:** total number of weights. CEL-CNN is 3 per-SU CNNs of
  15,930 parameters each, so 47,790.
* **Model file:** size of `torch.save(state_dict)` in bytes, divided by 1,024.
* **MACs per sample:** FLOPs counted by `torch.utils.flop_counter` for one
  forward pass at batch 8, divided by 2 (1 MAC = 2 FLOPs), then by 8.
* **Bytes per SU per decision:** the number of float32 values one SU sends
  to the fusion centre, times 4.

  | Model | What one SU sends | Bytes |
  |---|---|---|
  | CEL-CNN | 10 occupancy probabilities | 10 × 4 = 40 |
  | SpectralGNN | 10 channel tokens of 32 values each | 10 × 32 × 4 = 1,280 |
  | SpectralConcatMLP | the raw 32 × 10 PSD grid | 32 × 10 × 4 = 1,280 |
  | STGNN, ConcatMLP (old) | 32 handcrafted features | 32 × 4 = 128 |

### Speed, energy and memory (section 6)

**Timing loop**, for each model and batch size $b$:

1. One cold call, reported separately and not used.
2. 20 warm-up calls.
3. 200 timed calls with wall-clock times $t_1, \dots, t_{200}$
   (`time.perf_counter`). On the GPU, `torch.cuda.synchronize()` runs
   after each call, so the time includes the GPU kernels.

From that loop:

* **Latency** = $\operatorname{median}_i\, t_i$ at $b = 1$.
* **Throughput** = $b \,/\, \operatorname{median}_i\, t_i$ at $b = 512$.
* **Total energy per sample.** A background thread reads power every
  50 ms: the RAPL CPU-package counter on the laptop, nvidia-smi board power
  on the T4. Meanwhile the model runs back to back at $b = 512$ for
  $T \ge 3$ s and completes $k$ calls. With $\overline{P}_{busy}$ the mean
  reading, $E = \overline{P}_{busy}\, T / (k\, b)$. This includes the
  device's idle draw.
* **Dynamic energy per sample.** $\overline{P}_{idle}$ is the mean power
  over the 2 s before the run. Then
  $E_{dyn} = (\overline{P}_{busy} - \overline{P}_{idle})\, T / (k\, b)$.
* **Laptop CPU energy, averaged over runs.** The benchmark was run
  $R = 5$ times with $T \ge 10$ s, rotating the model order between runs.
  The table reports $\bar E = \frac1R\sum_r E_r$ and the sample standard
  deviation $\sqrt{\frac{1}{R-1}\sum_r (E_r - \bar E)^2}$, for both $E$
  and $E_{dyn}$. Savings use the means: $1 - \bar E_{model}/\bar E_{CEL}$.
* **Peak GPU memory:** `torch.cuda.max_memory_allocated()` at $b = 512$,
  with the counter reset before the run.
* **Ratios in the speed summary:**
  * Latency speed-up = $L_{CEL} / L_{model}$, e.g. 3.46 / 1.66 = 2.1x.
  * Throughput gain = $X_{model} / X_{CEL}$, e.g. 1,773 / 723 = 2.5x.
  * Energy saving = $1 - E_{model}/E_{CEL}$, e.g. 1 − 5.81/13.50 = 57 %
    (laptop CPU, total).
  * Per-SU speed-up = 1.93 / 1.03 = 1.9x.
* **Preprocessing:** median of 200 runs of `extract_channel_psd` on 3 SU
  frames of 1,024 IQ samples each.