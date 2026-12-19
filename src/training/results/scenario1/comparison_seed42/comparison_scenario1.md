# Scenario 1: detection results of CEL-CNN, SpectralGNN and SpectralConcatMLP

Better-than-CEL values are in **bold**.

## Detection results (test set)

| Model | F1 | PD | PFA | ROC-AUC | PD @ 1 % PFA | PD @ 5 % PFA | MCC |
|---|---|---|---|---|---|---|---|
| CEL-CNN (paper) | 0.9594 | 0.9438 | 0.0092 | 0.9819 | 0.9484 | 0.9689 | 0.9442 |
| SpectralGNN (ours) | **0.9664** | **0.9552** | **0.0084** | 0.9811 | **0.9565** | **0.9691** | **0.9537** |
| SpectralConcatMLP (ours) | **0.9667** | **0.9570** | **0.0089** | 0.9790 | **0.9579** | 0.9650 | **0.9541** |

Is the gain real? A paired block-bootstrap of the F1 difference to CEL-CNN,
on the same test frames, gives:

| Model | F1 gain over CEL-CNN | 95 % CI | Resamples where not better |
|---|---|---|---|
| SpectralGNN | +0.0070 | [+0.0043, +0.0104] | 0 % |
| SpectralConcatMLP | +0.0073 | [+0.0040, +0.0110] | 0 % |

The gain is small but significant: the CI excludes zero. This is one seed;
confirm it with 2–3 more seeds.

## Metric by metric

| Metric | CEL-CNN | SpectralGNN | SpectralConcatMLP | Better than CEL |
|---|---|---|---|---|
| F1 | 0.9594 | **0.9664** | **0.9667** | both |
| Missed detections (1 − PD) | 5.6 % | **4.5 %** | **4.3 %** | both (20 % / 23 % fewer misses) |
| False alarms (PFA) | 0.92 % | **0.84 %** | **0.89 %** | both |
| Exact-match ratio (all 10 channels right) | 0.866 | **0.890** | **0.892** | both |
| Worst channel PD (channel 6) | 0.891 | **0.927** | **0.937** | both |
| Frames where an SU would interfere with a PU | 11.6 % | **9.1 %** | **8.8 %** | both |
| Steady-state F1 (more than 2 s from a PU switch) | 0.9876 | **0.9948** | **0.9951** | both |
| Steady-state PFA | 0.15 % | **0.04 %** | **0.09 %** | both |
| Calibration error (ECE, lower is better) | 0.0465 | **0.0178** | **0.0161** | both |
| Brier score (lower is better) | 0.0252 | **0.0182** | **0.0182** | both |
| ROC-AUC | 0.9819 | 0.9811 | 0.9790 | tie / CEL |
| PD @ 1 % PFA | 0.9484 | **0.9565** | **0.9579** | both |
| PD @ 5 % PFA | 0.9689 | 0.9691 | 0.9650 | tie / CEL |
| PD @ 10 % PFA | 0.9725 | 0.9716 | 0.9676 | CEL |
| Transition-window F1 (within 2 s of a switch) | 0.660 | 0.667 | 0.667 | tie (label lag limits all) |
| Hitting a 5 % PFA target set on validation data | test PFA 4.0 % | test PFA 5.5 % | test PFA 5.0 % | SpectralConcatMLP on target; CEL below, SpectralGNN above |

Summary: both of our models beat CEL-CNN at the operating point a deployed
system uses (threshold 0.5), at low false-alarm rates (1 % PFA) and in
calibration. Ranking metrics at higher PFA (ROC-AUC, PD at 5 % and 10 % PFA)
are a tie or slightly favour CEL-CNN. SpectralGNN and SpectralConcatMLP are
equal on almost every metric with all three SUs working.

## Training plots (seed 42)

These come from the plots in `src/training/results/scenario1/comparison_seed42/`. Exact
numbers are from `src/training/results/scenario1/seed42/`
(`comparison_metrics.json`, `extended_metrics.json`). Values marked
*(read from plot)* are estimates taken from the images.

* **Where the gain over CEL-CNN comes from** (`test_metrics_comparison.png`).
  Our models improve on CEL-CNN through recall, not precision:
  * Recall is 0.944 / 0.955 / 0.957 for CEL-CNN / SpectralGNN / SpectralConcatMLP.
  * Precision is about the same for all three: 0.975 / 0.978 / 0.977.
  * SpectralConcatMLP is slightly ahead of SpectralGNN on recall and mean PD
    (0.9562 vs 0.9542).
* **Per-channel PD** (`test_per_channel_pd.png`). SpectralGNN's PD varies
  from 0.927 to 0.966 across channels, a spread of 0.039. CEL-CNN's spread is
  0.073 (0.891–0.964) and SpectralConcatMLP's is 0.029 (0.937–0.966).
  * Ch 5 is the weakest channel for every model. The plot counts channels
    from 0, so this is the channel called "channel 6" in the tables above.
  * On Ch 5 SpectralGNN is 0.010 below SpectralConcatMLP (0.927 vs 0.937).
  * It is also slightly behind on Ch 7 (0.949 vs 0.955) and Ch 9 (0.949 vs 0.953).
* **Per-channel PFA** (`test_per_channel_pfa.png`). SpectralGNN's PFA ranges
  from 0.0062 (Ch 3) to 0.0106 (Ch 0), a 1.7x spread; CEL-CNN's ranges from
  0.0071 to 0.0124. Ch 0 is SpectralGNN's worst channel, and it is no better
  than CEL-CNN there (0.0106 vs 0.0104). With a 0–1 y-axis every bar sits
  near zero, so these differences are invisible in the figure.
* **ROC and PD at fixed PFA** (`test_roc.png`, `pd_at_fixed_pfa.png`).
  * **1 % PFA:** our models lead clearly here (PD 0.948 / 0.957 / 0.958 for
    CEL-CNN / SpectralGNN / SpectralConcatMLP).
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
    0.15). This is expected, because SU dropout and the auxiliary local loss
    are active only during training. So train loss can't be read as a
    measure of fit.

## How each metric is calculated

Code: `src/training/metrics/extended.py` and `src/training/metrics/classification.py`
(per-channel metrics).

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

### Detection at threshold 0.5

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

"20 % / 23 % fewer misses" is $(0.0562 - 0.0448)/0.0562$ and
$(0.0562 - 0.0430)/0.0562$.

PD and PFA in this document are pooled. The `pd`/`pfa` fields in
`comparison_metrics.json` are a different quantity: the mean of the
per-channel values, $\frac1C\sum_c PD_c$. They differ slightly (CEL-CNN PD
0.9425 per-channel mean vs 0.9438 pooled). F1 is pooled in both files.

### Ranking and operating-point metrics

* **ROC-AUC.** Area under the ROC curve built from all $N C$ pairs
  $(p_{n,c}, y_{n,c})$ (`sklearn.roc_auc_score` on the flattened arrays).
  It is the probability that a random occupied decision gets a higher
  $p$ than a random idle one.
* **PD @ α PFA** (α = 1 %, 5 %, 10 %). Sweep the threshold $t$ over the test
  ROC curve and keep the best PD whose PFA meets the target:
  $PD@\alpha = \max_t \{ PD(t) : PFA(t) \le \alpha \}$. The threshold is
  picked with test labels, as in the CEL paper's Fig. 8. This is a ranking
  metric, not a setting a deployed system could reach.
* **Hitting a 5 % PFA target set on validation data** (deployable
  version). Take the probabilities of all idle validation decisions and
  set $\tau$ to their $(1-\alpha)$ quantile, with $\alpha = 0.05$. On the
  test set, decide $\hat y = \mathbb 1[p > \tau]$ and report test PFA.
  Here $\tau_{CEL} = 0.158$, $\tau_{SpectralGNN} = 0.042$ and
  $\tau_{SpectralConcatMLP} = 0.073$.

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

Steady-state F1 and PFA use the detection formulas above, with counts
pooled only over the decisions in $S$. The transition-window values do the
same over the decisions outside $S$.

### Significance: paired block bootstrap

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
