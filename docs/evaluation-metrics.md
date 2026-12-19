# Evaluation metrics for collaborative sensing under partial observations

This note lists the metrics used in the collaborative/cooperative spectrum
sensing (CSS) literature, says which ones this repository computes, and
explains why the others are not applicable to the 3-SU / 3-PU hardware
experiment.

## Sources reviewed

* W. Zhang, Y. Wang, X. Chen, L. Liu, Z. Tian, "Collaborative Learning Based
  Spectrum Sensing Under Partial Observations", IEEE TCCN, 2024
  (doi:10.1109/TCCN.2024.3391320) — the CEL baseline.
* W. Zhang et al., "Wideband Spectrum Sensing based on Collaborative
  Multi-Task Learning" (conference version of the above).
* S. Liu et al., "IRS-assisted decentralized learning for wideband spectrum
  sensing", arXiv:2504.01344, 2025 (same CEL architecture, partial
  observation by location).
* "Collaborative Spectrum Sensing in Cognitive and Intelligent Wireless
  Networks: An Artificial Intelligence Perspective", survey,
  arXiv:2602.09615, 2026 (GNN-based CSS, open challenges).
* Graph-learning CSS work: RoGL-CSS (IEEE TWC; PD at PFA = 10 % with missing
  and corrupted reports), SpecKriging (GNN kriging for secure CSS), hybrid
  CNN-GNN CSS (PD, PFA, AUC, accuracy vs a CNN-MLP baseline).
* Deep cooperative sensing with CNN/CNN-LSTM (W. Lee et al., IEEE TVT 2019;
  CNN-LSTM CSS reporting inference time on a desktop GPU).

## Metrics used in the literature and their status here

| Metric (literature) | Used by | Status in this repository |
|---|---|---|
| Training convergence (accuracy/loss vs epoch) | CEL Fig. 6, 9 | `training_convergence.png` |
| ROC curve, ROC-AUC | CEL Fig. 7, 10, 15; CNN-GNN | `test_roc.png`; pooled and per-channel AUC in `extended_metrics.json` |
| PD at a fixed PFA (5 % in CEL, 10 % in RoGL-CSS) | CEL Fig. 8, 11–14 | `pd_at_pfa_from_test_roc` (1, 5, 10 %) and `pd_at_fixed_pfa.png` |
| PD vs SNR | CEL, IRS paper | `detection_vs_snr.png` (logged SNR is censored, see below) |
| Accuracy / sensing error | most papers | reported |
| Per-band PD/PFA | multi-band papers | `test_per_channel_pd/pfa.png` |
| Energy detection + majority vote baseline | CEL | `ED-OR`, `ED-Majority` (hardware detector decisions) |
| Parameter count, MACs | CEL Table IV | `benchmark` complexity table |
| Runtime vs batch size | CEL Fig. 16 | `benchmark` (`latency_vs_batch.png`) on CPU, GPU, Jetson |
| Generalisation: changed channel / modulation / SU location | CEL cases 3–5 | not on hardware (single fixed setup); possible in `python-sim` by changing `SimulationConfig` for the test run |
| Small training data | CEL case 2 | not automated; run `training.scenario1.run` on a shorter dataset |
| Robustness to missing / failed sensors | RoGL-CSS, GNN survey | `su_failure_robustness` (drop one SU, keep one SU) |
| Reporting overhead (bytes per SU per decision) | survey, AirComp work | `report_bytes_per_su` in the benchmark |
| Energy per decision | survey (SNN work) | benchmark `--power` (Jetson INA3221, nvidia-smi, RAPL) |

## Additional metrics added for this work

These address what the CEL evaluation does not cover and what matters for a
real, partially observed deployment:

* **Collaboration gain:** `only SU1/2/3` vs `all SUs` in
  `su_failure_robustness` shows directly how much each SU misses on its own
  (the partial-observation problem) and how much fusion recovers.
* **Imbalance-aware scores:** MCC, balanced accuracy, and average precision;
  channels are occupied only about 27 % of the time.
* **Whole-spectrum metrics:** exact-match ratio (all 10 channels correct in
  a frame) and Hamming loss.
* **Dynamic spectrum access outcomes:** `frame_interference_rate` (share of
  frames in which an SU would transmit on an occupied channel) and
  `idle_capture_rate` (share of idle channels it would use).
* **CFAR-style operating point:** the threshold for 5 % PFA is fixed on the
  validation split and applied to test data, which shows whether the
  false-alarm target holds over time without peeking at test labels.
* **Calibration:** Brier score and expected calibration error of the soft
  outputs (relevant for soft fusion and for downstream DSA decisions).
* **Temporal behaviour:** steady-state metrics (more than 2 s from a PU
  switch), transition-window metrics, and onset-detection / release delays.
  PU logs lead the RF by about 1–1.5 s in the hardware set-up (see
  `dataset_analysis.rf_calibration`), so steady-state metrics separate model
  errors from label noise.
* **Statistical confidence:** moving-block bootstrap 95 % intervals (blocks
  of 600 frames, about one minute) and a paired bootstrap of the F1
  difference to CEL-CNN. Adjacent frames are strongly correlated, so naive
  per-frame confidence intervals would be far too narrow.

## Not applicable or not recommended

* **Uncensored PD vs SNR sweep:** the hardware writer logs SNR only for
  channels the local detector flags, so SNR-conditioned results are
  conditional on detection. A controlled sweep requires the simulator (set
  `tx_hardware_gain_db` or `rx_calibration_gain_db` per run).
* **Number-of-SUs sweeps (e.g. 10 SUs):** the hardware has three SUs; this
  can only be studied in simulation.
* **Byzantine / falsified reports:** not part of the experiment; could be
  simulated by corrupting one SU's PSD at test time.
* **Communication rounds to convergence for federated training:** only the
  CEL baseline trains collaboratively; centralised models have no rounds.
