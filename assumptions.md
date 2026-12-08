# Assumptions

Assumptions made while adding the spectral models, extended metrics,
inference benchmark, and simulation calibration (December 2026). Each one
says where it matters, so it can be revisited.

## Data and labels

1. **PU logs are the ground truth, but lead the RF.** The hardware PU logs an
   event with whole-second resolution *before* reconfiguring the SDR, and SU
   frames are timestamped after capture. Measured on Experiment_2 SU-001,
   the detector first sees a turn-on a median 1.48 s after the logged time
   and the last sighting of a turn-off is 0.74 s after it. Labels were
   **not** shifted or cleaned: all models are trained and tested on the
   same labels as before, and steady-state metrics (more than 2 s from a
   switch) are reported separately.
2. **Experiment_1 is not available locally.** All Experiment_1 numbers come
   from the existing `results_CEL` and `results_our_models` JSON files
   (trained on Colab). New models were validated end-to-end only on a
   1-hour simulated dataset; their Experiment_1 numbers must be produced by
   rerunning `training.paper_results` on Colab.
3. **Experiment_2 is used only for RF calibration.** It contains one SU
   stream (`su-001_exp2.jsonl`) and three PU logs, which is enough to
   measure noise, offsets, and timing but not to train fusion models.
4. **SU locations** in `training/config.py` match the simulation geometry.
   They are only used as graph distances and location embeddings; if the
   real hardware positions differ, update `SU_LOCATIONS`.
5. **Local detector decisions** for the energy-detection baselines are the
   binary features at indices 20–29 of the handcrafted node features, i.e.
   the `local_channels` (or `channels`) field written by the SU.

## Models

6. **Same input as CEL-CNN.** SpectralGNN and SpectralConcatMLP read the
   cached 32 x 10 PSD grid used by CEL-CNN, so differences between them and
   CEL-CNN come from architecture and fusion, not from features.
7. **Noise-floor referencing** (subtract the frame's median PSD bin, divide
   by 10 dB) is part of the new models. The median is a valid floor estimate
   because PU tones occupy only a few of the 320 grid cells.
8. **Hyperparameters were not tuned** on Experiment_1 (token size 32,
   16 stem filters, SU-dropout 15 %, auxiliary weight 0.3, AdamW at the
   repository's `lr` and `weight_decay`, cosine decay). They are reasonable
   defaults chosen to keep SpectralGNN below CEL-CNN's parameter count.
9. **STGNN and ConcatMLP were left unchanged** apart from the evaluation
   fix (below), so the existing results remain reproducible. The improved
   architectures are new classes rather than edits.
10. **SU failure for models without masking** (STGNN, ConcatMLP) is
    simulated by zeroing that SU's features; CEL-CNN averages the remaining
    SU models; the spectral models mask the SU out.

## Evaluation

11. **Bug fix changes baseline numbers.** `paper_results` previously validated
    and tested STGNN/ConcatMLP in training mode (Dropout active, BatchNorm
    using batch statistics). This was fixed, so retrained STGNN/ConcatMLP
    results will differ from `results_our_models`. CEL-CNN test results
    were already computed in eval mode.
12. **Block bootstrap** uses 600-frame blocks (about one minute at 9–10
    frames/s), longer than a typical PU event, to respect temporal
    correlation. 200 resamples for CIs, 500 for the paired F1 test.
13. **PD at fixed PFA** is reported in two ways: read from the test ROC (as
    in the CEL paper) and with a threshold fixed on validation data
    (deployable, CFAR-style).
14. **DSA metrics** assume an SU transmits on every channel it predicts
    idle; `frame_interference_rate` counts a frame as interfering if any
    occupied channel is predicted idle.

## Inference benchmark

15. **Latency does not depend on trained weights**; random initialisation is
    used when no checkpoint directory is given (recorded in the report).
16. **Jetson Nano target is JetPack 4.6** (Python 3.6, PyTorch 1.10), so the
    benchmark and every module it imports avoid Python 3.7+ syntax and
    PyTorch 2.x-only APIs. MACs fall back to module hooks on PyTorch < 2.1;
    use complexity numbers from a desktop run.
17. **Communication cost** is reported as float32 bytes each SU sends per
    decision: CEL-CNN 40 B (10 probabilities), STGNN/ConcatMLP 128 B,
    SpectralGNN 1,280 B (10 x 32 tokens), SpectralConcatMLP 1,280 B (PSD
    grid). Quantisation (fp16/int8) would reduce these proportionally.
18. **Preprocessing timing** uses the repository's feature code on JSON-style
    IQ lists, which is slower than a NumPy-native live pipeline; it is an
    upper bound.
19. **Power/energy** are whole-board or whole-device readings (INA3221,
    nvidia-smi, RAPL) and include idle draw; dynamic energy subtracts idle
    power measured just before each run.

## Simulation

20. **Calibrated values** (noise 31 counts RMS, 2-count DC residual,
    tone offsets of several kHz, frame jitter 9 ms, SU timestamp lag 0.4 s,
    PU start latency 0.6 ± 0.25 s) come from Experiment_2 SU-001 only and
    are assumed to hold for the other SUs and for Experiment_1.
21. **Hidden PUs come from obstruction, not distance.** With the example
    geometry, path loss alone cannot give both hardware-like SNR (median
    about 25 dB) and SUs that miss a PU. A 25 dB obstruction loss on
    SU-002↔PU-003 and SU-003↔PU-001 keeps the designed visibility pattern.
22. **Not modelled:** IQ-imbalance images and PU LO leakage (not visible
    above the noise in hardware), modulated waveforms, the PU cyclic-buffer
    wrap, and multipath delay spread.

## Environment

23. Tests and the smoke run used a throw-away CPU PyTorch environment in
    `~/.cache/po-test-venv` (not the project `.venv`, which has no PyTorch).
    Simulated data for the smoke run is in `~/.cache/po-sim-1h`; both can be
    deleted.
24. The local CPU benchmark used the 3-epoch smoke-run checkpoints
    (`~/.cache/po-e2e-results`). Latency, MACs, and parameter counts do not
    depend on the weight values, so these timings stand for the
    Experiment_1 models as well. Accuracy numbers from that run do not.
