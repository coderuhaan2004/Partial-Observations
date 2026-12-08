# Python IQ dataset simulation

This procedural NumPy/SciPy simulator generates three PU event logs and three
SU IQ datasets in the same JSONL shape used by the hardware pipeline.

From `src/python-sim`:

```bash
python -m pip install -r requirements.txt
python src/simulation.py --duration-seconds 60 --seed 0 --out ./dataset/sim/JSON
```

Each `su-00N.jsonl` record contains a UTC `timestamp`, zero-based `frame_id`,
1024 `[I, Q]` pairs in 12-bit ADC counts, `channels` and `local_channels`
(both the SU energy-detector result, exactly as the hardware writer stores
them), and nullable `snr_db` values. A simulation-only `true_channels` field
holds the physical on-air occupancy at capture time; the training loaders
ignore it and label frames from the PU logs, as for hardware data. Each
`pu-00N.jsonl` record contains the event `timestamp`, `channel_occupation`,
zero-based `channel_indices`, and the planned `duration_s`.

The default radio plan matches the hardware setup: 10 MHz sampling, ten
1 MHz-spaced channels, and 1024 samples per SU frame. Each occupied channel
uses the same complex-tone signal shape as the hardware PU transmitter, with
amplitude divided across simultaneous channels. PU events independently
select zero, one, or two channels and last 10–60 seconds.

## Calibration against hardware

The defaults in `src/simulation_config.py` were calibrated against the
Experiment_2 SU-001 capture with the RF calibration tool:

```bash
# from the repository root
PYTHONPATH=src python -m dataset_analysis.rf_calibration --data-dir <dataset dir>
```

Run it on a hardware capture and on a simulated dataset and compare the
JSON reports. With the defaults (10-minute run, seed 3) the comparison is:

| Statistic | Hardware SU-001 | Simulation SU-001..003 |
|---|---|---|
| Frame interval mean / std (s) | 0.105 / 0.009 | 0.106–0.118 / 0.009 |
| Median FFT-bin noise floor (dB) | 54.0 | 54.1 |
| Idle IQ RMS (counts) | 30.7 | 31.0–31.4 |
| DC residual above floor (dB) | 7.1 | 6.1–7.3 |
| Idle-channel peak, median (dB) | 62.7 | 62.6 |
| Occupied peak above floor, median (dB) | 25.3 | 21.7 (SU-001) |
| Detector turn-on after PU log, median (s) | 1.48 | 1.52–1.65 |
| Detector turn-off after next PU log, median (s) | 0.74 | 0.83–0.89 |

Remaining gap: the hardware occupied-channel SNR has a wider upper tail
(95th percentile 42.7 dB vs about 32–38 dB), most likely because the real
SU and PU geometry differs from the example triangle.

## Modelled effects

- **Geometry and hidden PUs:** PUs are at the corners of a 5 m equilateral
  triangle; SU-001 is near the centroid, SU-002 by the lower edge, and
  SU-003 by the right edge. Log-distance path loss (paper values
  α = 3.71, β = 10^-3.154) with 3.65 dB log-normal shadowing per link. The
  links SU-002↔PU-003 and SU-003↔PU-001 have an extra 25 dB obstruction loss,
  so SU-001 sees all PUs, SU-002 sees PU-001/002, and SU-003 sees
  PU-002/003 — the partial-observation (hidden-terminal) pattern.
- **Fading:** slow, frequency-selective Rician fading (K = 3 dB, 2 s
  coherence time) per PU-SU link and channel.
- **Oscillators:** each PU and SU has a static frequency offset
  (σ = 6 kHz and 5 kHz). Hardware tones were measured +6, −10 and −6 kHz from
  the channel centres.
- **Receiver:** complex AWGN of 31 counts RMS, a 2-count DC residual (lands
  in channel 5), 12-bit clipping, and the hardware detector
  (Hann FFT, per-channel maximum bin, 70 dB threshold from `config.yaml`).
- **PU timing:** as in `primary-user.py`, events are logged with whole-second
  resolution before the SDR is reconfigured; transmission starts
  0.6 ± 0.25 s later, and the next event is logged when it ends.
- **SU timing:** per-SU frame rates from Experiment_1 (9.43, 8.44, 8.47
  frames/s) with 9 ms interval jitter, and a 0.4 s timestamp lag because the
  hardware writer stamps frames with `datetime.now()` after capture.

The last two effects mean PU-log labels are wrong for about 1–1.5 s around
every switch, as in the hardware dataset. `true_channels` lets you measure
how much of a model's error is caused by this label noise.

## Not modelled

- Modulated PU waveforms, pulse shaping, or time-varying traffic within an
  event (the hardware PU transmits unmodulated tones).
- TX and RX IQ-imbalance images and PU LO leakage: measured mirror-channel
  and group-centre peaks were indistinguishable from idle channels.
- The cyclic-buffer wrap of the PU transmitter and TX analog filtering.
- Multipath delay spread beyond independent per-channel fading.
