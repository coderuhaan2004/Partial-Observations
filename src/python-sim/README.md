# Python IQ dataset simulation

This procedural NumPy/SciPy simulator generates three PU event logs and three
SU IQ datasets in the same JSONL shape used by the hardware pipeline.

From `src/python-sim`:

```bash
python -m pip install -r requirements.txt
python src/simulation.py --duration-seconds 60 --seed 0 --out ./dataset/sim/JSON
```

Each `su-00N.jsonl` record contains a UTC `timestamp`, zero-based `frame_id`,
1024 quantized `[I, Q]` pairs, global-truth `channels`, locally detected
`local_channels`, and nullable `snr_db` values. The local detector uses the
hardware pipeline's windowed FFT, per-channel maximum-bin power, and threshold.
Each `pu-00N.jsonl` record
contains the event timestamp, `channel_occupation`, zero-based
`channel_indices`, and event `duration_s`.

The default radio plan matches the hardware setup: 10 MHz sampling, ten
1 MHz-spaced channels, and 1024 samples per SU frame. Each occupied channel
uses the same complex-tone signal shape as the hardware PU transmitter, with
amplitude divided across simultaneous channels. PU events independently
select zero, one, or two channels and last 10–60 seconds.

PU positions are the corners of an equilateral triangle. SU-001 is near its
centroid, SU-002 is by the lower edge, and SU-003 is by the right edge. Signal
power falls with PU-to-SU distance using a log-normal shadowed path-loss
model; a fixed complex gain is drawn for each link. The geometry and default
receiver calibration place SU-001 within range of all PUs, SU-002 within range
of the two lower PUs, and SU-003 within range of the right and upper PUs.
Each PU also has a small independent oscillator offset so same-channel
transmissions do not remain artificially phase-locked. Noise, shadowing, and
detector threshold can occasionally make an individual local detection
differ from that ideal.

Defaults, geometry, propagation, noise, and ADC calibration are kept together
in `src/simulation_config.py`. The reference distance, path-loss exponent, and
beta follow the documented model. The 1 dB shadowing sigma, 6 dB receiver
calibration gain, 20-count noise RMS, and detector threshold are explicit
simulation calibration values, not measurements of a particular SDR. Tune
them against captured IQ if absolute RF levels need to match a specific
hardware session.

## Assumptions

- **Geometry:** The three PUs are placed at the corners of a 5 m equilateral
  triangle: `(0, 0)`, `(5, 0)`, and `(2.5, 4.33)` metres. SU-001 is placed at
  the centroid; SU-002 near the lower edge; and SU-003 near the right edge.
  These are example-based positions, not surveyed hardware coordinates.
- **PU waveform:** Each occupied channel is an unmodulated complex tone, as in
  the hardware transmitter implementation. Multiple active channels from one
  PU share the configured transmit amplitude equally. Modulated data,
  pulse-shaping, and time-varying traffic within an event are not modeled.
- **PU activity:** Each PU has an independent schedule. The active-channel
  count is selected uniformly from zero, one, or two, active channels are
  selected uniformly without replacement, and event durations are uniform
  from 10 to 60 seconds (the last event is shortened to end the requested
  simulation).
- **Propagation:** Distance-based loss uses the configured path-loss
  exponent and reference gain. Shadowing and phase are drawn once per
  PU-to-SU link and remain fixed during a run. There is no multipath or
  time-varying fading. The default 1 dB shadowing deviation is deliberately
  lower than the documented paper value to preserve the intended visibility
  pattern; propagation and receiver calibration still require measurement
  for a particular room.
- **Radio impairments and noise:** Each PU receives an independent
  zero-mean oscillator offset with a 50 Hz standard deviation. Receiver noise
  is complex AWGN with a 20-count RMS. The 6 dB receiver calibration gain,
  noise level, and detector threshold are simulation defaults rather than
  calibrated measurements.
- **Labels and IQ values:** `channels` is the union of scheduled PU activity;
  `local_channels` is the SU detector result and can differ because of path
  loss and noise. IQ components are rounded and clipped to signed 16-bit
  integer counts. Frame timestamps are evenly spaced at the configured
  9.18-frame-per-second rate.
