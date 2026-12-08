# Dataset analysis

Analyze a dataset directory containing the three SU frame files
(`su-001.jsonl` through `su-003.jsonl`) and three PU event files
(`pu-001.jsonl` through `pu-003.jsonl`). JSON arrays are also accepted for
`.json` event files. JSONL SU streams are processed one record at a time, so
large IQ arrays are not retained in memory.

Run from the repository root:

```bash
PYTHONPATH=src python -m dataset_analysis \
  --data-dir path/to/experiment/data \
  --output-dir path/to/experiment/summary
```

The report contains:

- `su_summary.csv`: frame counts, timestamp coverage/rate, and SNR statistics.
- `pu_summary.csv`: event/idle counts, logged duration, and duration-weighted
  per-channel occupancy for each PU.
- `channel_summary.csv`: global occupancy from the union of PU intervals and
  per-PU channel occupancy.
- `summary.txt`: a readable overview and metric definitions.
- `channel_occupancy.png`, `pu_channel_occupancy.png`, and
  `snr_distribution.png`.

The global occupancy fraction is based on the time covered by the PU event
logs; overlapping PUs are combined rather than double-counted. The analysis
supports any positive number of channels, although the experiment uses ten.

## RF calibration statistics

`rf_calibration.py` measures the radio and timing statistics used to
calibrate `src/python-sim`: noise floor, idle IQ RMS, DC residual, idle and
occupied channel peaks, per-PU tone frequency offsets, frame-interval
jitter, and how long after a logged PU event the SU detector actually sees
the channel switch. It works with one, two, or three SU streams.

```bash
PYTHONPATH=src python -m dataset_analysis.rf_calibration \
  --data-dir path/to/experiment --output calibration.json \
  --max-frames 40000 --stride 25
```

Run it on hardware and simulated data and compare the two reports.
