# Dataset analysis

Summarises a dataset collected by the [hardware experiment](../experiment/README.md)
or a simulation: frame counts, SNR, and how often each channel is occupied.
It also measures RF statistics used to calibrate the Python simulation.

## Files

```
dataset_analysis/
├── analysis.py        # dataset summary (CSV tables, plots, summary.txt)
├── rf_calibration.py  # noise floor, tone offsets, timing delays, etc.
├── __main__.py        # lets you run `python -m dataset_analysis`
├── test_analysis.py   # unit tests
├── scenario2_summary.py         # scenario-2 (moving SU) summary
├── dataset_summary_scenario1/   # Experiment_1 output
└── dataset_summary_scenario2/   # Experiment_2 output
```

## Run

From the repository root. The data folder must contain `su-001..003.jsonl`
and `pu-001..003.jsonl`.

Dataset summary:

```bash
PYTHONPATH=src python -m dataset_analysis \
  --data-dir path/to/data \
  --output-dir path/to/summary
```

RF calibration statistics (works with 1–3 SU files):

```bash
PYTHONPATH=src python -m dataset_analysis.rf_calibration \
  --data-dir path/to/data --output calibration.json \
  --max-frames 40000 --stride 25
```

## Output

- `su_summary.csv`, `pu_summary.csv`, `channel_summary.csv`: per-SU,
  per-PU and per-channel statistics.
- `summary.txt`: readable overview.
- `pu_channel_occupancy.png`, `snr_distribution.png`, `channel_occupancy.png`.
- `calibration.json`: RF statistics (from `rf_calibration`).
