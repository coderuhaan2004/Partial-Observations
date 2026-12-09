# Python simulation

A NumPy/SciPy copy of the [hardware experiment](../experiment/README.md),
calibrated against real captures. It writes 3 PU event logs and 3 SU IQ
datasets in the same JSONL format as the hardware.

It models PU/SU geometry with hidden PUs (each SU misses some PUs), path loss
and shadowing, slow fading, oscillator offsets, receiver noise, and the
hardware timing delays between PU logs and SU frames.

## Files

```
python-sim/
├── src/
│   ├── simulation.py         # entry point: generates the dataset
│   └── simulation_config.py  # all simulation settings (calibrated defaults)
├── tests/test_simulation.py  # unit tests
├── examples/                 # older standalone simulation sketches
├── sim_data/                 # default output folder
└── requirements.txt
```

## Run

From `src/python-sim`:

```bash
pip install -r requirements.txt
python src/simulation.py --duration-seconds 60 --seed 0 --out ./sim_data/JSON
```

Run the tests:

```bash
python -m pytest tests
```

## Output

- `su-00N.jsonl`: one frame per line with `timestamp`, `frame_id`, 1024
  `[I, Q]` pairs, detected `channels` / `local_channels`, `snr_db`, and a
  simulation-only `true_channels` (real on-air occupancy).
- `pu-00N.jsonl`: one occupation event per line.

## Checking against hardware

Compare RF statistics of a hardware capture and a simulated dataset (from the
repository root):

```bash
PYTHONPATH=src python -m dataset_analysis.rf_calibration --data-dir <dataset dir>
```
