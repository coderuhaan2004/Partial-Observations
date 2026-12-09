# Pretraining

Pretrains the STGNN's local encoder on data from a mobile SU, then trains
the STGNN on the stationary 3-SU data from the
[hardware experiment](../../experiment/README.md). The two scenarios can use
different PU logs.

## Files

```
pretraining/
├── main.py   # entry point
├── data.py   # reads the manifest and builds mobile/stationary datasets
├── model.py  # encoder and STGNN wiring
└── train.py  # pretraining and STGNN training loops
```

## Run

1. Create a JSON manifest next to the data files:

   ```json
   {
     "mobile_frames": "mobile-su.json",
     "mobile": [
       {"location": [0.0, 0.0],
        "start_timestamp": "2026-09-23T14:00:00+00:00",
        "end_timestamp": "2026-09-23T17:00:00+00:00"}
     ],
     "mobile_pu_logs": ["mobile-pu-001.json", "mobile-pu-002.json", "mobile-pu-003.json"],
     "stationary_su_frames": ["stationary-su-001.json", "stationary-su-002.json", "stationary-su-003.json"],
     "stationary_pu_logs": ["stationary-pu-001.json", "stationary-pu-002.json", "stationary-pu-003.json"],
     "stationary_locations": {"su1": [0.0, 0.0], "su2": [10.0, 0.0], "su3": [5.0, -2.87]}
   }
   ```

   Each `mobile` entry is one SU location and its time window (start
   inclusive, end exclusive). Instead of `mobile_frames` plus time windows,
   each entry can have its own `"frames"` file.

2. From the repository root:

   ```bash
   PYTHONPATH=src python -m training.pretraining.main path/to/manifest.json
   ```

## Output

- `checkpoints/pretrain/`: pretrained encoder.
- `checkpoints/stgnn/`: trained STGNN.
