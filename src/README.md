# src

Source code for the partial-observation spectrum sensing experiment. The
experiment has 3 primary users (PUs) occupying channels in a 10 MHz band and
3 secondary users (SUs) sensing it with PlutoSDRs. Each SU sees only part of
the PU activity, so a fusion model combines their observations.

```
src/
├── config.yaml                  # hardware experiment settings (SDRs, channels, fusion server)
├── experiment/                  # hardware experiment: PU, SU and fusion server scripts
├── MATLAB-simulation-experiment/ # MATLAB version of the hardware experiment
├── python-sim/                  # NumPy simulation calibrated against hardware data
├── dataset_analysis/            # dataset summaries and RF calibration statistics
├── training/                    # model training and evaluation
├── benchmark/                   # inference latency/energy benchmark
└── data/                        # collected datasets
```

Typical order:

1. Collect data with the hardware experiment ([experiment/](experiment/README.md)),
   or generate it with [python-sim/](python-sim/README.md) or
   [MATLAB-simulation-experiment/](MATLAB-simulation-experiment/README.md).
2. Check the data with [dataset_analysis/](dataset_analysis/README.md).
3. Train and compare models with [training/](training/README.md).
4. Measure inference speed with [benchmark/](benchmark/README.md).

All Python commands are run from the repository root with `PYTHONPATH=src`.
