# Training

Trains and compares models that fuse the 3 SUs' observations into one
per-channel occupancy decision. Data comes from the
[hardware experiment](../experiment/README.md) or a simulation; labels are
taken from the PU event logs.

Models: `STGNN`, `ConcatMLP`, `CEL-CNN` (paper baseline), `SpectralGNN`,
`SpectralGNN-MeanFusion`, `SpectralConcatMLP` and other SpectralGNN variants.

## Files

```
training/
├── config.py               # hyperparameters and SU locations
├── models/                 # model definitions, shared by both scenarios
│   ├── README.md           # how each model works
│   ├── cel_cnn.py          # CEL-CNN (paper's grouped CNN, one per SU)
│   ├── spectral_gnn.py     # SpectralGNN
│   ├── spectral_concat_mlp.py
│   ├── stgnn.py            # STGNN (handcrafted features) + edge weights
│   └── concat_mlp.py       # ConcatMLP (handcrafted features)
├── common/
│   ├── data.py             # reads SU/PU files, aligns them, builds features and labels
│   ├── training.py         # every training loop, prediction, checkpoint loading
│   └── plots.py            # result figures
├── metrics/
│   ├── classification.py   # F1 / PD / PFA at the 0.5 confidence threshold
│   └── extended.py         # ROC, PD at fixed PFA, CFAR, calibration, bootstrap
├── scenario1/              # three static SUs (Experiment_1)
│   ├── run.py              # train / evaluate all models
│   └── plot_comparison.py  # the three-model figures in results/scenario1/comparison_seed42
├── scenario2/              # one moving SU (Experiment_2)
│   ├── run.py              # train / evaluate CEL-CNN, SpectralGNN, SpectralConcatMLP
│   └── compare_scenarios.py
├── results/
│   ├── scenario1/seed42/             # scenario-1 run: checkpoints, metrics, figures
│   ├── scenario1/comparison_seed42/  # three-model comparison (md + figures)
│   ├── scenario1/archive (old)/      # earlier runs and logs
│   ├── scenario2/scenario1_weights/  # scenario-1 checkpoints evaluated on scenario 2
│   └── comparisons/                  # scenario 1 vs scenario 2 (compare_scenarios)
└── tests/
```

All models are trained by `common/training.py` with the same protocol:
class-balanced BCE, and the weights with the best validation F1 are kept.
Only one epoch of training differs per model family (CEL-CNN: one SGD model
per SU plus weight averaging; SpectralGNN/SpectralConcatMLP: AdamW with SU
dropout; STGNN/ConcatMLP: AdamW on handcrafted features).

## Scenario 1: three static SUs

From the repository root:

```bash
pip install -r src/training/requirements.txt

PYTHONPATH=src python -m training.scenario1.run \
  --data-dir src/data/secondary/Real/Experiment_1 \
  --output-dir src/training/results/scenario1/<run-name> \
  --epochs 30 \
  --models CEL-CNN SpectralGNN SpectralConcatMLP \
  --device cuda
```

- Leave out `--models` to train all 7 models (including STGNN, ConcatMLP and
  the two SpectralGNN ablations).
- Use `--su-files` / `--pu-files` (3 paths each) if file names differ.
- Use `--pretrained-dir src/training/results/scenario1/seed42` to evaluate
  saved `*_best.pt` weights without retraining.

Redraw the three-model figures from the saved seed-42 run:

```bash
PYTHONPATH=src python -m training.scenario1.plot_comparison
```

## Scenario 2: one moving SU

`scenario2/run.py` trains and evaluates CEL-CNN, SpectralGNN and
SpectralConcatMLP on Experiment_2, where one SU spent about 3.5 h at each of
the three scenario-1 SU positions (left, center, right). The models are not
changed. Each frame fills the SU slot of its position, and the other two
slots are masked. The split is chronological within each position (70/15/15),
and test metrics are also reported per position.

```bash
# Train on the moving-SU data
PYTHONPATH=src python -m training.scenario2.run \
  --data-dir src/data/secondary/Real/Experiment_2 \
  --output-dir src/training/results/scenario2/trained --epochs 30 --device cuda

# Scenario-1 weights on the same test split, without retraining
PYTHONPATH=src python -m training.scenario2.run \
  --data-dir src/data/secondary/Real/Experiment_2 \
  --output-dir src/training/results/scenario2/scenario1_weights \
  --pretrained-dir src/training/results/scenario1/seed42

# Side-by-side tables and plot
PYTHONPATH=src python -m training.scenario2.compare_scenarios \
  --run "S1: 3 static SUs" src/training/results/scenario1/seed42 \
  --run "S2: S1 weights" src/training/results/scenario2/scenario1_weights \
  --run "S2: trained" src/training/results/scenario2/trained \
  --output-dir src/training/results/comparisons
```

The move times (`--move-times`), the frames dropped around each move
(`--move-margin-s`, default 120 s) and the scenario-1 slot of each position
(`--position-slots`, default `su3 su1 su2` for left, center, right) can be
overridden.

## Metrics and tests

Recompute the extended metrics from saved predictions:

```bash
PYTHONPATH=src python -m training.metrics.extended \
  --predictions src/training/results/scenario1/seed42/test_predictions.npz
```

Run the tests:

```bash
PYTHONPATH=src python -m pytest src/training/tests
```

## Output

The output folder holds `*_best.pt` checkpoints, `comparison_metrics.json`,
`extended_metrics.json`, `test_predictions.npz`, and plots (ROC, per-channel
PD/PFA, detection vs SNR, training curves).

More detail: [docs/partial-observation-training.md](../../docs/partial-observation-training.md)
and [docs/evaluation-metrics.md](../../docs/evaluation-metrics.md).
