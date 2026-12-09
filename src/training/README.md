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
├── paper_results.py     # main entry: trains selected models, writes comparison figures
├── evaluation.py        # extra metrics from saved predictions
├── trainer.py           # shared training loop and metrics
├── spectral_train.py    # training for SpectralGNN / SpectralConcatMLP
├── config.py            # hyperparameters and SU locations
├── dataloaders/         # reads SU/PU JSONL files, builds features and labels
├── GNN/                 # STGNN and SpectralGNN models (+ standalone train/pretrain)
├── ConcatMLP/           # ConcatMLP and SpectralConcatMLP models
├── CEL/                 # paper's grouped CNN (CEL-CNN)
├── pretraining/         # mobile encoder pretraining (see its README)
├── tests/               # unit tests
├── results_all_seed42/  # latest results and checkpoints
└── results_old/         # earlier results
```

## Run

From the repository root:

```bash
pip install -r src/training/requirements.txt

PYTHONPATH=src python -m training.paper_results \
  --data-dir path/to/data \
  --output-dir path/to/results \
  --epochs 50 \
  --models CEL-CNN SpectralGNN \
  --device cuda
```

- Leave out `--models` to train all models.
- Use `--su-files` / `--pu-files` (3 paths each) if file names differ.
- Use `--pretrained-dir path/to/results` to evaluate saved `*_best.pt`
  weights without retraining.

Recompute extra metrics from saved predictions:

```bash
PYTHONPATH=src python -m training.evaluation \
  --predictions path/to/results/test_predictions.npz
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
