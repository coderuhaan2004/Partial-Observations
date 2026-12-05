import argparse
import json
from pathlib import Path

import torch

from training.config import CFG, SU_LOCATIONS
from training.dataloaders import JsonlFrameIndex, SpectrumDataset, label_shift_sweep
from training.GNN.graph import STGNN
from training.trainer import (
    WeightedChannelBCE,
    compute_metrics,
    compute_pos_weight,
    eval_epoch,
    train_epoch,
    train as _train,
)

__all__ = [
    "CFG",
    "JsonlFrameIndex",
    "SU_LOCATIONS",
    "SpectrumDataset",
    "STGNN",
    "WeightedChannelBCE",
    "compute_label_shift_sweep_metrics",
    "compute_metrics",
    "compute_pos_weight",
    "eval_epoch",
    "label_shift_sweep",
    "train",
    "train_epoch",
]


def compute_label_shift_sweep_metrics(
    all_logits,
    dataset,
    sample_indices,
    offsets_s,
):
    """Evaluate fixed predictions against labels at candidate time offsets."""
    shifted_labels = label_shift_sweep(dataset, offsets_s)
    indices = torch.as_tensor(sample_indices, dtype=torch.long)
    return {
        offset: compute_metrics(all_logits, labels[indices].numpy())
        for offset, labels in shifted_labels.items()
    }


def _report_label_shift_sweep(test_logits, dataset, test_indices):
    sweep_offsets = [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0]
    shift_metrics = compute_label_shift_sweep_metrics(
        test_logits,
        dataset,
        test_indices,
        sweep_offsets,
    )
    print("\nLabel timestamp-offset sweep (diagnostic; not used for selection):")
    for offset, metrics in shift_metrics.items():
        print(f"  offset {offset:+.2f}s: F1={metrics['f1']:.4f}")


def train(model, dataset, cfg):
    """Train a model and retain the GNN experiment's timestamp diagnostic."""
    return _train(model, dataset, cfg, after_test=_report_label_shift_sweep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default="src/data/secondary/Experiment_1",
        help="Experiment directory containing su-001..003.jsonl and pu-001..003.jsonl",
    )
    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    su_frames_list = [
        JsonlFrameIndex(data_dir / f"su-{index:03d}.jsonl")
        for index in range(1, 4)
    ]
    pu_logs_list = []
    for index in range(1, 4):
        with (data_dir / f"pu-{index:03d}.jsonl").open() as file:
            pu_logs_list.append([json.loads(line) for line in file if line.strip()])

    dataset = SpectrumDataset(su_frames_list, pu_logs_list, SU_LOCATIONS)
    print(f"Total samples: {len(dataset)}")
    print("Local-detector audit:")
    for report in dataset.audit_local_detection_agreement():
        print(
            f"  SU {report['su_index'] + 1}: "
            f"available={report['available_frames']:,}, "
            f"missing={report['missing_frames']:,}, "
            f"agreement={report['channel_agreement']}"
        )
    print("Local-detector audit:")
    for report in dataset.audit_local_detection_agreement():
        print(
            f"  SU {report['su_index'] + 1}: "
            f"available={report['available_frames']:,}, "
            f"missing={report['missing_frames']:,}, "
            f"agreement={report['channel_agreement']}"
        )

    model = STGNN(
        input_dim=CFG["input_dim"],
        latent_dim=CFG["latent_dim"],
        n_su=CFG["n_su"],
        n_ch=CFG["n_ch"],
        n_rounds=CFG["n_rounds"],
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")
    train(model, dataset, CFG)
