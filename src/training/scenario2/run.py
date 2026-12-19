"""Scenario 2: train and evaluate the scenario-1 models on one moving SU.

Experiment_2 recorded a single SU (su-001) for about 3.5 h at each of three
positions, in the order left, center, right, while the three PUs ran as in
scenario 1. Each position is one of the scenario-1 SU locations, so the
models are used unchanged (three SU slots, same parameters): every frame is
put in the SU slot of the position where it was recorded, and the other two
slots are marked unavailable.

* SpectralGNN / SpectralConcatMLP: ``su_mask`` holds only the current slot
  (the masking used for SU failures in scenario 1). SU dropout never removes
  the only available SU.
* CEL-CNN: only the local CNN of the current slot trains on, and predicts
  for, the frame; local weights are still collaborated after every epoch.

Unavailable slots repeat the observed PSD grid, so BatchNorm batch statistics
only see real measurements; the masks keep them out of every decision.

Splits are chronological within each position (70/15/15 by default), so
training, validation and test sets all cover the three positions and test
metrics are reported per position. Frames within ``--move-margin-s`` of a
move are dropped.

    PYTHONPATH=src python -m training.scenario2.run \
        --data-dir src/data/secondary/Real/Experiment_2 \
        --output-dir src/training/results/scenario2/trained --epochs 30 --device cuda
"""

import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from training.common.data import (
    LOCAL_DETECTION_FEATURES,
    JsonlFrameIndex,
    SpectrumDataset,
    parse_timestamp,
)
from training.common.plots import (
    plot_convergence,
    plot_pd_at_fixed_pfa,
    plot_per_channel_rate,
    plot_per_position,
    plot_roc,
    plot_test_metrics_comparison,
)
from training.common.training import (
    CHECKPOINT_FILES,
    SPECTRAL_MODEL_VARIANTS,
    count_parameters,
    evaluate_cel_models,
    fit_or_load_cel,
    fit_or_load_spectral,
    load_pu_log,
    make_loaders,
    predict_spectral_scores,
    resolve_device,
)
from training.config import CFG, SU_LOCATIONS
from training.metrics.classification import classification_metrics
from training.metrics.extended import evaluate_prediction_file


MODEL_NAMES = ("CEL-CNN",) + tuple(SPECTRAL_MODEL_VARIANTS)
DEFAULT_MODELS = ("CEL-CNN", "SpectralGNN", "SpectralConcatMLP")
SLOT_NAMES = ("su1", "su2", "su3")
POSITION_NAMES = ("left", "center", "right")
# The only two stalls longer than one second in su-001_exp2.jsonl (frames
# 116,315 and 232,050), where the SU was carried to its next position; the
# SU detector's per-PU detection rates change at both.
DEFAULT_MOVE_TIMES = ("2026-10-18T20:40:13+00:00", "2026-10-19T00:12:13+00:00")
# Scenario-1 SU slot of each position (left, center, right). su1 is the
# triangle centroid in training.config; left/right follow which PUs the SU
# hears best at each position. Override with --position-slots if needed.
DEFAULT_POSITION_SLOTS = ("su3", "su1", "su2")
# Name of the hardware energy detector baseline (the SU's own decisions).
DETECTOR_NAME = "SU detector"


def assign_positions(timestamps, move_times, margin_s):
    """Return each sample's position index, or -1 within margin_s of a move."""
    moves = [
        parse_timestamp(value) if isinstance(value, str) else value
        for value in move_times
    ]
    if moves != sorted(moves):
        raise ValueError("Move times must be in chronological order")
    positions = np.array(
        [bisect_right(moves, timestamp) for timestamp in timestamps],
        dtype=np.int64,
    )
    seconds = np.array([timestamp.timestamp() for timestamp in timestamps])
    for move in moves:
        positions[np.abs(seconds - move.timestamp()) <= margin_s] = -1
    return positions


def split_by_position(positions, n_positions, val_split, test_split):
    """Chronological train/val/test split inside every position."""
    splits = {"train": [], "val": [], "test": []}
    for position in range(n_positions):
        indices = np.flatnonzero(positions == position)
        test_count = int(len(indices) * test_split)
        val_count = int(len(indices) * val_split)
        train_count = len(indices) - val_count - test_count
        if min(train_count, val_count, test_count) < 1:
            raise ValueError(
                f"Position {position} has too few samples ({len(indices)}) "
                "for train/val/test splits"
            )
        splits["train"].append(indices[:train_count])
        splits["val"].append(indices[train_count:train_count + val_count])
        splits["test"].append(indices[train_count + val_count:])
    return {name: np.concatenate(parts) for name, parts in splits.items()}


class MovingSUDataset(Dataset):
    """One SU's PSD grids, placed in the SU slot of the position it was at.

    Yields (spectra (n_su, bins, n_ch), labels (n_ch,), available (n_su,)).
    """

    def __init__(self, spectra, labels, slots, n_su=3):
        if spectra.ndim != 3:
            raise ValueError("spectra must be shaped (samples, bins, channels)")
        self.spectra = spectra
        self.labels = labels
        self.slots = torch.as_tensor(slots, dtype=torch.long)
        self.n_su = n_su

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        slot = int(self.slots[index])
        if not 0 <= slot < self.n_su:
            raise IndexError(f"Sample {index} has no SU slot (dropped frame)")
        available = torch.zeros(self.n_su, dtype=torch.bool)
        available[slot] = True
        spectra = self.spectra[index].unsqueeze(0).expand(self.n_su, -1, -1)
        return spectra, self.labels[index], available


def _resolve_file(data_dir, supplied, pattern, kind):
    if supplied:
        path = Path(supplied)
        return path if path.is_absolute() else data_dir / path
    matches = sorted(data_dir.glob(pattern))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {kind} file matching {pattern} in {data_dir}, "
            f"found {len(matches)}; pass it explicitly"
        )
    return matches[0]


def _resolve_pu_files(data_dir, supplied):
    if supplied:
        return [_resolve_file(data_dir, path, None, "PU") for path in supplied]
    return [
        _resolve_file(data_dir, None, f"pu-{index:03d}*.json*", "PU")
        for index in range(1, 4)
    ]


def run_moving_su(
    data_dir,
    output_dir,
    su_file=None,
    pu_files=None,
    overrides=None,
    models=DEFAULT_MODELS,
    pretrained_dir=None,
    move_times=DEFAULT_MOVE_TIMES,
    move_margin_s=120.0,
    position_slots=DEFAULT_POSITION_SLOTS,
):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    selected_models = tuple(models)
    if not selected_models or len(set(selected_models)) != len(selected_models):
        raise ValueError("Select at least one model, without duplicates")
    unknown = set(selected_models) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unknown model(s): {', '.join(sorted(unknown))}")
    if len(position_slots) != len(move_times) + 1:
        raise ValueError("Give one SU slot per position (one more than moves)")
    if set(position_slots) - set(SLOT_NAMES):
        raise ValueError(f"Position slots must be among {SLOT_NAMES}")
    position_names = (
        POSITION_NAMES
        if len(position_slots) == len(POSITION_NAMES)
        else tuple(f"position {i + 1}" for i in range(len(position_slots)))
    )

    cfg = {"seed": 42, **CFG, **(overrides or {})}
    device = resolve_device(cfg)
    if cfg["n_su"] != 3 or cfg["n_ch"] != 10:
        raise ValueError("The scenario-1 models expect 3 SU slots and 10 channels")
    output_dir.mkdir(parents=True, exist_ok=True)

    su_path = _resolve_file(data_dir, su_file, "su-*.jsonl", "SU")
    pu_paths = _resolve_pu_files(data_dir, pu_files)
    dataset = SpectrumDataset(
        [JsonlFrameIndex(su_path)],
        [load_pu_log(path) for path in pu_paths],
        SU_LOCATIONS,
        include_cnn_features=True,
    )
    timestamps = [timestamp for _, timestamp in dataset.samples]
    positions = assign_positions(timestamps, move_times, move_margin_s)
    slot_of_position = np.array([SLOT_NAMES.index(s) for s in position_slots])
    slots = np.where(positions >= 0, slot_of_position[np.maximum(positions, 0)], -1)
    splits = split_by_position(
        positions, len(position_slots), cfg["val_split"], cfg["test_split"]
    )
    moving_dataset = MovingSUDataset(
        dataset.cnn_features[:, 0], dataset.labels, slots, n_su=cfg["n_su"]
    )
    train_loader, val_loader, test_loader = make_loaders(
        moving_dataset, splits, cfg
    )

    position_summary = {}
    for index, name in enumerate(position_names):
        selected = np.flatnonzero(positions == index)
        position_summary[name] = {
            "su_slot": position_slots[index],
            "su_location": SU_LOCATIONS[position_slots[index]].tolist(),
            "start": timestamps[selected[0]].isoformat(),
            "end": timestamps[selected[-1]].isoformat(),
            **{
                f"{split}_samples": int(np.sum(positions[indices] == index))
                for split, indices in splits.items()
            },
        }
        print(f"[data] {name} ({position_slots[index]}): {position_summary[name]}")
    print(
        f"[data] dropped {int(np.sum(positions < 0)):,} frames within "
        f"{move_margin_s:g} s of a move"
    )

    train_labels = dataset.labels[splits["train"]]
    val_labels = dataset.labels[splits["val"]].numpy().copy()
    test_labels = dataset.labels[splits["test"]].numpy().copy()
    test_positions = positions[splits["test"]]
    su_locations = [SU_LOCATIONS[name] for name in SLOT_NAMES]

    histories = {}
    states = {}
    parameter_counts = {}
    scores_by_method = {}
    val_scores_by_method = {}

    if "CEL-CNN" in selected_models:
        torch.manual_seed(cfg["seed"] + 2)
        cel_models, cel_history, cel_states = fit_or_load_cel(
            train_loader, val_loader, train_labels, cfg, pretrained_dir
        )
        scores, _, labels = evaluate_cel_models(cel_models, test_loader, device)
        if not np.array_equal(labels, test_labels):
            raise RuntimeError("CEL-CNN test samples do not match")
        scores_by_method["CEL-CNN"] = scores
        val_scores_by_method["CEL-CNN"] = evaluate_cel_models(
            cel_models, val_loader, device
        )[0]
        histories["CEL-CNN"] = cel_history
        states[CHECKPOINT_FILES["CEL-CNN"]] = cel_states
        parameter_counts["CEL-CNN"] = count_parameters(*cel_models)

    spectral_models = [n for n in selected_models if n in SPECTRAL_MODEL_VARIANTS]
    for seed_offset, name in enumerate(spectral_models, start=3):
        torch.manual_seed(cfg["seed"] + seed_offset)
        model, history, state = fit_or_load_spectral(
            name,
            su_locations,
            train_loader,
            val_loader,
            train_labels,
            cfg,
            pretrained_dir,
        )
        scores, labels, _ = predict_spectral_scores(model, test_loader, device)
        if not np.array_equal(labels, test_labels):
            raise RuntimeError(f"{name} test samples do not match")
        scores_by_method[name] = scores
        val_scores_by_method[name] = predict_spectral_scores(
            model, val_loader, device
        )[0]
        histories[name] = history
        states[CHECKPOINT_FILES[name]] = state
        parameter_counts[name] = count_parameters(model)

    # The SU's own hardware energy detector, the no-learning baseline.
    local_detections = (
        dataset.features[splits["test"]][:, :, LOCAL_DETECTION_FEATURES].numpy() > 0.5
    )
    detector_scores = local_detections[:, 0].astype(float)

    test_metrics = {
        name: classification_metrics(scores, test_labels)
        for name, scores in scores_by_method.items()
    }
    per_position = {}
    for name, scores in {**scores_by_method, DETECTOR_NAME: detector_scores}.items():
        per_position[name] = {}
        for index, position in enumerate(position_names):
            selected = test_positions == index
            per_position[name][position] = classification_metrics(
                scores[selected], test_labels[selected]
            )

    if any(histories.values()):
        plot_convergence(
            {name: h for name, h in histories.items() if h},
            output_dir / "training_convergence.png",
        )
    plot_test_metrics_comparison(
        test_metrics, parameter_counts, output_dir / "test_metrics_comparison.png"
    )
    plot_per_channel_rate(
        test_metrics,
        "per_channel_pd",
        "Probability of Detection (PD)",
        output_dir / "test_per_channel_pd.png",
    )
    plot_per_channel_rate(
        test_metrics,
        "per_channel_pfa",
        "Probability of False Alarm (PFA)",
        output_dir / "test_per_channel_pfa.png",
    )
    plot_roc(scores_by_method, test_labels, output_dir / "test_roc.png")
    plot_per_position(
        {name: m for name, m in per_position.items() if name != DETECTOR_NAME},
        output_dir / "test_per_position.png",
    )

    predictions_path = output_dir / "test_predictions.npz"
    np.savez_compressed(
        predictions_path,
        labels=test_labels,
        val_labels=val_labels,
        timestamps_s=np.array([timestamps[i].timestamp() for i in splits["test"]]),
        positions=test_positions,
        local_detections=local_detections,
        **{f"scores__{name}": s for name, s in scores_by_method.items()},
        **{f"val_scores__{name}": s for name, s in val_scores_by_method.items()},
    )
    extended_metrics = evaluate_prediction_file(predictions_path)
    (output_dir / "extended_metrics.json").write_text(
        json.dumps(extended_metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_pd_at_fixed_pfa(extended_metrics, output_dir / "pd_at_fixed_pfa.png")

    metrics = {
        "scenario": "moving SU (one SU at three positions)",
        "selected_models": selected_models,
        "loaded_from_checkpoint": [
            name for name in selected_models if histories.get(name) == []
        ],
        "input_files": {
            "su": str(su_path.resolve()),
            "pu": [str(path.resolve()) for path in pu_paths],
        },
        "move_times": list(move_times),
        "move_margin_s": move_margin_s,
        "position_slots": dict(zip(position_names, position_slots)),
        "positions": position_summary,
        "split": {
            "train_samples": int(len(splits["train"])),
            "validation_samples": int(len(splits["val"])),
            "test_samples": int(len(splits["test"])),
            "order": "chronological within each position",
        },
        "training_history": histories,
        "parameter_counts": parameter_counts,
        "test_metrics": test_metrics,
        "detector_test_metrics": classification_metrics(detector_scores, test_labels),
        "per_position_test_metrics": per_position,
        "extended_metrics_file": "extended_metrics.json",
        "settings": {
            "epochs": cfg["n_epochs"],
            "batch_size": cfg["batch_size"],
            "seed": cfg["seed"],
            "assumptions": [
                "Labels are the union of the three PU logs, as in scenario 1.",
                "Each frame fills the scenario-1 SU slot of its position; the "
                "other slots are masked (SpectralGNN, SpectralConcatMLP) or "
                "skipped (CEL-CNN local models), so model architectures and "
                "parameter counts are those of scenario 1.",
                "Positions are separated at move_times; frames within "
                "move_margin_s of a move are dropped.",
                "Splits are chronological within each position; checkpoints "
                "are chosen by validation F1 over all positions.",
                "'SU detector' is the SU's own hardware energy detector "
                "(local_channels), the single-SU analogue of ED-OR.",
            ],
        },
    }
    (output_dir / "comparison_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for name in selected_models:
        if histories.get(name):  # loaded checkpoints are not copied
            torch.save(states[CHECKPOINT_FILES[name]], output_dir / CHECKPOINT_FILES[name])
    print(f"Moving-SU figures and metrics saved to {output_dir}")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate models on one SU moved between positions."
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="src/training/results/scenario2/trained")
    parser.add_argument("--su-file", help="SU JSONL (default: the one su-*.jsonl)")
    parser.add_argument("--pu-files", nargs=3, help="PU JSON/JSONL logs")
    parser.add_argument("--epochs", type=int, default=CFG["n_epochs"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(DEFAULT_MODELS),
        metavar="MODEL",
        help=f"Models (default: {' '.join(DEFAULT_MODELS)})",
    )
    parser.add_argument(
        "--pretrained-dir",
        help=(
            "Directory with *_best.pt weights (e.g. scenario-1 results); "
            "models found there are evaluated without training."
        ),
    )
    parser.add_argument(
        "--move-times",
        nargs="+",
        default=list(DEFAULT_MOVE_TIMES),
        help="ISO timestamps at which the SU was moved",
    )
    parser.add_argument(
        "--move-margin-s",
        type=float,
        default=120.0,
        help="Drop frames this close to a move (default 120 s)",
    )
    parser.add_argument(
        "--position-slots",
        nargs="+",
        choices=SLOT_NAMES,
        default=list(DEFAULT_POSITION_SLOTS),
        help=(
            "Scenario-1 SU slot of each position, in recording order "
            f"(default: {' '.join(DEFAULT_POSITION_SLOTS)})"
        ),
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    run_moving_su(
        args.data_dir,
        args.output_dir,
        su_file=args.su_file,
        pu_files=args.pu_files,
        overrides={
            "n_epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "device": args.device,
        },
        models=args.models,
        pretrained_dir=args.pretrained_dir,
        move_times=args.move_times,
        move_margin_s=args.move_margin_s,
        position_slots=args.position_slots,
    )


if __name__ == "__main__":
    main()
