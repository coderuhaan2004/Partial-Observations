"""Scenario 1: three static SUs. Train every model and write the results.

    PYTHONPATH=src python -m training.scenario1.run \
        --data-dir src/data/secondary/Real/Experiment_1 \
        --output-dir src/training/results/scenario1/<run> --epochs 30
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training.common.data import (
    LOCAL_DETECTION_FEATURES,
    JsonlFrameIndex,
    SpectrumDataset,
)
from training.common.plots import (
    plot_convergence,
    plot_pd_at_fixed_pfa,
    plot_per_channel_rate,
    plot_roc,
    plot_su_scenarios,
    plot_test_metrics_comparison,
    snr_conditioned_roc,
    snr_trend,
)
from training.common.training import (
    CHECKPOINT_FILES,
    FEATURE_MODELS,
    SPECTRAL_MODEL_VARIANTS,
    cel_probabilities_per_su,
    chronological_splits,
    count_parameters,
    evaluate_cel_models,
    feature_forward,
    fit_or_load_cel,
    fit_or_load_feature,
    fit_or_load_spectral,
    load_pu_log,
    make_loaders,
    predict_feature_scores,
    predict_spectral_scores,
    psd_grid_dataset,
    resolve_device,
)
from training.config import CFG, SU_LOCATIONS
from training.metrics.classification import classification_metrics, rates
from training.metrics.extended import evaluate_prediction_file, fuse_local_decisions


MODEL_NAMES = FEATURE_MODELS + ("CEL-CNN",) + tuple(SPECTRAL_MODEL_VARIANTS)

# Which SUs report in each robustness scenario (SU1, SU2, SU3).
SU_SCENARIOS = (
    ("all SUs", (True, True, True)),
    ("without SU1", (False, True, True)),
    ("without SU2", (True, False, True)),
    ("without SU3", (True, True, False)),
    ("only SU1", (True, False, False)),
    ("only SU2", (False, True, False)),
    ("only SU3", (False, False, True)),
)


def _resolve_files(data_dir, prefix, supplied_files, suffixes):
    if supplied_files:
        paths = [
            Path(path) if Path(path).is_absolute() else data_dir / path
            for path in supplied_files
        ]
    else:
        paths = []
        for index in range(1, 4):
            matches = sorted(
                path
                for suffix in suffixes
                for path in data_dir.glob(f"{prefix}-{index:03d}*.{suffix}")
            )
            if not matches:
                raise FileNotFoundError(
                    f"No {prefix}-{index:03d} dataset found in {data_dir}"
                )
            if len(matches) != 1:
                raise ValueError(
                    f"Found multiple {prefix}-{index:03d} datasets in {data_dir}; "
                    f"select one with --{prefix}-files"
                )
            paths.append(matches[0])
    if len(paths) != 3:
        raise ValueError(f"Exactly three {prefix} dataset files are required")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Dataset file(s) not found: {', '.join(missing)}")
    return paths



def run_comparison(
    data_dir,
    output_dir,
    su_files=None,
    pu_files=None,
    overrides=None,
    models=None,
    pretrained_dir=None,
):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    selected_models = tuple(MODEL_NAMES if models is None else models)
    if not selected_models:
        raise ValueError("Select at least one model to train")
    if len(set(selected_models)) != len(selected_models):
        raise ValueError("Model selections must not contain duplicates")
    unknown_models = set(selected_models) - set(MODEL_NAMES)
    if unknown_models:
        raise ValueError(
            f"Unknown model(s): {', '.join(sorted(unknown_models))}"
        )
    cfg = {"seed": 42, **CFG, **(overrides or {})}
    device = resolve_device(cfg)
    if cfg["n_su"] != 3 or cfg["n_ch"] != 10:
        raise ValueError("This comparison expects exactly 3 SUs and 10 channels")

    output_dir.mkdir(parents=True, exist_ok=True)

    su_paths = _resolve_files(data_dir, "su", su_files, ("jsonl",))
    pu_paths = _resolve_files(data_dir, "pu", pu_files, ("json", "jsonl"))

    su_indexes = [JsonlFrameIndex(path) for path in su_paths]
    pu_logs = [load_pu_log(path) for path in pu_paths]
    spectral_models = [
        name for name in selected_models if name in SPECTRAL_MODEL_VARIANTS
    ]
    uses_psd_grid = "CEL-CNN" in selected_models or bool(spectral_models)
    dataset = SpectrumDataset(
        su_indexes,
        pu_logs,
        SU_LOCATIONS,
        include_cnn_features=uses_psd_grid,
    )
    print(f"Aligned dataset: {len(dataset):,} samples")
    print(
        "Finite SNR entries: "
        f"{int(torch.isfinite(dataset.snr_db).sum()):,}/"
        f"{dataset.snr_db.numel():,}"
    )

    splits = chronological_splits(len(dataset), cfg)
    n_train, n_val, n_test = (len(splits[k]) for k in ("train", "val", "test"))
    train_labels = dataset.labels[:n_train]
    # Copy: DataLoader workers started with spawn/forkserver move the dataset
    # tensors to shared memory, which would invalidate a NumPy view.
    test_labels = dataset.labels[n_train + n_val:].numpy().copy()
    su_locations = [SU_LOCATIONS[name] for name in ("su1", "su2", "su3")]

    histories = {}
    states = {}
    parameter_counts = {}
    scores_by_method = {}
    val_scores_by_method = {}
    # scenario name -> model name -> test scores with some SUs unavailable
    scenario_scores = {scenario: {} for scenario, _ in SU_SCENARIOS}

    def record(name, history, state, scores, labels, val_scores, *models):
        if not np.array_equal(labels, test_labels):
            raise RuntimeError("Selected model test samples do not match")
        scores_by_method[name] = scores
        val_scores_by_method[name] = val_scores
        histories[name] = history
        states[CHECKPOINT_FILES[name]] = state
        parameter_counts[name] = count_parameters(*models)

    feature_models = [name for name in FEATURE_MODELS if name in selected_models]
    if feature_models:
        train_loader, val_loader, test_loader = make_loaders(dataset, splits, cfg)
        for seed_offset, name in enumerate(FEATURE_MODELS):
            if name not in selected_models:
                continue
            torch.manual_seed(cfg["seed"] + seed_offset)
            model, history, state = fit_or_load_feature(
                name, train_loader, val_loader, train_labels, cfg, pretrained_dir
            )
            model.eval()
            scores, labels, _ = predict_feature_scores(
                test_loader, feature_forward(model), device
            )
            val_scores = predict_feature_scores(
                val_loader, feature_forward(model), device
            )[0]
            record(name, history, state, scores, labels, val_scores, model)
            for scenario, su_available in SU_SCENARIOS:
                scenario_scores[scenario][name] = predict_feature_scores(
                    test_loader, feature_forward(model, su_available), device
                )[0]

    cel_majority_vote_metrics = None
    if uses_psd_grid:
        grid_train_loader, grid_val_loader, grid_test_loader = make_loaders(
            psd_grid_dataset(dataset), splits, cfg
        )

    if "CEL-CNN" in selected_models:
        torch.manual_seed(cfg["seed"] + 2)
        cel_models, cel_history, cel_states = fit_or_load_cel(
            grid_train_loader, grid_val_loader, train_labels, cfg, pretrained_dir
        )
        cel_scores, cel_majority_vote, cel_labels = evaluate_cel_models(
            cel_models, grid_test_loader, device
        )
        record(
            "CEL-CNN",
            cel_history,
            cel_states,
            cel_scores,
            cel_labels,
            evaluate_cel_models(cel_models, grid_val_loader, device)[0],
            *cel_models,
        )
        per_su_probabilities = cel_probabilities_per_su(
            cel_models, grid_test_loader, device
        )
        for scenario, su_available in SU_SCENARIOS:
            scenario_scores[scenario]["CEL-CNN"] = per_su_probabilities[
                :, list(su_available)
            ].mean(axis=1)
        cel_majority_vote_metrics = classification_metrics(
            cel_majority_vote.astype(float),
            test_labels,
        )

    for seed_offset, name in enumerate(spectral_models, start=3):
        torch.manual_seed(cfg["seed"] + seed_offset)
        model, history, state = fit_or_load_spectral(
            name,
            su_locations,
            grid_train_loader,
            grid_val_loader,
            train_labels,
            cfg,
            pretrained_dir,
        )
        scores, labels, _ = predict_spectral_scores(model, grid_test_loader, device)
        val_scores = predict_spectral_scores(model, grid_val_loader, device)[0]
        record(name, history, state, scores, labels, val_scores, model)
        for scenario, su_available in SU_SCENARIOS:
            scenario_scores[scenario][name] = predict_spectral_scores(
                model, grid_test_loader, device, su_available=su_available
            )[0]

    test_metrics = {
        method: classification_metrics(scores, test_labels)
        for method, scores in scores_by_method.items()
    }

    # Conventional baseline: the SU hardware energy detectors with hard fusion.
    local_detections = (
        dataset.features[n_train + n_val:, :, LOCAL_DETECTION_FEATURES].numpy() > 0.5
    )
    su_scenario_metrics = {}
    for scenario, su_available in SU_SCENARIOS:
        kept = local_detections[:, list(su_available)]
        su_scenario_metrics[scenario] = {
            **{
                name: rates(scores, test_labels)
                for name, scores in scenario_scores[scenario].items()
            },
            "ED-OR": rates(fuse_local_decisions(kept, "or").astype(float), test_labels),
            "ED-Majority": rates(
                fuse_local_decisions(kept, "majority").astype(float), test_labels
            ),
        }

    plot_convergence(histories, output_dir / "training_convergence.png")
    plot_test_metrics_comparison(
        test_metrics,
        parameter_counts,
        output_dir / "test_metrics_comparison.png",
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
    snr_roc_report = snr_conditioned_roc(
        dataset.snr_db[n_train + n_val:].numpy(),
        test_labels,
        scores_by_method,
        output_dir / "snr_conditioned_roc.png",
    )
    snr_report = snr_trend(
        dataset.snr_db[n_train + n_val:].numpy(),
        test_labels,
        scores_by_method,
        output_dir / "detection_vs_snr.png",
    )
    plot_su_scenarios(su_scenario_metrics, output_dir / "su_failure_robustness.png")

    predictions_path = output_dir / "test_predictions.npz"
    np.savez_compressed(
        predictions_path,
        labels=test_labels,
        val_labels=dataset.labels[n_train:n_train + n_val].numpy().copy(),
        timestamps_s=np.array(
            [timestamp.timestamp() for _, timestamp in dataset.samples[n_train + n_val:]]
        ),
        local_detections=local_detections,
        **{f"scores__{name}": scores for name, scores in scores_by_method.items()},
        **{
            f"val_scores__{name}": scores
            for name, scores in val_scores_by_method.items()
        },
    )
    extended_metrics = evaluate_prediction_file(predictions_path)
    (output_dir / "extended_metrics.json").write_text(
        json.dumps(extended_metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_pd_at_fixed_pfa(extended_metrics, output_dir / "pd_at_fixed_pfa.png")

    assumptions = [
        "The three SU streams describe the same experiment and can be "
        "timestamp-aligned; PU event logs provide ground-truth labels.",
        "The experiment has three SUs and ten channels, with SU locations "
        "taken from training.config.SU_LOCATIONS.",
        "Checkpoints are selected by validation F1; final metrics use the "
        "held-out test split.",
        "The existing feature adapter substitutes -30 dB for null SNR "
        "input features before normalization; this sentinel is not a "
        "measured SNR and is excluded from the SNR plot.",
        "The SNR trend aggregates by maximum finite logged per-channel "
        "SNR across SUs and excludes channels with no finite SNR value.",
        "SU-failure scenarios: CEL-CNN averages the remaining SU models, "
        "PSD-grid models mask the missing SU, and STGNN/ConcatMLP receive "
        "all-zero features for it because they have no masking mechanism.",
        "ED-OR and ED-Majority fuse the hardware SU detector decisions "
        "(local_channels) and need no training.",
    ]
    if "CEL-CNN" in selected_models:
        assumptions.extend([
            "CEL-CNN uses one local model per SU, global PU labels, "
            "channel-aligned grouped branches, shared-stem averaging, "
            "channel-branch averaging, and probability-mean fusion. "
            "Paper-style majority-vote metrics are reported separately.",
            "CNN input is a 32-by-10 grid obtained by averaging adjacent "
            "Welch PSD bins; cached CNN grids use float16 to limit memory.",
        ])
    if spectral_models:
        assumptions.append(
            "SpectralGNN and SpectralConcatMLP use the same PSD grids and "
            "loaders as CEL-CNN, referenced to each frame's median bin, and "
            "are trained with AdamW, cosine learning-rate decay, and random "
            "single-SU dropout (see training/common/training.py)."
        )

    metrics = {
        "result_source": (
            "Selected-model metrics and plots are computed from the supplied "
            "SU/PU dataset files; no generated samples or hard-coded result values "
            "are used."
        ),
        "selected_models": selected_models,
        "loaded_from_checkpoint": [
            name for name in selected_models if histories.get(name) == []
        ],
        "input_files": {
            "su": [str(path.resolve()) for path in su_paths],
            "pu": [str(path.resolve()) for path in pu_paths],
        },
        "split": {
            "train_samples": n_train,
            "validation_samples": n_val,
            "test_samples": n_test,
            "order": "chronological",
        },
        "training_history": histories,
        "parameter_counts": parameter_counts,
        "test_metrics": test_metrics,
        "su_failure_robustness": su_scenario_metrics,
        "extended_metrics_file": "extended_metrics.json",
        "snr_trend": snr_report,
        "snr_conditioned_roc": snr_roc_report,
        "settings": {
            "epochs": cfg["n_epochs"],
            "batch_size": cfg["batch_size"],
            "seed": cfg["seed"],
            "assumptions": assumptions,
            "snr_binning": (
                "Up to eight quantile bins over eligible positive test examples; "
                "each x-value is the bin median and counts are in snr_trend."
            ),
            "snr_roc_binning": (
                "Three quantile groups from all finite test-channel SNR values; "
                "an ROC/AUC is emitted for a group only if it includes positive "
                "and negative ground-truth channels."
            ),
            "snr_plot": (
                "finite logged values only; not an uncensored controlled SNR sweep"
            ),
        },
    }
    if cel_majority_vote_metrics is not None:
        metrics["cel_majority_vote_metrics"] = cel_majority_vote_metrics
    (output_dir / "comparison_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for filename, state in states.items():
        torch.save(state, output_dir / filename)
    print(f"Selected-model figures and metrics saved to {output_dir}")
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train and compare selected models on three-SU data."
        )
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="src/training/results/scenario1/latest")
    parser.add_argument(
        "--su-files",
        nargs=3,
        help="Optional explicit SU JSONL paths (relative to --data-dir or absolute)",
    )
    parser.add_argument(
        "--pu-files",
        nargs=3,
        help="Optional explicit PU JSON/JSONL paths (relative to --data-dir or absolute)",
    )
    parser.add_argument("--epochs", type=int, default=CFG["n_epochs"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Training device (default: cuda; fails if CUDA is unavailable)",
    )
    parser.add_argument(
        "--pretrained-dir",
        help=(
            "Directory with saved *_best.pt weights (e.g. results/scenario1/seed42). "
            "Models with a checkpoint there are evaluated without training."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES),
        metavar="MODEL",
        help=(
            "Models to train and compare "
            f"(default: {' '.join(MODEL_NAMES)})"
        ),
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    overrides = {
        "n_epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": args.device,
    }
    run_comparison(
        args.data_dir,
        args.output_dir,
        su_files=args.su_files,
        pu_files=args.pu_files,
        overrides=overrides,
        models=args.models,
        pretrained_dir=args.pretrained_dir,
    )


if __name__ == "__main__":
    main()
