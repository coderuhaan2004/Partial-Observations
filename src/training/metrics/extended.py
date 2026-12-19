"""Extended evaluation metrics for collaborative wideband spectrum sensing.

All functions take per-channel occupancy probabilities ``scores`` and binary
``labels`` shaped (n_samples, n_channels) from the chronological test split.
They complement the F1/PD/PFA/ROC already reported by the scenario runners
(training.metrics.classification):

* operating-point metrics used in the CSS literature: PD at a fixed PFA
  (read from the test ROC, as in the CEL paper, and with a CFAR-style
  threshold calibrated on validation data only);
* threshold-free and imbalance-aware scores: ROC-AUC, average precision,
  MCC, balanced accuracy;
* wideband (whole spectrum map) metrics: exact-match ratio, Hamming loss;
* probability calibration (Brier score, ECE), which matters for soft fusion;
* dynamic-spectrum-access outcomes: frame interference rate and the share of
  idle channels that an SU would correctly use;
* temporal behaviour around PU switching: steady-state vs transition-window
  accuracy and detection/release delays;
* uncertainty: moving-block bootstrap confidence intervals and a paired
  bootstrap test of the F1 difference between two models.

Recompute everything from a saved prediction file without retraining:

    PYTHONPATH=src python -m training.metrics.extended \
        --predictions results/test_predictions.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


PFA_TARGETS = (0.01, 0.05, 0.10)


def _counts(predictions, labels):
    predictions = predictions.astype(bool)
    labels = labels.astype(bool)
    true_positive = int(np.sum(predictions & labels))
    false_positive = int(np.sum(predictions & ~labels))
    false_negative = int(np.sum(~predictions & labels))
    true_negative = int(np.sum(~predictions & ~labels))
    return true_positive, false_positive, false_negative, true_negative


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def threshold_metrics(predictions, labels):
    """Decision metrics from binary predictions, pooled over all channels."""
    tp, fp, fn, tn = _counts(predictions, labels)
    pd = _ratio(tp, tp + fn)
    pfa = _ratio(fp, fp + tn)
    precision = _ratio(tp, tp + fp)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    mcc_denominator = np.sqrt(
        float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )
    exact = np.all(predictions.astype(bool) == labels.astype(bool), axis=1)
    return {
        "f1": f1,
        "precision": precision,
        "pd": pd,
        "pfa": pfa,
        "accuracy": (tp + tn) / max(1, tp + fp + fn + tn),
        "balanced_accuracy": (
            (pd + 1 - pfa) / 2 if pd is not None and pfa is not None else None
        ),
        "mcc": (
            float((tp * tn - fp * fn) / mcc_denominator) if mcc_denominator else None
        ),
        "exact_match_ratio": float(np.mean(exact)),
        "hamming_loss": float(np.mean(predictions.astype(bool) != labels.astype(bool))),
    }


def ranking_metrics(scores, labels):
    """Threshold-free metrics: pooled and per-channel ROC-AUC, average precision."""
    truth = labels.astype(np.int32)
    result = {"roc_auc": None, "average_precision": None, "per_channel_roc_auc": []}
    if np.unique(truth).size == 2:
        result["roc_auc"] = float(roc_auc_score(truth.reshape(-1), scores.reshape(-1)))
        result["average_precision"] = float(
            average_precision_score(truth.reshape(-1), scores.reshape(-1))
        )
    for channel in range(truth.shape[1]):
        channel_truth = truth[:, channel]
        result["per_channel_roc_auc"].append(
            float(roc_auc_score(channel_truth, scores[:, channel]))
            if np.unique(channel_truth).size == 2
            else None
        )
    return result


def pd_at_pfa_from_roc(scores, labels, pfa_targets=PFA_TARGETS):
    """Highest test PD with test PFA <= target (the CEL paper's Fig. 8 style)."""
    truth = labels.astype(np.int32).reshape(-1)
    if np.unique(truth).size != 2:
        return {}
    false_alarm, detection, _ = roc_curve(truth, scores.reshape(-1))
    return {
        f"pd_at_pfa_{target:g}": float(detection[false_alarm <= target].max())
        for target in pfa_targets
    }


def cfar_metrics(val_scores, val_labels, test_scores, test_labels, target_pfa=0.05):
    """Fix the threshold on validation idle channels, then report test PD/PFA.

    This is the deployable version of "PD at PFA": the threshold never sees
    test labels, so the achieved test PFA shows how well the false-alarm
    target transfers over time.
    """
    idle_scores = val_scores[~val_labels.astype(bool)]
    if idle_scores.size == 0:
        return None
    threshold = float(np.quantile(idle_scores, 1 - target_pfa))
    metrics = threshold_metrics(test_scores > threshold, test_labels)
    return {
        "target_pfa": target_pfa,
        "threshold": threshold,
        "test_pd": metrics["pd"],
        "test_pfa": metrics["pfa"],
        "test_f1": metrics["f1"],
    }


def calibration_metrics(scores, labels, bins=15):
    """Brier score and expected calibration error over all channel decisions."""
    probabilities = scores.reshape(-1).astype(np.float64)
    truth = labels.reshape(-1).astype(np.float64)
    bin_index = np.minimum((probabilities * bins).astype(np.int64), bins - 1)
    bin_counts = np.bincount(bin_index, minlength=bins)
    confidence = np.bincount(bin_index, weights=probabilities, minlength=bins)
    accuracy = np.bincount(bin_index, weights=truth, minlength=bins)
    used = bin_counts > 0
    gaps = np.abs(confidence[used] - accuracy[used]) / bin_counts[used]
    return {
        "brier_score": float(np.mean((probabilities - truth) ** 2)),
        "expected_calibration_error": float(
            np.sum(gaps * bin_counts[used]) / probabilities.size
        ),
    }


def opportunity_metrics(predictions, labels):
    """What an SU would experience if it transmitted on every predicted-idle channel.

    frame_interference_rate: share of frames in which at least one occupied
    channel is predicted idle (the SU would collide with a PU).
    idle_capture_rate: share of truly idle channels the SU would use.
    """
    predictions = predictions.astype(bool)
    labels = labels.astype(bool)
    missed_occupied = labels & ~predictions
    idle = ~labels
    return {
        "frame_interference_rate": float(np.mean(missed_occupied.any(axis=1))),
        "idle_capture_rate": _ratio(int(np.sum(idle & ~predictions)), int(idle.sum())),
        "mean_idle_channels_per_frame": float(idle.sum(axis=1).mean()),
        "mean_usable_idle_channels_per_frame": float(
            (idle & ~predictions).sum(axis=1).mean()
        ),
    }


def _seconds_to_label_change(labels, timestamps_s):
    """Per element: seconds to the nearest label change on the same channel."""
    distance = np.full(labels.shape, np.inf)
    for channel in range(labels.shape[1]):
        changes = np.flatnonzero(np.diff(labels[:, channel].astype(np.int8))) + 1
        if changes.size == 0:
            continue
        change_times = timestamps_s[changes]
        position = np.searchsorted(change_times, timestamps_s)
        before = np.abs(timestamps_s - change_times[np.maximum(position - 1, 0)])
        after = np.abs(change_times[np.minimum(position, changes.size - 1)] - timestamps_s)
        distance[:, channel] = np.minimum(before, after)
    return distance


def _switch_delays(predictions, labels, timestamps_s, onset):
    """Delay from a labelled switch until the prediction first agrees with it."""
    delays = []
    never = 0
    target = 1 if onset else 0
    for channel in range(labels.shape[1]):
        column = labels[:, channel].astype(np.int8)
        changes = np.flatnonzero(np.diff(column)) + 1
        boundaries = np.append(changes, column.size)
        for change, next_change in zip(changes, boundaries[1:]):
            if column[change] != target:
                continue
            agree = np.flatnonzero(predictions[change:next_change, channel] == target)
            if agree.size:
                delays.append(timestamps_s[change + agree[0]] - timestamps_s[change])
            else:
                never += 1
    return {
        "events": len(delays) + never,
        "median_s": float(np.median(delays)) if delays else None,
        "p90_s": float(np.percentile(delays, 90)) if delays else None,
        "never_agreed": never,
    }


def transition_metrics(predictions, labels, timestamps_s, guard_s=2.0):
    """Separate steady-state performance from performance near PU switches.

    PU logs are written before the SDR starts or stops transmitting, so
    labels near a switch are unreliable; steady-state metrics exclude
    elements within guard_s of a label change on the same channel.
    """
    distance = _seconds_to_label_change(labels, timestamps_s)
    steady = distance > guard_s

    def masked(mask):
        if not mask.any():
            return None
        result = threshold_metrics(predictions[mask][:, None], labels[mask][:, None])
        return {key: result[key] for key in ("f1", "pd", "pfa", "accuracy")}

    return {
        "guard_s": guard_s,
        "steady_state": masked(steady),
        "transition_window": masked(~steady),
        "transition_window_share": float(np.mean(~steady)),
        "onset_detection_delay": _switch_delays(predictions, labels, timestamps_s, True),
        "release_delay": _switch_delays(predictions, labels, timestamps_s, False),
    }


def _block_indices(sample_count, block_length, rng):
    block_length = max(1, min(block_length, sample_count))
    block_count = int(np.ceil(sample_count / block_length))
    starts = rng.integers(0, sample_count - block_length + 1, block_count)
    return (starts[:, None] + np.arange(block_length)[None, :]).reshape(-1)[:sample_count]


def bootstrap_confidence_intervals(
    predictions, labels, block_length=600, resamples=200, seed=0, level=0.95
):
    """Moving-block bootstrap CIs for F1, PD, and PFA.

    Adjacent frames are strongly correlated, so contiguous blocks (default
    600 frames, about one minute, longer than a typical PU event) are
    resampled instead of individual frames.
    """
    rng = np.random.default_rng(seed)
    values = {"f1": [], "pd": [], "pfa": []}
    for _ in range(resamples):
        rows = _block_indices(labels.shape[0], block_length, rng)
        metrics = threshold_metrics(predictions[rows], labels[rows])
        for key in values:
            if metrics[key] is not None:
                values[key].append(metrics[key])
    tail = (1 - level) / 2 * 100
    return {
        key: (
            np.percentile(samples, [tail, 100 - tail]).tolist() if samples else None
        )
        for key, samples in values.items()
    }


def paired_f1_difference(
    predictions_a, predictions_b, labels, block_length=600, resamples=500, seed=0
):
    """Block-bootstrap CI of F1(a) - F1(b) on the same resampled test blocks."""
    rng = np.random.default_rng(seed)
    observed = (
        threshold_metrics(predictions_a, labels)["f1"]
        - threshold_metrics(predictions_b, labels)["f1"]
    )
    differences = []
    for _ in range(resamples):
        rows = _block_indices(labels.shape[0], block_length, rng)
        f1_a = threshold_metrics(predictions_a[rows], labels[rows])["f1"]
        f1_b = threshold_metrics(predictions_b[rows], labels[rows])["f1"]
        if f1_a is not None and f1_b is not None:
            differences.append(f1_a - f1_b)
    differences = np.asarray(differences)
    if differences.size == 0:
        return {"observed_f1_difference": float(observed), "ci95": None}
    return {
        "observed_f1_difference": float(observed),
        "ci95": np.percentile(differences, [2.5, 97.5]).tolist(),
        # One-sided bootstrap estimate of P(difference <= 0).
        "share_of_resamples_not_better": float(np.mean(differences <= 0)),
    }


def fuse_local_decisions(local_detections, rule):
    """Conventional hard-decision fusion of SU detector outputs (N, n_su, n_ch)."""
    votes = local_detections.astype(bool).sum(axis=1)
    n_su = local_detections.shape[1]
    if rule == "or":
        return votes >= 1
    if rule == "and":
        return votes == n_su
    if rule == "majority":
        return votes > n_su / 2
    raise ValueError(f"Unknown fusion rule: {rule}")


def evaluate_scores(
    scores,
    labels,
    timestamps_s=None,
    val_scores=None,
    val_labels=None,
    bootstrap_resamples=200,
):
    """Every extended metric for one model's soft test scores."""
    predictions = scores >= 0.5
    result = {
        "at_threshold_0_5": threshold_metrics(predictions, labels),
        "ranking": ranking_metrics(scores, labels),
        "pd_at_pfa_from_test_roc": pd_at_pfa_from_roc(scores, labels),
        "calibration": calibration_metrics(scores, labels),
        "spectrum_access": opportunity_metrics(predictions, labels),
    }
    if val_scores is not None and val_labels is not None:
        result["cfar_validation_threshold"] = cfar_metrics(
            val_scores, val_labels, scores, labels
        )
    if timestamps_s is not None:
        result["transitions"] = transition_metrics(predictions, labels, timestamps_s)
    if bootstrap_resamples:
        result["bootstrap_ci95"] = bootstrap_confidence_intervals(
            predictions, labels, resamples=bootstrap_resamples
        )
    return result


def evaluate_decisions(predictions, labels, timestamps_s=None):
    """Metrics that apply to hard decisions only (e.g. energy-detector fusion)."""
    result = {
        "at_threshold_0_5": threshold_metrics(predictions, labels),
        "spectrum_access": opportunity_metrics(predictions, labels),
    }
    if timestamps_s is not None:
        result["transitions"] = transition_metrics(predictions, labels, timestamps_s)
    return result


def evaluate_prediction_file(path, reference_model="CEL-CNN", bootstrap_resamples=200):
    """Compute the extended report from a runner's test_predictions.npz."""
    data = np.load(path)
    labels = data["labels"]
    timestamps_s = data["timestamps_s"]
    val_labels = data["val_labels"] if "val_labels" in data.files else None
    models = sorted(key[len("scores__"):] for key in data.files if key.startswith("scores__"))
    report = {"models": {}, "energy_detector_fusion": {}, "paired_f1_vs_reference": {}}
    for model in models:
        val_key = "val_scores__" + model
        report["models"][model] = evaluate_scores(
            data["scores__" + model],
            labels,
            timestamps_s,
            data[val_key] if val_key in data.files else None,
            val_labels,
            bootstrap_resamples,
        )
    if "local_detections" in data.files:
        for rule in ("or", "majority", "and"):
            report["energy_detector_fusion"][rule] = evaluate_decisions(
                fuse_local_decisions(data["local_detections"], rule),
                labels,
                timestamps_s,
            )
    if reference_model in models:
        reference = data["scores__" + reference_model] >= 0.5
        for model in models:
            if model != reference_model:
                report["paired_f1_vs_reference"][model] = paired_f1_difference(
                    data["scores__" + model] >= 0.5, reference, labels
                )
        report["reference_model"] = reference_model
    return report


def main():
    parser = argparse.ArgumentParser(description="Extended sensing metrics")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-model", default="CEL-CNN")
    parser.add_argument("--bootstrap-resamples", type=int, default=200)
    args = parser.parse_args()
    report = evaluate_prediction_file(
        args.predictions, args.reference_model, args.bootstrap_resamples
    )
    output = args.output or args.predictions.with_name("extended_metrics.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Extended metrics written to {output}")


if __name__ == "__main__":
    main()
