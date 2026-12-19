"""Detection metrics at the 0.5 confidence threshold.

Used for checkpoint selection during training and for the test_metrics
tables written by both scenario runners. Threshold-free and statistical
metrics (ROC, PD at fixed PFA, CFAR, calibration, bootstrap) are in
training.metrics.extended.
"""

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


THRESHOLD = 0.5


def sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def f1_at_threshold(scores, labels, threshold=THRESHOLD):
    """Micro F1 over every (sample, channel) decision."""
    return float(f1_score(
        np.asarray(labels).reshape(-1),
        (np.asarray(scores) >= threshold).astype(np.int32).reshape(-1),
        zero_division=0,
    ))


def classification_metrics(scores, labels, threshold=THRESHOLD):
    """Accuracy, precision, recall, F1, and per-channel / mean PD and PFA."""
    labels = labels.astype(np.int32)
    predictions = (scores >= threshold).astype(np.int32)
    truth = labels.reshape(-1)
    predicted = predictions.reshape(-1)
    per_channel_pd = []
    per_channel_pfa = []
    for channel in range(labels.shape[1]):
        channel_truth = labels[:, channel]
        channel_predictions = predictions[:, channel]
        positives = int(np.sum(channel_truth == 1))
        negatives = int(np.sum(channel_truth == 0))
        detected = int(np.sum((channel_predictions == 1) & (channel_truth == 1)))
        false_alarms = int(
            np.sum((channel_predictions == 1) & (channel_truth == 0))
        )
        per_channel_pd.append(detected / positives if positives else None)
        per_channel_pfa.append(false_alarms / negatives if negatives else None)

    valid_pd = [value for value in per_channel_pd if value is not None]
    valid_pfa = [value for value in per_channel_pfa if value is not None]
    return {
        "accuracy": float(np.mean(predicted == truth)),
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "f1": float(f1_score(truth, predicted, zero_division=0)),
        "pd": float(np.mean(valid_pd)) if valid_pd else None,
        "pfa": float(np.mean(valid_pfa)) if valid_pfa else None,
        "per_channel_pd": per_channel_pd,
        "per_channel_pfa": per_channel_pfa,
    }


def rates(scores, labels):
    """The F1 / PD / PFA subset of classification_metrics."""
    metrics = classification_metrics(scores, labels)
    return {key: metrics[key] for key in ("f1", "pd", "pfa")}
