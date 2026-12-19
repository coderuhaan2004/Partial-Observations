import unittest

import numpy as np

from training.metrics.extended import (
    calibration_metrics,
    cfar_metrics,
    evaluate_scores,
    fuse_local_decisions,
    opportunity_metrics,
    paired_f1_difference,
    pd_at_pfa_from_roc,
    threshold_metrics,
    transition_metrics,
)


class ThresholdMetricTests(unittest.TestCase):
    def test_counts_match_hand_computed_values(self):
        labels = np.array([[1, 0], [1, 0], [0, 1], [0, 0]])
        predictions = np.array([[1, 0], [0, 1], [0, 1], [0, 0]])
        metrics = threshold_metrics(predictions, labels)
        # tp=2, fp=1, fn=1, tn=4
        self.assertAlmostEqual(metrics["pd"], 2 / 3)
        self.assertAlmostEqual(metrics["pfa"], 1 / 5)
        self.assertAlmostEqual(metrics["f1"], 4 / 6)
        self.assertAlmostEqual(metrics["exact_match_ratio"], 0.75)
        self.assertAlmostEqual(metrics["hamming_loss"], 2 / 8)

    def test_opportunity_metrics_flag_any_missed_occupied_channel(self):
        labels = np.array([[1, 0, 0], [0, 0, 0]])
        predictions = np.array([[0, 0, 1], [0, 0, 0]])
        metrics = opportunity_metrics(predictions, labels)
        self.assertAlmostEqual(metrics["frame_interference_rate"], 0.5)
        self.assertAlmostEqual(metrics["idle_capture_rate"], 4 / 5)


class ScoreMetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.labels = (rng.random((2000, 10)) < 0.3).astype(np.int32)
        noise = rng.normal(0, 0.15, self.labels.shape)
        self.scores = np.clip(0.2 + 0.6 * self.labels + noise, 0, 1)

    def test_pd_at_pfa_increases_with_allowed_false_alarms(self):
        values = pd_at_pfa_from_roc(self.scores, self.labels)
        self.assertLessEqual(values["pd_at_pfa_0.01"], values["pd_at_pfa_0.1"])

    def test_cfar_threshold_transfers_false_alarm_target(self):
        result = cfar_metrics(self.scores, self.labels, self.scores, self.labels, 0.05)
        self.assertAlmostEqual(result["test_pfa"], 0.05, delta=0.01)

    def test_perfectly_calibrated_hard_scores_have_zero_ece(self):
        metrics = calibration_metrics(self.labels.astype(float), self.labels)
        self.assertEqual(metrics["brier_score"], 0.0)
        self.assertEqual(metrics["expected_calibration_error"], 0.0)

    def test_full_report_contains_bootstrap_intervals(self):
        timestamps = np.arange(self.labels.shape[0]) * 0.1
        report = evaluate_scores(
            self.scores, self.labels, timestamps, self.scores, self.labels, 20
        )
        low, high = report["bootstrap_ci95"]["f1"]
        self.assertLessEqual(low, report["at_threshold_0_5"]["f1"])
        self.assertGreaterEqual(high, report["at_threshold_0_5"]["f1"])


class TemporalMetricTests(unittest.TestCase):
    def test_onset_delay_is_time_until_first_agreeing_prediction(self):
        timestamps = np.arange(100) * 0.1
        labels = np.zeros((100, 1), dtype=np.int32)
        labels[50:] = 1
        predictions = labels.copy()
        predictions[50:55] = 0
        report = transition_metrics(predictions, labels, timestamps, guard_s=1.0)
        self.assertAlmostEqual(report["onset_detection_delay"]["median_s"], 0.5)
        self.assertEqual(report["steady_state"]["f1"], 1.0)


class FusionAndSignificanceTests(unittest.TestCase):
    def test_hard_fusion_rules(self):
        local = np.array([[[1], [1], [0]], [[1], [0], [0]]])
        np.testing.assert_array_equal(fuse_local_decisions(local, "or")[:, 0], [1, 1])
        np.testing.assert_array_equal(fuse_local_decisions(local, "majority")[:, 0], [1, 0])
        np.testing.assert_array_equal(fuse_local_decisions(local, "and")[:, 0], [0, 0])

    def test_identical_models_have_zero_f1_difference(self):
        labels = np.random.default_rng(1).random((1000, 4)) < 0.3
        result = paired_f1_difference(labels, labels, labels, resamples=20)
        self.assertEqual(result["observed_f1_difference"], 0.0)
        self.assertEqual(result["ci95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
