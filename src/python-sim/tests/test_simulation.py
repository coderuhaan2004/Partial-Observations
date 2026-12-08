from dataclasses import replace
from datetime import datetime, timezone
import unittest

import numpy as np

from simulation import (
    RicianFading,
    _make_pu_schedules,
    _make_received_frame,
    _pu_states_at,
    _su_capture_times,
    calculate_link_gains,
)
from simulation_config import DEFAULT_CONFIG


class SimulationVisibilityTests(unittest.TestCase):
    def test_triangle_geometry_produces_requested_visibility(self):
        config = replace(
            DEFAULT_CONFIG,
            shadow_sigma_db=0.0,
            noise_rms_counts=0.0,
        )
        rng = np.random.default_rng(42)
        link_gains, _ = calculate_link_gains(config, rng)
        phases = np.zeros((len(config.pu_ids), config.channel_count))
        oscillator_errors_hz = np.zeros(len(config.pu_ids))
        visibility = []

        for su_index in range(len(config.su_ids)):
            su_visibility = []
            for pu_index in range(len(config.pu_ids)):
                states = [
                    np.zeros(config.channel_count, dtype=bool)
                    for _ in config.pu_ids
                ]
                states[pu_index][2] = True
                _, _, local_channels, _ = _make_received_frame(
                    0.0,
                    su_index,
                    states,
                    link_gains,
                    phases,
                    oscillator_errors_hz,
                    config,
                    rng,
                )
                su_visibility.append(local_channels[2])
            visibility.append(su_visibility)

        self.assertEqual(
            visibility,
            [
                [True, True, True],
                [True, True, False],
                [False, True, True],
            ],
        )


class SimulationTimingTests(unittest.TestCase):
    def test_pu_transmission_starts_after_its_whole_second_log_time(self):
        config = replace(
            DEFAULT_CONFIG,
            pu_tx_start_latency_s=0.5,
            pu_tx_start_latency_std_s=0.0,
        )
        start_time = datetime(2026, 1, 1, 12, 0, 0, 700000, tzinfo=timezone.utc)
        schedules = _make_pu_schedules(
            200.0, config, start_time, np.random.default_rng(1)
        )
        schedule = schedules[0]
        first_active = next(
            index
            for index, event in enumerate(schedule["events"])
            if event["channel_indices"]
        )
        event = schedule["events"][first_active]
        self.assertRegex(event["timestamp"], r"T\d\d:\d\d:\d\d\+0000$")
        on_air_start = schedule["segment_starts_s"][2 * first_active + 1]
        log_start = schedule["segment_starts_s"][2 * first_active]
        self.assertAlmostEqual(on_air_start - log_start, 0.5)
        self.assertFalse(_pu_states_at([schedule], log_start + 0.25)[0].any())
        self.assertTrue(
            _pu_states_at([schedule], on_air_start + 0.01)[0][
                event["channel_indices"]
            ].all()
        )

    def test_capture_times_follow_rate_and_stay_ordered(self):
        times = _su_capture_times(100.0, 9.43, 0.009, np.random.default_rng(2))
        intervals = np.diff(times)
        self.assertTrue(np.all(intervals > 0))
        self.assertAlmostEqual(intervals.mean(), 1 / 9.43, places=3)
        self.assertLess(times[-1], 100.0)

    def test_rician_fading_has_unit_average_power(self):
        fading = RicianFading((200, 10), 3.0, 2.0, np.random.default_rng(3))
        power = np.mean(
            [np.mean(np.abs(fading.step(0.5)) ** 2) for _ in range(200)]
        )
        self.assertAlmostEqual(power, 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
