from dataclasses import replace
import unittest

import numpy as np

from simulation import _make_received_frame, calculate_link_gains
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


if __name__ == "__main__":
    unittest.main()
