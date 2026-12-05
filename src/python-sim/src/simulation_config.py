"""Default configuration for the hardware-shaped three-PU/three-SU simulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    sample_rate_hz: float = 10e6
    channel_count: int = 10
    channel_bandwidth_hz: float = 1e6
    channel_spacing_hz: float = 1e6
    frame_size: int = 1024
    frame_rate_hz: float = 9.18
    minimum_event_duration_s: float = 10.0
    maximum_event_duration_s: float = 60.0
    maximum_channels_per_pu: int = 2
    tx_peak_amplitude: float = 0.5 * (2**14)
    tx_hardware_gain_db: tuple[float, ...] = (-10.0, -10.0, -10.0)
    path_loss_exponent: float = 3.71
    reference_distance_m: float = 1.0
    path_loss_beta: float = 10 ** (-3.154)
    shadow_sigma_db: float = 1.0
    rx_calibration_gain_db: float = 6.0
    noise_rms_counts: float = 20.0
    detection_threshold_db: float = 77.0
    oscillator_error_std_hz: float = 50.0
    pu_positions_m: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (5.0, 0.0),
        (2.5, 4.3301270189),
    )
    su_positions_m: tuple[tuple[float, float], ...] = (
        (2.5, 1.443375673),
        (2.5, 0.6),
        (3.4, 2.4),
    )
    pu_ids: tuple[str, ...] = ("pu-001", "pu-002", "pu-003")
    su_ids: tuple[str, ...] = ("su-001", "su-002", "su-003")

    @property
    def channel_offsets_hz(self) -> tuple[float, ...]:
        midpoint = (self.channel_count - 1) / 2
        return tuple(
            (index - midpoint) * self.channel_spacing_hz
            for index in range(self.channel_count)
        )


DEFAULT_CONFIG = SimulationConfig()
