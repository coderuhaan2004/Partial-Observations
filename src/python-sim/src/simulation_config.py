"""Default configuration for the hardware-shaped three-PU/three-SU simulation.

Values marked "measured" were estimated from the Experiment_2 SU-001 IQ
capture with ``python -m dataset_analysis.rf_calibration``. Re-run that tool
on a new capture and update these values when the hardware setup changes.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    sample_rate_hz: float = 10e6
    channel_count: int = 10
    channel_bandwidth_hz: float = 1e6
    channel_spacing_hz: float = 1e6
    frame_size: int = 1024

    # SU frame timing. Rates are the Experiment_1 per-SU means; the interval
    # jitter is measured (std of SU-001 frame intervals).
    su_frame_rates_hz: tuple[float, ...] = (9.43, 8.44, 8.47)
    frame_interval_jitter_s: float = 0.009
    # Frames are timestamped by datetime.now() after capture and processing,
    # so a frame's timestamp is later than the RF it contains (measured).
    su_timestamp_lag_s: float = 0.4

    # PU activity, matching primary-user.py.
    minimum_event_duration_s: float = 10.0
    maximum_event_duration_s: float = 60.0
    maximum_channels_per_pu: int = 2
    # primary-user.py logs an event with whole-second resolution and then
    # reconfigures the SDR, so transmission starts after the logged time.
    pu_log_whole_seconds: bool = True
    pu_tx_start_latency_s: float = 0.6
    pu_tx_start_latency_std_s: float = 0.25

    # Transmitter and propagation.
    tx_peak_amplitude: float = 0.5 * (2**14)
    tx_hardware_gain_db: tuple[float, ...] = (-10.0, -10.0, -10.0)
    path_loss_exponent: float = 3.71
    reference_distance_m: float = 1.0
    path_loss_beta: float = 10 ** (-3.154)
    shadow_sigma_db: float = 3.65
    # (su_index, pu_index, extra loss in dB) for links behind an obstacle.
    # These create the hidden-PU pattern: SU-002 cannot see PU-003 and
    # SU-003 cannot see PU-001, while visible links keep hardware-like SNR.
    obstructed_links_db: tuple[tuple[int, int, float], ...] = (
        (1, 2, 25.0),
        (2, 0, 25.0),
    )
    # Slow, frequency-selective Rician fading per PU-SU link and channel.
    # Set fading_k_factor_db to None to disable fading.
    fading_k_factor_db: float | None = 3.0
    fading_coherence_time_s: float = 2.0

    # Receiver. Noise RMS and DC residual are measured; the threshold is the
    # hardware detection_threshold_db from config.yaml. The calibration gain
    # matches the measured median occupied-channel SNR (about 25 dB).
    rx_calibration_gain_db: float = 12.0
    noise_rms_counts: float = 31.0
    rx_dc_offset_counts: float = 2.0
    adc_full_scale_counts: int = 2047
    detection_threshold_db: float = 70.0

    # Oscillator offsets relative to the nominal channel centres. Measured
    # SU-001 tone offsets were about +6, -10 and -6 kHz for the three PUs.
    pu_oscillator_error_std_hz: float = 6000.0
    su_oscillator_error_std_hz: float = 5000.0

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
