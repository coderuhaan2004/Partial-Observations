"""Procedural IQ and hardware-format dataset generation."""

from bisect import bisect_right
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

import numpy as np
from scipy import signal

from simulation_config import DEFAULT_CONFIG, SimulationConfig


def _validate_config(config: SimulationConfig) -> None:
    if (
        not math.isfinite(config.sample_rate_hz)
        or config.sample_rate_hz <= 0
        or config.frame_size <= 0
    ):
        raise ValueError("Sample rate and frame size must be positive")
    if (
        config.channel_count <= 0
        or config.channel_spacing_hz <= 0
        or config.channel_bandwidth_hz <= 0
        or config.channel_bandwidth_hz > config.channel_spacing_hz
    ):
        raise ValueError("A valid positive channel plan is required")
    occupied_bandwidth_hz = (
        max(abs(offset) for offset in config.channel_offsets_hz)
        + config.channel_bandwidth_hz / 2
    )
    if occupied_bandwidth_hz > config.sample_rate_hz / 2:
        raise ValueError("Configured channels exceed the sample-rate Nyquist range")
    if len(config.pu_positions_m) != len(config.pu_ids):
        raise ValueError("PU positions and IDs must have the same length")
    if len(config.su_positions_m) != len(config.su_ids):
        raise ValueError("SU positions and IDs must have the same length")
    if len(config.su_frame_rates_hz) != len(config.su_ids):
        raise ValueError("Configure one frame rate per SU")
    if any(
        not math.isfinite(rate) or rate <= 0 for rate in config.su_frame_rates_hz
    ):
        raise ValueError("SU frame rates must be positive")
    if len(config.tx_hardware_gain_db) != len(config.pu_ids):
        raise ValueError("Configure one TX gain per PU")
    if config.maximum_channels_per_pu < 0:
        raise ValueError("Maximum channels per PU cannot be negative")
    if config.minimum_event_duration_s <= 0:
        raise ValueError("Minimum event duration must be positive")
    if config.maximum_event_duration_s < config.minimum_event_duration_s:
        raise ValueError("Maximum event duration must be at least the minimum")
    if config.path_loss_exponent <= 0 or config.reference_distance_m <= 0:
        raise ValueError("Path-loss exponent and reference distance must be positive")
    if config.path_loss_beta <= 0 or config.noise_rms_counts < 0:
        raise ValueError("Path-loss beta must be positive and noise cannot be negative")
    if (
        config.shadow_sigma_db < 0
        or config.pu_oscillator_error_std_hz < 0
        or config.su_oscillator_error_std_hz < 0
    ):
        raise ValueError(
            "Shadowing and oscillator frequency deviations cannot be negative"
        )
    if (
        config.frame_interval_jitter_s < 0
        or config.su_timestamp_lag_s < 0
        or config.pu_tx_start_latency_s < 0
        or config.pu_tx_start_latency_std_s < 0
    ):
        raise ValueError("Timing jitter, lags, and latencies cannot be negative")
    if config.fading_k_factor_db is not None and config.fading_coherence_time_s <= 0:
        raise ValueError("Fading coherence time must be positive")
    if config.adc_full_scale_counts <= 0:
        raise ValueError("ADC full scale must be positive")
    for su_index, pu_index, loss_db in config.obstructed_links_db:
        if not (0 <= su_index < len(config.su_ids) and 0 <= pu_index < len(config.pu_ids)):
            raise ValueError("Obstructed links must name existing SU and PU indices")
        if loss_db < 0:
            raise ValueError("Obstruction loss cannot be negative")


def calculate_link_gains(
    config: SimulationConfig, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return fixed complex PU-to-SU gains and their link distances."""
    pu_positions = np.asarray(config.pu_positions_m, dtype=float)
    su_positions = np.asarray(config.su_positions_m, dtype=float)
    distances = np.maximum(
        np.linalg.norm(su_positions[:, None, :] - pu_positions[None, :, :], axis=2),
        config.reference_distance_m,
    )
    shadow_db = rng.normal(0.0, config.shadow_sigma_db, distances.shape)
    for su_index, pu_index, loss_db in config.obstructed_links_db:
        shadow_db[su_index, pu_index] += loss_db
    power_gain = (
        config.path_loss_beta
        * (config.reference_distance_m / distances) ** config.path_loss_exponent
        * 10 ** (-shadow_db / 10)
    )
    phase = rng.uniform(0.0, 2 * np.pi, distances.shape)
    return np.sqrt(power_gain) * np.exp(1j * phase), distances


class RicianFading:
    """Unit-power Rician gains that evolve as a first-order Gauss-Markov process.

    Each entry is one PU-to-SU link on one channel, so fading is slow in time
    and independent across the 1 MHz-spaced channels.
    """

    def __init__(self, shape, k_factor_db, coherence_time_s, rng):
        k_factor = 10 ** (k_factor_db / 10)
        self._rng = rng
        self._coherence_time_s = coherence_time_s
        self._los = np.sqrt(k_factor / (k_factor + 1)) * np.exp(
            1j * rng.uniform(0.0, 2 * np.pi, shape)
        )
        self._scatter_scale = np.sqrt(1 / (k_factor + 1))
        self._scatter = self._complex_normal(shape)

    def _complex_normal(self, shape):
        return (
            self._rng.normal(0.0, np.sqrt(0.5), shape)
            + 1j * self._rng.normal(0.0, np.sqrt(0.5), shape)
        )

    def step(self, elapsed_since_last_s):
        """Advance the process and return the current complex gains."""
        correlation = np.exp(-max(elapsed_since_last_s, 0.0) / self._coherence_time_s)
        self._scatter = (
            correlation * self._scatter
            + np.sqrt(1 - correlation**2) * self._complex_normal(self._scatter.shape)
        )
        return self._los + self._scatter_scale * self._scatter


def _format_pu_timestamp(timestamp: datetime, whole_seconds: bool) -> str:
    # primary-user.py uses time.strftime("%Y-%m-%dT%H:%M:%S%z", time.gmtime()).
    if whole_seconds:
        return timestamp.strftime("%Y-%m-%dT%H:%M:%S+0000")
    return timestamp.isoformat(timespec="milliseconds")


def _make_pu_schedules(
    duration_s: float,
    config: SimulationConfig,
    start_time: datetime,
    rng: np.random.Generator,
) -> list[dict]:
    """Create logged PU events and the true on-air occupancy behind them.

    As in primary-user.py, an event is logged first and the transmission
    starts only after the SDR is reconfigured. The next event is logged when
    the transmission ends. While the SDR is being reconfigured the PU is
    silent.
    """
    schedules = []
    for pu_id in config.pu_ids:
        events = []
        segment_starts_s = []
        segment_states = []
        idle = np.zeros(config.channel_count, dtype=bool)
        elapsed_s = 0.0
        while elapsed_s < duration_s:
            event_duration_s = rng.uniform(
                config.minimum_event_duration_s,
                config.maximum_event_duration_s,
            )
            active_count = int(
                rng.integers(
                    0,
                    min(config.maximum_channels_per_pu, config.channel_count) + 1,
                )
            )
            active_channels = sorted(
                int(channel)
                for channel in rng.choice(
                    config.channel_count, active_count, replace=False
                )
            )
            occupancy = np.zeros(config.channel_count, dtype=bool)
            occupancy[active_channels] = True
            start_latency_s = (
                max(
                    0.0,
                    rng.normal(
                        config.pu_tx_start_latency_s,
                        config.pu_tx_start_latency_std_s,
                    ),
                )
                if active_channels
                else 0.0
            )
            events.append(
                {
                    "timestamp": _format_pu_timestamp(
                        start_time + timedelta(seconds=elapsed_s),
                        config.pu_log_whole_seconds,
                    ),
                    "channel_occupation": occupancy.tolist(),
                    "channel_indices": active_channels,
                    "duration_s": float(event_duration_s),
                }
            )
            segment_starts_s.extend([elapsed_s, elapsed_s + start_latency_s])
            segment_states.extend([idle, occupancy])
            elapsed_s += start_latency_s + event_duration_s
        schedules.append(
            {
                "pu_id": pu_id,
                "events": events,
                "segment_starts_s": segment_starts_s,
                "segment_states": segment_states,
            }
        )
    return schedules


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            )


def _pu_states_at(schedules: list[dict], elapsed_s: float) -> list[np.ndarray]:
    """Return each PU's true on-air channel occupancy at a capture time."""
    states = []
    for schedule in schedules:
        index = max(bisect_right(schedule["segment_starts_s"], elapsed_s) - 1, 0)
        states.append(schedule["segment_states"][index])
    return states


def _su_capture_times(
    duration_s: float,
    frame_rate_hz: float,
    jitter_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return jittered capture times, in seconds, for one SU stream."""
    nominal_interval_s = 1 / frame_rate_hz
    expected_count = int(duration_s * frame_rate_hz * 1.2) + 2
    intervals = np.maximum(
        rng.normal(nominal_interval_s, jitter_s, expected_count),
        0.1 * nominal_interval_s,
    )
    capture_times = np.concatenate(([0.0], np.cumsum(intervals)))
    return capture_times[capture_times < duration_s]


def _make_received_frame(
    elapsed_s: float,
    su_index: int,
    pu_states: list[np.ndarray],
    link_gains: np.ndarray,
    phases: np.ndarray,
    oscillator_errors_hz: np.ndarray,
    config: SimulationConfig,
    rng: np.random.Generator,
    channel_gains: np.ndarray | None = None,
) -> tuple[np.ndarray, list[bool], list[bool], list[float | None]]:
    """Synthesize one SU frame.

    ``oscillator_errors_hz`` holds each PU's frequency error relative to this
    SU. ``channel_gains`` optionally holds per-PU, per-channel fading gains.
    """
    sample_index = np.arange(config.frame_size, dtype=np.float64)
    sample_time = sample_index / config.sample_rate_hz
    channel_offsets = np.asarray(config.channel_offsets_hz)
    rx = (
        rng.normal(0.0, config.noise_rms_counts / np.sqrt(2), config.frame_size)
        + 1j
        * rng.normal(0.0, config.noise_rms_counts / np.sqrt(2), config.frame_size)
        + config.rx_dc_offset_counts
    )
    global_occupancy = np.zeros(config.channel_count, dtype=bool)
    rx_calibration_gain = 10 ** (config.rx_calibration_gain_db / 20)

    for pu_index, state in enumerate(pu_states):
        active_channels = np.flatnonzero(state)
        if active_channels.size == 0:
            continue
        global_occupancy |= state
        tx_gain = 10 ** (config.tx_hardware_gain_db[pu_index] / 20)
        pu_gain = link_gains[su_index, pu_index] * tx_gain * rx_calibration_gain
        pu_frequencies_hz = channel_offsets + oscillator_errors_hz[pu_index]
        base_phase = np.remainder(elapsed_s * pu_frequencies_hz, 1.0) * (
            2 * np.pi
        )
        channel_phase = (
            2
            * np.pi
            * pu_frequencies_hz[active_channels, None]
            * sample_time[None, :]
            + base_phase[active_channels, None]
            + phases[pu_index, active_channels, None]
        )
        tone_gains = (
            np.ones(active_channels.size)
            if channel_gains is None
            else channel_gains[pu_index, active_channels]
        )
        tone_sum = (tone_gains[:, None] * np.exp(1j * channel_phase)).sum(axis=0)
        tx_waveform = (
            config.tx_peak_amplitude * tone_sum / active_channels.size
        )
        rx += pu_gain * tx_waveform

    iq = np.column_stack((rx.real, rx.imag))
    iq = np.clip(
        np.rint(iq),
        -config.adc_full_scale_counts - 1,
        config.adc_full_scale_counts,
    ).astype(np.int16)
    local_occupancy, snr_db = _detect_channels(iq, config)
    return iq, global_occupancy.tolist(), local_occupancy, snr_db


def _detect_channels(
    iq: np.ndarray, config: SimulationConfig
) -> tuple[list[bool], list[float | None]]:
    samples = iq[:, 0].astype(np.float64) + 1j * iq[:, 1].astype(np.float64)
    window = signal.windows.hann(config.frame_size, sym=True)
    spectrum = np.fft.fftshift(np.fft.fft(samples * window))
    power = np.abs(spectrum) ** 2
    frequency_hz = np.fft.fftshift(
        np.fft.fftfreq(config.frame_size, d=1 / config.sample_rate_hz)
    )
    channel_power = []
    for center_hz in config.channel_offsets_hz:
        in_channel = (
            (frequency_hz >= center_hz - config.channel_bandwidth_hz / 2)
            & (frequency_hz < center_hz + config.channel_bandwidth_hz / 2)
        )
        if not np.any(in_channel):
            raise ValueError(
                f"No FFT bins found in channel centered at {center_hz:g} Hz"
            )
        channel_power.append(float(np.max(power[in_channel])))

    channel_power_array = np.asarray(channel_power)
    channel_power_db_array = 10 * np.log10(
        np.maximum(channel_power_array, 1e-12)
    )
    available_power = channel_power_array[
        channel_power_db_array <= config.detection_threshold_db
    ]
    noise_power = float(
        np.mean(available_power)
        if available_power.size
        else np.percentile(channel_power_array, 25)
    )
    detected = channel_power_db_array > config.detection_threshold_db
    snr_db = []
    for channel_signal_power, is_detected in zip(channel_power_array, detected):
        if not is_detected:
            snr_db.append(None)
            continue
        signal_power = max(channel_signal_power - noise_power, 0.0)
        snr_db.append(
            float(10 * np.log10(signal_power / noise_power))
            if signal_power > 0 and noise_power > 0
            else None
        )
    return detected.tolist(), snr_db


def run_simulation(
    output_dir: str | Path,
    duration_s: float = 60.0,
    seed: int = 0,
    config: SimulationConfig = DEFAULT_CONFIG,
) -> int:
    """Generate PU event logs and SU IQ-frame JSONL datasets.

    Returns the number of frames written by the first SU.
    """
    _validate_config(config)
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Duration must be a positive finite number")

    rng = np.random.default_rng(seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    start_time = datetime.now(timezone.utc)
    schedules = _make_pu_schedules(duration_s, config, start_time, rng)
    for schedule in schedules:
        _write_jsonl(output_path / f"{schedule['pu_id']}.jsonl", schedule["events"])

    link_gains, distances = calculate_link_gains(config, rng)
    phases = rng.uniform(
        0.0, 2 * np.pi, (len(config.pu_ids), config.channel_count)
    )
    pu_frequency_errors_hz = rng.normal(
        0.0, config.pu_oscillator_error_std_hz, len(config.pu_ids)
    )
    su_frequency_errors_hz = rng.normal(
        0.0, config.su_oscillator_error_std_hz, len(config.su_ids)
    )
    frame_counts = []
    for su_index, su_id in enumerate(config.su_ids):
        capture_times_s = _su_capture_times(
            duration_s,
            config.su_frame_rates_hz[su_index],
            config.frame_interval_jitter_s,
            rng,
        )
        if capture_times_s.size < 1:
            raise ValueError("Duration must include at least one SU frame")
        fading = (
            RicianFading(
                (len(config.pu_ids), config.channel_count),
                config.fading_k_factor_db,
                config.fading_coherence_time_s,
                rng,
            )
            if config.fading_k_factor_db is not None
            else None
        )
        oscillator_errors_hz = pu_frequency_errors_hz - su_frequency_errors_hz[su_index]
        progress_step = max(1, capture_times_s.size // 10)
        output_file = output_path / f"{su_id}.jsonl"
        previous_capture_s = 0.0
        with output_file.open("w", encoding="utf-8") as frame_file:
            for frame_id, capture_s in enumerate(capture_times_s):
                states = _pu_states_at(schedules, capture_s)
                channel_gains = (
                    fading.step(capture_s - previous_capture_s)
                    if fading is not None
                    else None
                )
                previous_capture_s = capture_s
                iq, true_channels, local_channels, snr_db = _make_received_frame(
                    capture_s,
                    su_index,
                    states,
                    link_gains,
                    phases,
                    oscillator_errors_hz,
                    config,
                    rng,
                    channel_gains=channel_gains,
                )
                timestamp = start_time + timedelta(
                    seconds=capture_s + config.su_timestamp_lag_s
                )
                record = {
                    "timestamp": timestamp.isoformat(timespec="microseconds"),
                    "frame_id": frame_id,
                    "iq": iq.tolist(),
                    # Hardware writers store the local detector in both fields.
                    "channels": local_channels,
                    "local_channels": local_channels,
                    "snr_db": snr_db,
                    # Simulation-only physical occupancy at capture time; the
                    # training loaders ignore it and label frames from PU logs.
                    "true_channels": true_channels,
                }
                frame_file.write(
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                )
                frame_count = frame_id + 1
                if frame_count % progress_step == 0 or frame_count == capture_times_s.size:
                    print(
                        f"{su_id}: wrote {frame_count:,}/{capture_times_s.size:,} frames"
                    )
        frame_counts.append(int(capture_times_s.size))

        print(
            f"{su_id} link distances (m): "
            + ", ".join(f"{distance:.2f}" for distance in distances[su_index])
        )
    print(
        "Generated "
        + ", ".join(
            f"{count:,} {su_id} frames"
            for su_id, count in zip(config.su_ids, frame_counts)
        )
        + f" and {len(schedules)} PU logs."
    )
    return frame_counts[0]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate hardware-shaped three-PU/three-SU IQ datasets."
    )
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--out", default="./sim_data/JSON")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_simulation(args.out, args.duration_seconds, args.seed)
