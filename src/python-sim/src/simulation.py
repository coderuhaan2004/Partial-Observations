"""Procedural IQ and hardware-format dataset generation."""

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
        not math.isfinite(config.frame_rate_hz)
        or config.frame_rate_hz <= 0
        or config.channel_count <= 0
        or config.channel_spacing_hz <= 0
        or config.channel_bandwidth_hz <= 0
        or config.channel_bandwidth_hz > config.channel_spacing_hz
    ):
        raise ValueError("Frame rate and a valid positive channel plan are required")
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
    if config.shadow_sigma_db < 0 or config.oscillator_error_std_hz < 0:
        raise ValueError(
            "Shadowing and oscillator frequency deviations cannot be negative"
        )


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
    power_gain = (
        config.path_loss_beta
        * (config.reference_distance_m / distances) ** config.path_loss_exponent
        * 10 ** (-shadow_db / 10)
    )
    phase = rng.uniform(0.0, 2 * np.pi, distances.shape)
    return np.sqrt(power_gain) * np.exp(1j * phase), distances


def _make_pu_schedules(
    duration_s: float,
    config: SimulationConfig,
    start_time: datetime,
    rng: np.random.Generator,
) -> list[dict]:
    schedules = []
    for pu_id in config.pu_ids:
        events = []
        starts_s = []
        elapsed_s = 0.0
        while elapsed_s < duration_s:
            event_duration_s = min(
                rng.uniform(
                    config.minimum_event_duration_s,
                    config.maximum_event_duration_s,
                ),
                duration_s - elapsed_s,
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
            occupancy = [
                channel in active_channels for channel in range(config.channel_count)
            ]
            event_time = start_time + timedelta(seconds=elapsed_s)
            events.append(
                {
                    "timestamp": event_time.isoformat(timespec="milliseconds"),
                    "channel_occupation": occupancy,
                    "channel_indices": active_channels,
                    "duration_s": float(event_duration_s),
                }
            )
            starts_s.append(elapsed_s)
            elapsed_s += event_duration_s
        schedules.append(
            {"pu_id": pu_id, "events": events, "starts_s": np.asarray(starts_s)}
        )
    return schedules


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            )


def _current_pu_states(
    schedules: list[dict], event_indices: list[int], elapsed_s: float
) -> list[np.ndarray]:
    states = []
    for schedule_index, schedule in enumerate(schedules):
        starts_s = schedule["starts_s"]
        while (
            event_indices[schedule_index] + 1 < len(starts_s)
            and starts_s[event_indices[schedule_index] + 1] <= elapsed_s
        ):
            event_indices[schedule_index] += 1
        event = schedule["events"][event_indices[schedule_index]]
        states.append(np.asarray(event["channel_occupation"], dtype=bool))
    return states


def _make_received_frame(
    elapsed_s: float,
    su_index: int,
    pu_states: list[np.ndarray],
    link_gains: np.ndarray,
    phases: np.ndarray,
    oscillator_errors_hz: np.ndarray,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[bool], list[bool], list[float | None]]:
    sample_index = np.arange(config.frame_size, dtype=np.float64)
    sample_time = sample_index / config.sample_rate_hz
    channel_offsets = np.asarray(config.channel_offsets_hz)
    rx = (
        rng.normal(0.0, config.noise_rms_counts / np.sqrt(2), config.frame_size)
        + 1j
        * rng.normal(0.0, config.noise_rms_counts / np.sqrt(2), config.frame_size)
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
        tone_sum = np.exp(1j * channel_phase).sum(axis=0)
        tx_waveform = (
            config.tx_peak_amplitude * tone_sum / active_channels.size
        )
        rx += pu_gain * tx_waveform

    iq = np.column_stack((rx.real, rx.imag))
    iq = np.clip(np.rint(iq), -32768, 32767).astype(np.int16)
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
    """Generate PU event logs and SU IQ-frame JSONL datasets."""
    _validate_config(config)
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Duration must be a positive finite number")
    frame_count = int(duration_s * config.frame_rate_hz)
    if frame_count < 1:
        raise ValueError("Duration must include at least one SU frame")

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
    oscillator_errors_hz = rng.normal(
        0.0, config.oscillator_error_std_hz, len(config.pu_ids)
    )
    progress_step = max(1, frame_count // 10)
    for su_index, su_id in enumerate(config.su_ids):
        event_indices = [0] * len(schedules)
        output_file = output_path / f"{su_id}.jsonl"
        with output_file.open("w", encoding="utf-8") as frame_file:
            for frame_id in range(frame_count):
                elapsed_s = frame_id / config.frame_rate_hz
                states = _current_pu_states(schedules, event_indices, elapsed_s)
                iq, channels, local_channels, snr_db = _make_received_frame(
                    elapsed_s,
                    su_index,
                    states,
                    link_gains,
                    phases,
                    oscillator_errors_hz,
                    config,
                    rng,
                )
                timestamp = start_time + timedelta(seconds=elapsed_s)
                record = {
                    "timestamp": timestamp.isoformat(timespec="milliseconds"),
                    "frame_id": frame_id,
                    "iq": iq.tolist(),
                    "channels": channels,
                    "local_channels": local_channels,
                    "snr_db": snr_db,
                }
                frame_file.write(
                    json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                )
                if (frame_id + 1) % progress_step == 0 or frame_id + 1 == frame_count:
                    print(
                        f"{su_id}: wrote {frame_id + 1:,}/{frame_count:,} frames"
                    )

        print(
            f"{su_id} link distances (m): "
            + ", ".join(f"{distance:.2f}" for distance in distances[su_index])
        )
    print(f"Generated {frame_count:,} frames per SU and {len(schedules)} PU logs.")
    return frame_count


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
