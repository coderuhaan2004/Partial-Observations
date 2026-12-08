"""Measure RF and timing statistics used to calibrate the Python simulation.

The same statistics are computed for hardware and simulated datasets, so the
two can be compared directly:

    PYTHONPATH=src python -m dataset_analysis.rf_calibration \
        --data-dir path/to/experiment --output calibration.json

Spectral statistics use a Hann-windowed FFT of each frame, as the SU detector
does, and skip frames close to PU events so that labels are reliable.
Switching latency compares the logged PU event time with the first or last
frame in which the SU detector sees that channel.
"""

import argparse
import bisect
import json
from pathlib import Path

import numpy as np

from dataset_analysis.analysis import _load_pu_events, _parse_timestamp, _resolve_triplet


PERCENTILES = (5, 25, 50, 75, 95)


def _percentiles(values):
    if not values:
        return None
    return dict(
        zip(
            (f"p{percentile}" for percentile in PERCENTILES),
            np.percentile(values, PERCENTILES).round(3).tolist(),
        )
    )


def _su_paths(data_dir):
    paths = []
    for index in range(1, 4):
        matches = sorted(data_dir.glob(f"su-{index:03d}*.jsonl"))
        if len(matches) > 1:
            raise ValueError(f"Multiple su-{index:03d} streams in {data_dir}")
        paths.extend(matches)
    if not paths:
        raise FileNotFoundError(f"No su-00N*.jsonl streams in {data_dir}")
    return paths


class _PuTimeline:
    """Look up each PU's logged channel set at a time."""

    def __init__(self, events_by_pu):
        self.events_by_pu = events_by_pu
        self.times = [
            [event["timestamp"].timestamp() for event in events]
            for events in events_by_pu
        ]

    def states_at(self, time_s):
        states = []
        for times, events in zip(self.times, self.events_by_pu):
            index = bisect.bisect_right(times, time_s) - 1
            states.append(None if index < 0 else np.asarray(events[index]["state"]))
        return states

    def seconds_since_last_event(self, time_s):
        ages = []
        for times in self.times:
            index = bisect.bisect_right(times, time_s) - 1
            ages.append(time_s - times[index] if index >= 0 else -np.inf)
        return min(ages)

    def channel_switches(self):
        """Yield (time, channel, turned_on) for channels no other PU holds."""
        for pu_index, events in enumerate(self.events_by_pu):
            previous = np.zeros(len(events[0]["state"]), dtype=bool)
            for event in events:
                state = np.asarray(event["state"], dtype=bool)
                time_s = event["timestamp"].timestamp()
                others = [
                    other
                    for other_index, other in enumerate(self.states_at(time_s))
                    if other_index != pu_index and other is not None
                ]
                held_elsewhere = (
                    np.any(others, axis=0) if others else np.zeros_like(state)
                )
                for channel in np.flatnonzero(state & ~previous & ~held_elsewhere):
                    yield time_s, int(channel), True
                for channel in np.flatnonzero(previous & ~state & ~held_elsewhere):
                    yield time_s, int(channel), False
                previous = state


def _channel_masks(frame_size, sample_rate_hz, channel_count):
    frequencies = np.fft.fftshift(np.fft.fftfreq(frame_size, 1 / sample_rate_hz))
    centers = (np.arange(channel_count) - (channel_count - 1) / 2) * (
        sample_rate_hz / channel_count
    )
    half_width = sample_rate_hz / channel_count / 2
    masks = [
        (frequencies >= center - half_width) & (frequencies < center + half_width)
        for center in centers
    ]
    return frequencies, centers, masks


def _switch_latencies(times, detections, timeline, window_s=(-3.0, 5.0)):
    """Return detector turn-on and turn-off latencies relative to PU logs."""
    turn_on = []
    turn_off = []
    for event_time, channel, turned_on in timeline.channel_switches():
        start = bisect.bisect_left(times, event_time + window_s[0])
        end = bisect.bisect_right(times, event_time + window_s[1])
        if start >= end or times[start] > event_time - 1 or times[end - 1] < event_time + 1:
            continue
        window_times = np.asarray(times[start:end])
        detected = detections[start:end, channel]
        before = window_times < event_time
        if turned_on:
            if detected[before].any():
                continue
            hits = np.flatnonzero(detected & ~before)
            if hits.size:
                turn_on.append(window_times[hits[0]] - event_time)
        else:
            hits = np.flatnonzero(detected)
            if hits.size:
                turn_off.append(window_times[hits[-1]] - event_time)
    return turn_on, turn_off


def measure_su_stream(
    path,
    timeline,
    sample_rate_hz=10e6,
    channel_count=10,
    threshold_db=70.0,
    stride=25,
    max_frames=None,
    guard_s=3.0,
):
    """Compute calibration statistics for one SU stream."""
    times = []
    detections = []
    idle_peaks, occupied_peaks, snr = [], [], []
    idle_rms, dc_excess, noise_floors = [], [], []
    tone_offsets = {}
    masks = None
    with Path(path).open("rb") as file:
        for frame_number, line in enumerate(file):
            if max_frames is not None and frame_number >= max_frames:
                break
            frame = json.loads(line)
            time_s = _parse_timestamp(frame["timestamp"], path).timestamp()
            iq = np.asarray(frame["iq"], dtype=np.float64)
            samples = iq[:, 0] + 1j * iq[:, 1]
            if masks is None:
                frequencies, centers, masks = _channel_masks(
                    samples.size, sample_rate_hz, channel_count
                )
                window = np.hanning(samples.size)
                dc_bins = np.abs(frequencies) < 2 * sample_rate_hz / samples.size
            power_db = 10 * np.log10(
                np.abs(np.fft.fftshift(np.fft.fft(samples * window))) ** 2 + 1e-12
            )
            channel_peaks = np.array([power_db[mask].max() for mask in masks])
            times.append(time_s)
            detections.append(channel_peaks > threshold_db)

            if frame_number % stride:
                continue
            states = timeline.states_at(time_s)
            if any(state is None for state in states):
                continue
            if timeline.seconds_since_last_event(time_s) < guard_s:
                continue
            occupied = np.any(states, axis=0)
            floor_db = float(np.median(power_db))
            noise_floors.append(floor_db)
            if not occupied.any():
                idle_rms.append(float(np.sqrt(np.mean(np.abs(samples) ** 2))))
                dc_excess.append(float(power_db[dc_bins].max() - floor_db))
            for channel in range(channel_count):
                if not occupied[channel]:
                    idle_peaks.append(float(channel_peaks[channel]))
                    continue
                occupied_peaks.append(float(channel_peaks[channel]))
                snr.append(float(channel_peaks[channel] - floor_db))
                owners = [
                    pu_index
                    for pu_index, state in enumerate(states)
                    if state[channel]
                ]
                if len(owners) == 1 and channel_peaks[channel] > threshold_db:
                    peak_bin = np.argmax(np.where(masks[channel], power_db, -np.inf))
                    tone_offsets.setdefault(owners[0] + 1, []).append(
                        float(frequencies[peak_bin] - centers[channel])
                    )

    if not times:
        raise ValueError(f"SU stream is empty: {path}")
    intervals = np.diff(times)
    turn_on, turn_off = _switch_latencies(times, np.asarray(detections), timeline)
    return {
        "file": str(path),
        "frames_read": len(times),
        "frame_interval_s": {
            "mean": float(intervals.mean()) if intervals.size else None,
            "std": float(intervals.std()) if intervals.size else None,
            **(_percentiles(intervals.tolist()) or {}),
        },
        "noise_floor_bin_db_median": (
            float(np.median(noise_floors)) if noise_floors else None
        ),
        "idle_iq_rms_counts_median": float(np.median(idle_rms)) if idle_rms else None,
        "dc_excess_over_floor_db_median": (
            float(np.median(dc_excess)) if dc_excess else None
        ),
        "idle_channel_peak_db": _percentiles(idle_peaks),
        "occupied_channel_peak_db": _percentiles(occupied_peaks),
        "occupied_peak_over_floor_db": _percentiles(snr),
        "tone_offset_hz_by_pu": {
            f"pu-{pu:03d}": _percentiles(values)
            for pu, values in sorted(tone_offsets.items())
        },
        "turn_on_latency_s": _percentiles(turn_on),
        "turn_on_switches": len(turn_on),
        "turn_off_latency_s": _percentiles(turn_off),
        "turn_off_switches": len(turn_off),
    }


def measure_dataset(data_dir, **kwargs):
    data_dir = Path(data_dir)
    _, events_by_pu = _load_pu_events(_resolve_triplet(data_dir, "pu"))
    timeline = _PuTimeline(events_by_pu)
    return {
        "data_dir": str(data_dir),
        "settings": kwargs,
        "definitions": {
            "turn_on_latency_s": (
                "First detector hit after a logged PU turn-on minus the logged "
                "time; includes PU log truncation, SDR start-up, and SU "
                "timestamp lag."
            ),
            "turn_off_latency_s": (
                "Last detector hit around a logged PU turn-off minus the logged "
                "time."
            ),
            "spectral statistics": (
                "Hann-windowed FFT of every stride-th frame at least guard_s "
                "after the latest PU event."
            ),
        },
        "secondary_users": [
            measure_su_stream(path, timeline, **kwargs)
            for path in _su_paths(data_dir)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    parser.add_argument("--max-frames", type=int, default=40000)
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--threshold-db", type=float, default=70.0)
    parser.add_argument("--guard-s", type=float, default=3.0)
    args = parser.parse_args()
    report = measure_dataset(
        args.data_dir,
        threshold_db=args.threshold_db,
        stride=args.stride,
        max_frames=args.max_frames,
        guard_s=args.guard_s,
    )
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
