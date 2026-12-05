"""Summarize SU frame streams and PU event logs without loading IQ data at once."""

import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path


SNR_MIN_DB = -100
SNR_MAX_DB = 100
SNR_BIN_WIDTH_DB = 2


def _resolve_triplet(data_dir, prefix):
    paths = []
    for index in range(1, 4):
        matches = sorted(
            path
            for suffix in ("jsonl", "json")
            for path in data_dir.glob(f"{prefix}-{index:03d}*.{suffix}")
            if path.is_file()
        )
        if not matches:
            raise FileNotFoundError(
                f"No {prefix}-{index:03d} dataset found in {data_dir}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Found multiple {prefix}-{index:03d} datasets in {data_dir}: "
                f"{', '.join(path.name for path in matches)}"
            )
        paths.append(matches[0])
    return paths


def _iter_records(path):
    """Yield JSONL records incrementally, or records from a JSON array."""
    with path.open(encoding="utf-8") as file:
        if path.suffix.lower() == ".json":
            payload = json.load(file)
            if isinstance(payload, dict):
                yield payload
            elif isinstance(payload, list):
                yield from payload
            else:
                raise ValueError(f"Expected a JSON object or array in {path}")
            return

        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {error}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object in {path} at line {line_number}"
                )
            yield record


def _parse_timestamp(value, path):
    if not isinstance(value, str):
        raise ValueError(f"Missing string timestamp in {path}")
    try:
        parsed = datetime.fromisoformat(
            value.replace("Z", "+00:00").replace("+0000", "+00:00")
        )
    except ValueError as error:
        raise ValueError(f"Invalid timestamp {value!r} in {path}") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _channel_vector(value, field, path, expected_count=None):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field} in {path} must be a non-empty channel array")
    if expected_count is not None and len(value) != expected_count:
        raise ValueError(
            f"{field} in {path} has {len(value)} channels; "
            f"expected {expected_count}"
        )
    if any(item not in (True, False, 0, 1) for item in value):
        raise ValueError(f"{field} in {path} must contain boolean values")
    return [bool(item) for item in value]


class _RunningStats:
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf

    def add(self, value):
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def result(self):
        if not self.count:
            return None, None, None, None
        standard_deviation = math.sqrt(self.m2 / self.count)
        return self.mean, standard_deviation, self.minimum, self.maximum


def _load_pu_events(paths):
    events_by_pu = []
    channel_count = None
    for path in paths:
        events = []
        for record in _iter_records(path):
            if not isinstance(record, dict):
                raise ValueError(f"Expected event objects in {path}")
            state = _channel_vector(
                record.get("channel_occupation"),
                "channel_occupation",
                path,
                channel_count,
            )
            if channel_count is None:
                channel_count = len(state)
            try:
                duration_s = float(record["duration_s"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid or missing duration_s in {path}"
                ) from error
            if not math.isfinite(duration_s) or duration_s < 0:
                raise ValueError(f"duration_s must be finite and non-negative in {path}")
            timestamp = _parse_timestamp(record.get("timestamp"), path)
            if events and timestamp < events[-1]["timestamp"]:
                raise ValueError(f"PU event timestamps are not ordered in {path}")
            events.append(
                {
                    "timestamp": timestamp,
                    "end": timestamp + timedelta(seconds=duration_s),
                    "duration_s": duration_s,
                    "state": state,
                }
            )
        if not events:
            raise ValueError(f"PU event log is empty: {path}")
        events_by_pu.append(events)
    return channel_count, events_by_pu


def _merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        elif end > merged[-1][1]:
            merged[-1][1] = end
    return merged


def _interval_duration(intervals):
    return sum((end - start).total_seconds() for start, end in intervals)


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_percent(value):
    return "n/a" if value is None else f"{100 * value:.2f}%"


def _build_summary(data_dir):
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")
    su_paths = _resolve_triplet(data_dir, "su")
    pu_paths = _resolve_triplet(data_dir, "pu")
    channel_count, events_by_pu = _load_pu_events(pu_paths)
    if channel_count is None:
        raise ValueError("PU event logs do not define a channel count")
    pu_ids = [path.stem.split(".")[0] for path in pu_paths]
    su_ids = [path.stem.split(".")[0] for path in su_paths]

    pu_rows = []
    all_event_starts = []
    all_event_ends = []
    coverage_intervals = []
    intervals_by_channel = [[] for _ in range(channel_count)]
    for pu_id, path, events in zip(pu_ids, pu_paths, events_by_pu):
        duration_total = sum(event["duration_s"] for event in events)
        channel_seconds = [
            sum(
                event["duration_s"]
                for event in events
                if event["state"][channel]
            )
            for channel in range(channel_count)
        ]
        for event in events:
            all_event_starts.append(event["timestamp"])
            all_event_ends.append(event["end"])
            if event["duration_s"]:
                coverage_intervals.append((event["timestamp"], event["end"]))
            for channel, occupied in enumerate(event["state"]):
                if occupied and event["duration_s"]:
                    intervals_by_channel[channel].append(
                        (event["timestamp"], event["end"])
                    )
        active_events = sum(any(event["state"]) for event in events)
        row = {
            "pu_id": pu_id,
            "file": path.name,
            "event_count": len(events),
            "active_event_count": active_events,
            "idle_event_count": len(events) - active_events,
            "active_event_fraction": active_events / len(events),
            "logged_duration_s": duration_total,
            "mean_event_duration_s": duration_total / len(events),
        }
        for channel, seconds in enumerate(channel_seconds, start=1):
            row[f"channel_{channel}_occupancy_s"] = seconds
            row[f"channel_{channel}_occupancy_fraction"] = (
                seconds / duration_total if duration_total else None
            )
        pu_rows.append(row)

    coverage_start = min(all_event_starts)
    coverage_end = max(all_event_ends)
    coverage_duration = _interval_duration(_merge_intervals(coverage_intervals))
    global_channel_seconds = [
        _interval_duration(_merge_intervals(intervals))
        for intervals in intervals_by_channel
    ]

    su_rows = []
    snr_histograms = []
    snr_edges = list(
        range(SNR_MIN_DB, SNR_MAX_DB + SNR_BIN_WIDTH_DB, SNR_BIN_WIDTH_DB)
    )
    for su_id, path in zip(su_ids, su_paths):
        frame_count = 0
        first_timestamp = None
        last_timestamp = None
        previous_timestamp = None
        interval_sum = 0.0
        interval_count = 0
        snr_stats = _RunningStats()
        histogram = [0] * (len(snr_edges) - 1)
        snr_underflow = 0
        snr_overflow = 0

        for frame in _iter_records(path):
            if not isinstance(frame, dict):
                raise ValueError(f"Expected frame objects in {path}")
            timestamp = _parse_timestamp(frame.get("timestamp"), path)
            frame_count += 1
            if first_timestamp is None:
                first_timestamp = timestamp
            last_timestamp = timestamp
            if previous_timestamp is not None:
                gap = (timestamp - previous_timestamp).total_seconds()
                if gap < 0:
                    raise ValueError(f"Timestamps are not ordered in {path}")
                interval_sum += gap
                interval_count += 1
            previous_timestamp = timestamp

            snr_values = frame.get("snr_db")
            if snr_values is not None:
                snr_values = snr_values if isinstance(snr_values, list) else []
                if len(snr_values) != channel_count:
                    raise ValueError(
                        f"snr_db in {path} has {len(snr_values)} channels; "
                        f"expected {channel_count}"
                    )
                for value in snr_values:
                    if value is None:
                        continue
                    try:
                        snr = float(value)
                    except (TypeError, ValueError) as error:
                        raise ValueError(f"Invalid SNR value in {path}") from error
                    if not math.isfinite(snr):
                        continue
                    snr_stats.add(snr)
                    if snr < SNR_MIN_DB:
                        snr_underflow += 1
                    elif snr >= SNR_MAX_DB:
                        snr_overflow += 1
                    else:
                        bin_index = int((snr - SNR_MIN_DB) // SNR_BIN_WIDTH_DB)
                        histogram[bin_index] += 1

        if not frame_count or first_timestamp is None or last_timestamp is None:
            raise ValueError(f"SU frame stream is empty: {path}")
        elapsed = (last_timestamp - first_timestamp).total_seconds()
        mean_interval = interval_sum / interval_count if interval_count else None
        snr_mean, snr_std, snr_minimum, snr_maximum = snr_stats.result()
        su_rows.append(
            {
                "su_id": su_id,
                "file": path.name,
                "frame_count": frame_count,
                "start_timestamp": first_timestamp.isoformat(),
                "end_timestamp": last_timestamp.isoformat(),
                "duration_s": elapsed,
                "mean_frame_interval_s": mean_interval,
                "mean_frame_rate_hz": (
                    1 / mean_interval if mean_interval else None
                ),
                "snr_value_count": snr_stats.count,
                "snr_mean_db": snr_mean,
                "snr_std_db": snr_std,
                "snr_min_db": snr_minimum,
                "snr_max_db": snr_maximum,
                "snr_below_plot_range": snr_underflow,
                "snr_above_plot_range": snr_overflow,
            }
        )
        snr_histograms.append(histogram)

    channel_rows = []
    for channel in range(channel_count):
        row = {
            "channel": channel + 1,
            "global_occupancy_seconds": global_channel_seconds[channel],
            "global_occupancy_fraction": (
                global_channel_seconds[channel] / coverage_duration
                if coverage_duration
                else None
            ),
        }
        for pu_index, pu_id in enumerate(pu_ids):
            row[f"{pu_id}_occupancy_fraction"] = pu_rows[pu_index][
                f"channel_{channel + 1}_occupancy_fraction"
            ]
        channel_rows.append(row)

    return {
        "data_dir": data_dir,
        "channel_count": channel_count,
        "su_ids": su_ids,
        "pu_ids": pu_ids,
        "coverage_start": coverage_start,
        "coverage_end": coverage_end,
        "coverage_duration_s": coverage_duration,
        "su_rows": su_rows,
        "pu_rows": pu_rows,
        "channel_rows": channel_rows,
        "snr_histograms": snr_histograms,
        "snr_bin_centers": [
            lower + SNR_BIN_WIDTH_DB / 2
            for lower in snr_edges[:-1]
        ],
        "global_channel_seconds": global_channel_seconds,
    }


def summarize_dataset(data_dir):
    """Return summary tables and metadata for a three-SU/three-PU dataset."""
    return _build_summary(data_dir)


def _write_text_report(summary, path):
    lines = [
        "Dataset summary",
        f"Dataset directory: {summary['data_dir']}",
        f"Secondary users: {', '.join(summary['su_ids'])}",
        f"Primary users: {', '.join(summary['pu_ids'])}",
        f"Channels: {summary['channel_count']}",
        f"PU log coverage: {summary['coverage_start'].isoformat()} to "
        f"{summary['coverage_end'].isoformat()} "
        f"({summary['coverage_duration_s']:.2f} seconds)",
        "",
        "Secondary-user streams:",
    ]
    for row in summary["su_rows"]:
        rate = row["mean_frame_rate_hz"]
        rate_text = "n/a" if rate is None else f"{rate:.3f} frames/s"
        lines.append(
            f"- {row['su_id']}: {row['frame_count']:,} frames, "
            f"{row['duration_s']:.2f} seconds, {rate_text}; "
            f"mean finite SNR {row['snr_mean_db'] if row['snr_mean_db'] is not None else 'n/a'} dB"
        )
    lines.append("")
    lines.append("Primary-user activity:")
    for row in summary["pu_rows"]:
        lines.append(
            f"- {row['pu_id']}: {row['event_count']:,} events, "
            f"{row['active_event_count']:,} active "
            f"({_format_percent(row['active_event_fraction'])}), "
            f"{row['logged_duration_s']:.2f} logged seconds"
        )
    lines.append("")
    lines.append("Global channel occupancy (PU event intervals):")
    for row in summary["channel_rows"]:
        lines.append(
            f"- Channel {row['channel']}: "
            f"{_format_percent(row['global_occupancy_fraction'])}"
        )
    lines.extend(
        [
            "",
            "Channel occupancy fractions use the union of "
            "duration-weighted PU event intervals, so overlapping PUs are not "
            "double-counted.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _create_plots(summary, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    channel_rows = summary["channel_rows"]
    channels = [row["channel"] for row in channel_rows]
    su_ids = summary["su_ids"]
    pu_ids = summary["pu_ids"]

    figure, axis = plt.subplots(figsize=(12, 6))
    positions = list(range(len(channels)))
    axis.bar(
        positions,
        [row["global_occupancy_fraction"] or 0 for row in channel_rows],
        width=0.65,
        label="Global PU occupancy",
    )
    axis.set(
        xlabel="Channel",
        ylabel="Fraction of PU log coverage occupied",
        title="Global PU occupancy by channel",
        xticks=positions,
        xticklabels=channels,
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "channel_occupancy.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 6))
    width = 0.8 / len(pu_ids)
    for group_index, pu_id in enumerate(pu_ids):
        key = f"{pu_id}_occupancy_fraction"
        values = [row[key] or 0 for row in channel_rows]
        offset = (group_index - (len(pu_ids) - 1) / 2) * width
        axis.bar([position + offset for position in positions], values, width, label=pu_id)
    axis.set(
        xlabel="Channel",
        ylabel="Fraction of PU logged time",
        title="Per-PU channel occupancy distribution",
        xticks=positions,
        xticklabels=channels,
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "pu_channel_occupancy.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(len(su_ids), 1, figsize=(10, 3 * len(su_ids)), sharex=True)
    if len(su_ids) == 1:
        axes = [axes]
    centers = summary["snr_bin_centers"]
    for axis, su_id, histogram, row in zip(
        axes, su_ids, summary["snr_histograms"], summary["su_rows"]
    ):
        axis.bar(centers, histogram, width=SNR_BIN_WIDTH_DB, align="center")
        axis.set_ylabel("Values")
        axis.set_title(
            f"{su_id}: {row['snr_value_count']:,} finite SNR values "
            f"(range {SNR_MIN_DB} to {SNR_MAX_DB} dB)"
        )
    axes[-1].set_xlabel("SNR (dB)")
    figure.suptitle("Per-SU SNR distribution")
    figure.tight_layout()
    figure.savefig(output_dir / "snr_distribution.png", dpi=160)
    plt.close(figure)


def analyze_dataset(data_dir, output_dir):
    """Write CSV tables, a text report, and plots; return summary metadata."""
    summary = _build_summary(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "su_summary.csv", summary["su_rows"])
    _write_csv(output_dir / "pu_summary.csv", summary["pu_rows"])
    _write_csv(output_dir / "channel_summary.csv", summary["channel_rows"])
    _write_text_report(summary, output_dir / "summary.txt")
    _create_plots(summary, output_dir)
    summary["output_dir"] = output_dir
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Summarize three-SU, three-PU JSON/JSONL experiment datasets."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_dataset(args.data_dir, args.output_dir)
    print(f"Dataset summary written to {result['output_dir']}")


if __name__ == "__main__":
    main()
