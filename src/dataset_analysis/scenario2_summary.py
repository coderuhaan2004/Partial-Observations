"""Dataset summary for scenario 2 (Experiment_2): one SU moved between positions.

su-001 was recorded for about 3.5 h at each of three positions (left, center,
right) while pu-001..pu-003 ran as in Experiment_1. This script reads the SU
stream in one pass and writes CSVs, summary.txt and plots:

* SU stream statistics per position (frames, rate, logged SNR);
* PU activity and channel occupancy;
* PU visibility per position: the SU detector's detection rate on channels
  used by only one PU, its false-alarm rate on vacant channels, and the
  median PSD peak above the vacant level (on every --psd-stride-th frame).

    python src/dataset_analysis/scenario2_summary.py \
        --data-dir src/data/secondary/Real/Experiment_2 \
        --output-dir src/dataset_analysis/dataset_summary_scenario2
"""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

# Same values as training/moving_su.py (DEFAULT_MOVE_TIMES, move margin).
MOVE_TIMES = ("2026-10-18T20:40:13+00:00", "2026-10-19T00:12:13+00:00")
MOVE_MARGIN_S = 120.0
POSITIONS = ("left", "center", "right")
PU_IDS = ("pu-001", "pu-002", "pu-003")
N_CH = 10
# Frames this close to any PU switch are left out of the visibility analysis
# (PU logs are written before the transmitter actually switches).
SWITCH_GUARD_S = 2.0


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00").replace("+0000", "+00:00"))


def load_pu(path):
    text = path.read_text(encoding="utf-8")
    try:
        records = json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    times = np.array([parse_time(r["timestamp"]).timestamp() for r in records])
    states = np.array([r["channel_occupation"] for r in records], dtype=bool)
    durations = np.array([float(r.get("duration_s", 0.0)) for r in records])
    return times, states, durations


def _field(line, name, closing):
    start = line.find(name) + len(name)
    return line[start:line.find(closing, start)]


def read_su(path, psd_stride):
    """One pass over the SU JSONL: timestamps, detector decisions, SNR, PSD peaks."""
    times, detections, snr, psd_index, psd_peak = [], [], [], [], []
    with open(path, "rb") as file:
        for index, line in enumerate(file):
            times.append(parse_time(_field(line, b'"timestamp":"', b'"').decode()).timestamp())
            detections.append([v == b"true" for v in _field(line, b'"channels":[', b"]").split(b",")])
            snr.append([
                np.nan if v == b"null" else float(v)
                for v in _field(line, b'"snr_db":[', b"]").split(b",")
            ])
            if index % psd_stride == 0:
                iq = np.array(json.loads(line)["iq"], dtype=float)
                _, psd = signal.welch(
                    iq[:, 0] + 1j * iq[:, 1], fs=10e6, nperseg=640, noverlap=320,
                    nfft=640, return_onesided=False,
                )
                psd_db = 10 * np.log10(np.fft.fftshift(np.abs(psd)) + 1e-12).reshape(N_CH, 64)
                psd_index.append(index)
                # Strongest bin of each channel above the frame's median bin.
                psd_peak.append(psd_db.max(axis=1) - np.median(psd_db))
            if (index + 1) % 50000 == 0:
                print(f"[su] {index + 1:,} frames", flush=True)
    return (np.array(times), np.array(detections, dtype=bool), np.array(snr),
            np.array(psd_index), np.array(psd_peak))


def state_at(pu, times):
    pu_times, states, _ = pu
    index = np.searchsorted(pu_times, times, side="right") - 1
    occupied = states[np.clip(index, 0, None)]
    occupied[index < 0] = False
    return occupied


def seconds_to_switch(pu_list, times):
    distance = np.full(times.shape, np.inf)
    for pu_times, _, _ in pu_list:
        index = np.clip(np.searchsorted(pu_times, times), 1, len(pu_times) - 1)
        nearest = np.minimum(np.abs(times - pu_times[index - 1]), np.abs(pu_times[index] - times))
        distance = np.minimum(distance, nearest)
    return distance


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def visibility(detected, occupied, mask):
    """Per-PU detection rate on single-PU channels and PFA on vacant channels.

    detected: (frames, channels); occupied: (frames, channels, PUs).
    """
    detected, occupied = detected[mask], occupied[mask]
    result = {}
    for pu in range(len(PU_IDS)):
        only = occupied[:, :, pu] & ~np.delete(occupied, pu, axis=2).any(axis=2)
        result[PU_IDS[pu]] = (float(detected[only].mean()) if only.any() else np.nan, int(only.sum()))
    vacant = ~occupied.any(axis=2)
    result["pfa"] = (float(detected[vacant].mean()), int(vacant.sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--psd-stride", type=int, default=15)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    su_path = sorted(args.data_dir.glob("su-*.jsonl"))[0]
    pu_paths = [sorted(args.data_dir.glob(f"{pu}*.json*"))[0] for pu in PU_IDS]
    pus = [load_pu(path) for path in pu_paths]
    times, detected, snr, psd_index, psd_peak = read_su(su_path, args.psd_stride)

    # Keep frames covered by every PU log, as the training pipeline does.
    covered = (times >= max(p[0][0] for p in pus)) & (times <= min(p[0][-1] for p in pus))
    moves = np.array([parse_time(t).timestamp() for t in MOVE_TIMES])
    position = np.searchsorted(moves, times, side="right")
    near_move = (np.abs(times[:, None] - moves[None, :]) <= MOVE_MARGIN_S).any(axis=1)
    position[near_move | ~covered] = -1

    # Per frame and channel: which PU occupies it (frame, pu, channel).
    occupied = np.stack([state_at(pu, times) for pu in pus], axis=1)
    steady = seconds_to_switch(pus, times) > SWITCH_GUARD_S
    occupied_ch = occupied.transpose(0, 2, 1)  # (frame, channel, pu)

    lines = ["Scenario 2 dataset summary (Experiment_2, one moving SU)",
             f"SU file: {su_path.name}; PU files: {', '.join(p.name for p in pu_paths)}",
             f"SU frames: {len(times):,} from {iso(times[0])} to {iso(times[-1])} UTC",
             f"Frames within {MOVE_MARGIN_S:g} s of a move or outside PU coverage: "
             f"{int(np.sum(position < 0)):,}", ""]

    # SU stream per position.
    su_rows = []
    for k, name in [(k, n) for k, n in enumerate(POSITIONS)] + [(None, "all")]:
        mask = (position >= 0) if k is None else (position == k)
        t = times[mask]
        values = snr[mask][np.isfinite(snr[mask])]
        # Sum over positions for "all", so the gaps around moves do not count.
        duration = (t[-1] - t[0]) if k is not None else 3600 * sum(
            r["duration_h"] for r in su_rows)
        su_rows.append({
            "position": name, "frames": int(mask.sum()),
            "start_utc": iso(t[0]), "end_utc": iso(t[-1]),
            "duration_h": duration / 3600,
            "frame_rate_hz": len(t) / duration,
            "mean_occupied_channels": float(occupied[mask].any(axis=1).sum(axis=1).mean()),
            "snr_values": int(values.size),
            "snr_values_per_frame": values.size / len(t),
            "snr_mean_db": float(values.mean()), "snr_std_db": float(values.std()),
            "snr_min_db": float(values.min()), "snr_max_db": float(values.max()),
        })
    write_csv(out / "su_positions.csv", su_rows)
    lines.append("SU stream per position:")
    lines += [f"- {r['position']}: {r['frames']:,} frames, {r['start_utc']} to {r['end_utc']}, "
              f"{r['frame_rate_hz']:.2f} frames/s, {r['snr_values_per_frame']:.2f} SNR values/frame, "
              f"SNR {r['snr_mean_db']:.1f} +/- {r['snr_std_db']:.1f} dB" for r in su_rows]

    # PU activity (time-based, from the logs).
    pu_rows = []
    for pu_id, (pu_times, states, durations), path in zip(PU_IDS, pus, pu_paths):
        logged = durations.sum()
        per_channel = (states * durations[:, None]).sum(axis=0) / logged
        pu_rows.append({
            "pu_id": pu_id, "file": path.name, "events": len(states),
            "active_events": int(states.any(axis=1).sum()),
            "active_share": float(states.any(axis=1).mean()),
            "logged_h": logged / 3600, "mean_event_s": float(durations.mean()),
            "mean_channels_occupied": float(per_channel.sum()),
            **{f"channel_{c + 1}_fraction": float(per_channel[c]) for c in range(N_CH)},
        })
    write_csv(out / "pu_summary.csv", pu_rows)
    lines += ["", "PU activity:"]
    lines += [f"- {r['pu_id']}: {r['events']} events, {r['active_share']:.1%} active, "
              f"{r['logged_h']:.2f} h, mean event {r['mean_event_s']:.1f} s, "
              f"{r['mean_channels_occupied']:.2f} channels on average" for r in pu_rows]

    # Channel occupancy over the kept SU frames (the training labels).
    kept = position >= 0
    global_occ = occupied[kept].any(axis=1).mean(axis=0)
    per_pu_occ = occupied[kept].mean(axis=0)
    channel_rows = [{
        "channel": c + 1, "global_fraction": float(global_occ[c]),
        **{f"{pu}_fraction": float(per_pu_occ[p, c]) for p, pu in enumerate(PU_IDS)},
    } for c in range(N_CH)]
    write_csv(out / "channel_summary.csv", channel_rows)
    lines += ["", f"Mean occupied channels per frame (union): {global_occ.sum():.2f}"]
    multiple = (occupied[kept].sum(axis=1) >= 2).mean()
    lines.append(f"Channel time with two or more PUs on it: {multiple:.1%}")

    # PU visibility per position.
    psd_position = position[psd_index]
    psd_occ = occupied_ch[psd_index]
    psd_steady = steady[psd_index]
    vis_rows = []
    for k, name in enumerate(POSITIONS):
        mask = (position == k) & steady
        det = visibility(detected, occupied_ch, mask)
        pmask = (psd_position == k) & psd_steady
        peak, occ = psd_peak[pmask], psd_occ[pmask]
        vacant_level = np.median(peak[~occ.any(axis=2)])
        row = {"position": name, "detector_pfa": det["pfa"][0],
               "median_vacant_peak_db": float(vacant_level)}
        for p, pu in enumerate(PU_IDS):
            only = occ[:, :, p] & ~np.delete(occ, p, axis=2).any(axis=2)
            row[f"{pu}_detection_rate"] = det[pu][0]
            row[f"{pu}_single_pu_elements"] = det[pu][1]
            row[f"{pu}_psd_margin_db"] = float(np.median(peak[only]) - vacant_level)
        vis_rows.append(row)
    write_csv(out / "pu_visibility.csv", vis_rows)
    lines += ["", f"PU visibility (frames > {SWITCH_GUARD_S:g} s from a PU switch; "
              f"PSD on every {args.psd_stride}th frame):"]
    lines += [f"- {r['position']}: detection " + ", ".join(
        f"{pu} {r[f'{pu}_detection_rate']:.3f}" for pu in PU_IDS)
        + f"; PFA {r['detector_pfa']:.4f}; PSD margin " + ", ".join(
        f"{pu} {r[f'{pu}_psd_margin_db']:+.1f} dB" for pu in PU_IDS) for r in vis_rows]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # Labels are only valid while every PU log is running.
    _plots(out, times, position, snr, detected, occupied_ch, steady & covered, moves,
           per_pu_occ, su_rows, vis_rows)


def _plots(out, times, position, snr, detected, occupied_ch, steady, moves,
           per_pu_occ, su_rows, vis_rows):
    colors = ("tab:blue", "tab:orange", "tab:green")
    x = np.arange(1, N_CH + 1)

    fig, axis = plt.subplots(figsize=(12, 4.5))
    for p, pu in enumerate(PU_IDS):
        axis.bar(x + (p - 1) * 0.27, per_pu_occ[p], 0.27, label=pu, color=colors[p])
    axis.set(xlabel="Channel", ylabel="Fraction of SU frames", xticks=x,
             title="Per-PU channel occupancy")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(out / "pu_channel_occupancy.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    bins = np.arange(-5, 65, 1.0)
    for k, (axis, name) in enumerate(zip(axes, POSITIONS)):
        values = snr[position == k]
        values = values[np.isfinite(values)]
        axis.hist(values, bins=bins, color=colors[k])
        axis.set(ylabel="Values", title=f"{name}: {values.size:,} logged SNR values "
                 f"({su_rows[k]['snr_values_per_frame']:.2f} per frame)")
    axes[-1].set_xlabel("Logged SNR (dB)")
    fig.suptitle("SNR distribution per SU position")
    fig.tight_layout()
    fig.savefig(out / "snr_distribution.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    xp = np.arange(len(POSITIONS))
    for p, pu in enumerate(PU_IDS):
        axes[0].bar(xp + (p - 1) * 0.27, [r[f"{pu}_detection_rate"] for r in vis_rows],
                    0.27, label=pu, color=colors[p])
        axes[1].bar(xp + (p - 1) * 0.27, [r[f"{pu}_psd_margin_db"] for r in vis_rows],
                    0.27, label=pu, color=colors[p])
    axes[0].set(xticks=xp, xticklabels=POSITIONS, ylim=(0, 1), ylabel="Detection rate",
                title="SU detector (70 dB threshold)")
    axes[1].set(xticks=xp, xticklabels=POSITIONS, ylabel="dB above vacant level",
                title="Median PSD peak above vacant level")
    for axis in axes:
        axis.grid(axis="y", alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "pu_visibility.png", dpi=160)
    plt.close(fig)

    # Detection rate per PU over time, 10-minute windows.
    fig, axis = plt.subplots(figsize=(12, 4))
    edges = np.arange(times[0], times[-1] + 600, 600)
    window = np.digitize(times, edges)
    centers, rates = [], []
    for w in np.unique(window):
        mask = (window == w) & steady
        occ = occupied_ch[mask]
        row = []
        for p in range(len(PU_IDS)):
            only = occ[:, :, p] & ~np.delete(occ, p, axis=2).any(axis=2)
            row.append(detected[mask][only].mean() if only.sum() > 50 else np.nan)
        centers.append(times[mask].mean() if mask.any() else np.nan)
        rates.append(row)
    hours = (np.array(centers) - times[0]) / 3600
    rates = np.array(rates)
    for p, pu in enumerate(PU_IDS):
        axis.plot(hours, rates[:, p], marker=".", color=colors[p], label=pu)
    for move in moves:
        axis.axvline((move - times[0]) / 3600, color="black", linestyle="--")
    for k, name in enumerate(POSITIONS):
        start = (times[position == k][0] - times[0]) / 3600
        axis.text(start + 0.1, 1.02, name, fontsize=10)
    axis.set(xlabel="Hours since recording start", ylabel="Detection rate",
             ylim=(0, 1.1), title="SU detection rate per PU (10-minute windows; dashed: moves)")
    axis.grid(alpha=0.3)
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "detection_over_time.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
