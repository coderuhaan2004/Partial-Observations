# Experiment 2 dataset analysis: one moving SU and three PUs

Source: `src/data/secondary/Real/Experiment_2/`, summarised by
`src/dataset_analysis/scenario2_summary.py` into this folder
(`summary.txt`, four CSV files and four plots).

## 1. Overview

| Item | Value |
|---|---|
| Secondary user (SU) | su-001, moved left → center → right |
| Primary users (PUs) | pu-001, pu-002, pu-003 |
| Channels | 10 channels of 1 MHz across 10 MHz |
| SU recording | 2026-10-18 17:13:20 to 2026-10-19 03:58:22 UTC, 355,475 frames |
| Frames analysed | 349,387 (10.6 h) |
| Frames dropped | 6,088: 3,801 within 120 s of a move, 2,287 after the first PU log ends |
| Labels | union of the three PUs' channel occupations at each frame time |

**How the positions were separated.** The stream has no position field. It
stalls for more than one second only twice, at 20:40:13 and 00:12:13 UTC, and
the SU's reception changes around both, so these are taken as the moves.
They are inferred from the data, not from an experiment log. Reception
settles up to about 5 minutes after each stall, so a few transitional
minutes may remain at the start of the center and right blocks.

## 2. SU stream by position

| Position | Frames | Duration (h) | Frames/s | Occupied channels / frame | SNR values / frame | SNR mean ± std (dB) | SNR range (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Left | 115,233 | 3.41 | 9.37 | 2.86 | 1.73 | 22.1 ± 7.3 | 2.0 to 51.8 |
| Center | 113,838 | 3.47 | 9.12 | 2.69 | 1.01 | 19.5 ± 5.9 | 4.4 to 50.4 |
| Right | 120,316 | 3.69 | 9.07 | 2.75 | 1.95 | 21.0 ± 5.0 | 4.8 to 55.1 |
| All | 349,387 | 10.57 | 9.18 | 2.77 | 1.57 | 21.1 ± 6.2 | 2.0 to 55.1 |

An SNR value is logged exactly when the SU's detector flags the channel, so
"SNR values / frame" is the number of channels detected per frame.

![SNR distribution per position](snr_distribution.png)

* **The center position detects the least:** 1.01 channels per frame while
  2.69 are occupied, against 1.73 at the left and 1.95 at the right.
* **The three blocks are balanced** in length and in PU activity, so this
  difference comes from reception, not from how busy the PUs were.
* **SNR is censored.** Only detected signals have an SNR, so the histograms
  do not show the weak signals that were missed.

## 3. PU visibility by position

| Position | Detection pu-001 | Detection pu-002 | Detection pu-003 | False alarms | PSD margin pu-001 | PSD margin pu-002 | PSD margin pu-003 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Left | 55.3 % | 99.9 % | 19.9 % | 0.02 % | +14.6 dB | +28.1 dB | +11.1 dB |
| Center | 12.6 % | 86.7 % | 2.1 % | 0.03 % | +7.7 dB | +21.2 dB | +5.1 dB |
| Right | 99.4 % | 97.2 % | 4.7 % | 0.03 % | +21.6 dB | +21.7 dB | +6.6 dB |

*Detection* is the SU's own 70 dB energy detector, on channels used by that
PU alone. *PSD margin* is the median channel peak above the level of vacant
channels, from every 15th frame. Frames within 2 s of any PU switch are left
out, because PU logs are written slightly before the transmitter switches.

![PU visibility per position](pu_visibility.png)

![Detection rate over time](detection_over_time.png)

* **pu-002 is heard everywhere** (87–100 %).
* **pu-001 depends on position:** almost always heard at the right, about
  half the time at the left, rarely at the center.
* **pu-003 is close to hidden everywhere** (2–20 %).
* **The center does not hear all three PUs.** The plan expected it to; in
  the data it is the weakest position for every PU. Possible causes are
  antenna orientation, an obstruction, or a different placement. The data
  cannot tell these apart.
* **Weak is not absent.** Undetected PUs still sit 5–15 dB above the vacant
  level, so a model that reads the PSD has evidence the detector discards.

## 4. PU activity

| PU | Events | Active events | Active share | Logged (h) | Mean event (s) | Mean channels occupied |
|---|---:|---:|---:|---:|---:|---:|
| pu-001 | 1,077 | 713 | 66.2 % | 10.53 | 35.2 | 1.03 |
| pu-002 | 1,081 | 716 | 66.2 % | 10.61 | 35.3 | 0.99 |
| pu-003 | 1,087 | 733 | 67.4 % | 10.56 | 35.0 | 1.02 |

The three PUs behave alike, and as in Experiment 1.

## 5. Channel occupancy

Share of analysed frames in which each channel is occupied. "Global" is the
union of all PUs (the training label).

| Channel | Global | pu-001 | pu-002 | pu-003 |
|---:|---:|---:|---:|---:|
| 1 | 27.4 % | 9.0 % | 10.1 % | 10.6 % |
| 2 | 27.6 % | 9.6 % | 10.9 % | 10.1 % |
| 3 | 28.4 % | 10.9 % | 11.2 % | 9.5 % |
| 4 | 26.7 % | 11.0 % | 7.5 % | 10.6 % |
| 5 | 27.1 % | 10.9 % | 9.9 % | 9.0 % |
| 6 | 28.4 % | 12.5 % | 8.4 % | 11.0 % |
| 7 | 27.9 % | 11.0 % | 10.9 % | 9.4 % |
| 8 | 27.6 % | 10.1 % | 10.2 % | 10.4 % |
| 9 | 27.1 % | 8.7 % | 11.0 % | 10.4 % |
| 10 | 28.8 % | 10.4 % | 9.8 % | 11.8 % |
| **Mean** | **27.7 %** | **10.4 %** | **10.0 %** | **10.3 %** |

![Per-PU channel occupancy](pu_channel_occupancy.png)

* **Channels are balanced:** 26.7–28.8 % occupied.
* **Two or more PUs share a channel** 2.8 % of the time.

## 6. Compared with Experiment 1

| | Experiment 1 (three static SUs) | Experiment 2 (one moving SU) |
|---|---|---|
| SUs observing at once | 3 | 1 |
| Recording | 9.9 h | 10.6 h analysed |
| Occupied channels on average | 2.68 of 10 | 2.77 of 10 |
| Channels detected per frame | 2.20 / 1.22 / 1.97 (su-001 / 002 / 003) | 1.73 / 1.01 / 1.95 (left / center / right) |
| Mean logged SNR | 24–25 dB | 19–22 dB |

* **The task is equally busy but harder to observe:** the PUs behave the
  same, but signals are weaker and no second SU can fill in a hidden PU.
* **The center differs most.** If it is the spot where su-001 stood in
  Experiment 1, detections there fell from 2.20 to 1.01 channels per frame.
  Which Experiment 1 SU stood at each position is an assumption that still
  needs confirming.

## 7. Summary

* About 3.5 h of data at each of three positions, balanced across channels
  and PUs.
* One SU rarely sees the whole band: pu-003 is mostly missed at every
  position, and pu-001 at the center.
* Report model results per position. An average over positions would hide
  how much weaker reception is at the center.
