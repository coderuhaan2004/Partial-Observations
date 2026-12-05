"""
sim_generate.py - NumPy digital twin of the static 3-SU / 3-PU experiment.

Writes the same template as the hardware logs:
  su-00N.json : JSONL, one frame per line
                {"timestamp","frame_id","iq":[[I,Q]*1024],"channels":[10 bool],"snr_db":[10 float|null]}
  pu-00N.json : JSON list of
                {"timestamp","channel_occupation":[10 bool],"channel_indices":[...],"duration_s"}

Only the radio path (PU -> channel -> SU front-end) is simulated.
Everything marked CALIBRATE / STAND-IN must be replaced with values or code
taken from the real experiment.

  pip install numpy scipy orjson
  python sim_generate.py --frames 100000 --out ./dataset/sim/JSON
  python sim_generate.py --replay pu-001.json pu-002.json pu-003.json --out ./dataset/sim/JSON
"""
import argparse, datetime as dt, json, os
import numpy as np, orjson
from scipy import signal
from scipy.ndimage import convolve1d

FS, NS, NCH, P = 20e6, 1024, 10, 3
FRAME_DT = 0.15                      # CALIBRATE: median gap between real SU frames
ADC_FS = 2048                        # CALIBRATE: 12-bit raw counts; match the real IQ numbers (int vs float)
UTC = dt.timezone.utc

# ---- CALIBRATE: per-bin SNR (dB) that PU p produces at SU j when active -----------------
# rows = PU1..PU3, cols = SU1..SU3.  PLACEHOLDER values: strong when "near", -5 dB when "far".
SNR_DB = np.array([[30., -5., 20.],
                   [22., 22., 20.],
                   [-5., 30., 20.]])
NOISE_STD = np.array([20., 20., 20.])   # CALIBRATE: noise rms in the same IQ units as the real JSON

# channel k <-> FFT bins (centred layout: bin 0 = -10 MHz = channel 0)
EDGES = np.round(np.linspace(0, NS, NCH + 1)).astype(int)
BIN2CH = np.repeat(np.arange(NCH), np.diff(EDGES))
LEAK = np.array([.05, .2, .5, .2, .05]); LEAK /= LEAK.sum()   # CALIBRATE: band-edge smearing


# ------------------------------ PU schedules -----------------------------------------
def synth_schedule(t0, duration, rng, p_idle=0.4, dwell=(15., 30.)):
    """CALIBRATE p_idle and dwell from the real PU logs (fraction of empty states, duration_s)."""
    starts, occ, t = [], [], t0
    while t < t0 + duration:
        n = 0 if rng.random() < p_idle else int(rng.integers(1, 3))
        row = np.zeros(NCH, bool); row[rng.choice(NCH, n, replace=False)] = True
        starts.append(t); occ.append(row); t += rng.uniform(*dwell)
    return np.array(starts), np.array(occ)


def load_real_schedule(path):
    log = json.load(open(path))
    t = np.array([dt.datetime.fromisoformat(e["timestamp"].replace("+0000", "+00:00")).timestamp()
                  for e in log])
    return t, np.array([e["channel_occupation"] for e in log], bool)


def write_pu_log(path, starts, occ, whole_second=True):
    log = []
    for i, (s, row) in enumerate(zip(starts, occ)):
        dur = (starts[i + 1] - s) if i + 1 < len(starts) else 20.0
        t = dt.datetime.fromtimestamp(s, UTC)
        log.append({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%S+0000") if whole_second else t.isoformat(),
                    "channel_occupation": row.tolist(),
                    "channel_indices": np.flatnonzero(row).tolist(),
                    "duration_s": float(dur)})
    json.dump(log, open(path, "w"), indent=2)


# ------------------------------ radio path -------------------------------------------
def synth(C, snr_db_p, rng):
    """C: (B,P,NCH) occupancy at this SU's frame times. Returns complex (B,NS), unit noise variance."""
    B = len(C)
    amp2 = np.einsum("bpk,p->bk", C.astype(float), 10 ** (snr_db_p / 10))   # powers add on shared channels
    amp = convolve1d(np.sqrt(amp2)[:, BIN2CH], LEAK, axis=1, mode="nearest")
    qpsk = (rng.choice([-1., 1.], (B, NS)) + 1j * rng.choice([-1., 1.], (B, NS))) / np.sqrt(2)
    noise = (rng.standard_normal((B, NS)) + 1j * rng.standard_normal((B, NS))) / np.sqrt(2)
    return np.fft.ifft(np.fft.ifftshift(amp * qpsk + noise, axes=1), axis=1, norm="ortho")


def make_device(rng):
    """Fixed per-SU impairments (drawn once): IQ gain/phase mismatch and DC offset."""
    g = 10 ** (rng.normal(0, 0.2) / 20); phi = np.deg2rad(rng.normal(0, 1.5))
    return dict(alpha=(1 + g * np.exp(-1j * phi)) / 2, beta=(1 - g * np.exp(1j * phi)) / 2,
                dc=complex(rng.normal(0, 0.005 * ADC_FS), rng.normal(0, 0.005 * ADC_FS)))


def front_end(x, dev, noise_std):
    y = noise_std * x
    y = dev["alpha"] * y + dev["beta"] * np.conj(y) + dev["dc"]
    iq = np.stack([y.real, y.imag], axis=-1)
    return np.clip(np.round(iq), -ADC_FS, ADC_FS - 1).astype(np.int16)    # (B,NS,2)


# STAND-IN: replace with the SU runtime's own detector / SNR code if it can be imported.
def channel_power(iq):
    x = iq[..., 0].astype(np.float64) + 1j * iq[..., 1]
    _, p = signal.welch(x, fs=FS, nperseg=640, noverlap=320, nfft=640,
                        return_onesided=False, axis=-1)
    return np.fft.fftshift(np.abs(p), axes=-1).reshape(len(x), NCH, 64).mean(-1)


def noise_reference(dev, noise_std, rng, n=3000):
    pw = channel_power(front_end(synth(np.zeros((n, P, NCH), bool), np.zeros(P), rng), dev, noise_std))
    return pw.mean(0), pw.std(0)


# ------------------------------ main --------------------------------------------------
def main(a):
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    if a.replay:
        sched = [load_real_schedule(p) for p in a.replay]
        T0 = max(s[0] for s, _ in sched)
        a.frames = int((min(s[-1] for s, _ in sched) - T0) / FRAME_DT)
    else:
        T0 = dt.datetime(2026, 1, 1, tzinfo=UTC).timestamp()
        sched = [synth_schedule(T0, a.frames * FRAME_DT + 60, rng) for _ in range(P)]
        for p, (s, o) in enumerate(sched):
            write_pu_log(f"{a.out}/pu-00{p+1}.json", s, o, whole_second=not a.fine_pu_ts)

    for j in range(3):
        dev = make_device(rng)
        ref_m, ref_s = noise_reference(dev, NOISE_STD[j], rng)
        # each SU runs its own clock: random phase + jitter (loader aligns by nearest timestamp)
        t = T0 + rng.uniform(0, FRAME_DT) + np.arange(a.frames) * FRAME_DT + rng.normal(0, 0.01, a.frames)
        with open(f"{a.out}/su-00{j+1}.json", "wb") as f:
            for s0 in range(0, a.frames, 2000):
                tb = t[s0:s0 + 2000]
                C = np.stack([o[np.searchsorted(s, tb, side="right") - 1] for s, o in sched], axis=1)
                iq = front_end(synth(C, SNR_DB[:, j], rng), dev, NOISE_STD[j])
                pw = channel_power(iq)
                det = pw > ref_m + 3 * ref_s                 # STAND-IN threshold
                snr = 10 * np.log10(pw / ref_m)              # STAND-IN SNR estimate
                for b in range(len(tb)):
                    rec = {"timestamp": dt.datetime.fromtimestamp(tb[b], UTC).isoformat(),
                           "frame_id": s0 + b, "iq": iq[b], "channels": det[b].tolist(),
                           "snr_db": [round(float(v), 4) if d else None for v, d in zip(snr[b], det[b])]}
                    f.write(orjson.dumps(rec, option=orjson.OPT_SERIALIZE_NUMPY) + b"\n")   # compact: loader needs '"timestamp":"'
        print(f"SU{j+1}: wrote {a.frames:,} frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100000)
    ap.add_argument("--out", default="./dataset/sim/JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fine-pu-ts", action="store_true", help="PU log timestamps with sub-second precision")
    ap.add_argument("--replay", nargs=3, metavar="PU_LOG", help="reuse the real PU logs as the schedule")
    main(ap.parse_args())