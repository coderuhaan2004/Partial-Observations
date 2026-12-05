import numpy as np
from scipy import signal

# --- 1. Simulation & RF Parameters ---
fs = 20e6              # 20 MHz wideband sampling rate
N = 16384              # Number of IQ samples per sensing window
t = np.arange(N) / fs
L = 5                  # Triangle side length (meters)
alpha = 3.0            # Path-loss exponent (indoor/lab environment)
tx_power = 1.0         # Normalized PU transmit power
noise_power = 2e-6     # Receiver noise floor (calibrated for partial visibility)

# --- 2. Geometry: 3 PUs at Triangle Vertices & 3 SUs ---
pu_pos = np.array([
    [0.0, 0.0],                       # PU 0 (Bottom-Left)
    [L, 0.0],                         # PU 1 (Bottom-Right)
    [L / 2, (np.sqrt(3) / 2) * L]     # PU 2 (Top)
])

su_pos = np.array([
    [L / 2, (np.sqrt(3) / 6) * L],    # SU 0: Centroid (sees all 3 PUs)
    [L / 2, 0.12 * L],                # SU 1: Near bottom edge (sees PU 0 & PU 1)
    [0.68 * L, 0.48 * L]              # SU 2: Near right edge (sees PU 1 & PU 2)
])

# --- 3. Generate Wideband PU Signals (3 distinct sub-bands) ---
# Center frequencies: -6 MHz, 0 MHz, +6 MHz (complex baseband)
pu_freqs = [-6e6, 0.0, 6e6]
pu_bandwidth = 2e6
pu_signals = np.zeros((3, N), dtype=complex)

# Design low-pass shaping filter for 2 MHz bandlimited signals
sos_shape = signal.butter(6, pu_bandwidth / 2, btype='low', fs=fs, output='sos')

rng = np.random.default_rng(42)
for i, fc in enumerate(pu_freqs):
    # Baseband complex Gaussian/QPSK-like noise shaped to 2 MHz
    raw_bb = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
    shaped_bb = signal.sosfilt(sos_shape, raw_bb)
    shaped_bb /= np.std(shaped_bb)  # Normalize to unit power
    # Frequency shift to PU's sub-band
    pu_signals[i] = np.sqrt(tx_power) * shaped_bb * np.exp(1j * 2 * np.pi * fc * t)

# --- 4. Simulate Reception at Each SU ---
su_rx_signals = np.zeros((3, N), dtype=complex)

for s_idx in range(3):
    # Additive White Gaussian Noise (AWGN) at SU receiver
    noise = np.sqrt(noise_power / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    rx = noise.copy()
    
    print(f"--- SU {s_idx} ---")
    for p_idx in range(3):
        dist = np.linalg.norm(su_pos[s_idx] - pu_pos[p_idx])
        path_loss = (1.0 / dist) ** alpha
        # Small-scale Rayleigh fading (complex Gaussian channel coefficient)
        h = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
        
        rx += h * np.sqrt(path_loss) * pu_signals[p_idx]
        snr_db = 10 * np.log10((tx_power * path_loss) / noise_power)
        print(f"  Distance to PU {p_idx}: {dist:.1f} m | Avg SNR: {snr_db:.1f} dB")
        
    su_rx_signals[s_idx] = rx

# --- 5. Compute Observed Wideband PSD via Welch's Method ---
for s_idx in range(3):
    freqs, psd = signal.welch(su_rx_signals[s_idx], fs=fs, nperseg=512, return_onesided=False)
    freqs_mhz = np.fft.fftshift(freqs) / 1e6
    psd_db = 10 * np.log10(np.fft.fftshift(psd))
    # `psd_db` now contains the wideband spectrum observation for SU `s_idx`
