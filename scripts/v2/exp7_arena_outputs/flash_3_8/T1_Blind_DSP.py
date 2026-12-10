import os
import sys
import numpy as np
import scipy.ndimage
import scipy.special
import soundfile as sf
import librosa


def denoise_speech(in_wav: str, out_wav: str) -> None:
    # 1. Load input WAV (preserving native sample rate and sample count)
    y, sr = sf.read(in_wav, dtype="float32")
    orig_len = len(y)

    # Convert to mono if multi-channel
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    # Handle silence or near-zero input
    peak_val = np.max(np.abs(y))
    if peak_val < 1e-7:
        out_dir = os.path.dirname(os.path.abspath(out_wav))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        sf.write(out_wav, y, sr, subtype="PCM_16")
        return

    # STFT configuration: 23.2 ms window for speech stationarity at 22,050 Hz
    N_win = 512
    N_fft = 1024
    hop = 128  # 75% overlap for smooth COLA reconstruction
    win = np.hanning(N_win).astype(np.float32)

    # Pad if shorter than analysis window
    if orig_len < N_win:
        y_proc = np.pad(y, (0, N_win - orig_len))
    else:
        y_proc = y

    # Compute STFT
    Y = librosa.stft(
        y_proc, n_fft=N_fft, hop_length=hop, win_length=N_win, window="hann"
    )
    R = np.abs(Y)
    P_y = R**2
    num_bins, num_frames = P_y.shape
    freqs = np.linspace(0.0, sr / 2.0, num_bins)

    # 2. Robust Noise PSD Estimation
    # A. Donoho's difference estimator: high-frequency sample differences isolate Gaussian noise
    diff = (y_proc[1:] - y_proc[:-1]) / np.sqrt(2.0)
    sigma_diff = float(np.median(np.abs(diff)) / 0.6745)
    win_energy = float(np.sum(win**2))
    white_psd_theory = (sigma_diff**2) * win_energy

    # B. Empirical estimate from the lowest 15% energy frames
    frame_energy = np.sum(P_y, axis=0)
    q15 = np.percentile(frame_energy, 15)
    quiet_mask = frame_energy <= q15
    if np.any(quiet_mask):
        psd_quiet = np.mean(P_y[:, quiet_mask], axis=1)
    else:
        psd_quiet = np.full(num_bins, white_psd_theory, dtype=np.float32)

    # C. Per-bin quantile estimate (scaled for Rayleigh/Exponential distribution)
    # CDF: F(x) = 1 - exp(-x / lambda) => for q=0.15, scale factor is -ln(0.85) = 0.1625
    psd_percentile = np.percentile(P_y, 15, axis=1) / 0.1625

    # Fuse noise estimators: cap at 1.2x theoretical white noise to prevent speech formant leakage
    noise_psd = np.minimum(psd_quiet, psd_percentile)
    noise_psd = scipy.ndimage.gaussian_filter1d(noise_psd, sigma=3.0)
    noise_psd = np.minimum(noise_psd, 1.20 * white_psd_theory)
    noise_psd = np.maximum(noise_psd, 1e-12)

    # 3. Decision-Directed A Priori SNR Estimation & Ephraim-Malah Log-MMSE Gain
    gamma = np.maximum(P_y / noise_psd[:, np.newaxis], 1e-10)

    # Frequency-dependent smoothing factor:
    # 0.96 for < 3.5 kHz (solid harmonics, no musical noise)
    # 0.85 for >= 3.5 kHz (fast tracking for consonant bursts, fricatives, /s/, /sh/)
    alpha = 0.85 + 0.11 / (1.0 + np.exp((freqs - 3500.0) / 400.0))
    alpha = alpha[:, np.newaxis]

    xi_min = 10.0 ** (-2.5)  # -25 dB floor on a priori SNR
    G = np.zeros_like(P_y, dtype=np.float32)
    X_prev_mag2 = P_y[:, 0].copy()

    for m in range(num_frames):
        gamma_m = gamma[:, m]
        if m == 0:
            xi_m = np.maximum(gamma_m - 1.0, xi_min)
        else:
            xi_m = alpha[:, 0] * (X_prev_mag2 / noise_psd) + (
                1.0 - alpha[:, 0]
            ) * np.maximum(gamma_m - 1.0, xi_min)
            xi_m = np.maximum(xi_m, xi_min)

        # Log-MMSE core: v = (xi / (1 + xi)) * gamma
        v = (xi_m / (1.0 + xi_m)) * gamma_m
        v_clipped = np.clip(v, 1e-6, 100.0)

        # LSA gain formula: G = (xi / (1 + xi)) * exp(0.5 * exp1(v))
        exp1_v = scipy.special.exp1(v_clipped)
        factor = np.exp(np.minimum(0.5 * exp1_v, 15.0))
        gain_m = (xi_m / (1.0 + xi_m)) * factor
        gain_m = np.clip(gain_m, 0.0, 1.0)

        G[:, m] = gain_m
        X_prev_mag2 = (gain_m * R[:, m]) ** 2

    # 4. Consonant/Fricative Protection (> 4 kHz) & Adaptive Floor
    hf_mask = freqs >= 3500.0
    hf_energy = np.sum(P_y[hf_mask, :], axis=0)
    hf_noise_energy = np.sum(noise_psd[hf_mask])
    hf_ratio = hf_energy / (hf_noise_energy + 1e-9)

    # Detect high-frequency consonant activity
    fricative_active = hf_ratio > 1.5

    # Base spectral floor of -24 dB (0.063) prevents harsh gating and musical chirps
    G_floor = np.full_like(G, 0.063, dtype=np.float32)

    # Raise floor to ~0.24 (-12.4 dB) in high-frequency bins during fricative activity
    hf_weight = np.clip((freqs - 3500.0) / 1500.0, 0.0, 1.0)[:, np.newaxis]
    G_floor[hf_mask, :] = np.where(
        fricative_active[np.newaxis, :],
        0.063 + 0.18 * hf_weight[hf_mask],
        0.063,
    )

    G = np.maximum(G, G_floor)

    # 5. 2D Time-Frequency Smoothing to Eradicate Musical Noise
    # Gentle Gaussian smoothing across frequency (1.2 bins ~ 25 Hz) and time (1.5 frames ~ 8.7 ms)
    G_smooth = scipy.ndimage.gaussian_filter(G, sigma=(1.2, 1.5))
    G_smooth = np.clip(G_smooth, G_floor, 1.0)

    # 6. Reconstruction via ISTFT with Exact Sample Count Matching
    X_clean = G_smooth * Y
    y_out = librosa.istft(
        X_clean,
        hop_length=hop,
        win_length=N_win,
        window="hann",
        length=orig_len,
    )

    # Clean numerical anomalies and enforce exact sample count
    y_out = np.nan_to_num(y_out, nan=0.0, posinf=0.0, neginf=0.0)
    if len(y_out) > orig_len:
        y_out = y_out[:orig_len]
    elif len(y_out) < orig_len:
        y_out = np.pad(y_out, (0, orig_len - len(y_out)))

    # Peak normalization protection to prevent 16-bit integer clipping
    out_peak = np.max(np.abs(y_out))
    if out_peak > 0.999:
        y_out = y_out * (0.999 / out_peak)

    # 7. Write Output WAV as PCM_16
    out_dir = os.path.dirname(os.path.abspath(out_wav))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    sf.write(out_wav, y_out.astype(np.float32), sr, subtype="PCM_16")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>")
        sys.exit(1)

    denoise_speech(sys.argv[1], sys.argv[2])
