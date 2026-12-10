import argparse
import os
import numpy as np
import soundfile as sf
from scipy.ndimage import convolve1d
from scipy.sparse import csr_matrix
from scipy.special import exp1


def stft(x: np.ndarray, n_fft: int, hop: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Compute centered, reflect-padded STFT with sqrt-Hann analysis window."""
    orig_len = len(x)
    pad = n_fft // 2
    if orig_len > 1:
        left_pad = min(pad, orig_len - 1)
        x_tmp = np.pad(x, (left_pad, left_pad), mode="reflect")
        rem = pad - left_pad
        x_pad = np.pad(x_tmp, (rem, rem), mode="constant") if rem > 0 else x_tmp
    else:
        x_pad = np.pad(x, (pad, pad), mode="constant")

    num_frames = max(1, int(np.ceil((len(x_pad) - n_fft) / hop)) + 1)
    total_len = (num_frames - 1) * hop + n_fft
    tail = total_len - len(x_pad)
    if tail > 0:
        x_pad = np.pad(x_pad, (0, tail), mode="constant")

    win = np.hanning(n_fft + 1)[:-1]
    sqrt_win = np.sqrt(win)

    idx = np.arange(n_fft)[None, :] + np.arange(num_frames)[:, None] * hop
    frames = x_pad[idx]
    spec = np.fft.rfft(frames * sqrt_win[None, :], axis=1)
    return spec, win, pad, total_len


def istft(
    spec: np.ndarray,
    win: np.ndarray,
    n_fft: int,
    hop: int,
    pad: int,
    total_len: int,
    orig_len: int,
) -> np.ndarray:
    """Reconstruct time-domain signal with exact squared-window COLA normalization."""
    sqrt_win = np.sqrt(win)
    frames = np.fft.irfft(spec, n=n_fft, axis=1) * sqrt_win[None, :]
    y_pad = np.zeros(total_len, dtype=np.float64)
    ola_norm = np.zeros(total_len, dtype=np.float64)

    num_frames = frames.shape[0]
    for t in range(num_frames):
        start = t * hop
        y_pad[start : start + n_fft] += frames[t]
        ola_norm[start : start + n_fft] += win

    valid = ola_norm > 1e-12
    y_pad[valid] /= ola_norm[valid]
    return y_pad[pad : pad + orig_len]


def build_frequency_smoother(
    freqs: np.ndarray,
    low_cutoff_hz: float,
    high_cutoff_hz: float,
    low_hw: int,
    high_hw: int,
) -> csr_matrix:
    """Build sparse (K, K) column-normalized frequency-adaptive smoothing matrix."""
    n_bins = len(freqs)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for j in range(n_bins):
        if j == 0 or j == n_bins - 1:
            rows.append(j)
            cols.append(j)
            vals.append(1.0)
            continue

        frac = np.clip((freqs[j] - low_cutoff_hz) / max(high_cutoff_hz - low_cutoff_hz, 1.0), 0.0, 1.0)
        hw = int(round(low_hw + frac * (high_hw - low_hw)))
        i_start = max(1, j - hw)
        i_end = min(n_bins - 2, j + hw)
        idx = np.arange(i_start, i_end + 1)
        w = 0.5 * (1.0 + np.cos(np.pi * (idx - j) / (hw + 1)))
        w /= np.sum(w)

        rows.extend(idx.tolist())
        cols.extend([j] * len(idx))
        vals.extend(w.tolist())

    return csr_matrix((vals, (rows, cols)), shape=(n_bins, n_bins), dtype=np.float64)


def smooth_spectrum_1d(spec_1d: np.ndarray, size: int = 5) -> np.ndarray:
    """Smooth interior frequency bins without mixing DC or Nyquist."""
    out = spec_1d.copy()
    if len(out) > 4:
        out[1:-1] = convolve1d(out[1:-1], np.ones(size) / size, mode="nearest")
    return out


def estimate_noise_psd(power: np.ndarray, freqs: np.ndarray, sr: int) -> np.ndarray:
    """Estimate stationary broadband noise PSD via quiet-frame VAD and HF valley floor."""
    n_frames, n_bins = power.shape
    nyq = 0.5 * sr

    speech_mask = (freqs >= 120.0) & (freqs <= min(4000.0, 0.45 * sr))
    low_mid_mask = (freqs >= 150.0) & (freqs <= min(3500.0, 0.40 * sr))
    hf_mask = (freqs >= 4500.0) & (freqs <= min(9500.0, 0.88 * nyq))

    if not np.any(speech_mask):
        speech_mask = (freqs > 0) & (freqs < nyq)
    if not np.any(low_mid_mask):
        low_mid_mask = speech_mask
    if not np.any(hf_mask):
        hf_mask = freqs >= 0.55 * nyq

    # High-frequency white-noise baseline from temporal 20th percentile (Exp(1) unbiased)
    q = 0.20
    q_scale = -np.log(1.0 - q)
    if n_frames >= 8:
        hf_q = np.quantile(power[:, hf_mask], q, axis=0) / q_scale
        sigma_hf2 = float(np.median(hf_q))
    else:
        sigma_hf2 = float(np.median(power[:, hf_mask]))

    e_speech = np.mean(power[:, speech_mask], axis=1)
    e_full = np.mean(power[:, 1:-1], axis=1)
    e_vad = 0.6 * e_speech + 0.4 * e_full

    n_init = min(n_frames, max(4, int(np.ceil(0.15 * n_frames))))
    init_idx = np.argpartition(e_vad, n_init - 1)[:n_init]
    n0 = np.mean(power[init_idx], axis=0)

    ratio = float(np.median(n0[low_mid_mask])) / max(sigma_hf2, 1e-18)
    if ratio <= 2.2:
        # Quiet frames genuinely represent noise-only segments; iteratively refine mask
        n_est = n0
        for _ in range(2):
            e_n_speech = float(np.mean(n_est[speech_mask]))
            e_n_full = float(np.mean(n_est[1:-1]))
            quiet = (e_speech <= 1.45 * e_n_speech) & (e_full <= 1.60 * e_n_full)
            if int(np.sum(quiet)) >= max(4, int(0.05 * n_frames)):
                n_est = np.mean(power[quiet], axis=0)
        n_est = smooth_spectrum_1d(n_est, size=5)
    else:
        # Continuous speech without pauses: anchor speech band to HF white-noise floor
        q_low = 0.15
        n_pct = np.quantile(power, q_low, axis=0) / (-np.log(1.0 - q_low))
        n_pct = smooth_spectrum_1d(n_pct, size=5)
        low_band = freqs < 4500.0
        n_pct[low_band] = np.clip(n_pct[low_band], 0.75 * sigma_hf2, 1.30 * sigma_hf2)
        n_est = n_pct

    return np.maximum(n_est, 1e-16)


def log_ramp(x: np.ndarray, x_min: float, x_max: float) -> np.ndarray:
    """Map SNR values smoothly to [0, 1] on a logarithmic scale."""
    denom = np.log10(x_max / x_min)
    return np.clip(np.log10(np.maximum(x, x_min) / x_min) / denom, 0.0, 1.0)


def denoise_speech(x: np.ndarray, sr: int) -> np.ndarray:
    """Remove broadband white noise using transient-aware TSNR + OM-LSA."""
    orig_len = len(x)
    if orig_len == 0 or np.max(np.abs(x)) < 1e-9:
        return np.zeros(orig_len, dtype=np.float64)

    x_centered = x - np.mean(x)

    # 1024-pt (~46.4 ms) window with 256-pt (~11.6 ms) hop at 22,050 Hz
    n_fft = 1 << int(np.round(np.log2(max(256.0, 0.0464 * sr))))
    hop = n_fft // 4

    spec, win, pad, total_len = stft(x_centered, n_fft, hop)
    power = np.real(spec * np.conj(spec))
    n_frames, n_bins = power.shape
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    lambda_d = estimate_noise_psd(power, freqs, sr)
    gamma = np.minimum(power / lambda_d[None, :], 1e4)

    w_local = build_frequency_smoother(freqs, 2200.0, 9000.0, low_hw=1, high_hw=8)
    w_global = build_frequency_smoother(freqs, 1500.0, 9000.0, low_hw=10, high_hw=20)
    gamma_freq_sm = gamma @ w_local

    # Pass 1 & 2: Transient-aware Decision-Directed + Two-Step Noise Reduction (TSNR)
    xi_min = 1e-3
    xi_max = 1e3
    alpha_base = 0.95
    alpha_onset = 0.65
    g_min = 0.03  # ~ -30.5 dB smooth spectral floor

    xi_all = np.empty((n_frames, n_bins), dtype=np.float64)
    xi_prev = np.clip(gamma[0] - 1.0, xi_min, xi_max)

    for t in range(n_frames):
        if t + 1 < n_frames:
            is_onset = (gamma_freq_sm[t] > 2.8) & (gamma_freq_sm[t + 1] > 1.8) & (xi_prev < 1.2)
            is_burst = (gamma_freq_sm[t] > 5.0) & (xi_prev < 1.2)
            onset = is_onset | is_burst
        else:
            onset = (gamma_freq_sm[t] > 4.0) & (xi_prev < 1.2)

        alpha_t = np.where(onset, alpha_onset, alpha_base)
        xi_1 = alpha_t * xi_prev + (1.0 - alpha_t) * np.maximum(gamma[t] - 1.0, 0.0)
        xi_1 = np.clip(xi_1, xi_min, xi_max)

        v_1 = np.clip((xi_1 / (1.0 + xi_1)) * gamma[t], 1e-12, 700.0)
        g_1 = np.clip((xi_1 / (1.0 + xi_1)) * np.exp(0.5 * exp1(v_1)), g_min, 1.0)

        xi_tsnr = np.clip(0.75 * (g_1**2) * gamma[t] + 0.25 * xi_1, xi_min, xi_max)
        xi_all[t] = xi_tsnr

        v_2 = np.clip((xi_tsnr / (1.0 + xi_tsnr)) * gamma[t], 1e-12, 700.0)
        g_2 = np.clip((xi_tsnr / (1.0 + xi_tsnr)) * np.exp(0.5 * exp1(v_2)), g_min, 1.0)
        xi_prev = np.clip((g_2**2) * gamma[t], xi_min, xi_max)

    # Multi-scale speech presence probability (OM-LSA)
    xi_t = convolve1d(xi_all, [0.2, 0.6, 0.2], axis=0, mode="nearest")
    xi_local = xi_t @ w_local
    xi_global = xi_t @ w_global

    speech_band = (freqs >= 120.0) & (freqs <= min(3500.0, 0.40 * sr))
    hf_speech_band = (freqs >= 3500.0) & (freqs <= min(9000.0, 0.85 * 0.5 * sr))
    if not np.any(speech_band):
        speech_band = freqs > 0
    if not np.any(hf_speech_band):
        hf_speech_band = speech_band

    xi_frame = np.maximum(
        np.mean(xi_t[:, speech_band], axis=1),
        np.mean(xi_t[:, hf_speech_band], axis=1),
    )

    p_local = log_ramp(xi_local, 0.12, 1.8)
    p_global = log_ramp(xi_global, 0.10, 1.5)
    p_frame = log_ramp(xi_frame, 0.12, 1.2)[:, None]

    q = np.clip(1.0 - p_local * p_global * p_frame, 1e-4, 0.998)

    # Above 3 kHz, blend moderately with ERB-smoothed xi_local to preserve fricatives
    hf_blend = np.clip((freqs - 3000.0) / 2000.0, 0.0, 0.45)[None, :]
    xi_eff = np.clip((1.0 - hf_blend) * xi_all + hf_blend * xi_local, xi_min, xi_max)

    v = np.clip((xi_eff / (1.0 + xi_eff)) * gamma, 1e-12, 700.0)
    g_h1 = np.clip((xi_eff / (1.0 + xi_eff)) * np.exp(0.5 * exp1(v)), g_min, 1.0)

    lr_inv = (q / (1.0 - q)) * (1.0 + xi_eff) * np.exp(-np.minimum(v, 500.0))
    spp = 1.0 / (1.0 + lr_inv)

    gain = (g_h1**spp) * (g_min ** (1.0 - spp))

    # Gentle temporal log-gain smoothing to remove frame-to-frame micro-jitter
    log_gain = convolve1d(np.log(np.maximum(gain, g_min)), [0.1, 0.8, 0.1], axis=0, mode="nearest")
    gain = np.exp(log_gain)

    # Zero DC and taper sub-65 Hz rumble
    gain[:, 0] = 0.0
    sub_mask = (freqs > 0.0) & (freqs < 65.0)
    if np.any(sub_mask):
        gain[:, sub_mask] *= np.clip((freqs[sub_mask] - 20.0) / 45.0, 0.1, 1.0)[None, :]

    y = istft(spec * gain, win, n_fft, hop, pad, total_len, orig_len)
    return np.clip(y, -1.0, 32767.0 / 32768.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-channel DSP speech denoiser (TSNR + OM-LSA)")
    parser.add_argument("in_wav", help="Path to noisy input WAV file")
    parser.add_argument("out_wav", help="Path to denoised output WAV file")
    args = parser.parse_args()

    data, sr = sf.read(args.in_wav, dtype="float64", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    denoised = denoise_speech(data, sr)

    parent_dir = os.path.dirname(os.path.abspath(args.out_wav))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    sf.write(args.out_wav, denoised, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
