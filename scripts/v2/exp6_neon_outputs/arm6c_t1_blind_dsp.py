#!/usr/bin/env python3
"""Pure-DSP speech denoising via unbiased MMSE-SPP noise estimation and
frequency-aware Optimally-Modified Log-Spectral Amplitude (OM-LSA) with
onset-aware Two-Step Noise Reduction (TSNR).

CLI:
    python script.py <in_wav> <out_wav>
"""

import os
import sys
import numpy as np
import soundfile as sf
from scipy import ndimage, signal, special


def _compute_mmse_spp_null_stats(xi_h1: float, q_prior: float):
    """Compute exact bias correction and H0 moments for MMSE-SPP noise estimation."""
    x_grid = np.linspace(0.0, 50.0, 50001, dtype=np.float64)
    tw = np.ones_like(x_grid)
    tw[0] = 0.5
    tw[-1] = 0.5

    prior_ratio = (1.0 - q_prior) / q_prior
    c_exp = xi_h1 / (1.0 + xi_h1)
    p_h1 = 1.0 / (1.0 + prior_ratio * (1.0 + xi_h1) * np.exp(-x_grid * c_exp))
    exp_x = np.exp(-x_grid)

    # Bias factor of weighted mean E[(1 - p(X)) X] / E[1 - p(X)] under X ~ Exp(1)
    w_noise = (1.0 - p_h1) * exp_x
    c_bias = np.sum(tw * w_noise * x_grid) / np.sum(tw * w_noise)

    # Mean and variance of p_h1(X) under pure noise H0
    dx = x_grid[1] - x_grid[0]
    p_null_mean = np.sum(tw * p_h1 * exp_x) * dx
    p_null_var = np.sum(tw * ((p_h1 - p_null_mean) ** 2) * exp_x) * dx
    return float(c_bias), float(p_null_mean), float(p_null_var)


def _estimate_noise_psd(
    P: np.ndarray, freqs: np.ndarray, eps: float
) -> np.ndarray:
    """Estimate unbiased stationary noise PSD from power spectrogram P (F, T)."""
    n_bins, n_frames = P.shape
    frame_energy = np.mean(P, axis=0)

    # Exclude STFT zero-padded boundary frames and digital-silence padding
    valid_mask = np.ones(n_frames, dtype=bool)
    if n_frames > 8:
        valid_mask[:2] = False
        valid_mask[-2:] = False
    med_energy = float(np.median(frame_energy[valid_mask]))
    if med_energy > 0.0:
        valid_mask &= frame_energy > (1e-6 * med_energy)
    if int(np.sum(valid_mask)) < 4:
        valid_mask = np.ones(n_frames, dtype=bool)

    P_valid = P[:, valid_mask]
    T_valid = P_valid.shape[1]

    # Initial estimate: quietest 20% frames bounded by unbiased 20th-percentile
    fe_valid = frame_energy[valid_mask]
    if T_valid >= 5:
        fe_smooth = ndimage.uniform_filter1d(fe_valid, size=3, mode="nearest")
    else:
        fe_smooth = fe_valid

    n_quiet = min(T_valid, max(4, int(0.20 * T_valid)))
    quiet_idx = np.argpartition(fe_smooth, n_quiet - 1)[:n_quiet]
    lambda_quiet = np.mean(P_valid[:, quiet_idx], axis=1)
    lambda_q20 = np.percentile(P_valid, 20.0, axis=1) / (-np.log(0.80))
    lambda_d = np.maximum(np.minimum(lambda_quiet, 1.25 * lambda_q20), eps)

    # Iterative unbiased MMSE-SPP refinement
    xi_h1 = 10.0  # 10 dB fixed H1 prior SNR
    q_prior = 0.5
    c_bias, p_null_mean, p_null_var = _compute_mmse_spp_null_stats(xi_h1, q_prior)
    c_exp = xi_h1 / (1.0 + xi_h1)
    factor = ((1.0 - q_prior) / q_prior) * (1.0 + xi_h1)

    p_h1 = np.zeros_like(P_valid)
    for _ in range(12):
        gamma_est = P_valid / np.maximum(lambda_d[:, None], eps)
        arg = np.clip(-gamma_est * c_exp, -60.0, 0.0)
        p_h1 = 1.0 / (1.0 + factor * np.exp(arg))
        w_noise = 1.0 - p_h1
        w_sum = np.sum(w_noise, axis=1)
        new_lambda = np.where(
            w_sum > 2.0,
            np.sum(w_noise * P_valid, axis=1) / (np.maximum(w_sum, eps) * c_bias),
            lambda_d,
        )
        lambda_d = np.maximum(new_lambda, eps)

    # If sufficient verified noise-only frames exist, average raw power across them
    # for zero speech-leakage and zero truncation bias
    band_mask = (freqs >= 150.0) & (freqs <= min(8500.0, float(freqs[-1])))
    if int(np.sum(band_mask)) < 8:
        band_mask = np.ones(n_bins, dtype=bool)
    n_band = int(np.sum(band_mask))
    frame_spp = np.mean(p_h1[band_mask, :], axis=0)
    spp_thresh = p_null_mean + 3.5 * np.sqrt(p_null_var / max(n_band, 1))
    noise_frames = frame_spp <= spp_thresh

    if int(np.sum(noise_frames)) >= max(8, int(0.08 * T_valid)):
        lambda_d = np.maximum(np.mean(P_valid[:, noise_frames], axis=1), eps)

    # Smooth noise PSD gently across frequency to reduce per-bin variance
    df = float(freqs[1] - freqs[0]) if n_bins > 1 else 21.5
    med_size = max(5, int(round(540.0 / df)) | 1)
    avg_size = max(3, int(round(320.0 / df)) | 1)
    med_size = min(med_size, n_bins if n_bins % 2 == 1 else max(1, n_bins - 1))
    avg_size = min(avg_size, n_bins)

    lambda_med = ndimage.median_filter(lambda_d, size=med_size, mode="reflect")
    lambda_smooth = ndimage.uniform_filter1d(lambda_med, size=avg_size, mode="reflect")
    return np.maximum(lambda_smooth, eps)


def _log_ramp(z: np.ndarray, z_min: float, z_max: float) -> np.ndarray:
    """Log-linear mapping from [z_min, z_max] to [0, 1]."""
    z_safe = np.maximum(z, 1e-12)
    return np.clip(np.log(z_safe / z_min) / np.log(z_max / z_min), 0.0, 1.0)


def denoise_channel(x: np.ndarray, sr: int) -> np.ndarray:
    """Denoise a single-channel speech signal while preserving exact length."""
    n_samples = len(x)
    if n_samples == 0:
        return x.copy()
    if float(np.max(np.abs(x))) < 1e-10:
        return np.zeros(n_samples, dtype=np.float64)

    # Remove DC offset
    x_in = x.astype(np.float64) - float(np.mean(x))

    # Choose ~46 ms analysis window (1024 at 22,050 Hz) for harmonic resolution
    n_fft = int(2 ** np.round(np.log2(max(256.0, sr * 0.046))))
    n_fft = int(np.clip(n_fft, 256, 2048))
    hop = n_fft // 4

    if n_samples < n_fft:
        x_proc = np.pad(x_in, (0, n_fft - n_samples), mode="constant")
    else:
        x_proc = x_in

    freqs, _, Zxx = signal.stft(
        x_proc,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        boundary="zeros",
        padded=True,
    )

    P = (Zxx.real ** 2) + (Zxx.imag ** 2)
    n_bins, n_frames = P.shape
    eps = 1e-12 * max(float(np.mean(P)), 1e-12)

    # 1. Estimate unbiased noise PSD
    noise_psd = _estimate_noise_psd(P, freqs, eps)

    # 2. Decision-Directed (DD) a priori SNR with MMSE-LSA gain recursion
    dt = hop / float(sr)
    alpha_dd = float(np.clip(np.exp(-dt / 0.28), 0.90, 0.98))  # ~0.96 at 11.6 ms
    xi_min = 10.0 ** (-22.0 / 10.0)
    xi_max = 10.0 ** (35.0 / 10.0)
    gamma_max = 1000.0
    g_min = 10.0 ** (-25.0 / 20.0)  # -25 dB floor: clean pauses without pumping

    gamma = np.clip(P / np.maximum(noise_psd[:, None], eps), 1e-10, gamma_max)
    xi_dd = np.empty_like(gamma)

    prev_post_xi = np.zeros(n_bins, dtype=np.float64)
    for t in range(n_frames):
        g_t = gamma[:, t]
        inst_xi = np.maximum(g_t - 1.0, 0.0)
        if t == 0:
            xi_t = np.clip((1.0 - alpha_dd) * inst_xi, xi_min, xi_max)
        else:
            xi_t = np.clip(
                alpha_dd * prev_post_xi + (1.0 - alpha_dd) * inst_xi,
                xi_min,
                xi_max,
            )
        ratio_t = xi_t / (1.0 + xi_t)
        nu_t = np.clip(ratio_t * g_t, 1e-10, 700.0)
        G_t = np.clip(ratio_t * np.exp(0.5 * special.exp1(nu_t)), g_min, 1.0)
        xi_dd[:, t] = xi_t
        prev_post_xi = (G_t ** 2) * g_t

    # 3. Onset-aware Two-Step Noise Reduction (TSNR) refinement
    # Eliminates 1-frame DD lag on plosives/consonants without destabilizing vowels
    g_wiener = xi_dd / (1.0 + xi_dd)
    xi_tsnr = np.clip(
        0.98 * (g_wiener ** 2) * gamma + 0.02 * np.maximum(gamma - 1.0, 0.0),
        xi_min,
        xi_max,
    )
    xi_final = np.where(
        xi_tsnr > xi_dd,
        0.35 * xi_dd + 0.65 * xi_tsnr,
        0.70 * xi_dd + 0.30 * xi_tsnr,
    )
    xi_final = np.clip(xi_final, xi_min, xi_max)

    # 4. Multi-scale OM-LSA Speech Presence Probability (with HF fricative protection)
    zeta = ndimage.convolve1d(
        xi_dd, weights=np.array([0.25, 0.50, 0.25]), axis=1, mode="nearest"
    )

    df = float(freqs[1] - freqs[0]) if n_bins > 1 else 21.5
    w_loc = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    zeta_local = ndimage.convolve1d(zeta, weights=w_loc, axis=0, mode="reflect")

    glob_len = max(5, int(round(650.0 / df)) | 1)
    w_glob = signal.windows.hann(glob_len + 2)[1:-1]
    w_glob /= np.sum(w_glob)
    zeta_global = ndimage.convolve1d(zeta, weights=w_glob, axis=0, mode="reflect")

    low_band = (freqs >= 100.0) & (freqs <= 4000.0)
    high_band = (freqs > 4000.0) & (freqs <= min(10500.0, float(freqs[-1])))
    if np.any(low_band) and np.any(high_band):
        zeta_low = np.mean(zeta[low_band, :], axis=0)
        zeta_high = np.mean(zeta[high_band, :], axis=0)
        zeta_frame = np.maximum(zeta_low, zeta_high)
    elif np.any(low_band):
        zeta_frame = np.mean(zeta[low_band, :], axis=0)
    else:
        zeta_frame = np.mean(zeta, axis=0)

    # Calibrate SPP thresholds to the analytical pure-noise baseline of xi_dd
    noise_xi_base = (1.0 - alpha_dd) * np.exp(-1.0) + alpha_dd * (g_min ** 2)
    p_local = _log_ramp(zeta_local, 4.5 * noise_xi_base, 22.0 * noise_xi_base)
    p_global = _log_ramp(zeta_global, 2.8 * noise_xi_base, 14.0 * noise_xi_base)
    p_frame = _log_ramp(zeta_frame, 2.0 * noise_xi_base, 7.0 * noise_xi_base)

    # Below 2.5 kHz: prioritize harmonic separation (P_local * P_global).
    # Above 4.0 kHz: preserve diffuse broadband fricatives (/s/, /f/, /sh/, /th/).
    fric_ramp = np.clip((freqs - 2500.0) / 1500.0, 0.0, 1.0)
    w_fric = 0.25 + 0.63 * fric_ramp
    p_spec = np.maximum(p_local * p_global, w_fric[:, None] * p_global)
    q_absence = np.clip(1.0 - p_spec * p_frame[None, :], 0.02, 0.996)

    # A posteriori speech presence probability p(k, t)
    ratio = xi_final / (1.0 + xi_final)
    nu = np.clip(ratio * gamma, 1e-10, 700.0)
    log_odds_h0 = np.log(q_absence / (1.0 - q_absence)) + np.log1p(xi_final) - nu
    p_spp = 1.0 / (1.0 + np.exp(np.clip(log_odds_h0, -60.0, 60.0)))

    # 5. OM-LSA log-spectral gain with gentle band-aware anti-musical-noise smoothing
    G_lsa = np.clip(ratio * np.exp(0.5 * special.exp1(nu)), g_min, 1.0)
    log_G = p_spp * np.log(G_lsa) + (1.0 - p_spp) * np.log(g_min)

    # Temporal-only smoothing for low/mid band (keeps harmonics razor-sharp)
    log_G_low = ndimage.convolve1d(
        log_G, weights=np.array([0.12, 0.76, 0.12]), axis=1, mode="nearest"
    )
    # Mild 2D smoothing for high band (eliminates high-frequency sparkle/musical noise)
    log_G_high = ndimage.gaussian_filter(log_G, sigma=(0.7, 0.7), mode="nearest")
    hf_blend = np.clip((freqs - 3000.0) / 1000.0, 0.0, 1.0)[:, None]
    log_G_smooth = (1.0 - hf_blend) * log_G_low + hf_blend * log_G_high

    G = np.clip(np.exp(log_G_smooth), g_min, 1.0)

    # Gentle sub-speech rumble taper below 70 Hz (human f0 >= ~75 Hz)
    sub_taper = np.where(
        freqs < 70.0,
        0.5 * (1.0 - np.cos(np.pi * freqs / 70.0)),
        1.0,
    )
    G *= sub_taper[:, None]

    # 6. Synthesize time-domain signal with exact original phase & length
    _, y_proc = signal.istft(
        G * Zxx,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        nfft=n_fft,
        boundary=True,
    )

    if len(y_proc) < n_samples:
        y_out = np.pad(y_proc, (0, n_samples - len(y_proc)), mode="constant")
    else:
        y_out = y_proc[:n_samples]

    return np.clip(y_out, -1.0, 1.0)


def denoise_wav(in_wav: str, out_wav: str) -> None:
    """Read input WAV, denoise all channels, and save PCM_16 output WAV."""
    audio, sr = sf.read(in_wav, dtype="float64", always_2d=False)

    if audio.ndim == 1:
        cleaned = denoise_channel(audio, sr)
    else:
        cleaned = np.column_stack(
            [denoise_channel(audio[:, ch], sr) for ch in range(audio.shape[1])]
        )

    out_dir = os.path.dirname(os.path.abspath(out_wav))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    sf.write(out_wav, cleaned, sr, subtype="PCM_16")


def main() -> None:
    if len(sys.argv) != 3:
        sys.stderr.write(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>\n")
        sys.exit(1)
    denoise_wav(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()