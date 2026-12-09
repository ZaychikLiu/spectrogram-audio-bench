#!/usr/bin/env python3
"""Pure-DSP speech enhancement (OM-LSA + frequency-adaptive SPP + adaptive DD).

Designed for 22,050 Hz mono English speech corrupted by broadband Gaussian white
noise (~8 dB SNR), preserving speech harmonics, >4 kHz fricatives/consonants,
natural voice timbre, and exact sample count/rate (PCM_16) without musical noise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import convolve1d
from scipy.signal.windows import hann
from scipy.special import exp1


def _hann_kernel(length: int) -> np.ndarray:
    """Return a normalized symmetric non-zero Hann smoothing kernel."""
    n = max(1, int(length))
    if n == 1:
        return np.ones(1, dtype=np.float64)
    k = hann(n + 2, sym=True)[1:-1]
    return k / np.sum(k)


def _smoothstep(x: np.ndarray | float, lo: np.ndarray | float, hi: np.ndarray | float) -> np.ndarray | float:
    """Smooth cubic Hermite ramp mapped to [0, 1]."""
    t = np.clip((x - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _stft_analysis(
    x: np.ndarray,
    win_len: int,
    hop_len: int,
    n_fft: int,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Compute unit-white-noise-variance STFT with boundary padding."""
    orig_len = x.shape[0]
    pad_left = win_len
    total_min = pad_left + orig_len + win_len
    n_hops = int(np.ceil((total_min - win_len) / hop_len))
    padded_len = win_len + n_hops * hop_len
    pad_right = padded_len - pad_left - orig_len

    pad_mode = "reflect" if orig_len > max(pad_left, pad_right) else "constant"
    x_pad = np.pad(x, (pad_left, pad_right), mode=pad_mode)

    win = np.sqrt(hann(win_len, sym=False)).astype(np.float64)
    w_norm = float(np.sqrt(np.sum(win * win)))

    starts = np.arange(0, padded_len - win_len + 1, hop_len, dtype=np.int64)
    idx = starts[:, None] + np.arange(win_len, dtype=np.int64)[None, :]
    frames = x_pad[idx] * win[None, :]
    Y = np.fft.rfft(frames, n=n_fft, axis=1) / w_norm
    return Y, win, w_norm, pad_left, padded_len


def _istft_synthesis(
    S_hat: np.ndarray,
    win: np.ndarray,
    w_norm: float,
    hop_len: int,
    n_fft: int,
    pad_left: int,
    padded_len: int,
    orig_len: int,
) -> np.ndarray:
    """Exact weighted overlap-add synthesis trimmed to original sample count."""
    win_len = win.shape[0]
    win_sq = win * win
    rec_frames = np.fft.irfft(S_hat * w_norm, n=n_fft, axis=1)[:, :win_len] * win[None, :]

    y_pad = np.zeros(padded_len, dtype=np.float64)
    w_acc = np.zeros(padded_len, dtype=np.float64)
    for m in range(rec_frames.shape[0]):
        s = m * hop_len
        y_pad[s : s + win_len] += rec_frames[m]
        w_acc[s : s + win_len] += win_sq

    y_pad /= np.maximum(w_acc, 1e-12)
    return y_pad[pad_left : pad_left + orig_len]


def _estimate_noise_psd(P: np.ndarray, freqs: np.ndarray, sr: int) -> np.ndarray:
    """Estimate stationary/white noise PSD robustly across 5 frequency bands."""
    M, K = P.shape
    scale = sr / 22050.0
    edges = np.array([0.0, 1000.0, 2500.0, 4500.0, 7500.0], dtype=np.float64) * scale
    edges = np.append(edges, freqs[-1] + 1.0)

    k_t = _hann_kernel(5)
    lambda_raw = np.zeros(K, dtype=np.float64)
    band_medians = []
    band_masks = []

    for b in range(5):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not np.any(mask):
            continue
        band_masks.append(mask)
        n_b = int(np.sum(mask))

        E_b = np.mean(P[:, mask], axis=1)
        E_sm = convolve1d(E_b, k_t, axis=0, mode="nearest") if M >= 5 else E_b
        sigma_b = float(np.sqrt(1.3 / max(n_b, 1)))

        ref = float(np.percentile(E_sm, 5))
        qmask1 = E_sm <= ref * (1.0 + 6.0 * sigma_b)
        if int(np.sum(qmask1)) < min(5, M):
            order = np.argsort(E_sm)
            qmask1 = np.zeros(M, dtype=bool)
            qmask1[order[: max(1, min(M, max(5, M // 12)))]] = True

        mu = float(np.median(E_sm[qmask1]))
        qmask2 = E_sm <= mu * (1.0 + 3.5 * sigma_b)
        if int(np.sum(qmask2)) < min(5, M):
            qmask2 = qmask1

        band_psd = np.mean(P[qmask2][:, mask], axis=0)
        lambda_raw[mask] = band_psd
        band_medians.append(float(np.median(band_psd)))

    # Guard against continuous-speech files with zero silent frames in low bands:
    # check against bias-corrected long-time minimum statistics and high-band floor.
    if M >= 15 and len(band_medians) >= 3:
        P_long = convolve1d(P, _hann_kernel(min(15, M)), axis=0, mode="nearest")
        per_bin_floor = np.percentile(P_long, 5, axis=0) / 0.365
        hi_ref = float(np.median(band_medians[2:]))
        for idx, mask in enumerate(band_masks[:2]):
            if band_medians[idx] > 2.5 * hi_ref:
                ratio = float(np.percentile(lambda_raw[mask], 85) / np.maximum(np.percentile(lambda_raw[mask], 15), 1e-18))
                if ratio > 2.5:
                    lambda_raw[mask] = np.minimum(lambda_raw[mask], per_bin_floor[mask])
                    band_medians[idx] = float(np.median(lambda_raw[mask]))

    smooth_bins = max(5, int(round(450.0 / max(freqs[1] - freqs[0], 1.0))) | 1)
    lambda_smooth = convolve1d(lambda_raw, _hann_kernel(min(smooth_bins, K)), mode="reflect")

    # If subband medians confirm flat broadband white noise, stabilize with global median.
    if len(band_medians) >= 3:
        b_arr = np.maximum(np.array(band_medians, dtype=np.float64), 1e-18)
        if float(np.max(b_arr) / np.min(b_arr)) < 1.35:
            global_white = float(np.median(lambda_raw))
            lambda_smooth = 0.75 * global_white + 0.25 * lambda_smooth

    return np.maximum(lambda_smooth, 1e-18)


def _denoise_channel(x: np.ndarray, sr: int) -> np.ndarray:
    """Denoise a 1D speech signal using OM-LSA with frequency-adaptive SPP."""
    orig_len = x.shape[0]
    if orig_len == 0 or float(np.max(np.abs(x))) < 1e-12:
        return x.copy()

    win_len = max(64, int(round(0.03483 * sr / 4.0)) * 4)
    hop_len = win_len // 4
    n_fft = 1 << int(np.ceil(np.log2(max(win_len, 256))))

    Y, win, w_norm, pad_left, padded_len = _stft_analysis(x, win_len, hop_len, n_fft)
    M, K = Y.shape
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    P = np.real(Y) ** 2 + np.imag(Y) ** 2

    noise_psd = _estimate_noise_psd(P, freqs, sr)
    gamma = np.clip(P / noise_psd[None, :], 1e-8, 1e4)

    # Frequency-adaptive 2D smoothed SNR maps:
    # - Below ~3.2 kHz: narrow frequency kernel preserves pitch harmonics and valleys.
    # - Above ~4.0 kHz: wider kernel collapses white-noise variance to preserve soft fricatives.
    df = float(freqs[1] - freqs[0]) if K > 1 else 21.5
    n3 = max(3, int(round(65.0 / df)) | 1)
    n9 = max(5, int(round(195.0 / df)) | 1)
    n15 = max(7, int(round(325.0 / df)) | 1)
    n25 = max(11, int(round(540.0 / df)) | 1)

    k_f3 = _hann_kernel(min(n3, K))
    k_f9 = _hann_kernel(min(n9, K))
    k_f15 = _hann_kernel(min(n15, K))
    k_f25 = _hann_kernel(min(n25, K))

    g_f3 = convolve1d(gamma, k_f3, axis=1, mode="reflect")
    g_f9 = convolve1d(gamma, k_f9, axis=1, mode="reflect")
    g_f15 = convolve1d(gamma, k_f15, axis=1, mode="reflect")
    g_f25 = convolve1d(gamma, k_f25, axis=1, mode="reflect")

    w_hi_1d = np.clip((freqs - 3200.0) / 2200.0, 0.0, 1.0)
    w_hi = w_hi_1d[None, :]

    gamma_loc_f = (1.0 - w_hi) * g_f3 + w_hi * g_f15
    gamma_wide_f = (1.0 - w_hi) * g_f9 + w_hi * g_f25

    gamma_loc = convolve1d(gamma_loc_f, _hann_kernel(min(3, M)), axis=0, mode="nearest")
    gamma_wide = convolve1d(gamma_wide_f, _hann_kernel(min(5, M)), axis=0, mode="nearest")

    # Broadband frame activity over 6 coarse frequency bands (catches both low vowels & >4 kHz fricatives).
    band_edges = np.linspace(0, K, 7, dtype=int)
    band_means = [np.mean(gamma_wide[:, band_edges[i] : band_edges[i + 1]], axis=1) for i in range(6) if band_edges[i + 1] > band_edges[i]]
    frame_peak = np.max(np.stack(band_means, axis=0), axis=0)

    # Multi-scale context prior q(m, k)
    th_loc_lo = (1.0 - w_hi) * 1.30 + w_hi * 1.15
    th_loc_hi = (1.0 - w_hi) * 2.80 + w_hi * 2.10
    p_loc = 0.02 + 0.97 * _smoothstep(gamma_loc, th_loc_lo, th_loc_hi)

    th_w_lo = (1.0 - w_hi) * 1.45 + w_hi * 1.30
    th_w_hi = (1.0 - w_hi) * 2.50 + w_hi * 2.00
    p_wide = 0.02 + 0.97 * _smoothstep(gamma_wide, th_w_lo, th_w_hi)

    p_frame = 0.08 + 0.91 * _smoothstep(frame_peak, 1.38, 1.95)
    q = np.clip(p_loc * p_wide * p_frame[:, None], 1e-4, 0.98)

    # Adaptive Decision-Directed a priori SNR + posterior Speech Presence Probability
    xi = np.zeros((M, K), dtype=np.float64)
    p = np.zeros((M, K), dtype=np.float64)
    xi_ml = np.maximum(gamma_loc - 1.0, 0.0)

    alpha_max = (1.0 - w_hi_1d) * 0.94 + w_hi_1d * 0.86
    alpha_min = 0.35

    xi[0] = np.maximum(xi_ml[0], 1e-4)
    xi_c0 = np.maximum(xi[0], 1.2)
    nu_p0 = (xi_c0 / (1.0 + xi_c0)) * gamma_loc[0]
    inv_lr0 = ((1.0 - q[0]) / q[0]) * (1.0 + xi_c0) * np.exp(-np.minimum(nu_p0, 50.0))
    p[0] = 1.0 / (1.0 + inv_lr0)

    for m in range(1, M):
        xi_prev = xi[m - 1]
        xi_prev_wide = (1.0 - w_hi_1d) * convolve1d(xi_prev, k_f9, mode="reflect") + w_hi_1d * convolve1d(xi_prev, k_f25, mode="reflect")
        ref_wide = 1.0 + xi_prev_wide
        mismatch = np.abs(gamma_wide[m] - ref_wide) / np.maximum(gamma_wide[m], ref_wide)
        delta_gate = np.clip((mismatch - 0.28) / 0.40, 0.0, 1.0)
        alpha = alpha_max - (alpha_max - alpha_min) * delta_gate

        gw_prev = xi_prev / (1.0 + xi_prev)
        post_snr_prev = (gw_prev * gw_prev) * gamma_loc[m - 1] + 0.75 * p[m - 1] * gw_prev
        xi[m] = np.maximum(alpha * post_snr_prev + (1.0 - alpha) * xi_ml[m], 1e-4)

        xi_c = np.maximum(xi[m], 1.2)
        nu_p = (xi_c / (1.0 + xi_c)) * gamma_loc[m]
        inv_lr = ((1.0 - q[m]) / q[m]) * (1.0 + xi_c) * np.exp(-np.minimum(nu_p, 50.0))
        p[m] = 1.0 / (1.0 + inv_lr)

    # Optimally Modified Log-Spectral Amplitude (OM-LSA) gain
    g_min = 0.045
    xi_h1 = np.clip(xi / np.maximum(p, 0.35), 1e-4, 1e4)
    ratio = xi_h1 / (1.0 + xi_h1)
    nu = np.clip(ratio * gamma_loc, 1e-5, 50.0)
    G_H1 = np.clip(ratio * np.exp(0.5 * exp1(nu)), g_min, 1.0)
    G = (G_H1 ** p) * (g_min ** (1.0 - p))

    S_hat = G * Y
    return _istft_synthesis(S_hat, win, w_norm, hop_len, n_fft, pad_left, padded_len, orig_len)


def denoise_wav(in_wav: str, out_wav: str) -> None:
    """Read WAV, denoise speech cleanly, and write PCM_16 preserving exact length and SR."""
    data, sr = sf.read(in_wav, dtype="float64", always_2d=False)

    if data.ndim == 1:
        y = _denoise_channel(data, sr)
    elif data.ndim == 2 and data.shape[1] == 1:
        y = _denoise_channel(data[:, 0], sr)[:, None]
    else:
        y = np.column_stack([_denoise_channel(data[:, c], sr) for c in range(data.shape[1])])

    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak > 0.999:
        y = y * (0.999 / peak)

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), y, sr, subtype="PCM_16")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean broadband white-noise speech denoiser (OM-LSA).")
    parser.add_argument("in_wav", help="Input noisy WAV file path.")
    parser.add_argument("out_wav", help="Output denoised WAV file path (PCM_16).")
    args = parser.parse_args()
    denoise_wav(args.in_wav, args.out_wav)


if __name__ == "__main__":
    main()
