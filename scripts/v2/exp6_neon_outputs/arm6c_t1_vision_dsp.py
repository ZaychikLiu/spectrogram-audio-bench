#!/usr/bin/env python3
"""
Spectrogram-tailored denoiser for English speech corrupted by stationary
broadband white noise (voiced harmonics ~150-3200 Hz, fricatives up to ~8000 Hz,
speech-free noise-only upper band >8050 Hz).

Usage:
    python script.py <in_wav> <out_wav>
"""

import sys
import numpy as np
import soundfile as sf
from scipy import ndimage, signal, special


def _smooth_noise_psd(psd: np.ndarray, freqs: np.ndarray, hp_hz: float) -> np.ndarray:
    """Smooth broadband noise PSD across frequency above the HPF transition."""
    out = psd.copy()
    passband = freqs >= max(hp_hz * 1.4, 95.0)
    if np.sum(passband) >= 15:
        pb = ndimage.median_filter(out[passband], size=11, mode="nearest")
        pb = ndimage.gaussian_filter1d(pb, sigma=4.0, mode="nearest")
        out[passband] = pb
    return np.maximum(out, 1e-12)


def _tsnr_mmse_lsa_pass(
    gamma: np.ndarray,
    alpha: float = 0.96,
    beta: float = 0.96,
    xi_min: float = 10.0 ** (-2.3),
    g_min: float = 10.0 ** (-26.0 / 20.0),
) -> np.ndarray:
    """Single-direction Two-Step Noise Reduction (TSNR) with Ephraim-Malah MMSE-LSA."""
    n_freqs, n_frames = gamma.shape
    gain_out = np.empty((n_freqs, n_frames), dtype=np.float64)
    prev_snr = np.full(n_freqs, xi_min, dtype=np.float64)

    for t in range(n_frames):
        g_t = gamma[:, t]
        g_excess = np.maximum(g_t - 1.0, 0.0)

        # Step 1: Decision-Directed a priori SNR & MMSE-LSA gain
        xi_dd = np.maximum(alpha * prev_snr + (1.0 - alpha) * g_excess, xi_min)
        r_dd = xi_dd / (1.0 + xi_dd)
        v_dd = np.clip(r_dd * g_t, 1e-8, 500.0)
        g_dd = np.clip(r_dd * np.exp(0.5 * special.exp1(v_dd)), g_min, 1.0)

        # Step 2: TSNR refinement to eliminate DD onset lag while avoiding musical noise
        xi_tsnr = np.maximum(
            beta * (g_dd * g_dd) * g_t + (1.0 - beta) * g_excess,
            xi_min,
        )
        r_tsnr = xi_tsnr / (1.0 + xi_tsnr)
        v_tsnr = np.clip(r_tsnr * g_t, 1e-8, 500.0)
        g_tsnr = np.clip(r_tsnr * np.exp(0.5 * special.exp1(v_tsnr)), g_min, 1.0)

        gain_out[:, t] = g_tsnr
        prev_snr = (g_dd * g_dd) * g_t

    return gain_out


def denoise_channel(x: np.ndarray, sr: int) -> np.ndarray:
    """Denoise a single audio channel while preserving exact length and passband gain."""
    orig_len = len(x)
    if orig_len < 16 or np.max(np.abs(x)) < 1e-12:
        return np.clip(x.astype(np.float64, copy=True), -1.0, 1.0)

    # 1. Remove DC offset and sub-speech rumble (<65 Hz) with zero-phase HPF
    y = x.astype(np.float64, copy=True) - float(np.mean(x))
    nyq = 0.5 * sr
    hp_hz = 65.0
    if orig_len > 32 and hp_hz < 0.25 * nyq:
        sos_hp = signal.butter(2, hp_hz / nyq, btype="highpass", output="sos")
        y = signal.sosfiltfilt(sos_hp, y)

    # 2. Exact-COLA/WOLA STFT (32 ms periodic Hann window, 75% overlap, 1024-pt FFT @ 22.05 kHz)
    hop = max(16, int(round(0.008 * sr)))
    nperseg = 4 * hop
    if nperseg > orig_len:
        nperseg = max(16, (orig_len // 4) * 4)
        hop = max(4, nperseg // 4)
    noverlap = nperseg - hop
    nfft = 1 << int(np.ceil(np.log2(max(nperseg, 1024 if sr >= 16000 else nperseg))))

    freqs, _, Zxx = signal.stft(
        y,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary="zeros",
        padded=True,
    )
    power = np.abs(Zxx) ** 2
    n_freqs, n_frames = power.shape

    # 3. Two-pass unbiased stationary noise PSD estimation from speech-band quiet frames
    speech_hi = min(7950.0, 0.90 * nyq)
    speech_band = (freqs >= 100.0) & (freqs <= speech_hi)
    if not np.any(speech_band):
        speech_band = np.ones(n_freqs, dtype=bool)

    frame_energy = np.mean(power[speech_band, :], axis=0)
    frame_energy_sm = ndimage.median_filter(frame_energy, size=min(3, n_frames))
    e_p10 = np.percentile(frame_energy_sm, 10)
    quiet_mask = frame_energy_sm <= 1.35 * e_p10
    min_quiet = max(8, int(0.12 * n_frames))
    if np.sum(quiet_mask) < min_quiet:
        idx = np.argsort(frame_energy_sm)[: min(min_quiet, n_frames)]
        quiet_mask = np.zeros(n_frames, dtype=bool)
        quiet_mask[idx] = True

    noise_psd_1 = _smooth_noise_psd(np.mean(power[:, quiet_mask], axis=1), freqs, hp_hz)

    post_snr_frame = np.mean(
        power[speech_band, :] / np.maximum(noise_psd_1[speech_band, None], 1e-12),
        axis=0,
    )
    post_snr_sm = ndimage.median_filter(post_snr_frame, size=min(3, n_frames))
    pure_noise_mask = post_snr_sm <= 1.35
    if np.sum(pure_noise_mask) >= max(10, int(0.08 * n_frames)):
        noise_psd = _smooth_noise_psd(
            np.mean(power[:, pure_noise_mask], axis=1), freqs, hp_hz
        )
    else:
        noise_psd = noise_psd_1

    # 4. Bidirectional (zero-lag, tail-free) TSNR MMSE-LSA gain estimation
    noise_overest = 1.05
    gamma = np.clip(power / (noise_overest * noise_psd[:, None]), 1e-6, 1e4)
    g_fwd = _tsnr_mmse_lsa_pass(gamma)
    g_bwd = _tsnr_mmse_lsa_pass(gamma[:, ::-1])[:, ::-1]
    gain = np.sqrt(g_fwd * g_bwd)

    # 5. Band-aware gain smoothing: preserve sharp harmonics (<3.3 kHz),
    #    smooth diffuse fricatives (3.3-8.0 kHz) to suppress residual musicality
    gain_harm = ndimage.gaussian_filter(gain, sigma=(0.35, 0.60), mode="nearest")
    gain_fric = ndimage.gaussian_filter(gain, sigma=(1.00, 0.80), mode="nearest")
    blend = np.clip((freqs - 3100.0) / 400.0, 0.0, 1.0)[:, None]
    gain = (1.0 - blend) * gain_harm + blend * gain_fric

    # 6. Smooth raised-cosine band masks: zero sub-speech (<40 Hz) and speech-free (>8.45 kHz) noise
    t_hp = np.clip((freqs - 40.0) / 35.0, 0.0, 1.0)
    hp_mask = 0.5 * (1.0 - np.cos(np.pi * t_hp))
    gain *= hp_mask[:, None]

    if nyq > 8500.0:
        t_lp = np.clip((freqs - 8000.0) / 450.0, 0.0, 1.0)
        lp_mask = 0.5 * (1.0 + np.cos(np.pi * t_lp))
        gain *= lp_mask[:, None]

    # 7. Reconstruct waveform with exact original length
    _, y_enh = signal.istft(
        Zxx * gain,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary=True,
    )
    y_enh = np.real(y_enh[:orig_len])
    if len(y_enh) < orig_len:
        y_enh = np.pad(y_enh, (0, orig_len - len(y_enh)))

    return np.clip(y_enh, -1.0, 1.0)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("Usage: python script.py <in_wav> <out_wav>")

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    audio, sr = sf.read(in_wav, dtype="float64", always_2d=False)

    if audio.ndim == 1:
        out = denoise_channel(audio, sr)
    else:
        out = np.column_stack(
            [denoise_channel(audio[:, ch], sr) for ch in range(audio.shape[1])]
        )

    sf.write(out_wav, out, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()