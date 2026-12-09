#!/usr/bin/env python3
"""
Spectrogram-tailored stationary broadband speech denoiser.

Designed from visual spectrogram inspection (sr=22050 Hz):
- Stationary broadband white-like noise across 0-11025 Hz with clean leading/trailing
  margins and inter-word pauses.
- Voiced speech harmonics concentrated in ~100-3500 Hz.
- Unvoiced fricative/sibilant columns extending from ~2500 Hz up to ~7800-8000 Hz.
- Pure out-of-band noise above ~8000 Hz and below ~80 Hz.

Pipeline:
1. Zero-phase 80 Hz high-pass filter to remove sub-fundamental DC/rumble before analysis.
2. Unbiased stationary noise PSD estimation from interior silence frames detected via
   a smoothed speech-band (120-7800 Hz) energy envelope, with mild spectral smoothing.
3. Decision-Directed + blended Two-Step MMSE Log-Spectral Amplitude (Ephraim-Malah)
   estimation to suppress stationary broadband noise without musical noise.
4. Band-aware Optimally Modified LSA (OM-LSA) speech presence probability:
   - Compact local smoothing below ~2800 Hz to preserve narrowband harmonic ridges
     while attenuating inter-harmonic valleys.
   - Vertical-band smoothing across 2600-8000 Hz to retain diffuse fricative columns.
5. Smooth gain roll-off above ~7900 Hz and below ~80 Hz, followed by zero-phase
   80-8000 Hz bandpass cleanup after ISTFT, preserving exact length, sample rate,
   and PCM_16 encoding.
"""

import sys
import numpy as np
import librosa
import soundfile as sf
from scipy import ndimage, signal
from scipy.special import exp1


def _zero_phase_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Apply zero-phase SOS filtering safely for any signal length."""
    if x.size <= 64:
        return x.copy()
    return signal.sosfiltfilt(sos, x)


def _estimate_stationary_noise_psd(
    power_spec: np.ndarray,
    freqs: np.ndarray,
) -> np.ndarray:
    """Estimate stationary noise PSD from interior silence frames."""
    n_freq, n_frames = power_spec.shape
    speech_band = (freqs >= 120.0) & (freqs <= 7800.0)
    if not np.any(speech_band):
        speech_band = np.ones(n_freq, dtype=bool)

    frame_energy = np.mean(power_spec[speech_band, :], axis=0)
    smooth_len = min(5, max(1, n_frames))
    smooth_energy = ndimage.uniform_filter1d(frame_energy, size=smooth_len, mode="nearest")

    # Stationary noise floor from quietest 10% of smoothed frames; capture all silence frames
    e_floor = np.percentile(smooth_energy, 10.0)
    noise_mask = smooth_energy <= (1.35 * e_floor)

    # Erode only boundaries adjacent to speech frames (preserve leading/trailing margins)
    if n_frames >= 12:
        eroded = ndimage.binary_erosion(
            noise_mask,
            structure=np.ones(5, dtype=bool),
            border_value=1,
        )
        if np.sum(eroded) >= max(8, int(0.06 * n_frames)):
            noise_mask = eroded

    # Fallback if utterance has very few pauses
    min_frames = min(n_frames, max(6, int(0.10 * n_frames)))
    if np.sum(noise_mask) < min_frames:
        idx = np.argsort(smooth_energy)[:min_frames]
        noise_mask = np.zeros(n_frames, dtype=bool)
        noise_mask[idx] = True

    noise_frames = power_spec[:, noise_mask]
    psd_mean = np.mean(noise_frames, axis=1)
    # Exponential-distribution median-to-mean correction guards against stray speech leakage
    psd_med_corr = np.median(noise_frames, axis=1) / np.log(2.0)
    psd_noise = np.minimum(psd_mean, 1.15 * psd_med_corr)

    # Light spectral smoothing above 150 Hz lowers estimation variance for broadband noise
    high_idx = freqs >= 150.0
    if np.sum(high_idx) >= 5:
        psd_noise[high_idx] = ndimage.uniform_filter1d(
            psd_noise[high_idx], size=5, mode="nearest"
        )

    floor_eps = max(1e-12, 1e-10 * float(np.max(power_spec)))
    return np.maximum(psd_noise, floor_eps)


def _denoise_channel(y: np.ndarray, sr: int) -> np.ndarray:
    """Denoise a single 1D audio channel while preserving exact sample count."""
    n_samples = y.shape[0]
    y_work = np.asarray(y, dtype=np.float64)

    if n_samples == 0 or float(np.max(np.abs(y_work))) < 1e-10:
        return np.zeros(n_samples, dtype=np.float64)

    nyq = 0.5 * sr
    hp_hz = 80.0
    lp_hz = min(8000.0, 0.90 * nyq)

    # 1. Remove sub-fundamental DC/rumble before STFT analysis
    if hp_hz < 0.45 * sr:
        sos_hp = signal.butter(4, hp_hz / nyq, btype="highpass", output="sos")
        y_hp = _zero_phase_filter(y_work, sos_hp)
    else:
        y_hp = y_work

    # 2. STFT (~23.2 ms window, 75% overlap, 21.5 Hz bin resolution at sr=22050)
    hop_length = max(64, int(round(0.0058 * sr)) // 16 * 16)
    win_length = hop_length * 4
    n_fft = 1 << (win_length * 2 - 1).bit_length()

    stft = librosa.stft(
        y_hp,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
    )
    power = (stft.real ** 2) + (stft.imag ** 2)
    n_freq, n_frames = power.shape
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # 3. Stationary noise PSD estimation
    psd_noise = _estimate_stationary_noise_psd(power, freqs)
    eps = max(1e-12, 1e-10 * float(np.max(power)))

    # 4. Decision-Directed MMSE-LSA (Ephraim-Malah) -> suppresses musical noise
    alpha_dd = 0.98
    xi_min = 10.0 ** (-2.2)      # -22 dB a priori SNR floor
    g_min = 10.0 ** (-26.0 / 20.0)  # -26 dB gain floor (clean silence without gating)

    gamma = np.clip(power / (psd_noise[:, None] + eps), 1e-10, 1e4)
    xi_dd = np.empty_like(gamma)
    g_dd = np.empty_like(gamma)

    prev_clean_psd = np.zeros(n_freq, dtype=np.float64)
    for m in range(n_frames):
        gm = gamma[:, m]
        if m == 0:
            xi_m = np.maximum((1.0 - alpha_dd) * np.maximum(gm - 1.0, 0.0), xi_min)
        else:
            xi_m = (
                alpha_dd * (prev_clean_psd / (psd_noise + eps))
                + (1.0 - alpha_dd) * np.maximum(gm - 1.0, 0.0)
            )
            xi_m = np.maximum(xi_m, xi_min)
        xi_dd[:, m] = xi_m

        ratio = xi_m / (1.0 + xi_m)
        v = np.clip(ratio * gm, 1e-10, 700.0)
        g_m = np.clip(ratio * np.exp(0.5 * exp1(v)), g_min, 1.0)
        g_dd[:, m] = g_m
        prev_clean_psd = (g_m ** 2) * power[:, m]

    # Blended two-step refinement reduces 1-frame DD onset/offset lag without variance spike
    xi_tsnr = np.maximum(0.5 * xi_dd + 0.5 * (g_dd ** 2) * gamma, xi_min)
    ratio2 = xi_tsnr / (1.0 + xi_tsnr)
    v2 = np.clip(ratio2 * gamma, 1e-10, 700.0)
    g_lsa = np.clip(ratio2 * np.exp(0.5 * exp1(v2)), g_min, 1.0)

    # 5. Band-aware OM-LSA speech presence probability
    # Compact smoothing tracks narrowband harmonics (<~2800 Hz)
    xi_local = ndimage.uniform_filter(xi_tsnr, size=(3, 5), mode="nearest")
    # Wider vertical smoothing captures broadband diffuse fricative columns (2500-8000 Hz)
    xi_fric = ndimage.uniform_filter(xi_tsnr, size=(15, 3), mode="nearest")

    fric_blend = np.clip((freqs - 2600.0) / 600.0, 0.0, 1.0)[:, None]
    xi_band = (1.0 - fric_blend) * xi_local + fric_blend * np.maximum(xi_local, 1.25 * xi_fric)
    xi_band_db = 10.0 * np.log10(np.maximum(xi_band, 1e-10))

    spp = 1.0 / (1.0 + np.exp(-np.clip((xi_band_db + 8.0) / 2.5, -30.0, 30.0)))
    gain = np.power(g_lsa, spp) * np.power(g_min, 1.0 - spp)

    # Smooth spectral taper outside visually observed speech band (~80-8000 Hz)
    low_taper = np.where(
        freqs < 50.0,
        0.0,
        np.where(
            freqs < 90.0,
            0.5 * (1.0 - np.cos(np.pi * (freqs - 50.0) / 40.0)),
            1.0,
        ),
    )
    high_taper = np.where(
        freqs <= 7800.0,
        1.0,
        np.where(
            freqs < 8300.0,
            0.5 * (1.0 + np.cos(np.pi * (freqs - 7800.0) / 500.0)),
            0.0,
        ),
    )
    gain *= (low_taper * high_taper)[:, None]

    # Very light temporal smoothing prevents abrupt frame-to-frame gain steps
    if n_frames > 3:
        gain = ndimage.gaussian_filter1d(gain, sigma=0.6, axis=1, mode="nearest")
    gain = np.clip(gain, 0.0, 1.0)

    # 6. Inverse STFT preserving exact sample count
    y_out = librosa.istft(
        stft * gain,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
        length=n_samples,
    )

    # 7. Final zero-phase bandpass cleanup (80-8000 Hz) to eliminate any ISTFT out-of-band leakage
    if hp_hz < lp_hz < nyq:
        sos_bp = signal.butter(4, [hp_hz / nyq, lp_hz / nyq], btype="bandpass", output="sos")
        y_out = _zero_phase_filter(y_out, sos_bp)

    return np.clip(y_out, -1.0, 1.0)


def denoise_file(in_wav: str, out_wav: str) -> None:
    audio, sr = sf.read(in_wav, dtype="float64", always_2d=False)

    if audio.ndim == 1:
        cleaned = _denoise_channel(audio, sr)
    else:
        cleaned = np.column_stack(
            [_denoise_channel(audio[:, ch], sr) for ch in range(audio.shape[1])]
        )

    sf.write(out_wav, cleaned, sr, subtype="PCM_16")


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)
    denoise_file(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()