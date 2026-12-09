#!/usr/bin/env python3
"""Speech denoising script tailored for stationary broadband hiss with consonant preservation.

Usage:
    python script.py <in_wav> <out_wav>
"""

import sys
import numpy as np
import soundfile as sf
import librosa
from scipy import signal
from scipy.special import exp1
import noisereduce as nr


def _match_length(x: np.ndarray, target_len: int) -> np.ndarray:
    """Force 1D array to exact target sample count."""
    if len(x) > target_len:
        return x[:target_len]
    if len(x) < target_len:
        return np.pad(x, (0, target_len - len(x)), mode="constant")
    return x


def _highpass_subspeech(x: np.ndarray, sr: int, cutoff_hz: float = 75.0) -> np.ndarray:
    """Zero-phase Butterworth high-pass filter to remove DC offset and sub-speech rumble."""
    if sr <= 2000 or cutoff_hz >= 0.45 * sr or len(x) < 64:
        return x - np.mean(x)
    sos = signal.butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x)


def _select_noise_frames(mag: np.ndarray, n_fft: int) -> np.ndarray:
    """Identify noise-only STFT frame indices using low RMS energy and high spectral flatness."""
    n_frames = mag.shape[1]
    min_frames = max(6, int(0.08 * n_frames))

    rms = librosa.feature.rms(S=mag, frame_length=n_fft)[0]
    flatness = librosa.feature.spectral_flatness(S=mag)[0]
    rms_db = 20.0 * np.log10(rms + 1e-12)

    low_energy_thresh = np.percentile(rms_db, 18.0)
    low_energy_mask = rms_db <= low_energy_thresh

    if np.sum(low_energy_mask) >= min_frames:
        flat_thresh = np.percentile(flatness[low_energy_mask], 20.0)
        noise_mask = low_energy_mask & (flatness >= flat_thresh)
    else:
        noise_mask = low_energy_mask

    noise_idx = np.flatnonzero(noise_mask)
    if len(noise_idx) < min_frames:
        noise_idx = np.argsort(rms_db)[:min_frames]
        noise_idx.sort()
    return noise_idx


def _remove_stationary_tones(
    x: np.ndarray, sr: int, power: np.ndarray, noise_idx: np.ndarray, freqs: np.ndarray
) -> np.ndarray:
    """Surgically notch out any sharp stationary tonal peaks (>12 dB above local noise floor)."""
    if len(x) < 64 or len(noise_idx) < 4:
        return x

    # Unbiased median-based noise PSD estimator for complex Gaussian noise
    noise_psd = np.median(power[:, noise_idx], axis=1) / np.log(2.0)
    noise_db = 10.0 * np.log10(noise_psd + 1e-20)

    k = min(15, len(noise_db) if len(noise_db) % 2 == 1 else len(noise_db) - 1)
    if k < 5:
        return x

    baseline_db = signal.medfilt(noise_db, kernel_size=k)
    prominence_db = noise_db - baseline_db

    valid = (freqs >= 45.0) & (freqs <= 0.45 * sr) & (prominence_db > 12.0)
    cand_bins = np.flatnonzero(valid)
    if len(cand_bins) == 0:
        return x

    cand_bins = cand_bins[np.argsort(prominence_db[cand_bins])[::-1]]
    selected_freqs = []
    for b_idx in cand_bins:
        f0 = float(freqs[b_idx])
        if all(abs(f0 - sf0) >= 35.0 for sf0 in selected_freqs):
            selected_freqs.append(f0)
        if len(selected_freqs) >= 6:
            break

    y = x.copy()
    for f0 in selected_freqs:
        b, a = signal.iirnotch(f0, Q=35.0, fs=sr)
        y = signal.filtfilt(b, a, y)
    return y


def _extract_noise_clip(
    x: np.ndarray, sr: int, noise_idx: np.ndarray, n_frames: int, hop_length: int, n_fft: int
) -> np.ndarray | None:
    """Concatenate noise-only regions with short cosine tapers to avoid boundary clicks."""
    mask = np.zeros(n_frames, dtype=bool)
    mask[noise_idx] = True

    segments = []
    n_samples = len(x)
    fade_len = max(1, int(0.004 * sr))

    i = 0
    while i < n_frames:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n_frames and mask[j]:
            j += 1
        start = max(0, i * hop_length)
        end = min(n_samples, j * hop_length)
        if end - start >= hop_length:
            seg = x[start:end].copy()
            f = min(fade_len, len(seg) // 4)
            if f > 1:
                ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(f) / f))
                seg[:f] *= ramp
                seg[-f:] *= ramp[::-1]
            segments.append(seg)
        i = j

    if not segments:
        return None
    noise_clip = np.concatenate(segments)
    return noise_clip if len(noise_clip) >= n_fft else None


def _mmse_lsa_postfilter(
    y_stage1: np.ndarray,
    sr: int,
    noise_idx: np.ndarray,
    n_fft: int,
    hop_length: int,
    orig_len: int,
) -> np.ndarray:
    """Decision-Directed Ephraim-Malah MMSE-LSA refinement with high-frequency consonant protection."""
    eps = 1e-12
    S1 = librosa.stft(
        y_stage1,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=True,
    )
    mag1 = np.abs(S1)
    power1 = mag1 ** 2
    n_bins, n_frames = mag1.shape
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    valid_noise_idx = noise_idx[noise_idx < n_frames]
    if len(valid_noise_idx) < 2:
        valid_noise_idx = np.arange(min(4, n_frames))

    # Upper-trimmed mean of residual noise power per frequency bin
    noise_sorted = np.sort(power1[:, valid_noise_idx], axis=1)
    keep_n = max(1, int(0.85 * noise_sorted.shape[1]))
    lambda_d = np.mean(noise_sorted[:, :keep_n], axis=1) * 1.08

    # Gentle 3-tap frequency smoothing of noise PSD
    if n_bins >= 3:
        lam_pad = np.pad(lambda_d, (1, 1), mode="edge")
        lambda_d = 0.2 * lam_pad[:-2] + 0.6 * lam_pad[1:-1] + 0.2 * lam_pad[2:]
    lambda_d = np.maximum(lambda_d, eps)

    # Frame-level speech presence probability with fast attack (~15 ms) and gentle release (~70 ms)
    speech_bins = freqs >= 120.0
    if not np.any(speech_bins):
        speech_bins = np.ones(n_bins, dtype=bool)
    frame_snr_lin = np.sum(power1[speech_bins], axis=0) / (np.sum(lambda_d[speech_bins]) + eps)
    frame_snr_db = 10.0 * np.log10(np.maximum(frame_snr_lin, eps))

    attack_coeff = float(np.exp(-hop_length / max(1.0, 0.015 * sr)))
    release_coeff = float(np.exp(-hop_length / max(1.0, 0.070 * sr)))
    snr_smooth = np.empty_like(frame_snr_db)
    snr_smooth[0] = frame_snr_db[0]
    for t in range(1, n_frames):
        c = attack_coeff if frame_snr_db[t] > snr_smooth[t - 1] else release_coeff
        snr_smooth[t] = c * snr_smooth[t - 1] + (1.0 - c) * frame_snr_db[t]

    p_speech = 1.0 / (1.0 + np.exp(-np.clip((snr_smooth - 3.0) / 1.5, -20.0, 20.0)))

    # Protect high-frequency fricatives/sibilants (>3 kHz) during active speech while keeping pauses clean
    hf_weight = np.clip((freqs - 3000.0) / 1500.0, 0.0, 1.0)

    alpha_dd = 0.98
    xi_min = 10.0 ** (-2.5)
    G = np.empty_like(mag1)
    prev_clean_power = np.zeros(n_bins, dtype=np.float64)

    for t in range(n_frames):
        ps = p_speech[t]
        lam_t = lambda_d * (1.0 - 0.18 * ps * hf_weight)
        g_min_t = 0.035 + 0.045 * ps

        gamma = np.minimum(power1[:, t] / np.maximum(lam_t, eps), 1e4)
        if t == 0:
            xi = np.maximum(gamma - 1.0, xi_min)
        else:
            xi = alpha_dd * (prev_clean_power / np.maximum(lam_t, eps)) + (1.0 - alpha_dd) * np.maximum(
                gamma - 1.0, 0.0
            )
            xi = np.maximum(xi, xi_min)

        v = np.clip((xi / (1.0 + xi)) * gamma, 1e-10, 50.0)
        gain = (xi / (1.0 + xi)) * np.exp(0.5 * exp1(v))
        gain = np.clip(gain, g_min_t, 1.0)

        prev_clean_power = (gain * mag1[:, t]) ** 2
        G[:, t] = gain

    # Light frequency smoothing on gain map to suppress any isolated residual sparkle
    if n_bins >= 3:
        G_smooth = G.copy()
        G_smooth[1:-1, :] = 0.15 * G[:-2, :] + 0.70 * G[1:-1, :] + 0.15 * G[2:, :]
        G = G_smooth

    y_out = librosa.istft(
        G * S1,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=True,
        length=orig_len,
    )
    return _match_length(y_out, orig_len)


def denoise_channel(x: np.ndarray, sr: int) -> np.ndarray:
    """Full denoising pipeline for a single audio channel."""
    orig_len = len(x)
    if orig_len == 0 or np.max(np.abs(x)) < 1e-9:
        return np.zeros(orig_len, dtype=np.float64)

    # Choose STFT window (~21-32 ms) suited to speech formants and transient consonants
    target_n_fft = 512 if sr <= 18000 else 1024
    max_pow2 = 1 << max(6, int(np.floor(np.log2(max(64, orig_len)))))
    n_fft = min(target_n_fft, max_pow2)
    hop_length = max(16, n_fft // 4)

    # Stage 1: Zero-phase sub-speech high-pass filter (removes DC and rumble below 75 Hz)
    x_hp = _highpass_subspeech(x, sr, cutoff_hz=75.0)

    # Analyze STFT to locate clean noise-only frames and check for narrowband tones
    S0 = librosa.stft(
        x_hp,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=True,
    )
    mag0 = np.abs(S0)
    power0 = mag0 ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    noise_idx = _select_noise_frames(mag0, n_fft)

    # Stage 2: Conditional zero-phase narrowband notch filtering (no-op if pure broadband hiss)
    x_clean_tones = _remove_stationary_tones(x_hp, sr, power0, noise_idx, freqs)

    # Stage 3: Gentle stationary spectral gating via noisereduce using extracted noise profile
    y_noise = _extract_noise_clip(x_clean_tones, sr, noise_idx, mag0.shape[1], hop_length, n_fft)
    y_stage1 = nr.reduce_noise(
        y=x_clean_tones.astype(np.float32),
        sr=sr,
        y_noise=y_noise.astype(np.float32) if y_noise is not None else None,
        stationary=True,
        prop_decrease=0.60,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=hop_length,
        n_std_thresh_stationary=1.1,
        freq_mask_smooth_hz=450,
        time_mask_smooth_ms=45,
    ).astype(np.float64)
    y_stage1 = _match_length(y_stage1, orig_len)

    # Stage 4: Decision-Directed MMSE-LSA refinement for musical-noise-free hiss removal
    y_out = _mmse_lsa_postfilter(y_stage1, sr, noise_idx, n_fft, hop_length, orig_len)
    y_out = np.nan_to_num(y_out, nan=0.0, posinf=0.0, neginf=0.0)
    return _match_length(y_out, orig_len)


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    audio, sr = sf.read(in_wav, dtype="float64", always_2d=True)
    orig_len, n_channels = audio.shape

    denoised = np.zeros_like(audio, dtype=np.float64)
    for ch in range(n_channels):
        denoised[:, ch] = denoise_channel(audio[:, ch], sr)

    # Prevent PCM_16 clipping while preserving natural unity gain on speech
    peak = float(np.max(np.abs(denoised)))
    if peak > 0.99:
        denoised *= 0.99 / peak

    out_data = denoised[:, 0] if n_channels == 1 else denoised
    sf.write(out_wav, out_data, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()