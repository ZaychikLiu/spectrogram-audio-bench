import argparse
import inspect
import numpy as np
import soundfile as sf
import librosa
import noisereduce as nr
from scipy.ndimage import convolve1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.special import exp1


def _mmse_lsa_gain(xi: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Compute bounded Ephraim-Malah MMSE Log-Spectral Amplitude gain."""
    xi_c = np.maximum(xi, 1e-5)
    gamma_c = np.maximum(gamma, 0.15)
    v = np.clip((xi_c / (1.0 + xi_c)) * gamma_c, 1e-6, 500.0)
    gain = (xi_c / (1.0 + xi_c)) * np.exp(0.5 * exp1(v))
    return np.clip(gain, 0.0, 1.0)


def _decision_directed_directional(
    gamma: np.ndarray,
    gamma_smooth: np.ndarray,
    alpha: float = 0.96,
    reverse: bool = False,
) -> np.ndarray:
    """Run one causal (forward or backward) Decision-Directed a-priori SNR pass."""
    n_freqs, n_frames = gamma.shape
    xi = np.empty((n_freqs, n_frames), dtype=np.float64)
    indices = range(n_frames - 1, -1, -1) if reverse else range(n_frames)

    first = True
    prev_idx = 0
    g_prev = None
    for t in indices:
        if first:
            xi_t = np.maximum(gamma_smooth[:, t] - 1.0, 1e-4)
            first = False
        else:
            xi_t = (
                alpha * ((g_prev ** 2) * gamma[:, prev_idx])
                + (1.0 - alpha) * np.maximum(gamma_smooth[:, t] - 1.0, 0.0)
            )
            xi_t = np.maximum(xi_t, 1e-4)
        xi[:, t] = xi_t
        g_prev = _mmse_lsa_gain(xi_t, gamma[:, t])
        prev_idx = t
    return xi


def _build_noise_reference(
    y_stage1: np.ndarray,
    noise_mask: np.ndarray,
    n_fft: int,
    hop_length: int,
) -> np.ndarray:
    """Extract a click-free stationary noise reference from quiet segments."""
    orig_len = len(y_stage1)
    n_frames = len(noise_mask)
    padded = np.concatenate(([False], noise_mask, [False]))
    starts = np.flatnonzero(padded[1:] & ~padded[:-1])
    ends = np.flatnonzero(~padded[1:] & padded[:-1])

    segments = []
    for s, e in zip(starts, ends):
        if e - s < 4:
            continue
        s_samp = max(0, s * hop_length + (n_fft // 2 if s > 0 else 0))
        e_samp = min(
            orig_len,
            (e - 1) * hop_length - (n_fft // 2 if e < n_frames else -hop_length),
        )
        if e_samp - s_samp >= 2 * hop_length:
            seg = y_stage1[s_samp:e_samp].copy()
            fade = min(128, len(seg) // 4)
            if fade > 0:
                win = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
                seg[:fade] *= win
                seg[-fade:] *= win[::-1]
            segments.append(seg)

    if segments:
        y_noise = np.concatenate(segments)
        if len(y_noise) >= 4 * n_fft:
            return y_noise

    # Fallback: synthesize stationary noise matching the quiet-frame spectrum
    stft_s1 = librosa.stft(
        y_stage1,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=True,
    )
    noise_mag = np.sqrt(
        np.mean(np.abs(stft_s1[:, noise_mask]) ** 2, axis=1, keepdims=True)
    )
    synth_frames = max(32, (4 * n_fft) // hop_length + 4)
    rng = np.random.default_rng(0)
    phases = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(len(noise_mag), synth_frames)))
    return librosa.istft(
        noise_mag * phases,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=True,
    )


def denoise_channel(audio: np.ndarray, sr: int) -> np.ndarray:
    """Denoise a single mono audio channel tailored to broadband noise + 8 kHz speech."""
    y = np.asarray(audio, dtype=np.float64)
    orig_len = len(y)
    if orig_len < 64 or np.max(np.abs(y)) < 1e-8:
        return y

    eps = 1e-12
    nyq = 0.5 * sr

    # 1. Remove sub-fundamental low-frequency noise (< 70 Hz) without phase distortion
    hp_hz = min(70.0, 0.1 * nyq)
    if hp_hz > 1.0:
        sos_hp = butter(4, hp_hz, btype="highpass", fs=sr, output="sos")
        y_hp = sosfiltfilt(sos_hp, y)
    else:
        y_hp = y.copy()

    # 2. STFT analysis sized for ~46 ms window at 22050 Hz (1024 FFT, 256 hop)
    n_fft = int(2 ** round(np.log2(max(256.0, sr * 0.046))))
    hop_length = n_fft // 4
    stft_mat = librosa.stft(
        y_hp,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=True,
    )
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    power = np.abs(stft_mat) ** 2
    n_frames = power.shape[1]

    # 3. Dual-band speech activity score (protects both voiced harmonics and fricatives)
    low_band = (freqs >= max(100.0, hp_hz)) & (freqs <= min(4000.0, 0.45 * sr))
    if not np.any(low_band):
        low_band = freqs >= hp_hz
    high_band = (freqs >= min(3500.0, 0.35 * sr)) & (freqs <= min(8200.0, 0.48 * sr))

    smooth_len = min(5, n_frames)
    e_low = uniform_filter1d(np.mean(power[low_band, :], axis=0), size=smooth_len, mode="nearest")
    if np.any(high_band):
        e_high = uniform_filter1d(np.mean(power[high_band, :], axis=0), size=smooth_len, mode="nearest")
        e_score = np.maximum(
            e_low / (np.percentile(e_low, 10) + eps),
            e_high / (np.percentile(e_high, 10) + eps),
        )
    else:
        e_score = e_low / (np.percentile(e_low, 10) + eps)

    noise_thresh = 1.6 * np.percentile(e_score, 5)
    noise_mask = e_score <= noise_thresh
    min_frames = min(n_frames, max(8, int(np.ceil(0.08 * n_frames))))
    max_frames = max(min_frames, int(0.35 * n_frames))

    n_selected = int(np.sum(noise_mask))
    if n_selected < min_frames:
        order = np.argsort(e_score)
        noise_mask = np.zeros(n_frames, dtype=bool)
        noise_mask[order[:min_frames]] = True
    elif n_selected > max_frames:
        order = np.argsort(e_score)
        noise_mask = np.zeros(n_frames, dtype=bool)
        noise_mask[order[:max_frames]] = True

    # Stationary noise PSD per bin, gently smoothed across frequency to prevent musical dips
    noise_psd = np.mean(power[:, noise_mask], axis=1)
    smooth_freq_mask = freqs >= 140.0
    if np.sum(smooth_freq_mask) >= 5:
        noise_psd[smooth_freq_mask] = uniform_filter1d(
            noise_psd[smooth_freq_mask], size=5, mode="nearest"
        )
    noise_psd = np.maximum(noise_psd, eps)

    # 4. Band-aware spectral smoothing of instantaneous SNR (sharp harmonics, pooled fricatives)
    gamma = np.clip(power / noise_psd[:, None], 1e-4, 1e4)
    split_hz = min(3200.0, 0.55 * nyq)
    k_low = np.array([0.15, 0.70, 0.15], dtype=np.float64)
    k_high = np.hanning(9)[1:-1]
    k_high = k_high / np.sum(k_high)

    gamma_low = convolve1d(gamma, k_low, axis=0, mode="nearest")
    gamma_high = convolve1d(gamma, k_high, axis=0, mode="nearest")
    gamma_smooth = np.where((freqs < split_hz)[:, None], gamma_low, gamma_high)

    # Bidirectional Decision-Directed MMSE-LSA (eliminates onset lag and musical noise)
    xi_fwd = _decision_directed_directional(gamma, gamma_smooth, alpha=0.96, reverse=False)
    xi_bwd = _decision_directed_directional(gamma, gamma_smooth, alpha=0.96, reverse=True)
    xi = 0.5 * (xi_fwd + xi_bwd)
    gain = _mmse_lsa_gain(xi, gamma)

    gain_floor = np.where(freqs < split_hz, 0.08, 0.06)[:, None]
    gain = np.maximum(gain, gain_floor)

    # Smooth roll-off above observed ~8000 Hz speech ceiling (removes pure noise in top quarter)
    if nyq > 9000.0:
        taper_start = 8150.0
        taper_end = 8550.0
        taper = np.ones_like(freqs, dtype=np.float64)
        trans = (freqs >= taper_start) & (freqs <= taper_end)
        taper[trans] = 0.5 * (
            1.0 + np.cos(np.pi * (freqs[trans] - taper_start) / (taper_end - taper_start))
        )
        taper[freqs > taper_end] = 0.0
        taper = 1e-4 + (1.0 - 1e-4) * taper
        gain *= taper[:, None]

    y_mmse = librosa.istft(
        stft_mat * gain,
        hop_length=hop_length,
        win_length=n_fft,
        window="hann",
        center=True,
        length=orig_len,
    )

    # 5. Gentle stationary spectral-gating polish via noisereduce using clean quiet-frame reference
    y_noise = _build_noise_reference(y_mmse, noise_mask, n_fft, hop_length)
    if np.max(np.abs(y_noise)) > 1e-9 and np.max(np.abs(y_mmse)) > 1e-9:
        sig_params = inspect.signature(nr.reduce_noise).parameters
        nr_kwargs = {
            "y": y_mmse,
            "sr": sr,
            "y_noise": y_noise,
            "stationary": True,
            "prop_decrease": 0.55,
            "n_std_thresh_stationary": 1.1,
            "n_fft": n_fft,
            "win_length": n_fft,
            "hop_length": hop_length,
            "freq_mask_smooth_hz": 120,
            "time_mask_smooth_ms": 50,
            "use_tqdm": False,
        }
        filtered_kwargs = {k: v for k, v in nr_kwargs.items() if k in sig_params}
        y_out = np.asarray(nr.reduce_noise(**filtered_kwargs), dtype=np.float64)
    else:
        y_out = y_mmse

    y_out = np.nan_to_num(y_out, nan=0.0, posinf=0.0, neginf=0.0)
    if len(y_out) > orig_len:
        y_out = y_out[:orig_len]
    elif len(y_out) < orig_len:
        y_out = np.pad(y_out, (0, orig_len - len(y_out)))

    peak = float(np.max(np.abs(y_out)))
    if peak > 0.99:
        y_out = y_out * (0.99 / peak)

    return y_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Denoise noisy English speech with stationary broadband noise and 8 kHz upper speech cutoff."
    )
    parser.add_argument("in_wav", help="Path to input noisy WAV file")
    parser.add_argument("out_wav", help="Path to output denoised WAV file")
    args = parser.parse_args()

    audio, sr = sf.read(args.in_wav, always_2d=False)
    if audio.ndim == 1:
        denoised = denoise_channel(audio, sr)
    else:
        channels = [denoise_channel(audio[:, c], sr) for c in range(audio.shape[1])]
        denoised = np.stack(channels, axis=1)

    sf.write(args.out_wav, denoised.astype(np.float32), sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
