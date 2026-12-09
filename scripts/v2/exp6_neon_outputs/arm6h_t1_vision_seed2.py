import sys
import numpy as np
import librosa
import soundfile as sf
from scipy import ndimage, signal, special


def _smooth_db_ramp(val: np.ndarray, db_min: float, db_max: float) -> np.ndarray:
    """Map linear SNR ratio to [0, 1] using a linear ramp in dB."""
    val_db = 10.0 * np.log10(np.maximum(val, 1e-12))
    return np.clip((val_db - db_min) / (db_max - db_min), 0.0, 1.0)


def _estimate_stationary_noise_psd(
    power: np.ndarray,
    freqs: np.ndarray,
    hp_hz: float,
    lp_hz: float,
    overestimation: float = 1.12,
) -> np.ndarray:
    """Estimate stationary per-bin noise PSD from speech-free frames (no voiced or fricative energy)."""
    n_bins, n_frames = power.shape
    low_mask = (freqs >= max(100.0, hp_hz)) & (freqs <= min(3000.0, lp_hz))
    high_mask = (freqs >= 2500.0) & (freqs <= lp_hz)

    e_low = np.mean(power[low_mask, :], axis=0) if np.any(low_mask) else np.mean(power, axis=0)
    e_high = np.mean(power[high_mask, :], axis=0) if np.any(high_mask) else e_low

    if n_frames >= 3:
        e_low_s = ndimage.median_filter(e_low, size=3, mode="nearest")
        e_high_s = ndimage.median_filter(e_high, size=3, mode="nearest")
    else:
        e_low_s, e_high_s = e_low, e_high

    r_low = e_low_s / (np.percentile(e_low_s, 10) + 1e-12)
    r_high = e_high_s / (np.percentile(e_high_s, 10) + 1e-12)
    activity = np.maximum(r_low, r_high)

    # Select frames that are quiet in BOTH the harmonic band and the fricative band
    thresh = np.percentile(activity, 10) * 1.35
    quiet_mask = activity <= thresh
    min_quiet = max(6, int(0.12 * n_frames))
    if np.sum(quiet_mask) < min_quiet:
        quiet_idx = np.argsort(activity)[: min(min_quiet, n_frames)]
        noise_psd = np.mean(power[:, quiet_idx], axis=1)
    else:
        noise_psd = np.mean(power[:, quiet_mask], axis=1)

    # Light frequency smoothing above hp_hz reduces variance of stationary broadband noise estimate
    in_band = freqs >= hp_hz
    if np.sum(in_band) >= 7:
        smoothed = ndimage.median_filter(noise_psd[in_band], size=7, mode="nearest")
        smoothed = ndimage.uniform_filter1d(smoothed, size=7, mode="nearest")
        noise_psd = noise_psd.copy()
        noise_psd[in_band] = smoothed

    return np.maximum(noise_psd * overestimation, 1e-12)


def denoise_channel(x: np.ndarray, sr: int) -> np.ndarray:
    """
    Denoise single-channel speech tailored to stationary broadband noise + ~8 kHz speech cutoff:
    1) Zero-phase 80 Hz HPF to remove sub-fundamental / 0 Hz edge energy.
    2) STFT (1024-pt Hann, 256 hop) OM-LSA (Ephraim-Malah MMSE-LSA + multi-scale Cohen SPP
       with separate harmonic/fricative frame tracking and Decision-Directed a priori SNR).
    3) Zero-phase 8100 Hz LPF to remove pure out-of-band noise above the ~8 kHz speech cutoff.
    """
    orig_len = len(x)
    x = np.asarray(x, dtype=np.float64)
    if orig_len == 0 or np.max(np.abs(x)) < 1e-10:
        return np.zeros(orig_len, dtype=np.float64)

    hp_hz = 80.0
    lp_hz = min(8100.0, 0.47 * sr)

    # 1. Remove DC and bottom-edge (<80 Hz) rumble before STFT analysis
    if orig_len > 32 and hp_hz < 0.45 * sr:
        sos_hp = signal.butter(4, hp_hz, btype="highpass", fs=sr, output="sos")
        x_proc = signal.sosfiltfilt(sos_hp, x)
    else:
        x_proc = x - np.mean(x)

    # 2. High-resolution STFT to separate speech harmonics (~150-3000 Hz) and fricatives (2-8 kHz)
    n_fft = 1024 if sr >= 16000 else 512
    hop_length = n_fft // 4
    win_length = n_fft

    S = librosa.stft(
        x_proc,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
    )
    power = (S.real ** 2) + (S.imag ** 2)
    n_bins, n_frames = power.shape
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    noise_psd = _estimate_stationary_noise_psd(power, freqs, hp_hz=hp_hz, lp_hz=lp_hz)

    # OM-LSA parameters
    alpha_dd = 0.92          # Decision-Directed smoothing (suppresses musical noise, tracks onsets)
    beta_zeta = 0.50         # Temporal smoothing for multi-scale SPP
    xi_min = 10.0 ** (-25.0 / 10.0)
    g_min = 10.0 ** (-26.0 / 20.0)   # -26 dB floor: clean silences without harsh gating

    # Frequency smoothing kernels for local (harmonic) and global (fricative) SPP scales
    local_win = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    global_win = signal.windows.hann(21, sym=True)
    global_win /= np.sum(global_win)

    low_mask = (freqs >= 100.0) & (freqs <= min(3000.0, lp_hz))
    high_mask = (freqs >= 2500.0) & (freqs <= min(8000.0, lp_hz))
    oob_mask = (freqs < hp_hz) | (freqs > lp_hz)

    gain_mat = np.empty((n_bins, n_frames), dtype=np.float64)
    prev_clean_pow = (g_min ** 2) * noise_psd
    zeta = np.full(n_bins, xi_min, dtype=np.float64)

    for l in range(n_frames):
        gamma = np.minimum(power[:, l] / noise_psd, 1e4)

        # Decision-Directed a priori SNR
        xi = alpha_dd * (prev_clean_pow / noise_psd) + (1.0 - alpha_dd) * np.maximum(gamma - 1.0, 0.0)
        xi = np.clip(xi, xi_min, 1e4)

        # Multi-scale smoothed a priori SNR for speech presence probability
        zeta = beta_zeta * zeta + (1.0 - beta_zeta) * xi
        zeta_local = ndimage.convolve1d(zeta, local_win, mode="nearest")
        zeta_global = ndimage.convolve1d(zeta, global_win, mode="nearest")

        # Separate low-band (voiced) and high-band (unvoiced fricative) frame indicators
        z_low = np.mean(zeta[low_mask]) if np.any(low_mask) else np.mean(zeta)
        z_high = np.mean(zeta[high_mask]) if np.any(high_mask) else z_low
        zeta_frame = max(z_low, z_high)

        p_local = _smooth_db_ramp(zeta_local, -10.0, -5.0)
        p_global = _smooth_db_ramp(zeta_global, -11.0, -6.0)
        p_frame = float(_smooth_db_ramp(np.array([zeta_frame]), -12.0, -7.0)[0])

        p_prior = p_local * p_global * p_frame
        p_prior[oob_mask] = 0.0
        q_abs = np.clip(1.0 - p_prior, 0.05, 0.995)

        # Ephraim-Malah MMSE-LSA gain and posterior SPP
        v = np.clip((xi / (1.0 + xi)) * gamma, 1e-6, 50.0)
        g_h1 = (xi / (1.0 + xi)) * np.exp(0.5 * special.exp1(v))
        g_h1 = np.clip(g_h1, g_min, 1.0)

        p_post = 1.0 / (1.0 + (q_abs / (1.0 - q_abs)) * (1.0 + xi) * np.exp(-v))
        gain = (g_h1 ** p_post) * (g_min ** (1.0 - p_post))

        gain_mat[:, l] = gain
        prev_clean_pow = (gain ** 2) * power[:, l]

    # Mild temporal log-gain smoothing (±1 hop) removes residual micro-jitter without smearing harmonics
    if n_frames >= 3:
        log_g = np.log(np.maximum(gain_mat, g_min))
        log_g = ndimage.convolve1d(log_g, np.array([0.15, 0.70, 0.15]), axis=1, mode="nearest")
        gain_mat = np.exp(log_g)

    S_clean = S * gain_mat
    y = librosa.istft(
        S_clean,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
        length=orig_len,
    )

    # 3. Zero-phase low-pass filter above ~8.1 kHz to cleanly eliminate pure out-of-band noise
    if orig_len > 36 and lp_hz < 0.48 * sr:
        sos_lp = signal.butter(6, lp_hz, btype="lowpass", fs=sr, output="sos")
        y = signal.sosfiltfilt(sos_lp, y)

    return y[:orig_len]


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    audio, sr = sf.read(in_wav, always_2d=False, dtype="float64")

    if audio.ndim == 1:
        cleaned = denoise_channel(audio, sr)
    else:
        cleaned = np.column_stack(
            [denoise_channel(audio[:, ch], sr) for ch in range(audio.shape[1])]
        )

    peak = float(np.max(np.abs(cleaned))) if cleaned.size > 0 else 0.0
    if peak > 0.999:
        cleaned = cleaned * (0.999 / peak)

    sf.write(out_wav, cleaned, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()