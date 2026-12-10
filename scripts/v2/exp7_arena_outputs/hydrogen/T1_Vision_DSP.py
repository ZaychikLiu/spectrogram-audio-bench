import sys
import numpy as np
import soundfile as sf
import librosa
import noisereduce as nr
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey


def extract_noise_profile(y: np.ndarray, sr: int, n_fft: int) -> np.ndarray | None:
    """Collect lowest-energy short blocks (tapered to avoid splice clicks) as noise reference."""
    block_len = max(n_fft, int(0.05 * sr))
    n_blocks = len(y) // block_len
    if n_blocks < 4:
        return None

    blocks = y[: n_blocks * block_len].reshape(n_blocks, block_len)
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    n_quiet = max(2, int(np.ceil(0.20 * n_blocks)))
    quiet_idx = np.argsort(rms)[:n_quiet]

    window = tukey(block_len, alpha=0.25).astype(y.dtype)
    quiet_blocks = blocks[quiet_idx] * window
    noise_clip = quiet_blocks.reshape(-1)
    return noise_clip if len(noise_clip) >= 2 * n_fft else None


def zero_phase_filter(y: np.ndarray, sr: int, btype: str, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth filter if length and Nyquist constraints are met."""
    nyq = 0.5 * sr
    if cutoff_hz <= 0.0 or cutoff_hz >= nyq or len(y) <= 3 * (2 * order + 1):
        return y
    sos = butter(order, cutoff_hz / nyq, btype=btype, output="sos")
    return sosfiltfilt(sos, y).astype(y.dtype)


def denoise_channel(y: np.ndarray, sr: int) -> np.ndarray:
    """Remove stationary broadband white noise and out-of-band energy while avoiding musical noise."""
    n_samples = len(y)
    if n_samples == 0:
        return y

    # Remove DC / sub-fundamental rumble (<75 Hz) observed along the bottom border.
    cleaned = zero_phase_filter(y, sr, btype="highpass", cutoff_hz=75.0, order=4)

    # Stationary spectral gating with smoothed TF masks and soft floor (prop_decrease=0.88)
    # to suppress broadband noise without inducing musical-noise warbling.
    n_fft = 1024
    hop_length = 256
    y_noise = extract_noise_profile(cleaned, sr, n_fft=n_fft)

    cleaned = nr.reduce_noise(
        y=cleaned,
        sr=sr,
        y_noise=y_noise,
        stationary=True,
        prop_decrease=0.88,
        n_std_thresh_stationary=1.5,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=hop_length,
        freq_mask_smooth_hz=350,
        time_mask_smooth_ms=50,
    )

    # Preserve exact sample count.
    if len(cleaned) > n_samples:
        cleaned = cleaned[:n_samples]
    elif len(cleaned) < n_samples:
        cleaned = np.pad(cleaned, (0, n_samples - len(cleaned)))

    # Smooth low-pass above the ~8.2 kHz fricative ceiling to strip pure upper-band noise.
    lp_cutoff = min(8800.0, 0.82 * (0.5 * sr))
    cleaned = zero_phase_filter(cleaned, sr, btype="lowpass", cutoff_hz=lp_cutoff, order=4)

    return cleaned


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    audio, sr = sf.read(in_wav, dtype="float32", always_2d=False)

    if audio.ndim == 1:
        out = denoise_channel(audio, sr)
    else:
        out = np.column_stack([denoise_channel(audio[:, ch], sr) for ch in range(audio.shape[1])])

    # Guard against PCM_16 clipping/overflow while preserving exact length and sample rate.
    out = np.clip(out, -1.0, 32767.0 / 32768.0)
    sf.write(out_wav, out, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
