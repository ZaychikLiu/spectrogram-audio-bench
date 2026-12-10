import sys
import numpy as np
import soundfile as sf
import librosa
import noisereduce as nr
from scipy.signal import butter, sosfiltfilt


def highpass_filter(y: np.ndarray, sr: int, cutoff_hz: float = 65.0) -> np.ndarray:
    """Apply a zero-phase 4th-order Butterworth high-pass filter to remove sub-vocal rumble."""
    nyquist = 0.5 * sr
    if cutoff_hz <= 0.0 or cutoff_hz >= nyquist:
        return y
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y, axis=0).astype(np.float32, copy=False)


def extract_quietest_segment(
    y: np.ndarray, sr: int, target_sec: float = 0.4, min_samples: int = 2048
) -> np.ndarray | None:
    """Find the contiguous lowest-energy segment to estimate the stationary noise floor."""
    n_samples = len(y)
    if n_samples <= min_samples:
        return None

    n_fft = 1024 if sr <= 24000 else 2048
    hop_length = n_fft // 4
    win_samples = max(min_samples, min(int(target_sec * sr), n_samples // 3))
    if win_samples < n_fft:
        return None

    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)[0]
    win_frames = max(1, int(np.ceil((win_samples - n_fft) / hop_length)) + 1)
    if len(rms) <= win_frames:
        return None

    # Moving sum of frame energy to locate the cleanest contiguous noise region
    energy = rms ** 2
    cumsum = np.concatenate(([0.0], np.cumsum(energy)))
    window_energies = cumsum[win_frames:] - cumsum[:-win_frames]
    best_frame = int(np.argmin(window_energies))

    start = best_frame * hop_length
    end = min(n_samples, start + win_samples)
    if end - start < n_fft:
        return None
    return y[start:end]


def denoise_channel(y: np.ndarray, sr: int) -> np.ndarray:
    """Clean steady broadband hiss and sub-bass rumble while preserving consonants and timbre."""
    n_samples = len(y)
    work = y.astype(np.float32, copy=True)
    work -= np.mean(work)

    # Remove sub-vocal rumble without touching female fundamental frequencies (~170-230 Hz)
    work = highpass_filter(work, sr, cutoff_hz=65.0)

    n_fft = 1024 if sr <= 24000 else 2048
    hop_length = n_fft // 4
    if n_samples >= n_fft:
        noise_clip = extract_quietest_segment(work, sr, target_sec=0.4, min_samples=n_fft)

        # Primary stationary pass tuned for steady broadband hiss with smooth masking
        work = nr.reduce_noise(
            y=work,
            sr=sr,
            y_noise=noise_clip,
            stationary=True,
            prop_decrease=0.90,
            n_std_thresh_stationary=1.35,
            n_fft=n_fft,
            hop_length=hop_length,
            freq_mask_smooth_hz=450,
            time_mask_smooth_ms=45,
        )

        # Very gentle non-stationary cleanup to tame minor residual fluctuations without dulling sibilants
        work = nr.reduce_noise(
            y=work,
            sr=sr,
            stationary=False,
            prop_decrease=0.25,
            thresh_n_mult_nonstationary=2.5,
            time_constant_s=1.2,
            n_fft=n_fft,
            hop_length=hop_length,
            freq_mask_smooth_hz=500,
            time_mask_smooth_ms=50,
        )

    # Guarantee exact sample count
    if len(work) > n_samples:
        work = work[:n_samples]
    elif len(work) < n_samples:
        work = np.pad(work, (0, n_samples - len(work)), mode="constant")

    return work.astype(np.float32, copy=False)


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    audio, sr = sf.read(in_wav, dtype="float32", always_2d=False)

    if audio.ndim == 1:
        cleaned = denoise_channel(audio, sr)
    else:
        channels = [denoise_channel(audio[:, ch], sr) for ch in range(audio.shape[1])]
        cleaned = np.column_stack(channels)

    # Prevent PCM_16 clipping while preserving natural speech loudness
    peak = float(np.max(np.abs(cleaned))) if cleaned.size > 0 else 0.0
    if peak > 0.99:
        cleaned = cleaned * (0.99 / peak)
    cleaned = np.clip(cleaned, -1.0, 1.0)

    sf.write(out_wav, cleaned, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
