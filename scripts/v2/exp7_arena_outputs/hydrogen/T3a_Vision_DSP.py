import sys
import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d


def nearest_zero_crossing(
    mono: np.ndarray, idx: int, radius: int, prefer_positive_slope: bool = True
) -> int:
    """Snap sample index to the nearest zero-crossing within +/- radius."""
    lo = max(1, idx - radius)
    hi = min(len(mono) - 1, idx + radius)
    seg = mono[lo - 1 : hi + 1]
    if prefer_positive_slope:
        crossings = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0))[0]
    else:
        crossings = np.where(
            ((seg[:-1] <= 0.0) & (seg[1:] > 0.0))
            | ((seg[:-1] >= 0.0) & (seg[1:] < 0.0))
        )[0]
    if crossings.size == 0 and prefer_positive_slope:
        crossings = np.where(
            ((seg[:-1] <= 0.0) & (seg[1:] > 0.0))
            | ((seg[:-1] >= 0.0) & (seg[1:] < 0.0))
        )[0]
    if crossings.size == 0:
        return idx
    candidates = lo + crossings
    return int(candidates[np.argmin(np.abs(candidates - idx))])


def pitch_cycle_align(
    mono: np.ndarray, left_idx: int, right_idx: int, fade_len: int, search_radius: int
) -> int:
    """Refine right_idx within +/- search_radius to maximize waveform phase correlation."""
    left_start = max(0, left_idx - fade_len)
    ref = mono[left_start:left_idx]
    if ref.size < 8 or np.sqrt(np.mean(ref ** 2)) < 1e-5:
        return right_idx

    ref_norm = np.linalg.norm(ref) + 1e-12
    best_idx = right_idx
    best_score = -np.inf

    lo = max(0, right_idx - search_radius)
    hi = min(len(mono) - fade_len, right_idx + search_radius)
    for cand in range(lo, hi + 1):
        seg = mono[cand : cand + len(ref)]
        score = float(np.dot(ref, seg) / (ref_norm * (np.linalg.norm(seg) + 1e-12)))
        if score > best_score:
            best_score = score
            best_idx = cand
    return best_idx


def find_valley_before_fricative(
    mono: np.ndarray,
    sr: int,
    rms_env: np.ndarray,
    t_min: float,
    t_max: float,
) -> int:
    """Locate the RMS valley just before the 'sh' fricative onset around t_start."""
    lo = max(0, int(round(t_min * sr)))
    hi = min(len(mono) - 1, int(round(t_max * sr)))

    # Use high-frequency STFT energy (>2.2 kHz) to identify the 'sh' onset inside the window.
    stft_mag = np.abs(librosa.stft(mono[lo:hi], n_fft=512, hop_length=64))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    hf_energy = np.sum(stft_mag[freqs >= 2200.0, :] ** 2, axis=0)
    if hf_energy.size > 0 and np.max(hf_energy) > 0:
        sh_peak_frame = int(np.argmax(hf_energy))
        sh_onset_est = lo + sh_peak_frame * 64
        search_hi = max(lo + int(0.015 * sr), min(hi, sh_onset_est))
    else:
        search_hi = hi

    valley_offset = int(np.argmin(rms_env[lo : search_hi + 1]))
    return lo + valley_offset


def find_valley_before_next_word(
    mono: np.ndarray,
    sr: int,
    rms_env: np.ndarray,
    t_min: float,
    t_max: float,
) -> int:
    """Locate the RMS valley after 'shocked' release and before 'I was' voicing onset."""
    lo = max(0, int(round(t_min * sr)))
    hi = min(len(mono) - 1, int(round(t_max * sr)))

    # Guard against cutting into the voiced onset of "I was" at the right edge.
    local_rms = rms_env[lo : hi + 1]
    quiet_ref = float(np.percentile(local_rms, 20))
    onset_candidates = np.where(local_rms > max(quiet_ref * 4.0, 0.02))[0]
    if onset_candidates.size > 0:
        # Only clamp if there is an earlier quiet region before the rise.
        first_rise = int(onset_candidates[0])
        if first_rise > int(0.010 * sr):
            hi = lo + first_rise

    valley_offset = int(np.argmin(rms_env[lo : hi + 1]))
    return lo + valley_offset


def excise_word_shocked(in_wav: str, out_wav: str) -> None:
    audio, sr = sf.read(in_wav, dtype="float64", always_2d=False)
    mono = np.mean(audio, axis=1) if audio.ndim == 2 else audio

    # 10 ms sample-level RMS envelope for precise valley localization.
    rms_win = max(1, int(round(0.010 * sr)))
    rms_env = np.sqrt(np.maximum(uniform_filter1d(mono ** 2, size=rms_win), 0.0))

    # Nominal boundaries for "shocked" are [3.90, 4.18] s; refine around each edge.
    start_valley = find_valley_before_fricative(mono, sr, rms_env, 3.85, 3.94)
    end_valley = find_valley_before_next_word(mono, sr, rms_env, 4.15, 4.23)

    zc_radius = max(1, int(round(0.005 * sr)))
    fade_len = max(16, int(round(0.008 * sr)))
    pitch_radius = max(1, int(round(0.010 * sr)))

    cut_start = nearest_zero_crossing(mono, start_valley, zc_radius, prefer_positive_slope=True)
    cut_end = pitch_cycle_align(mono, cut_start, end_valley, fade_len, pitch_radius)
    cut_end = nearest_zero_crossing(
        mono, cut_end, max(1, int(round(0.002 * sr))), prefer_positive_slope=True
    )

    # Ensure valid, non-overlapping crossfade margins.
    cut_start = max(fade_len + 1, cut_start)
    cut_end = min(len(mono) - fade_len - 1, max(cut_start + fade_len, cut_end))

    # Smooth raised-cosine (Hann) crossfade joining "how much" into "I was".
    t = np.linspace(0.0, np.pi, fade_len + 2)[1:-1]
    w_out = 0.5 * (1.0 + np.cos(t))
    w_in = 1.0 - w_out

    left_tail = audio[cut_start - fade_len : cut_start]
    right_head = audio[cut_end : cut_end + fade_len]
    if audio.ndim == 2:
        xfade = left_tail * w_out[:, None] + right_head * w_in[:, None]
    else:
        xfade = left_tail * w_out + right_head * w_in

    out_audio = np.concatenate(
        [audio[: cut_start - fade_len], xfade, audio[cut_end + fade_len :]], axis=0
    )
    out_audio = np.clip(out_audio, -1.0, 1.0)
    sf.write(out_wav, out_audio, sr, subtype="PCM_16")


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)
    excise_word_shocked(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
