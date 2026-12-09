#!/usr/bin/env python3
"""Cleanly excise the target word 'shocked' (~[3.90, 4.18] s) from speech audio."""

from pathlib import Path
import sys

import librosa
import numpy as np
from scipy import signal
import soundfile as sf


T_START_APPROX = 3.90  # s (~53.42% of 7.30 s; 'ch'/'sh' transition)
T_END_APPROX = 4.18    # s (~57.26% of 7.30 s; 'kt' closure valley before 'I')


def find_rms_valley(
    rms: np.ndarray,
    times: np.ndarray,
    anchor_t: float,
    t_lo: float,
    t_hi: float,
    prior_weight: float = 0.15,
) -> float:
    """Locate the local RMS minimum within [t_lo, t_hi] with a mild anchor prior."""
    mask = (times >= t_lo) & (times <= t_hi)
    if not np.any(mask):
        return float(np.clip(anchor_t, times[0], times[-1]))

    w_times = times[mask]
    w_rms = rms[mask]
    rms_min = float(np.min(w_rms))
    rms_scale = max(float(np.max(w_rms) - rms_min), 1e-4)
    norm_rms = (w_rms - rms_min) / rms_scale

    half_span = max(0.5 * (t_hi - t_lo), 1e-6)
    prior = prior_weight * ((w_times - anchor_t) / half_span) ** 2
    best_idx = int(np.argmin(norm_rms + prior))
    return float(w_times[best_idx])


def snap_to_zero_crossing(sig: np.ndarray, idx: int, max_radius: int) -> int:
    """Snap a sample index to the nearest rising zero-crossing within max_radius."""
    n = len(sig)
    lo = max(1, idx - max_radius)
    hi = min(n - 2, idx + max_radius)
    if lo >= hi:
        return int(np.clip(idx, 0, n - 1))

    seg = sig[lo : hi + 1]
    rising = np.where((seg[:-1] <= 0.0) & (seg[1:] > 0.0))[0]
    if rising.size > 0:
        cands = lo + rising
        best = int(cands[np.argmin(np.abs(cands - idx))])
        return best + 1 if abs(sig[best + 1]) < abs(sig[best]) else best

    any_zc = np.where(np.signbit(seg[:-1]) != np.signbit(seg[1:]))[0]
    if any_zc.size > 0:
        cands = lo + any_zc
        best = int(cands[np.argmin(np.abs(cands - idx))])
        return best + 1 if abs(sig[best + 1]) < abs(sig[best]) else best

    return int(lo + np.argmin(np.abs(seg)))


def align_pitch_cycle(
    sig: np.ndarray,
    s_idx: int,
    e_idx: int,
    xfade_len: int,
    max_shift: int,
    rms: np.ndarray,
    hop_len: int,
) -> int:
    """Fine-tune right cut edge via WSOLA-style normalized cross-correlation."""
    half = xfade_len // 2
    left_win = sig[s_idx - half : s_idx - half + xfade_len]
    left_norm = float(np.linalg.norm(left_win))
    if left_norm < 1e-9 or max_shift <= 0:
        return e_idx

    lo_e = max(s_idx + xfade_len, half, e_idx - max_shift)
    hi_e = min(len(sig) - (xfade_len - half), e_idx + max_shift)
    if lo_e >= hi_e:
        return e_idx

    search_buf = sig[lo_e - half : hi_e - half + xfade_len]
    dots = signal.correlate(search_buf, left_win, mode="valid")
    csum = np.concatenate(([0.0], np.cumsum(search_buf * search_buf)))
    right_norms = np.sqrt(np.maximum(csum[xfade_len:] - csum[:-xfade_len], 0.0))

    corr = np.where(right_norms > 1e-9, dots / (left_norm * np.maximum(right_norms, 1e-9)), 0.0)
    cand_es = np.arange(lo_e, hi_e + 1)

    base_frame = int(np.clip(round(e_idx / hop_len), 0, len(rms) - 1))
    rms_cap = max(2.5 * float(rms[base_frame]), 1e-4)
    cand_frames = np.clip(np.round(cand_es / hop_len).astype(int), 0, len(rms) - 1)

    dist_penalty = 0.05 * ((cand_es - e_idx) / float(max_shift)) ** 2
    scores = corr - dist_penalty
    invalid = (rms[cand_frames] > rms_cap) & (cand_es != e_idx)
    scores[invalid] = -np.inf

    return int(cand_es[int(np.argmax(scores))])


def excise_word(
    y: np.ndarray,
    sr: int,
    t_start_approx: float = T_START_APPROX,
    t_end_approx: float = T_END_APPROX,
    xfade_ms: float = 15.0,
) -> tuple[np.ndarray, float, float]:
    """Excise the target word around [t_start_approx, t_end_approx] with click-free crossfade."""
    y_mono = np.mean(y, axis=1) if y.ndim == 2 else y
    n_samples = len(y_mono)
    duration = n_samples / float(sr)

    frame_len = max(64, int(round(0.012 * sr)))  # 12 ms short-time RMS window
    hop_len = max(1, int(round(0.001 * sr)))     # 1 ms hop
    rms = librosa.feature.rms(
        y=y_mono.astype(np.float32),
        frame_length=frame_len,
        hop_length=hop_len,
        center=True,
    )[0].astype(np.float64)
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_len)

    # 1. Local RMS valley refinement (tightly bounded to avoid eating 'much' or 'I')
    t_start = find_rms_valley(
        rms,
        times,
        anchor_t=t_start_approx,
        t_lo=max(0.0, t_start_approx - 0.025),
        t_hi=min(duration, t_start_approx + 0.025),
        prior_weight=0.15,
    )
    t_end = find_rms_valley(
        rms,
        times,
        anchor_t=t_end_approx,
        t_lo=max(t_start + 0.05, t_end_approx - 0.025),
        t_hi=min(duration, t_end_approx + 0.030),
        prior_weight=0.10,
    )

    # 2. Zero-crossing refinement (±3 ms)
    zc_radius = max(1, int(round(0.003 * sr)))
    s_idx = snap_to_zero_crossing(y_mono, int(round(t_start * sr)), zc_radius)
    e_idx = snap_to_zero_crossing(y_mono, int(round(t_end * sr)), zc_radius)

    # 3. Pitch-cycle / waveform phase alignment (±5 ms) for the overlap region
    xfade_len = max(16, int(round((xfade_ms / 1000.0) * sr)))
    if xfade_len % 2 == 1:
        xfade_len += 1
    half = xfade_len // 2

    s_idx = int(np.clip(s_idx, half, n_samples - xfade_len - half))
    e_idx = int(np.clip(e_idx, s_idx + xfade_len, n_samples - (xfade_len - half)))

    max_shift = int(round(0.005 * sr))
    e_idx = align_pitch_cycle(y_mono, s_idx, e_idx, xfade_len, max_shift, rms, hop_len)

    # 4. Centered C1-continuous raised-cosine (Hann) crossfade splice
    phase = np.linspace(0.0, np.pi, xfade_len, dtype=np.float64)
    fade_out = 0.5 * (1.0 + np.cos(phase))
    fade_in = 0.5 * (1.0 - np.cos(phase))
    if y.ndim == 2:
        fade_out = fade_out[:, None]
        fade_in = fade_in[:, None]

    prefix = y[: s_idx - half]
    left_xf = y[s_idx - half : s_idx - half + xfade_len]
    right_xf = y[e_idx - half : e_idx - half + xfade_len]
    suffix = y[e_idx - half + xfade_len :]

    crossfaded = left_xf * fade_out + right_xf * fade_in
    out = np.concatenate([prefix, crossfaded, suffix], axis=0)
    out = np.clip(out, -1.0, 1.0)

    return out, s_idx / float(sr), e_idx / float(sr)


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: python {Path(sys.argv[0]).name} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    y, sr = sf.read(str(in_path), dtype="float64", always_2d=False)
    out, t_start, t_end = excise_word(y, sr)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), out, sr, subtype="PCM_16")

    in_dur = len(y) / float(sr)
    out_dur = len(out) / float(sr)
    print(
        f"Excised [{t_start:.4f}s, {t_end:.4f}s] ({t_end - t_start:.4f}s): "
        f"{in_dur:.4f}s -> {out_dur:.4f}s (PCM_16, sr={sr})"
    )


if __name__ == "__main__":
    main()