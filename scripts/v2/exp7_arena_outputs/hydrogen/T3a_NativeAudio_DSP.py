#!/usr/bin/env python3
"""Automatically localize and cleanly excise a target word from a WAV file."""

import argparse
import difflib
import re
import sys
from typing import Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.ndimage import gaussian_filter1d


def normalize_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def localize_word_with_asr(
    wav_path: str,
    target_word: str = "shocked",
    model_size: str = "base.en",
) -> Tuple[float, float, str]:
    """Return (start_sec, end_sec, matched_text) for target_word using faster-whisper."""
    target_norm = normalize_token(target_word)
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        wav_path,
        language="en",
        word_timestamps=True,
        vad_filter=False,
    )

    words = []
    for segment in segments:
        if segment.words:
            for w in segment.words:
                if w.start is not None and w.end is not None:
                    words.append((normalize_token(w.word), float(w.start), float(w.end), w.word.strip()))

    if not words:
        raise RuntimeError("ASR returned no word-level timestamps.")

    # 1. Exact normalized match
    for norm, start, end, raw in words:
        if norm == target_norm:
            return start, end, raw

    # 2. Prefix/substring match (e.g., if punctuation or inflection differs)
    for norm, start, end, raw in words:
        if target_norm in norm or (len(norm) >= 4 and norm in target_norm):
            return start, end, raw

    # 3. Fuzzy fallback
    best_score = 0.0
    best_match: Optional[Tuple[float, float, str]] = None
    for norm, start, end, raw in words:
        score = difflib.SequenceMatcher(None, target_norm, norm).ratio()
        if score > best_score:
            best_score = score
            best_match = (start, end, raw)

    if best_match is not None and best_score >= 0.6:
        return best_match

    transcript = " ".join(raw for _, _, _, raw in words)
    raise ValueError(f"Target word {target_word!r} not found in transcript: {transcript!r}")


def find_energy_valley_sample(
    mono: np.ndarray,
    sr: int,
    approx_sec: float,
    search_back_sec: float,
    search_fwd_sec: float,
    hop_ms: float = 2.0,
    frame_ms: float = 12.0,
) -> int:
    """Find a low-energy valley in the smoothed RMS envelope near approx_sec."""
    hop_length = max(1, int(round(hop_ms * 1e-3 * sr)))
    frame_length = max(hop_length * 2, int(round(frame_ms * 1e-3 * sr)))

    rms = librosa.feature.rms(y=mono, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    rms_smooth = gaussian_filter1d(rms.astype(np.float64), sigma=2.0)

    center_frame = int(round((approx_sec * sr) / hop_length))
    back_frames = int(round((search_back_sec * sr) / hop_length))
    fwd_frames = int(round((search_fwd_sec * sr) / hop_length))

    f_lo = max(0, center_frame - back_frames)
    f_hi = min(len(rms_smooth) - 1, center_frame + fwd_frames)
    if f_hi <= f_lo:
        return int(np.clip(round(approx_sec * sr), 0, len(mono) - 1))

    window = rms_smooth[f_lo : f_hi + 1]
    # Add a gentle quadratic proximity prior so ties prefer staying near the ASR boundary
    rel = np.arange(f_lo, f_hi + 1) - center_frame
    scale = max(1.0, 0.5 * (back_frames + fwd_frames))
    peak = max(float(np.max(window)), 1e-8)
    cost = window + 0.08 * peak * (rel / scale) ** 2

    best_frame = f_lo + int(np.argmin(cost))
    return int(np.clip(best_frame * hop_length, 0, len(mono) - 1))


def snap_to_zero_crossing(
    mono: np.ndarray,
    sr: int,
    sample_idx: int,
    radius_ms: float = 8.0,
) -> int:
    """Snap sample_idx to the nearest zero-crossing with minimal amplitude."""
    radius = max(1, int(round(radius_ms * 1e-3 * sr)))
    lo = max(0, sample_idx - radius)
    hi = min(len(mono) - 1, sample_idx + radius)
    if hi <= lo:
        return sample_idx

    seg = mono[lo : hi + 1]
    crossings = np.where((seg[:-1] * seg[1:]) <= 0.0)[0]
    if len(crossings) == 0:
        return lo + int(np.argmin(np.abs(seg)))

    # Pick crossing minimizing distance while breaking ties by sample magnitude
    candidates = lo + crossings
    best = min(
        candidates,
        key=lambda idx: (abs(idx - sample_idx), abs(float(mono[idx]))),
    )
    return int(best)


def excise_and_crossfade(
    audio: np.ndarray,
    sr: int,
    start_idx: int,
    end_idx: int,
    fade_ms: float = 15.0,
) -> np.ndarray:
    """Remove audio[start_idx:end_idx] and join with a raised-cosine crossfade."""
    n_samples = audio.shape[0]
    start_idx = int(np.clip(start_idx, 0, n_samples))
    end_idx = int(np.clip(end_idx, start_idx, n_samples))

    fade_len = int(round(fade_ms * 1e-3 * sr))
    fade_len = min(fade_len, start_idx, n_samples - end_idx)

    if fade_len <= 1:
        return np.concatenate([audio[:start_idx], audio[end_idx:]], axis=0)

    # Raised-cosine (cos^2 / sin^2) weights sum strictly to 1.0 with zero slope at boundaries
    phase = np.pi * np.arange(fade_len, dtype=np.float64) / float(fade_len)
    fade_in = 0.5 * (1.0 - np.cos(phase))
    fade_out = 1.0 - fade_in

    if audio.ndim == 2:
        fade_in = fade_in[:, None]
        fade_out = fade_out[:, None]

    left_pre = audio[: start_idx - fade_len]
    left_tail = audio[start_idx - fade_len : start_idx]
    right_head = audio[end_idx : end_idx + fade_len]
    right_post = audio[end_idx + fade_len :]

    crossfaded = left_tail * fade_out + right_head * fade_in
    return np.concatenate([left_pre, crossfaded, right_post], axis=0)


def process_audio(in_wav: str, out_wav: str, target_word: str = "shocked") -> None:
    audio, sr = sf.read(in_wav, dtype="float64", always_2d=False)
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=1)

    asr_start, asr_end, matched = localize_word_with_asr(in_wav, target_word=target_word)

    # Refine boundaries to local acoustic energy valleys, then zero-crossings
    valley_start = find_energy_valley_sample(
        mono, sr, asr_start, search_back_sec=0.07, search_fwd_sec=0.04
    )
    valley_end = find_energy_valley_sample(
        mono, sr, asr_end, search_back_sec=0.04, search_fwd_sec=0.07
    )

    cut_start = snap_to_zero_crossing(mono, sr, valley_start, radius_ms=8.0)
    cut_end = snap_to_zero_crossing(mono, sr, valley_end, radius_ms=8.0)
    if cut_end <= cut_start:
        cut_start = int(np.clip(round(asr_start * sr), 0, len(mono)))
        cut_end = int(np.clip(round(asr_end * sr), cut_start + 1, len(mono)))

    out_audio = excise_and_crossfade(audio, sr, cut_start, cut_end, fade_ms=15.0)
    out_audio = np.clip(out_audio, -1.0, 1.0)
    sf.write(out_wav, out_audio, sr, subtype="PCM_16")

    print(
        f"Matched {matched!r}: ASR=[{asr_start:.3f}s, {asr_end:.3f}s], "
        f"excised=[{cut_start / sr:.3f}s, {cut_end / sr:.3f}s] -> {out_wav}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Localize and cleanly excise a target word from a WAV file."
    )
    parser.add_argument("in_wav", help="Path to input WAV file")
    parser.add_argument("out_wav", help="Path to output PCM_16 WAV file")
    parser.add_argument("--word", default="shocked", help="Target word to excise (default: shocked)")
    args = parser.parse_args()

    process_audio(args.in_wav, args.out_wav, target_word=args.word)
    return 0


if __name__ == "__main__":
    sys.exit(main())
