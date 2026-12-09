#!/usr/bin/env python3
"""
Automatically localize and cleanly excise a target word (default: "shocked")
from a WAV recording using faster-whisper word-level alignment, acoustic
energy-valley refinement, zero-crossing snapping, and raised-cosine crossfading.

Usage:
    python script.py <in_wav> <out_wav> [--target shocked] [--fade-ms 15.0]
"""

import argparse
import difflib
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import butter, sosfiltfilt


def normalize_token(text: str) -> str:
    """Lowercase and strip non-alphabetic punctuation from a word token."""
    return re.sub(r"[^a-z']", "", text.strip().lower())


def load_whisper_model(preferred_model: Optional[str] = None) -> WhisperModel:
    """Load a faster-whisper model, preferring locally cached models first."""
    candidates: List[str] = []
    if preferred_model:
        candidates.append(preferred_model)
    for name in (
        "small.en",
        "base.en",
        "small",
        "base",
        "medium.en",
        "medium",
        "tiny.en",
        "tiny",
        "large-v3",
        "large-v2",
    ):
        if name not in candidates:
            candidates.append(name)

    compute_types = ("int8", "float32")

    # 1. Try already-cached local models first (fast and works offline)
    for model_name in candidates:
        for ctype in compute_types:
            try:
                return WhisperModel(
                    model_name,
                    device="cpu",
                    compute_type=ctype,
                    local_files_only=True,
                )
            except Exception:
                continue

    # 2. Fall back to downloading a compact English/multilingual model
    download_candidates = (
        [preferred_model] if preferred_model else ["base.en", "base", "small.en", "tiny.en"]
    )
    last_err: Optional[Exception] = None
    for model_name in download_candidates:
        for ctype in compute_types:
            try:
                return WhisperModel(
                    model_name,
                    device="cpu",
                    compute_type=ctype,
                    local_files_only=False,
                )
            except Exception as exc:
                last_err = exc
                continue

    raise RuntimeError(f"Failed to load any faster-whisper model: {last_err}")


def transcribe_words(
    mono_audio: np.ndarray,
    sr: int,
    model: WhisperModel,
) -> Tuple[str, List[Dict[str, object]]]:
    """Transcribe mono audio at 16 kHz and return full text plus word timestamps."""
    if sr != 16000:
        audio_16k = librosa.resample(
            mono_audio.astype(np.float32), orig_sr=sr, target_sr=16000
        )
    else:
        audio_16k = mono_audio.astype(np.float32)

    segments, _ = model.transcribe(
        audio_16k,
        language="en",
        word_timestamps=True,
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
    )

    words: List[Dict[str, object]] = []
    texts: List[str] = []
    for seg in segments:
        if seg.text:
            texts.append(seg.text.strip())
        for w in seg.words or []:
            if w.start is None or w.end is None:
                continue
            words.append(
                {
                    "raw": w.word.strip(),
                    "norm": normalize_token(w.word),
                    "start": float(w.start),
                    "end": float(w.end),
                }
            )

    return " ".join(texts).strip(), words


def find_target_word_indices(
    words: List[Dict[str, object]], target_word: str
) -> List[int]:
    """Locate indices of the target word with exact, stem, and fuzzy fallbacks."""
    target = normalize_token(target_word)
    if not target:
        raise ValueError("Target word must contain alphabetic characters.")

    # Pass 1: exact normalized match
    exact = [i for i, w in enumerate(words) if w["norm"] == target]
    if exact:
        return exact

    # Pass 2: prefix/stem containment match (e.g., "shock" vs "shocked")
    stem = target[:-2] if target.endswith("ed") and len(target) > 4 else target
    partial = [
        i
        for i, w in enumerate(words)
        if w["norm"] and (target in str(w["norm"]) or str(w["norm"]).startswith(stem))
    ]
    if partial:
        return partial

    # Pass 3: highest-similarity fuzzy match above threshold
    best_idx = -1
    best_ratio = 0.0
    for i, w in enumerate(words):
        cand = str(w["norm"])
        if not cand:
            continue
        ratio = difflib.SequenceMatcher(None, target, cand).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = i

    if best_idx >= 0 and best_ratio >= 0.72:
        return [best_idx]

    return []


def compute_envelopes(
    mono: np.ndarray, sr: int, frame_ms: float = 12.0, hop_ms: float = 2.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute fine-grained full-band and low-band (<1.5 kHz) RMS envelopes."""
    frame_len = max(64, int(round(frame_ms * 1e-3 * sr)))
    hop_len = max(16, int(round(hop_ms * 1e-3 * sr)))

    rms_full = librosa.feature.rms(
        y=mono, frame_length=frame_len, hop_length=hop_len, center=True
    )[0]

    # Low-frequency (<1500 Hz) band tracks voiced vowel onsets/offsets cleanly
    if sr > 3600 and len(mono) > 32:
        cutoff = min(1500.0, 0.45 * sr)
        sos = butter(4, cutoff, btype="lowpass", fs=sr, output="sos")
        low_sig = sosfiltfilt(sos, mono)
        rms_low = librosa.feature.rms(
            y=low_sig, frame_length=frame_len, hop_length=hop_len, center=True
        )[0]
    else:
        rms_low = rms_full.copy()

    times = librosa.frames_to_time(
        np.arange(len(rms_full)), sr=sr, hop_length=hop_len
    )
    return times, rms_full, rms_low


def refine_word_boundaries(
    mono: np.ndarray,
    sr: int,
    words: List[Dict[str, object]],
    match_idx: int,
) -> Tuple[float, float]:
    """
    Refine ASR word start/end timestamps to adjacent acoustic energy valleys
    while respecting neighboring word boundaries.
    """
    duration = len(mono) / float(sr)
    times, rms_full, rms_low = compute_envelopes(mono, sr)

    cur = words[match_idx]
    w_start = float(cur["start"])
    w_end = float(cur["end"])
    w_dur = max(w_end - w_start, 0.05)

    prev_w = words[match_idx - 1] if match_idx > 0 else None
    next_w = words[match_idx + 1] if match_idx + 1 < len(words) else None

    # --- Left boundary (valley between previous word and target onset) ---
    if prev_w is not None and 0.0 <= (w_start - float(prev_w["end"])) <= 0.12:
        anchor_start = 0.5 * (float(prev_w["end"]) + w_start)
    else:
        anchor_start = w_start

    lo_s = max(0.0, anchor_start - 0.050)
    if prev_w is not None:
        prev_start = float(prev_w["start"])
        prev_end = float(prev_w["end"])
        # Protect at least the first 75% of the preceding word and its trailing consonant
        lo_s = max(lo_s, prev_start + 0.75 * max(prev_end - prev_start, 0.02))
        if prev_end <= w_start + 0.02:
            lo_s = max(lo_s, prev_end - 0.030)
    hi_s = min(duration, w_start + 0.045, w_start + 0.35 * w_dur)

    cut_start = anchor_start
    if hi_s > lo_s + 0.004:
        mask = (times >= lo_s) & (times <= hi_s)
        if np.any(mask):
            t_win = times[mask]
            e_full = rms_full[mask]
            e_norm = e_full / (np.percentile(e_full, 95) + 1e-12)
            dist_pen = ((t_win - anchor_start) / max(hi_s - lo_s, 1e-3)) ** 2
            score = e_norm + 0.15 * dist_pen
            cut_start = float(t_win[int(np.argmin(score))])

    # --- Right boundary (valley after target release, before next word onset) ---
    if next_w is not None and 0.0 <= (float(next_w["start"]) - w_end) <= 0.12:
        anchor_end = 0.5 * (w_end + float(next_w["start"]))
    else:
        anchor_end = w_end

    # Keep backward search tight so we do not stop inside a pre-release stop closure
    lo_e = max(cut_start + 0.04, w_end - 0.025, w_start + 0.70 * w_dur)
    hi_e = min(duration, anchor_end + 0.055)
    if next_w is not None:
        next_start = float(next_w["start"])
        next_end = float(next_w["end"])
        hi_e = min(hi_e, next_start + min(0.025, 0.25 * max(next_end - next_start, 0.02)))

    cut_end = anchor_end
    if hi_e > lo_e + 0.004:
        mask = (times >= lo_e) & (times <= hi_e)
        if np.any(mask):
            t_win = times[mask]
            e_full = rms_full[mask]
            e_low = rms_low[mask]
            ef_norm = e_full / (np.percentile(e_full, 95) + 1e-12)
            el_norm = e_low / (np.percentile(e_low, 95) + 1e-12)
            dist_pen = ((t_win - anchor_end) / max(hi_e - lo_e, 1e-3)) ** 2
            score = 0.65 * ef_norm + 0.35 * el_norm + 0.15 * dist_pen
            cut_end = float(t_win[int(np.argmin(score))])

    cut_start = float(np.clip(cut_start, 0.0, duration))
    cut_end = float(np.clip(cut_end, cut_start, duration))
    return cut_start, cut_end


def snap_to_zero_crossing(
    mono: np.ndarray,
    idx: int,
    sr: int,
    search_ms: float = 5.0,
    prefer_rising: bool = True,
) -> int:
    """Snap a sample index to the cleanest nearby zero-crossing."""
    n = len(mono)
    if n < 3:
        return int(np.clip(idx, 0, max(0, n - 1)))

    idx = int(np.clip(idx, 1, n - 2))
    radius = max(1, int(round(search_ms * 1e-3 * sr)))
    lo = max(1, idx - radius)
    hi = min(n - 2, idx + radius)
    seg = mono[lo : hi + 1]
    local_peak = float(np.max(np.abs(seg))) + 1e-12

    best_pos = idx
    best_cost = float("inf")
    found_crossing = False

    for offset in range(len(seg) - 1):
        a = float(seg[offset])
        b = float(seg[offset + 1])
        if a == 0.0 or (a < 0.0 < b) or (a > 0.0 > b):
            found_crossing = True
            pos = lo + offset + (1 if abs(b) < abs(a) else 0)
            amp_norm = min(abs(a), abs(b)) / local_peak
            dist_norm = abs(pos - idx) / float(radius)
            is_rising = b >= a
            slope_pen = 0.0 if (is_rising == prefer_rising) else 0.20
            cost = amp_norm + 0.25 * dist_norm + slope_pen
            if cost < best_cost:
                best_cost = cost
                best_pos = pos

    if found_crossing:
        return best_pos

    return lo + int(np.argmin(np.abs(seg)))


def excise_and_crossfade(
    audio_2d: np.ndarray,
    sr: int,
    s_idx: int,
    e_idx: int,
    fade_ms: float = 15.0,
) -> np.ndarray:
    """
    Remove audio_2d[s_idx:e_idx] and join the surrounding speech with a
    C1-smooth raised-cosine (Hann) crossfade using only kept boundary tails.
    """
    n_samples = audio_2d.shape[0]
    s_idx = int(np.clip(s_idx, 0, n_samples))
    e_idx = int(np.clip(e_idx, s_idx, n_samples))

    if e_idx <= s_idx:
        return audio_2d

    fade_len = int(round(fade_ms * 1e-3 * sr))

    # Edge case: excision reaches start of clip
    if s_idx == 0:
        out = audio_2d[e_idx:].copy()
        fl = min(fade_len, len(out))
        if fl >= 2:
            t = np.linspace(0.0, 1.0, fl, endpoint=False)[:, None]
            out[:fl] *= 0.5 * (1.0 - np.cos(np.pi * t))
        return out

    # Edge case: excision reaches end of clip
    if e_idx == n_samples:
        out = audio_2d[:s_idx].copy()
        fl = min(fade_len, len(out))
        if fl >= 2:
            t = np.linspace(0.0, 1.0, fl, endpoint=False)[:, None]
            out[-fl:] *= 0.5 * (1.0 + np.cos(np.pi * t))
        return out

    # Standard interior splice: crossfade kept left tail with kept right head
    fl = min(fade_len, s_idx, n_samples - e_idx)
    if fl < 2:
        return np.concatenate([audio_2d[:s_idx], audio_2d[e_idx:]], axis=0)

    left_keep = audio_2d[: s_idx - fl]
    left_tail = audio_2d[s_idx - fl : s_idx]
    right_head = audio_2d[e_idx : e_idx + fl]
    right_keep = audio_2d[e_idx + fl :]

    t = np.linspace(0.0, 1.0, fl, endpoint=False, dtype=np.float64)[:, None]
    fade_out = 0.5 * (1.0 + np.cos(np.pi * t))
    fade_in = 0.5 * (1.0 - np.cos(np.pi * t))
    xfade = left_tail * fade_out + right_head * fade_in

    return np.concatenate([left_keep, xfade, right_keep], axis=0)


def process_audio(
    in_wav: str,
    out_wav: str,
    target_word: str = "shocked",
    fade_ms: float = 15.0,
    model_name: Optional[str] = None,
) -> None:
    audio, sr = sf.read(in_wav, dtype="float64", always_2d=False)
    was_1d = audio.ndim == 1
    audio_2d = audio[:, None] if was_1d else audio
    mono = np.mean(audio_2d, axis=1)

    model = load_whisper_model(preferred_model=model_name)
    transcript, words = transcribe_words(mono, sr, model)
    print(f"Transcript: {transcript}")

    match_indices = find_target_word_indices(words, target_word)
    if not match_indices:
        raise RuntimeError(
            f"Target word {target_word!r} not found in transcript: {transcript!r}"
        )

    # Compute refined spans first on the original timeline, then excise right-to-left
    spans: List[Tuple[int, int, float, float, float, float]] = []
    for idx in match_indices:
        w = words[idx]
        raw_s, raw_e = float(w["start"]), float(w["end"])
        ref_s, ref_e = refine_word_boundaries(mono, sr, words, idx)
        s_idx = snap_to_zero_crossing(
            mono, int(round(ref_s * sr)), sr, search_ms=5.0, prefer_rising=True
        )
        e_idx = snap_to_zero_crossing(
            mono, int(round(ref_e * sr)), sr, search_ms=5.0, prefer_rising=True
        )
        if e_idx <= s_idx:
            s_idx = int(round(ref_s * sr))
            e_idx = int(round(ref_e * sr))
        spans.append((s_idx, e_idx, raw_s, raw_e, s_idx / sr, e_idx / sr))

    out_2d = audio_2d.copy()
    for s_idx, e_idx, raw_s, raw_e, cut_s, cut_e in sorted(
        spans, key=lambda x: x[0], reverse=True
    ):
        print(
            f"Excising {target_word!r}: "
            f"ASR=[{raw_s:.3f}s, {raw_e:.3f}s] -> "
            f"refined=[{cut_s:.3f}s, {cut_e:.3f}s] "
            f"(fade={fade_ms:.1f}ms)"
        )
        out_2d = excise_and_crossfade(out_2d, sr, s_idx, e_idx, fade_ms=fade_ms)

    out_2d = np.clip(out_2d, -1.0, 1.0)
    out_audio = out_2d[:, 0] if was_1d else out_2d

    out_dir = os.path.dirname(os.path.abspath(out_wav))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sf.write(out_wav, out_audio, sr, subtype="PCM_16")

    print(
        f"Saved {out_wav} (PCM_16, {sr} Hz): "
        f"{len(audio_2d) / sr:.3f}s -> {len(out_2d) / sr:.3f}s"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Localize and cleanly excise a target word from a WAV file."
    )
    parser.add_argument("in_wav", help="Path to input WAV file")
    parser.add_argument("out_wav", help="Path to output WAV file (PCM_16)")
    parser.add_argument(
        "--target",
        default="shocked",
        help="Target word to remove (default: shocked)",
    )
    parser.add_argument(
        "--fade-ms",
        type=float,
        default=15.0,
        help="Crossfade duration in milliseconds (default: 15.0)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional faster-whisper model name (default: auto-select)",
    )
    args = parser.parse_args()

    process_audio(
        in_wav=args.in_wav,
        out_wav=args.out_wav,
        target_word=args.target,
        fade_ms=args.fade_ms,
        model_name=args.model,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())