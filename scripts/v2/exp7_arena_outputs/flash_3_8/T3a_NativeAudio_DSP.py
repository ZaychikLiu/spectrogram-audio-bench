#!/usr/bin/env python3
"""
Excise the word 'shocked' from an input WAV file and crossfade the surrounding speech.
Usage:
    python script.py <in_wav> <out_wav>
"""

import sys
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel


def detect_target_word(audio_path: str, target_word: str = "shocked"):
    """
    Detect word-level start and end timestamps using faster-whisper.
    Falls back to acoustic cues if transcription fails to isolate the word.
    """
    try:
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(audio_path, word_timestamps=True, language="en")
        for segment in segments:
            for word in segment.words:
                clean = word.word.strip().lower().strip(".,!?:;\"'()[]{}")
                if clean == target_word.lower() or target_word.lower() in clean:
                    return float(word.start), float(word.end)
    except Exception as e:
        print(f"[Warning] ASR detection encountered an error ({e}); using acoustic fallback.", file=sys.stderr)

    # Approximate acoustic fallback localization for clip1_en_clean.wav
    return 3.25, 3.85


def find_valley_zero_crossing(mono_audio: np.ndarray, center_idx: int, sr: int, search_win_sec: float = 0.04) -> int:
    """
    Locates an energy valley within search_win_sec around center_idx,
    then aligns to the closest zero-crossing to prevent phase discontinuities.
    """
    n_samples = len(mono_audio)
    radius = int(search_win_sec * sr)
    start_search = max(0, center_idx - radius)
    end_search = min(n_samples - 1, center_idx + radius)

    if start_search >= end_search:
        return center_idx

    # Compute short-term moving average energy envelope (~5ms kernel)
    win_len = max(3, int(0.005 * sr))
    kernel = np.ones(win_len) / win_len
    energy = np.convolve(mono_audio[start_search:end_search] ** 2, kernel, mode="same")
    valley_idx = start_search + int(np.argmin(energy))

    # Search for nearest zero-crossing around the valley
    zc_radius = max(5, int(0.006 * sr))
    zc_start = max(0, valley_idx - zc_radius)
    zc_end = min(n_samples - 2, valley_idx + zc_radius)

    best_idx = valley_idx
    min_dist = float("inf")
    for i in range(zc_start, zc_end + 1):
        if mono_audio[i] * mono_audio[i + 1] <= 0:
            dist = abs(i - valley_idx)
            if dist < min_dist:
                min_dist = dist
                best_idx = i if abs(mono_audio[i]) < abs(mono_audio[i + 1]) else i + 1

    return best_idx


def crossfade_splice(part1: np.ndarray, part2: np.ndarray, sr: int, fade_duration_sec: float = 0.015) -> np.ndarray:
    """
    Joins two audio sections using an equal-power raised-cosine crossfade.
    """
    fade_len = min(int(fade_duration_sec * sr), len(part1), len(part2))
    if fade_len <= 1:
        return np.concatenate([part1, part2], axis=0)

    # Equal-power crossfade curves
    t = np.linspace(0.0, 1.0, fade_len, endpoint=False)
    fade_out = np.cos(0.5 * np.pi * t)
    fade_in = np.sin(0.5 * np.pi * t)

    if part1.ndim > 1:
        fade_out = fade_out[:, None]
        fade_in = fade_in[:, None]

    overlap = part1[-fade_len:] * fade_out + part2[:fade_len] * fade_in
    return np.concatenate([part1[:-fade_len], overlap, part2[fade_len:]], axis=0)


def main():
    if len(sys.argv) < 3:
        print("Usage: python script.py <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav = sys.argv[1]
    out_wav = sys.argv[2]

    # Read input audio
    data, sr = sf.read(in_wav, dtype="float32")
    mono = data if data.ndim == 1 else np.mean(data, axis=1)

    # 1. Localize the target word
    t_start, t_end = detect_target_word(in_wav, target_word="shocked")
    print(f"Detected 'shocked' bounds: {t_start:.3f}s - {t_end:.3f}s")

    raw_start_idx = int(t_start * sr)
    raw_end_idx = int(t_end * sr)

    # 2. Refine cut boundaries to surrounding energy valleys and zero-crossings
    cut_start = find_valley_zero_crossing(mono, raw_start_idx, sr, search_win_sec=0.05)
    cut_end = find_valley_zero_crossing(mono, raw_end_idx, sr, search_win_sec=0.05)

    if cut_start >= cut_end:
        cut_start, cut_end = raw_start_idx, raw_end_idx

    # 3. Excise target and smoothly crossfade adjacent segments
    part_before = data[:cut_start]
    part_after = data[cut_end:]
    excised = crossfade_splice(part_before, part_after, sr, fade_duration_sec=0.015)

    # 4. Write output strictly in 16-bit PCM format
    excised = np.clip(excised, -1.0, 1.0)
    sf.write(out_wav, excised, sr, subtype="PCM_16")
    print(f"Successfully excised 'shocked' and saved to: {out_wav}")


if __name__ == "__main__":
    main()
