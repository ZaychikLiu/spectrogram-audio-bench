#!/usr/bin/env python3
"""Synthesize intermittent 2.5-7.5 kHz birdsong timed around speech pauses."""

import argparse
import os
import sys

import librosa
import numpy as np
import soundfile as sf
from scipy import signal


def _asymmetric_envelope(n_samples: int, sr: int, attack_s: float = 0.008) -> np.ndarray:
    """Create a smooth bird-syllable amplitude envelope with fast attack and natural decay."""
    if n_samples <= 4:
        return np.ones(n_samples, dtype=np.float64)
    attack_n = max(2, min(int(attack_s * sr), n_samples // 3))
    decay_n = n_samples - attack_n

    attack = 0.5 * (1.0 - np.cos(np.pi * np.arange(attack_n) / attack_n))
    t_decay = np.linspace(0.0, 1.0, decay_n, endpoint=True)
    # Tapered exponential decay + cosine end-fade to prevent clicks
    decay = np.exp(-2.6 * t_decay) * 0.5 * (1.0 + np.cos(np.pi * (t_decay ** 1.6)))
    return np.concatenate([attack, decay])


def _synthesize_sweep(
    sr: int,
    rng: np.random.Generator,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Synthesize a single FM chirp sweep (upward, downward, or arched)."""
    dur = rng.uniform(0.055, 0.135)
    n = max(16, int(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    u = t / dur

    shape = rng.choice(["up", "down", "arch"])
    f_lo = rng.uniform(f_min, f_min + 0.35 * (f_max - f_min))
    f_hi = rng.uniform(max(f_lo + 700.0, 0.55 * (f_min + f_max)), f_max)

    if shape == "up":
        freq = f_lo + (f_hi - f_lo) * (u ** rng.uniform(0.7, 1.5))
    elif shape == "down":
        freq = f_hi - (f_hi - f_lo) * (u ** rng.uniform(0.65, 1.35))
    else:
        peak_pos = rng.uniform(0.35, 0.65)
        arch = np.exp(-((u - peak_pos) ** 2) / (2.0 * (0.25 ** 2)))
        freq = f_lo + (f_hi - f_lo) * arch

    # Subtle biological FM vibrato
    vib_rate = rng.uniform(22.0, 48.0)
    vib_depth = rng.uniform(35.0, 110.0)
    freq = np.clip(freq + vib_depth * np.sin(2.0 * np.pi * vib_rate * t), f_min, f_max)

    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    wave = np.sin(phase)

    # Light second harmonic only if comfortably below band ceiling
    if np.max(freq) * 2.0 < f_max:
        wave = wave + 0.12 * np.sin(2.0 * phase)

    env = _asymmetric_envelope(n, sr, attack_s=rng.uniform(0.005, 0.012))
    return wave * env


def _synthesize_warble(
    sr: int,
    rng: np.random.Generator,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Synthesize a melodic warble with smooth frequency and amplitude modulation."""
    dur = rng.uniform(0.13, 0.24)
    n = max(32, int(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    u = t / dur

    f_center = rng.uniform(f_min + 450.0, f_max - 900.0)
    contour = rng.uniform(-500.0, 650.0) * np.sin(np.pi * u * rng.uniform(1.0, 2.0))
    mod_rate = rng.uniform(12.0, 24.0)
    mod_depth = rng.uniform(180.0, 520.0)

    freq = f_center + contour + mod_depth * np.sin(2.0 * np.pi * mod_rate * t)
    freq = np.clip(freq, f_min, f_max)

    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    am = 1.0 - 0.22 * (0.5 * (1.0 - np.cos(2.0 * np.pi * mod_rate * t)))
    env = _asymmetric_envelope(n, sr, attack_s=rng.uniform(0.010, 0.020))
    return np.sin(phase) * am * env


def _synthesize_trill(
    sr: int,
    rng: np.random.Generator,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Synthesize a rapid multi-pulse avian trill."""
    n_pulses = int(rng.integers(4, 9))
    pulse_dur = rng.uniform(0.018, 0.032)
    gap_dur = rng.uniform(0.010, 0.022)

    f_start = rng.uniform(f_min + 600.0, f_max - 1200.0)
    f_step = rng.uniform(-120.0, 160.0)
    bw = rng.uniform(550.0, 1300.0)
    upward = bool(rng.integers(0, 2))

    parts = []
    for idx in range(n_pulses):
        pn = max(12, int(pulse_dur * sr))
        t = np.arange(pn, dtype=np.float64) / sr
        u = t / pulse_dur
        base_f = f_start + idx * f_step
        if upward:
            freq = base_f + bw * (u ** 0.85)
        else:
            freq = base_f + bw * (1.0 - u ** 0.85)
        freq = np.clip(freq, f_min, f_max)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        pulse = np.sin(phase) * _asymmetric_envelope(pn, sr, attack_s=0.004)
        # Subtle pulse-level tapering across the trill
        pulse *= 0.75 + 0.25 * np.sin(np.pi * (idx + 0.5) / n_pulses)
        parts.append(pulse)
        if idx < n_pulses - 1:
            parts.append(np.zeros(max(4, int(gap_dur * sr)), dtype=np.float64))

    return np.concatenate(parts)


def _synthesize_bout(
    sr: int,
    rng: np.random.Generator,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Assemble 2-4 varied syllables into a short natural birdsong bout."""
    n_syllables = int(rng.integers(2, 5))
    chunks = []
    for i in range(n_syllables):
        kind = rng.choice(["sweep", "warble", "trill"], p=[0.48, 0.28, 0.24])
        if kind == "sweep":
            syl = _synthesize_sweep(sr, rng, f_min, f_max)
        elif kind == "warble":
            syl = _synthesize_warble(sr, rng, f_min, f_max)
        else:
            syl = _synthesize_trill(sr, rng, f_min, f_max)

        # Normalize syllable peak and apply slight natural level variation
        peak = np.max(np.abs(syl))
        if peak > 1e-8:
            syl = syl / peak * rng.uniform(0.65, 1.0)
        chunks.append(syl)

        if i < n_syllables - 1:
            gap_n = int(rng.uniform(0.055, 0.165) * sr)
            chunks.append(np.zeros(gap_n, dtype=np.float64))

    bout = np.concatenate(chunks)

    # Add subtle acoustic early reflections for natural outdoor ambience
    tail_n = int(0.06 * sr)
    padded = np.concatenate([bout, np.zeros(tail_n, dtype=np.float64)])
    out = padded.copy()
    for delay_s, gain in ((0.017, 0.16), (0.039, 0.08)):
        d = int(delay_s * sr)
        if d < len(padded):
            out[d:] += gain * padded[:-d]
    return out


def _analyze_speech_pauses(
    mono: np.ndarray,
    sr: int,
) -> tuple[list[tuple[int, int]], np.ndarray, float]:
    """Detect quiet/pause intervals and build a smooth speech-activity ducking envelope."""
    n_samples = len(mono)
    frame_len = max(256, int(0.030 * sr))
    hop_len = max(64, int(0.010 * sr))

    rms = librosa.feature.rms(y=mono.astype(np.float32), frame_length=frame_len, hop_length=hop_len)[0]
    if len(rms) == 0:
        return [(0, n_samples)], np.ones(n_samples, dtype=np.float64), 0.05

    non_zero_rms = rms[rms > 1e-6]
    if len(non_zero_rms) == 0:
        # Silent input fallback
        return [(0, n_samples)], np.ones(n_samples, dtype=np.float64), 0.05

    active_speech_rms = float(np.percentile(non_zero_rms, 75))

    # Identify active speech segments with librosa.effects.split
    speech_intervals = librosa.effects.split(
        mono.astype(np.float32),
        top_db=26,
        frame_length=frame_len,
        hop_length=hop_len,
    )

    # Invert speech intervals to find candidate pause / low-energy regions
    pause_intervals: list[tuple[int, int]] = []
    cursor = 0
    for start, end in speech_intervals:
        if start > cursor:
            pause_intervals.append((int(cursor), int(start)))
        cursor = max(cursor, int(end))
    if cursor < n_samples:
        pause_intervals.append((int(cursor), int(n_samples)))

    # Smooth sample-level speech mask for subtle ducking when a chirp overlaps speech
    speech_mask = np.zeros(n_samples, dtype=np.float64)
    pad = int(0.04 * sr)
    for start, end in speech_intervals:
        s = max(0, int(start) - pad)
        e = min(n_samples, int(end) + pad)
        speech_mask[s:e] = 1.0

    # Smooth transitions (~80 ms window) so ducking never pumps abruptly
    win_n = max(1, int(0.08 * sr))
    kernel = np.hanning(win_n + 2)[1:-1]
    kernel /= np.sum(kernel)
    smooth_speech = np.convolve(speech_mask, kernel, mode="same")
    duck_curve = 1.0 - 0.62 * np.clip(smooth_speech, 0.0, 1.0)

    return pause_intervals, duck_curve, active_speech_rms


def _place_birdsong(
    n_samples: int,
    sr: int,
    pause_intervals: list[tuple[int, int]],
    rng: np.random.Generator,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Place intermittent birdsong bouts naturally around detected pauses."""
    track = np.zeros(n_samples, dtype=np.float64)
    min_pause_n = int(0.14 * sr)
    valid_pauses = [(s, e) for s, e in pause_intervals if (e - s) >= min_pause_n]

    placed_starts: list[int] = []
    min_spacing_n = int(0.65 * sr)

    # Prioritize detected pauses (lead-in, mid-sentence breath pauses, trailing tail)
    for s, e in valid_pauses:
        if len(placed_starts) >= 5:
            break
        bout = _synthesize_bout(sr, rng, f_min, f_max)
        pause_len = e - s

        # Skip ultra-short pauses with some probability for natural intermittency
        if pause_len < int(0.22 * sr) and rng.random() < 0.35:
            continue

        jitter_hi = max(1, min(pause_len // 3, int(0.25 * sr)))
        start_idx = s + int(rng.integers(0, jitter_hi))

        if any(abs(start_idx - prev) < min_spacing_n for prev in placed_starts):
            continue

        end_idx = min(n_samples, start_idx + len(bout))
        seg_len = end_idx - start_idx
        if seg_len > int(0.08 * sr):
            # Fade out cleanly if truncated by end of recording
            seg = bout[:seg_len].copy()
            if end_idx == n_samples and seg_len < len(bout):
                fade_n = min(seg_len, int(0.03 * sr))
                seg[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)
            track[start_idx:end_idx] += seg
            placed_starts.append(start_idx)

    # If the clip has very few/no pauses, insert 1-2 light intermittent chirps in quieter spots
    if not placed_starts and n_samples > int(0.5 * sr):
        n_fallback = 1 if n_samples < int(2.5 * sr) else 2
        for k in range(n_fallback):
            bout = _synthesize_bout(sr, rng, f_min, f_max)
            lo = int((0.15 + 0.45 * k) * n_samples)
            hi = max(lo + 1, int((0.35 + 0.45 * k) * n_samples))
            start_idx = int(rng.integers(lo, min(hi, n_samples)))
            end_idx = min(n_samples, start_idx + len(bout))
            if end_idx > start_idx:
                track[start_idx:end_idx] += bout[: end_idx - start_idx]

    return track


def process_audio(in_wav: str, out_wav: str, seed: int = 42) -> None:
    """Load input WAV, synthesize pause-aware birdsong, protect 0-3 kHz speech, and save PCM_16."""
    audio, sr = sf.read(in_wav, always_2d=True, dtype="float64")
    n_samples, n_channels = audio.shape
    mono = np.mean(audio, axis=1)

    nyquist = 0.5 * sr
    f_min = min(2800.0, 0.65 * nyquist)
    f_max = min(7500.0, 0.90 * nyquist)
    if f_max <= f_min + 200.0:
        raise ValueError(f"Sample rate {sr} Hz is too low to synthesize 2.5-7.5 kHz birdsong.")

    rng = np.random.default_rng(seed)
    pause_intervals, duck_curve, speech_rms = _analyze_speech_pauses(mono, sr)
    bird_mono = _place_birdsong(n_samples, sr, pause_intervals, rng, f_min, f_max)

    # Strict zero-phase bandpass [~2.65 kHz, ~7.5 kHz] so 0-2.5 kHz speech formants stay untouched
    hp_hz = min(2650.0, 0.72 * nyquist)
    lp_hz = min(7500.0, 0.92 * nyquist)
    if np.any(bird_mono) and hp_hz < lp_hz:
        sos = signal.butter(6, [hp_hz, lp_hz], btype="bandpass", fs=sr, output="sos")
        bird_mono = signal.sosfiltfilt(sos, bird_mono)

    # Apply smooth speech-aware ducking
    bird_mono = bird_mono * duck_curve

    # Calibrate birdsong level relative to speech RMS while preventing speech clipping
    bird_peak = float(np.max(np.abs(bird_mono)))
    if bird_peak > 1e-8:
        active_bird = bird_mono[np.abs(bird_mono) > 0.05 * bird_peak]
        bird_rms = float(np.sqrt(np.mean(active_bird ** 2))) if len(active_bird) else bird_peak * 0.3
        target_bird_rms = np.clip(0.24 * speech_rms, 0.008, 0.065)
        gain = target_bird_rms / max(bird_rms, 1e-8)
        bird_mono = bird_mono * gain

    # Broadcast (or subtly pan if stereo) without modifying original speech samples' 0-3 kHz band
    if n_channels == 1:
        bird_layer = bird_mono[:, None]
    else:
        # Subtle spatial width across stereo channels while keeping energy balanced
        pan_gains = np.linspace(0.85, 1.0, n_channels)
        bird_layer = bird_mono[:, None] * pan_gains[None, :]

    # Ensure adding birdsong does not clip the 16-bit full scale by scaling only bird_layer if needed
    headroom = 0.985 - np.max(np.abs(audio))
    bird_max = float(np.max(np.abs(bird_layer)))
    if headroom > 0.0 and bird_max > headroom:
        # Scale down only where combined peak would exceed 0.985
        combined_abs = np.abs(audio + bird_layer)
        max_combined = float(np.max(combined_abs))
        if max_combined > 0.985:
            scale = max(0.0, (0.985 - float(np.max(np.abs(audio)))) / max(bird_max, 1e-8))
            bird_layer = bird_layer * min(1.0, max(0.25, scale))

    mixed = np.clip(audio + bird_layer, -1.0, 1.0)
    if n_channels == 1:
        mixed = mixed[:, 0]

    out_dir = os.path.dirname(os.path.abspath(out_wav))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sf.write(out_wav, mixed, sr, subtype="PCM_16")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize realistic intermittent birdsong (2.5-7.5 kHz) around speech pauses."
    )
    parser.add_argument("in_wav", help="Path to input WAV file")
    parser.add_argument("out_wav", help="Path to output PCM_16 WAV file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    process_audio(args.in_wav, args.out_wav, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
