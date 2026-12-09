#!/usr/bin/env python3
"""Synthesize realistic intermittent birdsong (2.5-7.5 kHz) timed around speech pauses
and mix onto a speech WAV while preserving 0-3 kHz speech clarity, duration, sample rate,
and PCM_16 encoding.

Usage:
    python script.py <in_wav> <out_wav>
"""

import argparse
import numpy as np
import librosa
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d


def make_envelope(
    n_samples: int, attack_frac: float = 0.14, release_frac: float = 0.34
) -> np.ndarray:
    """Create a smooth raised-cosine attack/sustain/release envelope."""
    if n_samples <= 1:
        return np.ones(n_samples, dtype=np.float64)
    env = np.ones(n_samples, dtype=np.float64)
    n_att = max(1, min(n_samples // 2, int(round(n_samples * attack_frac))))
    n_rel = max(1, min(n_samples - n_att, int(round(n_samples * release_frac))))
    env[:n_att] = 0.5 * (
        1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_att, endpoint=False))
    )
    env[n_samples - n_rel :] = 0.5 * (
        1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_rel, endpoint=True))
    )
    return env


def add_segment(buf: np.ndarray, seg: np.ndarray, start_idx: int) -> None:
    """Safely accumulate a 1D segment into a 1D buffer at start_idx."""
    n = len(buf)
    m = len(seg)
    src_start = max(0, -start_idx)
    dst_start = max(0, start_idx)
    dst_end = min(n, start_idx + m)
    if dst_end > dst_start:
        length = dst_end - dst_start
        buf[dst_start:dst_end] += seg[src_start : src_start + length]


def synth_syrinx_tone(
    f_inst: np.ndarray,
    env: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    f_min: float,
    f_max: float,
    harmonic_amt: float = 0.10,
    breath_amt: float = 0.015,
    am_mod: np.ndarray | None = None,
) -> np.ndarray:
    """Generate a phase-continuous FM bird tone with alias-free harmonic & breathiness."""
    n_samps = len(f_inst)
    if n_samps == 0:
        return np.zeros(0, dtype=np.float64)

    f_clipped = np.clip(f_inst, f_min, f_max)
    phase = 2.0 * np.pi * np.cumsum(f_clipped) / float(sr)
    sig = np.sin(phase)

    # Add soft 2nd harmonic only where it stays safely below Nyquist (prevents aliasing)
    harm_gate = np.clip((0.44 * sr - 2.0 * f_clipped) / 500.0, 0.0, 1.0)
    if harmonic_amt > 0.0 and np.any(harm_gate > 0.0):
        sig = sig + harmonic_amt * harm_gate * np.sin(2.0 * phase + 0.35)

    if breath_amt > 0.0:
        sig = sig + breath_amt * rng.standard_normal(n_samps)

    if am_mod is not None:
        sig = sig * am_mod

    sig = sig * env
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig /= peak
    return sig


def synth_sweep(
    sr: int, rng: np.random.Generator, f_min: float, f_max: float, upward: bool | None = None
) -> np.ndarray:
    """Curved FM upsweep or downsweep chirp with subtle vibrato."""
    dur = float(rng.uniform(0.060, 0.125))
    n = max(16, int(round(dur * sr)))
    t = np.linspace(0.0, dur, n, endpoint=False)
    u = np.linspace(0.0, 1.0, n, endpoint=False)

    if upward is None:
        upward = bool(rng.random() < 0.55)

    span = f_max - f_min
    if upward:
        f0 = f_min + rng.uniform(0.08, 0.32) * span
        f1 = min(f_max, f0 + rng.uniform(0.28, 0.58) * span)
        curve = float(rng.uniform(0.65, 1.45))
    else:
        f0 = f_min + rng.uniform(0.55, 0.94) * span
        f1 = max(f_min, f0 - rng.uniform(0.28, 0.58) * span)
        curve = float(rng.uniform(0.60, 1.35))

    vib_hz = float(rng.uniform(28.0, 52.0))
    vib_depth = float(rng.uniform(45.0, 130.0))
    f_inst = f0 + (f1 - f0) * (u ** curve) + vib_depth * np.sin(2.0 * np.pi * vib_hz * t)
    env = make_envelope(n, attack_frac=0.14, release_frac=0.38)
    return synth_syrinx_tone(f_inst, env, sr, rng, f_min, f_max, harmonic_amt=0.10)


def synth_arch(sr: int, rng: np.random.Generator, f_min: float, f_max: float) -> np.ndarray:
    """Classic songbird arched/chevron whistle rising to a peak and gliding back down."""
    dur = float(rng.uniform(0.085, 0.165))
    n = max(16, int(round(dur * sr)))
    t = np.linspace(0.0, dur, n, endpoint=False)
    u = np.linspace(0.0, 1.0, n, endpoint=False)

    span = f_max - f_min
    f_start = f_min + rng.uniform(0.14, 0.36) * span
    f_peak = min(f_max, f_start + rng.uniform(0.32, 0.56) * span)
    f_end = f_min + rng.uniform(0.16, 0.44) * span
    peak_pos = float(rng.uniform(0.32, 0.58))

    f_inst = np.empty(n, dtype=np.float64)
    rise = u <= peak_pos
    u_rise = u[rise] / max(1e-6, peak_pos)
    u_fall = (u[~rise] - peak_pos) / max(1e-6, 1.0 - peak_pos)
    f_inst[rise] = f_start + (f_peak - f_start) * np.sin(0.5 * np.pi * u_rise)
    f_inst[~rise] = f_end + (f_peak - f_end) * np.cos(0.5 * np.pi * u_fall)

    vib_hz = float(rng.uniform(30.0, 48.0))
    f_inst += rng.uniform(35.0, 95.0) * np.sin(2.0 * np.pi * vib_hz * t)
    env = make_envelope(n, attack_frac=0.16, release_frac=0.36)
    return synth_syrinx_tone(f_inst, env, sr, rng, f_min, f_max, harmonic_amt=0.12)


def synth_warble(sr: int, rng: np.random.Generator, f_min: float, f_max: float) -> np.ndarray:
    """Melodic FM/AM warble with drifting carrier pitch."""
    dur = float(rng.uniform(0.16, 0.28))
    n = max(32, int(round(dur * sr)))
    t = np.linspace(0.0, dur, n, endpoint=False)
    u = np.linspace(0.0, 1.0, n, endpoint=False)

    span = f_max - f_min
    f_base0 = f_min + rng.uniform(0.24, 0.58) * span
    f_base1 = np.clip(f_base0 + rng.uniform(-0.22, 0.24) * span, f_min + 0.15 * span, f_max - 0.15 * span)
    fm_hz = float(rng.uniform(14.0, 25.0))
    fm_depth = float(rng.uniform(320.0, 680.0))

    fm_phase = 2.0 * np.pi * fm_hz * t + rng.uniform(0.0, 2.0 * np.pi)
    f_inst = (
        f_base0
        + (f_base1 - f_base0) * (0.5 - 0.5 * np.cos(np.pi * u))
        + fm_depth * np.sin(fm_phase)
        + 0.25 * fm_depth * np.sin(2.0 * fm_phase + 0.6)
    )
    am_mod = 0.84 + 0.16 * np.sin(fm_phase + 0.4)
    env = make_envelope(n, attack_frac=0.14, release_frac=0.32)
    return synth_syrinx_tone(
        f_inst, env, sr, rng, f_min, f_max, harmonic_amt=0.09, am_mod=am_mod
    )


def synth_trill(sr: int, rng: np.random.Generator, f_min: float, f_max: float) -> np.ndarray:
    """Rapid staccato burst of 3-5 repeating micro-chirps with natural taper."""
    n_notes = int(rng.integers(3, 6))
    note_dur = float(rng.uniform(0.032, 0.048))
    gap_dur = float(rng.uniform(0.022, 0.038))
    step_samps = max(8, int(round((note_dur + gap_dur) * sr)))
    note_samps = max(8, int(round(note_dur * sr)))
    total_samps = (n_notes - 1) * step_samps + note_samps
    buf = np.zeros(total_samps, dtype=np.float64)

    span = f_max - f_min
    downward = bool(rng.random() < 0.65)
    f_hi = f_min + rng.uniform(0.58, 0.92) * span
    f_lo = max(f_min + 0.10 * span, f_hi - rng.uniform(0.26, 0.48) * span)
    drift_per_note = float(rng.uniform(-90.0, 70.0))

    for i in range(n_notes):
        u = np.linspace(0.0, 1.0, note_samps, endpoint=False)
        shift = i * drift_per_note
        if downward:
            f_inst = (f_hi + shift) + ((f_lo + shift) - (f_hi + shift)) * (u ** 0.85)
        else:
            f_inst = (f_lo + shift) + ((f_hi + shift) - (f_lo + shift)) * (u ** 0.9)
        env = make_envelope(note_samps, attack_frac=0.15, release_frac=0.40)
        note = synth_syrinx_tone(
            f_inst, env, sr, rng, f_min, f_max, harmonic_amt=0.08, breath_amt=0.012
        )
        # Gentle natural arc in amplitude across the trill
        gain = 0.72 + 0.28 * np.sin(np.pi * (i + 0.5) / n_notes)
        add_segment(buf, gain * note, i * step_samps)

    return buf


def synth_bird_bout(
    bout_type: str, sr: int, rng: np.random.Generator, f_min: float, f_max: float
) -> np.ndarray:
    """Assemble a natural 1-3 syllable birdsong bout."""
    if bout_type == "single_call":
        return synth_arch(sr, rng, f_min, f_max) if rng.random() < 0.6 else synth_sweep(sr, rng, f_min, f_max)

    if bout_type == "double_chirp":
        c1 = synth_sweep(sr, rng, f_min, f_max, upward=True)
        c2 = synth_arch(sr, rng, f_min, f_max)
        gap = int(round(rng.uniform(0.050, 0.095) * sr))
        out = np.zeros(len(c1) + gap + len(c2), dtype=np.float64)
        add_segment(out, 0.85 * c1, 0)
        add_segment(out, 1.00 * c2, len(c1) + gap)
        return out

    if bout_type == "trill_burst":
        trill = synth_trill(sr, rng, f_min, f_max)
        if rng.random() < 0.45:
            tail = synth_sweep(sr, rng, f_min, f_max, upward=True)
            gap = int(round(rng.uniform(0.045, 0.080) * sr))
            out = np.zeros(len(trill) + gap + len(tail), dtype=np.float64)
            add_segment(out, 0.92 * trill, 0)
            add_segment(out, 0.80 * tail, len(trill) + gap)
            return out
        return trill

    # warble_phrase
    intro = synth_sweep(sr, rng, f_min, f_max, upward=True)
    warble = synth_warble(sr, rng, f_min, f_max)
    gap = int(round(rng.uniform(0.045, 0.085) * sr))
    out = np.zeros(len(intro) + gap + len(warble), dtype=np.float64)
    add_segment(out, 0.78 * intro, 0)
    add_segment(out, 1.00 * warble, len(intro) + gap)
    return out


def add_outdoor_reflections(
    stem: np.ndarray, sr: int, rng: np.random.Generator
) -> np.ndarray:
    """Apply subtle, softened outdoor early reflections to the birdsong stem."""
    out = stem.copy()
    n = len(stem)
    taps = [
        (float(rng.uniform(0.022, 0.038)), 0.16),
        (float(rng.uniform(0.050, 0.075)), 0.09),
        (float(rng.uniform(0.085, 0.118)), 0.045),
    ]
    for delay_s, gain in taps:
        d = int(round(delay_s * sr))
        if 0 < d < n:
            delayed = np.zeros(n, dtype=np.float64)
            delayed[d:] = stem[:-d]
            if n >= 3:
                delayed[1:-1] = (
                    0.25 * delayed[:-2] + 0.50 * delayed[1:-1] + 0.25 * delayed[2:]
                )
            out += gain * delayed
    return out


def bandpass_bird_stem(stem: np.ndarray, sr: int) -> np.ndarray:
    """Zero-phase bandpass filter keeping birdsong cleanly in ~2.65-7.45 kHz
    so 0-3 kHz Mandarin speech remains unmasked."""
    nyq = 0.5 * sr
    low_hz = min(2650.0, 0.34 * sr)
    high_hz = min(7450.0, 0.465 * sr)
    if len(stem) <= 64 or not (0.0 < low_hz < high_hz < nyq):
        return stem
    sos = signal.butter(6, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, stem)


def analyze_speech_cadence(
    mono: np.ndarray, sr: int
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Analyze speech RMS, pause regions, and smooth speech-activity envelope."""
    n_samples = len(mono)
    frame_len = min(max(64, int(round(0.025 * sr))), max(64, n_samples))
    hop_len = min(max(16, int(round(0.010 * sr))), max(16, frame_len // 2))

    rms = librosa.feature.rms(
        y=mono.astype(np.float32),
        frame_length=frame_len,
        hop_length=hop_len,
        center=True,
    )[0].astype(np.float64)
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_len)
    rms_smooth = gaussian_filter1d(rms, sigma=3.0)

    p95 = float(np.percentile(rms_smooth, 95)) if len(rms_smooth) > 0 else 0.0
    active_mask = rms_smooth > max(1e-5, 0.15 * p95)
    if np.any(active_mask):
        speech_rms = float(np.sqrt(np.mean(rms[active_mask] ** 2)))
    else:
        speech_rms = float(np.sqrt(np.mean(mono ** 2)))
    speech_rms = max(speech_rms, 1e-3)

    # Smooth speech activity in [0, 1] for gentle ducking during active speech
    activity_frames = np.clip(
        (rms_smooth - 0.10 * p95) / max(1e-6, 0.35 * p95), 0.0, 1.0
    )
    activity_frames = gaussian_filter1d(activity_frames, sigma=4.0)
    sample_times = np.arange(n_samples, dtype=np.float64) / float(sr)
    if len(times) >= 2:
        speech_activity = np.interp(sample_times, times, activity_frames)
    else:
        speech_activity = np.zeros(n_samples, dtype=np.float64)

    return speech_rms, rms_smooth, times, speech_activity


def schedule_bird_anchors(
    rms_smooth: np.ndarray, times: np.ndarray, duration: float, rng: np.random.Generator
) -> list[float]:
    """Select intermittent birdsong start times naturally anchored around speech pauses."""
    if duration < 0.25 or len(times) < 2:
        return []

    hop_sec = float(times[1] - times[0])
    p95 = float(np.percentile(rms_smooth, 95))
    pause_thresh = max(1e-5, 0.22 * p95)
    pause_score = 1.0 - np.clip(rms_smooth / max(1e-6, 0.38 * p95), 0.0, 1.0)

    candidates: list[tuple[float, float]] = []

    # 1. Contiguous low-energy pause segments (leading, inter-clause, trailing)
    is_pause = rms_smooth <= pause_thresh
    padded = np.concatenate(([False], is_pause, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]

    for s_idx, e_idx in zip(starts, ends):
        t0 = float(times[s_idx])
        t1 = float(times[min(e_idx, len(times) - 1)])
        seg_dur = t1 - t0
        if seg_dur < 0.07:
            continue
        if seg_dur > 1.8:
            t_cur = t0 + float(rng.uniform(0.15, 0.45))
            while t_cur < t1 - 0.35:
                candidates.append((t_cur, 1.4 + float(rng.uniform(0.0, 0.2))))
                t_cur += float(rng.uniform(1.3, 2.2))
        else:
            # Anchor slightly into the pause so the chirp sits naturally inside it
            anchor = t0 + min(0.12, 0.30 * seg_dur)
            mean_score = float(np.mean(pause_score[s_idx:e_idx]))
            priority = 1.0 + min(seg_dur, 0.8) + 0.6 * mean_score
            candidates.append((anchor, priority))

    # 2. Local RMS dips (phrase-boundary cadence valleys)
    min_dist = max(1, int(round(0.60 / max(1e-6, hop_sec))))
    valleys, _ = signal.find_peaks(-rms_smooth, distance=min_dist)
    for v_idx in valleys:
        t_v = float(times[v_idx])
        if 0.08 <= t_v <= max(0.08, duration - 0.22):
            candidates.append((t_v, 0.65 * float(pause_score[v_idx]) + 0.15))

    # Determine intermittent bout count and spacing
    n_target = max(2, int(round(duration / 1.55))) if duration >= 2.0 else 1
    min_spacing = min(1.35, max(0.55, duration / float(n_target + 1)))

    # Greedily select highest-priority well-spaced anchors
    candidates.sort(key=lambda item: item[1], reverse=True)
    selected: list[float] = []
    for t_cand, _ in candidates:
        t_clamped = float(np.clip(t_cand, 0.03, max(0.03, duration - 0.24)))
        if all(abs(t_clamped - t_sel) >= min_spacing for t_sel in selected):
            selected.append(t_clamped)
            if len(selected) >= n_target:
                break

    # Fallback: fill under-covered windows at their lowest-energy frames
    if len(selected) < n_target:
        edges_t = np.linspace(0.05, max(0.10, duration - 0.25), n_target + 1)
        for i in range(n_target):
            w0, w1 = float(edges_t[i]), float(edges_t[i + 1])
            if any(abs(t_sel - 0.5 * (w0 + w1)) < 0.65 * min_spacing for t_sel in selected):
                continue
            mask = (times >= w0) & (times <= w1)
            if np.any(mask):
                idxs = np.where(mask)[0]
                best_idx = idxs[int(np.argmin(rms_smooth[idxs]))]
                t_best = float(np.clip(times[best_idx], 0.03, max(0.03, duration - 0.24)))
                if all(abs(t_best - t_sel) >= 0.55 * min_spacing for t_sel in selected):
                    selected.append(t_best)

    selected.sort()
    return selected


def mix_birdsong(
    in_wav: str, out_wav: str, seed: int = 42, bird_level_db: float = -12.5
) -> None:
    """Synthesize intermittent birdsong around speech pauses and write PCM_16 WAV."""
    audio, sr = sf.read(in_wav, dtype="float64", always_2d=False)
    is_mono = audio.ndim == 1
    if len(audio) == 0:
        sf.write(out_wav, audio, sr, subtype="PCM_16")
        return

    mono = audio if is_mono else np.mean(audio, axis=1)
    n_samples = len(mono)
    n_channels = 1 if is_mono else audio.shape[1]
    duration = n_samples / float(sr)

    rng = np.random.default_rng(seed)

    # Chirp frequency bounds (~2.75-7.35 kHz, safely inside Nyquist at >=16 kHz)
    f_min = min(2750.0, 0.36 * sr)
    f_max = min(7350.0, 0.455 * sr)
    if f_min >= f_max:
        sf.write(out_wav, np.clip(audio, -0.9999, 0.9999), sr, subtype="PCM_16")
        return

    speech_rms, rms_smooth, times, speech_activity = analyze_speech_cadence(mono, sr)
    anchors = schedule_bird_anchors(rms_smooth, times, duration, rng)

    bout_palette = ["single_call", "double_chirp", "trill_burst", "warble_phrase"]
    bird_stem = np.zeros((n_samples, n_channels), dtype=np.float64)
    prev_type = ""

    for t_anchor in anchors:
        choices = [b for b in bout_palette if b != prev_type]
        bout_type = str(rng.choice(choices))
        prev_type = bout_type

        bout = synth_bird_bout(bout_type, sr, rng, f_min, f_max)
        bout_gain = float(rng.uniform(0.75, 1.05))
        bout = bout * bout_gain

        # Keep bout comfortably inside clip boundaries
        start_idx = int(round(t_anchor * sr))
        max_start = max(0, n_samples - len(bout) - int(round(0.02 * sr)))
        start_idx = min(start_idx, max_start)

        if n_channels == 1:
            add_segment(bird_stem[:, 0], bout, start_idx)
        else:
            # Subtle per-bout stereo placement for multi-channel recordings
            pan = float(rng.uniform(0.28, 0.72))
            gains = np.ones(n_channels, dtype=np.float64)
            gains[0] = np.cos(0.5 * np.pi * pan) * np.sqrt(2.0)
            gains[1] = np.sin(0.5 * np.pi * pan) * np.sqrt(2.0)
            for ch in range(n_channels):
                add_segment(bird_stem[:, ch], gains[ch] * bout, start_idx)

    # Add outdoor ambience and strictly band-limit birdsong to protect 0-3 kHz speech
    for ch in range(n_channels):
        ch_sig = add_outdoor_reflections(bird_stem[:, ch], sr, rng)
        ch_sig = bandpass_bird_stem(ch_sig, sr)
        bird_stem[:, ch] = ch_sig

    # Calibrate birdsong level relative to active speech RMS
    bird_mono = np.mean(bird_stem, axis=1)
    bird_peak = float(np.max(np.abs(bird_mono)))
    if bird_peak > 1e-8:
        active_bird = bird_mono[np.abs(bird_mono) > 0.05 * bird_peak]
        bird_rms = float(np.sqrt(np.mean(active_bird ** 2))) if len(active_bird) > 0 else bird_peak
        target_rms = speech_rms * (10.0 ** (bird_level_db / 20.0))
        bird_stem *= target_rms / max(bird_rms, 1e-8)

    # Smoothly duck birdsong by ~7 dB during active speech syllables
    duck_gain = 1.0 - 0.55 * speech_activity
    bird_stem *= duck_gain[:, None]

    # Tiny fade at clip boundaries to guarantee zero clicks
    fade_len = min(int(round(0.010 * sr)), n_samples // 10)
    if fade_len > 1:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)[:, None]
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float64)[:, None]
        bird_stem[:fade_len] *= fade_in
        bird_stem[-fade_len:] *= fade_out

    mixed = audio + (bird_stem[:, 0] if is_mono else bird_stem)

    # Linear peak headroom guard (zero nonlinear distortion in 0-3 kHz speech)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.985:
        mixed = mixed * (0.985 / peak)
    mixed = np.clip(mixed, -0.9999, 0.9999)

    sf.write(out_wav, mixed, sr, subtype="PCM_16")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mix realistic intermittent birdsong (2.5-7.5 kHz) onto speech audio."
    )
    parser.add_argument("in_wav", help="Input WAV path")
    parser.add_argument("out_wav", help="Output WAV path (PCM_16)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--bird-db",
        type=float,
        default=-12.5,
        help="Birdsong active RMS level in dB relative to speech RMS (default: -12.5)",
    )
    args = parser.parse_args()
    mix_birdsong(args.in_wav, args.out_wav, seed=args.seed, bird_level_db=args.bird_db)


if __name__ == "__main__":
    main()