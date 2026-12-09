#!/usr/bin/env python3
"""Synthesize realistic intermittent natural birdsong and mix onto speech.

Usage:
    python script.py <in_wav> <out_wav>
"""

import argparse
import sys
import numpy as np
import scipy.signal as signal
import librosa
import soundfile as sf


def make_envelope(n_samples: int, att_frac: float = 0.14, rel_frac: float = 0.28) -> np.ndarray:
    """Create a smooth, click-free asymmetric raised-cosine envelope."""
    if n_samples <= 2:
        return np.ones(n_samples, dtype=np.float64)

    n_att = max(2, int(round(n_samples * att_frac)))
    n_rel = max(2, int(round(n_samples * rel_frac)))
    if n_att + n_rel > n_samples:
        scale = n_samples / float(n_att + n_rel)
        n_att = max(1, int(np.floor(n_att * scale)))
        n_rel = max(1, n_samples - n_att)

    env = np.ones(n_samples, dtype=np.float64)
    env[:n_att] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_att, endpoint=False)))
    env[-n_rel:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_rel, endpoint=True)))

    # Subtle natural body decay so notes feel organic rather than flat-topped
    t = np.linspace(0.0, 1.0, n_samples, endpoint=False)
    env *= 1.0 - 0.18 * (t ** 1.6)
    peak = np.max(env)
    return env / peak if peak > 1e-12 else env


def synth_syllable(
    sr: int,
    dur: float,
    kind: str,
    f_low: float,
    f_high: float,
    rng: np.random.Generator,
    amp: float = 1.0,
) -> np.ndarray:
    """Synthesize a single natural songbird syllable with continuous-phase FM."""
    n = max(16, int(round(dur * sr)))
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    t_sec = t * dur

    f_min_safe = 3250.0
    f_max_safe = min(6500.0, 0.43 * sr)
    f_lo = float(np.clip(min(f_low, f_high), f_min_safe, f_max_safe - 150.0))
    f_hi = float(np.clip(max(f_low, f_high), f_lo + 120.0, f_max_safe))

    if kind == "arch":
        # Inverted-U parabolic/sine arch typical of robins, thrushes, and warblers
        skew = rng.uniform(0.75, 1.15)
        contour = np.sin(np.pi * (t ** skew)) ** rng.uniform(0.95, 1.35)
        f_inst = f_lo + (f_hi - f_lo) * contour
        att_frac, rel_frac = 0.14, 0.30
    elif kind == "down_sweep":
        # Curved downward FM sweep
        curve = rng.uniform(0.65, 1.35)
        f_inst = f_hi * ((f_lo / f_hi) ** (t ** curve))
        att_frac, rel_frac = 0.10, 0.32
    elif kind == "up_sweep":
        # Curved upward FM sweep
        curve = rng.uniform(0.70, 1.30)
        f_inst = f_lo * ((f_hi / f_lo) ** (t ** curve))
        att_frac, rel_frac = 0.16, 0.24
    elif kind == "hook":
        # Quick rising grace-note hook into a smooth descending glide
        peak_pos = rng.uniform(0.22, 0.36)
        f_end = rng.uniform(f_lo + 0.15 * (f_hi - f_lo), f_lo + 0.45 * (f_hi - f_lo))
        f_inst = np.empty(n, dtype=np.float64)
        up = t <= peak_pos
        u_up = t[up] / max(peak_pos, 1e-6)
        u_dn = (t[~up] - peak_pos) / max(1.0 - peak_pos, 1e-6)
        f_inst[up] = f_lo + (f_hi - f_lo) * (0.5 * (1.0 - np.cos(np.pi * u_up)))
        f_inst[~up] = f_hi + (f_end - f_hi) * (0.5 * (1.0 - np.cos(np.pi * (u_dn ** 0.85))))
        att_frac, rel_frac = 0.12, 0.30
    else:
        # Short crisp micro-chirp for rapid trills (slight arched descent)
        f_mid = f_lo + 0.75 * (f_hi - f_lo)
        f_inst = f_mid + (f_hi - f_mid) * np.sin(np.pi * (t ** 0.65)) - (f_mid - f_lo) * (t ** 1.3)
        att_frac, rel_frac = 0.14, 0.30

    # Organic micro-vibrato on longer syllables
    if dur >= 0.065:
        vib_hz = rng.uniform(26.0, 44.0)
        vib_depth = rng.uniform(18.0, 55.0)
        vib_env = np.sin(np.pi * t)
        f_inst = f_inst + vib_depth * vib_env * np.sin(2.0 * np.pi * vib_hz * t_sec + rng.uniform(0, 2 * np.pi))

    f_inst = np.clip(f_inst, f_min_safe, f_max_safe)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)

    # Fundamental + frequency-gated harmonics cleanly capped within <= 7.55 kHz
    lp_harm = min(7550.0, 0.46 * sr)
    sig = np.sin(phase)

    h2_mask = np.clip((lp_harm - 2.0 * f_inst) / 550.0, 0.0, 1.0)
    h2_amp = rng.uniform(0.11, 0.22)
    sig += h2_amp * h2_mask * np.sin(2.0 * phase + rng.uniform(0.0, 2.0 * np.pi))

    h3_mask = np.clip((lp_harm - 3.0 * f_inst) / 550.0, 0.0, 1.0)
    if np.any(h3_mask > 0.0):
        sig += rng.uniform(0.02, 0.05) * h3_mask * np.sin(3.0 * phase + rng.uniform(0.0, 2.0 * np.pi))

    env = make_envelope(n, att_frac=att_frac, rel_frac=rel_frac)
    if dur >= 0.08:
        am_hz = rng.uniform(22.0, 38.0)
        env = env * (1.0 + 0.06 * np.sin(2.0 * np.pi * am_hz * t_sec))

    out = sig * env

    # Very subtle syrinx airiness strictly confined to the syllable envelope and 3.4-6.8 kHz
    if n >= 64:
        nyq = 0.5 * sr
        b_lo = min(3400.0, 0.35 * sr) / nyq
        b_hi = min(6800.0, 0.45 * sr) / nyq
        if b_lo < b_hi:
            sos_air = signal.butter(4, [b_lo, b_hi], btype="bandpass", output="sos")
            air = signal.sosfiltfilt(sos_air, rng.standard_normal(n))
            air_rms = float(np.sqrt(np.mean(air ** 2)) + 1e-12)
            out_rms = float(np.sqrt(np.mean(out ** 2)) + 1e-12)
            out = out + (0.028 * out_rms / air_rms) * air * env

    return amp * out


def build_trill(sr: int, rng: np.random.Generator, base_low: float, base_high: float) -> np.ndarray:
    """Synthesize a rapid multi-pulse bird trill with natural pitch and amplitude contour."""
    n_pulses = int(rng.integers(4, 7))
    pulse_dur = float(rng.uniform(0.030, 0.044))
    gap_dur = float(rng.uniform(0.015, 0.025))
    gap_samples = max(4, int(round(gap_dur * sr)))

    parts = []
    drift_dir = rng.choice([-1.0, 1.0])
    for i in range(n_pulses):
        frac = i / max(1, n_pulses - 1)
        # Natural swell-and-taper across the trill
        amp = 0.62 + 0.38 * np.sin(np.pi * (0.15 + 0.70 * frac))
        pitch_shift = drift_dir * 180.0 * (frac - 0.5) + rng.uniform(-60.0, 60.0)
        p_dur = pulse_dur * rng.uniform(0.92, 1.08)
        pulse = synth_syllable(
            sr=sr,
            dur=p_dur,
            kind="trill_pulse",
            f_low=base_low + pitch_shift,
            f_high=base_high + pitch_shift,
            rng=rng,
            amp=amp,
        )
        parts.append(pulse)
        if i < n_pulses - 1:
            parts.append(np.zeros(gap_samples, dtype=np.float64))

    return np.concatenate(parts)


def build_bout(sr: int, archetype: int, rng: np.random.Generator) -> np.ndarray:
    """Build one cohesive multi-note birdsong phrase/bout."""
    segments = []

    def add_gap(lo_s: float, hi_s: float) -> None:
        segments.append(np.zeros(max(8, int(round(rng.uniform(lo_s, hi_s) * sr))), dtype=np.float64))

    if archetype % 3 == 0:
        # Phrase A: hooked chirp -> inverted-U arch -> light downward sweep
        segments.append(synth_syllable(sr, rng.uniform(0.085, 0.125), "hook", 3450.0, 5250.0, rng, amp=0.92))
        add_gap(0.055, 0.095)
        segments.append(synth_syllable(sr, rng.uniform(0.110, 0.155), "arch", 3650.0, 5650.0, rng, amp=1.00))
        add_gap(0.060, 0.105)
        segments.append(synth_syllable(sr, rng.uniform(0.065, 0.095), "down_sweep", 3500.0, 5900.0, rng, amp=0.78))
    elif archetype % 3 == 1:
        # Phrase B: gentle rising lead-in -> rapid trill
        segments.append(synth_syllable(sr, rng.uniform(0.075, 0.110), "up_sweep", 3400.0, 5150.0, rng, amp=0.82))
        add_gap(0.045, 0.080)
        segments.append(build_trill(sr, rng, base_low=4050.0, base_high=5750.0))
    else:
        # Phrase C: paired double-chirp call -> expressive inverted-U arch
        segments.append(synth_syllable(sr, rng.uniform(0.060, 0.085), "down_sweep", 3750.0, 5550.0, rng, amp=0.88))
        add_gap(0.038, 0.062)
        segments.append(synth_syllable(sr, rng.uniform(0.065, 0.092), "down_sweep", 3950.0, 5850.0, rng, amp=0.95))
        add_gap(0.070, 0.115)
        segments.append(synth_syllable(sr, rng.uniform(0.105, 0.150), "arch", 3500.0, 5350.0, rng, amp=0.92))

    return np.concatenate(segments)


def compute_upper_mid_energy(speech_mono: np.ndarray, sr: int, n_fft: int = 1024, hop_length: int = 256):
    """Track frame-level speech energy in the 3.2-7.5 kHz band via librosa STFT."""
    S = np.abs(librosa.stft(speech_mono.astype(np.float32), n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band = (freqs >= 3200.0) & (freqs <= min(7500.0, 0.48 * sr))
    if np.any(band):
        band_energy = np.mean(S[band, :] ** 2, axis=0)
    else:
        band_energy = np.mean(S ** 2, axis=0)

    # Smooth energy contour slightly (~80 ms window)
    win_frames = max(3, int(round(0.08 * sr / hop_length)) | 1)
    kernel = np.hanning(win_frames)
    kernel /= np.sum(kernel)
    smooth_energy = np.convolve(band_energy, kernel, mode="same")
    times = librosa.frames_to_time(np.arange(len(smooth_energy)), sr=sr, hop_length=hop_length)
    return times, smooth_energy


def apply_outdoor_reverb(dry: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle short outdoor early reflections so chirps sit naturally in space."""
    ir_len = max(32, int(round(0.16 * sr)))
    ir = np.zeros(ir_len, dtype=np.float64)
    ir[0] = 1.0

    # Sparse early reflections (trees / ground / open-air distance cues)
    taps = [(0.015, 0.11), (0.031, -0.075), (0.052, 0.048), (0.079, -0.030)]
    for delay_s, gain in taps:
        idx = int(round(delay_s * sr))
        if 1 <= idx < ir_len:
            ir[idx] += gain

    # Very light exponentially decaying diffuse air tail
    t_ir = np.arange(ir_len, dtype=np.float64) / float(sr)
    tail = rng.standard_normal(ir_len) * np.exp(-t_ir / 0.042)
    tail[: max(1, int(round(0.010 * sr)))] = 0.0
    ir += 0.016 * tail

    wet = signal.fftconvolve(dry, ir, mode="full")[: len(dry)]
    return wet


def bandpass_bird_bus(bird: np.ndarray, sr: int) -> np.ndarray:
    """Apply steep zero-phase bandpass (3.1-7.6 kHz) so 0-3 kHz speech stays completely clean."""
    n = bird.shape[0]
    if n < 64:
        return bird

    nyq = 0.5 * sr
    hp_hz = min(3100.0, 0.40 * sr)
    lp_hz = min(7600.0, 0.46 * sr)
    if hp_hz >= lp_hz * 0.95:
        return bird

    sos_hp = signal.butter(8, hp_hz / nyq, btype="highpass", output="sos")
    sos_lp = signal.butter(6, lp_hz / nyq, btype="lowpass", output="sos")

    out = signal.sosfiltfilt(sos_hp, bird, axis=0)
    out = signal.sosfiltfilt(sos_lp, out, axis=0)
    return out


def synthesize_birdsong_track(speech_mono: np.ndarray, sr: int, seed: int = 42) -> np.ndarray:
    """Schedule and render intermittent natural birdsong bouts aligned to quieter upper-mid slots."""
    rng = np.random.default_rng(seed)
    n_samples = len(speech_mono)
    duration = n_samples / float(sr)
    bird_dry = np.zeros(n_samples, dtype=np.float64)

    if duration < 0.15:
        return bird_dry

    times, band_energy = compute_upper_mid_energy(speech_mono, sr)
    hop_dt = float(times[1] - times[0]) if len(times) > 1 else 0.01

    margin_start = min(0.18, 0.08 * duration)
    margin_end = min(0.20, 0.08 * duration)
    usable = max(0.05, duration - margin_start - margin_end)

    # Place intermittent phrases (~1 bout every 1.4-1.5 s, leaving genuine quiet gaps between bouts)
    n_bouts = max(1, int(round(usable / 1.45)))
    sector_dur = usable / float(n_bouts)

    for b_idx in range(n_bouts):
        bout = build_bout(sr, archetype=b_idx, rng=rng)
        bout_dur = len(bout) / float(sr)

        # Keep bouts reasonably sized inside short sectors
        max_bout_dur = max(0.12, sector_dur * 0.72)
        if bout_dur > max_bout_dur:
            cut_n = max(16, int(round(max_bout_dur * sr)))
            bout = bout[:cut_n].copy()
            fade_n = min(cut_n // 3, int(round(0.020 * sr)))
            if fade_n > 1:
                bout[-fade_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
            bout_dur = len(bout) / float(sr)

        sec_start = margin_start + b_idx * sector_dur
        sec_end = sec_start + sector_dur
        latest_start = max(sec_start, sec_end - bout_dur)

        # Pick start time inside this sector with lowest upper-mid (3.2-7.5 kHz) speech energy
        cand_starts = np.linspace(sec_start, latest_start, num=25)
        best_start = float(cand_starts[len(cand_starts) // 2])
        best_score = np.inf
        bout_frames = max(1, int(round(bout_dur / max(hop_dt, 1e-4))))

        for c_t in cand_starts:
            f0 = int(np.searchsorted(times, c_t))
            f1 = min(len(band_energy), f0 + bout_frames)
            if f1 <= f0:
                score = 0.0
            else:
                score = float(np.mean(band_energy[f0:f1]))
            # Mildly favor centering away from hard sector borders so bouts stay separated
            center_bias = 0.08 * abs((c_t - sec_start) / max(latest_start - sec_start, 1e-6) - 0.5)
            total_score = score * (1.0 + center_bias)
            if total_score < best_score:
                best_score = total_score
                best_start = float(c_t)

        # Slight per-bout distance/level variation for natural depth
        bout_gain = float(rng.uniform(0.78, 1.05))
        start_idx = int(round(best_start * sr))
        end_idx = min(n_samples, start_idx + len(bout))
        if end_idx > start_idx:
            seg = bout[: end_idx - start_idx] * bout_gain
            bird_dry[start_idx:end_idx] += seg

    bird_wet = apply_outdoor_reverb(bird_dry, sr, rng)
    bird_clean = bandpass_bird_bus(bird_wet, sr)

    # Gentle boundary fades to guarantee zero edge clicks
    edge_n = min(n_samples // 10, int(round(0.015 * sr)))
    if edge_n > 1:
        bird_clean[:edge_n] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, edge_n, endpoint=False)))
        bird_clean[-edge_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, edge_n, endpoint=True)))

    return bird_clean


def mix_speech_and_birdsong(speech: np.ndarray, bird_mono: np.ndarray, sr: int) -> np.ndarray:
    """Calibrate natural birdsong level and mix without modifying 0-3 kHz speech."""
    speech_mono = speech if speech.ndim == 1 else np.mean(speech, axis=1)

    # Measure active speech RMS (ignoring silent pauses)
    sp_frames = librosa.feature.rms(y=speech_mono.astype(np.float32), frame_length=1024, hop_length=256)[0]
    sp_thresh = float(np.max(sp_frames) * 0.12) if len(sp_frames) else 0.0
    active_sp = sp_frames[sp_frames > sp_thresh]
    speech_rms = float(np.sqrt(np.mean(active_sp ** 2))) if len(active_sp) else float(np.sqrt(np.mean(speech_mono ** 2)))
    if speech_rms < 1e-6:
        speech_rms = 0.05

    # Measure active birdsong chirp RMS (only where chirps are active)
    bd_frames = librosa.feature.rms(y=bird_mono.astype(np.float32), frame_length=512, hop_length=128)[0]
    bd_thresh = float(np.max(bd_frames) * 0.20) if len(bd_frames) else 0.0
    active_bd = bd_frames[bd_frames > bd_thresh]
    bird_rms = float(np.sqrt(np.mean(active_bd ** 2))) if len(active_bd) else float(np.sqrt(np.mean(bird_mono ** 2)))

    if bird_rms < 1e-9:
        return np.clip(speech, -1.0, 1.0)

    # Target active chirp RMS ~ -13 dB relative to active speech (~0.22x): clear yet unobtrusive
    target_bird_rms = 0.22 * speech_rms
    bird_scaled = bird_mono * (target_bird_rms / bird_rms)

    if speech.ndim == 2:
        n_ch = speech.shape[1]
        bird_bus = np.repeat(bird_scaled[:, None], n_ch, axis=1)
        if n_ch >= 2:
            # Subtle natural stereo offset on birdsong while leaving speech untouched
            shift = max(1, int(round(0.00025 * sr)))
            bird_bus[:, 0] *= 0.92
            bird_bus[:, 1] = np.roll(bird_bus[:, 1], shift) * 1.00
            bird_bus[:shift, 1] = 0.0
    else:
        bird_bus = bird_scaled

    # Headroom protection strictly on bird_bus so original 0-3 kHz speech is never rescaled
    peak_limit = 0.985
    speech_peak = float(np.max(np.abs(speech)))
    mix = speech + bird_bus
    mix_peak = float(np.max(np.abs(mix)))

    if mix_peak > peak_limit:
        if speech_peak < peak_limit:
            avail = peak_limit - speech_peak
            excess = max(mix_peak - speech_peak, 1e-9)
            bird_bus = bird_bus * max(0.25, min(1.0, avail / excess))
            mix = speech + bird_bus

        if float(np.max(np.abs(mix))) > peak_limit:
            allowed = np.maximum(0.0, peak_limit - np.abs(speech))
            b_abs = np.abs(bird_bus)
            gain = np.where(b_abs > 1e-9, np.minimum(1.0, allowed / np.maximum(b_abs, 1e-9)), 1.0)
            win_len = max(5, int(round(0.004 * sr)) | 1)
            kernel = np.hanning(win_len)
            kernel /= np.sum(kernel)
            if gain.ndim == 1:
                gain = np.convolve(gain, kernel, mode="same")
            else:
                for ch in range(gain.shape[1]):
                    gain[:, ch] = np.convolve(gain[:, ch], kernel, mode="same")
            bird_bus = bandpass_bird_bus(bird_bus * gain, sr)
            mix = speech + bird_bus

    return np.clip(mix, -1.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mix realistic intermittent birdsong onto clean speech.")
    parser.add_argument("in_wav", help="Path to input speech WAV file")
    parser.add_argument("out_wav", help="Path to output mixed WAV file (PCM_16)")
    args = parser.parse_args()

    speech, sr = sf.read(args.in_wav, dtype="float64", always_2d=False)
    speech_mono = speech if speech.ndim == 1 else np.mean(speech, axis=1)

    bird_mono = synthesize_birdsong_track(speech_mono, sr=sr, seed=42)
    mixed = mix_speech_and_birdsong(speech, bird_mono, sr=sr)

    # Preserve exact input length, channel layout, sample rate, and PCM_16 encoding
    assert mixed.shape == speech.shape
    sf.write(args.out_wav, mixed, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()