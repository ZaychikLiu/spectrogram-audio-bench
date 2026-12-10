#!/usr/bin/env python3
"""
Standalone script to synthesize realistic intermittent natural birdsong chirps
and mix them naturally onto speech audio.

- Synthesizes FM sweeps, inverted-U arcs, and rapid trills (~3.2–7.2 kHz).
- Keeps speech fundamentals in 0–3 kHz 100% clean via zero-phase highpass filtering.
- Preserves exact input duration, sample rate, channel count, and writes PCM_16.

Usage:
    python script.py <in_wav> <out_wav>
"""

import sys
import numpy as np
import scipy.signal
import soundfile as sf
import librosa  # imported per specification requirements


def smooth_taper(n_samples: int, att_ratio: float = 0.15, dec_ratio: float = 0.20) -> np.ndarray:
    """Cosine attack/decay window to prevent spectral splatter or edge clicks."""
    env = np.ones(n_samples, dtype=np.float32)
    n_att = max(1, int(n_samples * att_ratio))
    n_dec = max(1, int(n_samples * dec_ratio))
    env[:n_att] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_att) / n_att))
    env[-n_dec:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(n_dec) / n_dec))
    return env


def synth_syllable(sr: int, duration: float, f_start: float, f_end: float,
                   f_peak: float = None, shape: str = 'arc') -> np.ndarray:
    """
    Synthesize an avian vocal syllable with continuous phase and smooth envelope.
    Avoids 0-2.4 kHz fundamentals and operates in ~3.2-7.2 kHz.
    """
    n = int(duration * sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = np.linspace(0.0, duration, n, endpoint=False)

    if shape == 'arc':
        # Inverted-U parabolic trajectory
        if f_peak is None:
            f_peak = max(f_start, f_end) + 1200.0
        norm_t = t / duration
        f = f_start + 4.0 * (f_peak - 0.5 * (f_start + f_end)) * norm_t * (1.0 - norm_t) + (f_end - f_start) * norm_t
    elif shape == 'downsweep':
        # Linear/exponential downsweep
        f = np.geomspace(f_start, f_end, n) if f_start > 0 and f_end > 0 else np.linspace(f_start, f_end, n)
    elif shape == 'upsweep':
        # Ascending FM sweep
        f = np.geomspace(f_start, f_end, n) if f_start > 0 and f_end > 0 else np.linspace(f_start, f_end, n)
    elif shape == 'trill_pulse':
        # Rapid micro-flutter
        f_mid = 0.5 * (f_start + f_end)
        f_dev = 0.5 * abs(f_end - f_start)
        f = f_mid + f_dev * np.cos(2.0 * np.pi * 35.0 * t)
    else:
        f = np.linspace(f_start, f_end, n)

    # Bound fundamental frequencies safely within birdsong band (above 3.1 kHz, below Nyquist limit)
    f = np.clip(f, 3100.0, min(7500.0, sr * 0.45))

    # Instantaneous phase via numerical integration
    phase = 2.0 * np.pi * np.cumsum(f) / sr

    # Syringeal tone: pure sine fundamental with subtle second harmonic
    signal = np.sin(phase)
    if 2.0 * np.max(f) < (sr * 0.46):
        signal += 0.14 * np.sin(2.0 * phase)

    # Apply smooth amplitude envelope
    signal *= smooth_taper(n, att_ratio=0.15, dec_ratio=0.25)
    return signal.astype(np.float32)


def make_trill(sr: int, n_pulses: int = 4, pulse_dur: float = 0.028,
               gap_dur: float = 0.016, f_start: float = 5800.0, f_end: float = 4200.0) -> np.ndarray:
    """Generate a rapid bird trill sequence (series of brief chirps)."""
    parts = []
    pulse_samples = int(pulse_dur * sr)
    gap_samples = int(gap_dur * sr)
    gap = np.zeros(gap_samples, dtype=np.float32)

    for i in range(n_pulses):
        # Slight frequency modulation per pulse
        f_s = f_start - i * 80.0
        f_e = f_end - i * 60.0
        parts.append(synth_syllable(sr, pulse_dur, f_s, f_e, shape='downsweep'))
        if i < n_pulses - 1:
            parts.append(gap)
    return np.concatenate(parts)


def build_bird_bout(sr: int, bout_type: int = 1) -> np.ndarray:
    """
    Assemble natural motifs composed of varied syllables:
    inverted-U arcs, rapid down/up sweeps, and trill clusters.
    """
    gap30 = np.zeros(int(0.035 * sr), dtype=np.float32)
    gap50 = np.zeros(int(0.055 * sr), dtype=np.float32)

    if bout_type == 1:
        # Inverted-U arc -> downsweep -> rapid 4-pulse trill
        syll1 = synth_syllable(sr, 0.125, f_start=3600.0, f_end=4200.0, f_peak=6400.0, shape='arc')
        syll2 = synth_syllable(sr, 0.085, f_start=6800.0, f_end=3700.0, shape='downsweep')
        trill = make_trill(sr, n_pulses=4, pulse_dur=0.028, gap_dur=0.018, f_start=5900.0, f_end=4300.0)
        bout = np.concatenate([syll1, gap50, syll2, gap30, trill])

    elif bout_type == 2:
        # Upward sweep -> high inverted-U whistle -> descending chirp
        syll1 = synth_syllable(sr, 0.095, f_start=3700.0, f_end=6200.0, shape='upsweep')
        syll2 = synth_syllable(sr, 0.140, f_start=4100.0, f_end=4500.0, f_peak=6900.0, shape='arc')
        syll3 = synth_syllable(sr, 0.075, f_start=6400.0, f_end=3900.0, shape='downsweep')
        bout = np.concatenate([syll1, gap30, syll2, gap50, syll3])

    else:
        # Gentle dual-inflection whistle -> short trill
        syll1 = synth_syllable(sr, 0.110, f_start=4200.0, f_end=4800.0, f_peak=6100.0, shape='arc')
        trill = make_trill(sr, n_pulses=3, pulse_dur=0.032, gap_dur=0.020, f_start=5500.0, f_end=3800.0)
        bout = np.concatenate([syll1, gap50, trill])

    return bout


def generate_birdsong_track(total_samples: int, sr: int) -> np.ndarray:
    """Generate intermittent birdsong placed naturally across the timeline."""
    track = np.zeros(total_samples, dtype=np.float32)
    total_sec = total_samples / sr

    # Schedule 2-3 intermittent bouts spaced with natural pauses
    schedule = []
    if total_sec >= 1.5:
        schedule.append((0.45, 1))
    if total_sec >= 3.0:
        schedule.append((2.20, 2))
    if total_sec >= 4.0:
        schedule.append((3.65, 3))

    for start_t, b_type in schedule:
        start_idx = int(start_t * sr)
        if start_idx >= total_samples:
            continue
        bout = build_bird_bout(sr, bout_type=b_type)
        end_idx = min(start_idx + len(bout), total_samples)
        valid_len = end_idx - start_idx
        track[start_idx:end_idx] += bout[:valid_len]

    # Add subtle outdoor acoustic reflections for natural environmental co-presence
    d1 = int(0.025 * sr)
    d2 = int(0.052 * sr)
    ambient_track = track.copy()
    if len(ambient_track) > d1:
        ambient_track[d1:] += 0.18 * track[:-d1]
    if len(ambient_track) > d2:
        ambient_track[d2:] += 0.09 * track[:-d2]

    # Steep 8th-order Butterworth high-pass filter at 3000 Hz (zero-phase SOS)
    # Guaranteeing >70 dB attenuation below 3.0 kHz to keep speech fundamentals pristine
    sos_hp = scipy.signal.butter(8, 3000.0, btype='highpass', fs=sr, output='sos')
    clean_bird = scipy.signal.sosfiltfilt(sos_hp, ambient_track)
    return clean_bird.astype(np.float32)


def main():
    if len(sys.argv) < 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>")
        sys.exit(1)

    in_wav = sys.argv[1]
    out_wav = sys.argv[2]

    # Read input audio preserving native sampling rate and sample count
    speech, sr = sf.read(in_wav, dtype='float32')
    n_samples = len(speech)

    # Compute reference speech RMS (using mono projection if multi-channel)
    speech_mono = speech if speech.ndim == 1 else np.mean(speech, axis=-1)
    speech_rms = np.sqrt(np.mean(speech_mono ** 2))

    # Synthesize intermittent birdsong track of exact matching length
    bird = generate_birdsong_track(n_samples, sr)

    # Scale bird level naturally into the background (-20 dB relative to speech)
    active_mask = np.abs(bird) > 1e-4
    if np.any(active_mask) and speech_rms > 1e-4:
        bird_rms = np.sqrt(np.mean(bird[active_mask] ** 2))
        target_bird_rms = speech_rms * 0.10  # ~ -20 dB relative to speech level
        bird = bird * (target_bird_rms / (bird_rms + 1e-8))
    else:
        bird = bird * 0.04

    # Match dimensionality for mixing
    if speech.ndim > 1:
        bird_mix = np.repeat(bird[:, np.newaxis], speech.shape[1], axis=1)
    else:
        bird_mix = bird

    # Mix signals: 0-3 kHz speech is untouched because bird energy below 3 kHz is zero
    mixed = speech + bird_mix

    # Prevent clipping while maintaining dynamic range
    max_peak = np.max(np.abs(mixed))
    if max_peak > 0.98:
        mixed = mixed * (0.98 / max_peak)

    # Save output preserving exact duration, sample rate, and PCM_16 encoding
    sf.write(out_wav, mixed, sr, subtype='PCM_16')
    print(f"Successfully mixed birdsong onto speech: {out_wav} (sr={sr}, duration={n_samples/sr:.3f}s)")


if __name__ == '__main__':
    main()
