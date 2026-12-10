import sys
import numpy as np
import scipy.signal as signal
import librosa
import soundfile as sf


def _make_envelope(n_samples: int, sr: int, attack_ms: float = 10.0, decay_ms: float = 22.0) -> np.ndarray:
    """Create a smooth raised-cosine attack/decay amplitude envelope."""
    env = np.ones(n_samples, dtype=np.float64)
    n_att = min(int(round(attack_ms * 1e-3 * sr)), n_samples // 2)
    n_dec = min(int(round(decay_ms * 1e-3 * sr)), n_samples - n_att)
    if n_att > 0:
        env[:n_att] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_att) / n_att))
    if n_dec > 0:
        env[-n_dec:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, n_dec + 1) / n_dec))
    return env


def _synthesize_harmonic_tone(
    f_inst: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    harmonic_weights: tuple[float, float, float] = (1.0, 0.24, 0.06),
    max_freq_hz: float = 7400.0,
) -> np.ndarray:
    """Render a phase-continuous tone with band-limited harmonics."""
    phase = 2.0 * np.pi * np.cumsum(f_inst) / sr
    out = np.zeros_like(f_inst, dtype=np.float64)
    nyq_limit = min(max_freq_hz, 0.45 * sr)
    for k, weight in enumerate(harmonic_weights, start=1):
        if weight <= 0.0:
            continue
        f_k = k * f_inst
        # Smoothly attenuate harmonics approaching the upper band ceiling.
        rolloff = 1.0 / (1.0 + np.power(np.maximum(f_k, 1.0) / nyq_limit, 10.0))
        phase_offset = rng.uniform(0.0, 2.0 * np.pi) if k > 1 else 0.0
        out += weight * rolloff * np.sin(k * phase + phase_offset)
    return out


def synth_fm_sweep(
    sr: int,
    rng: np.random.Generator,
    f_start: float,
    f_end: float,
    dur_s: float,
    vibrato_hz: float = 42.0,
    vibrato_depth_hz: float = 45.0,
) -> np.ndarray:
    """Synthesize a smooth nonlinear FM sweep chirp."""
    n = max(int(round(dur_s * sr)), 64)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    # Smooth S-curve trajectory for organic avian glide.
    glide = 0.5 * (1.0 - np.cos(np.pi * np.power(t, rng.uniform(0.75, 1.25))))
    f_inst = f_start + (f_end - f_start) * glide
    f_inst += vibrato_depth_hz * np.sin(2.0 * np.pi * vibrato_hz * np.arange(n) / sr)
    tone = _synthesize_harmonic_tone(f_inst, sr, rng, harmonic_weights=(1.0, 0.26, 0.06))
    return tone * _make_envelope(n, sr, attack_ms=9.0, decay_ms=24.0)


def synth_inverted_u_arc(
    sr: int,
    rng: np.random.Generator,
    f_base: float,
    f_peak: float,
    dur_s: float,
    asym: float = 0.45,
) -> np.ndarray:
    """Synthesize an inverted-U frequency arc chirp."""
    n = max(int(round(dur_s * sr)), 64)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    # Skewed raised-cosine arch peaking around t = asym.
    warped = np.where(
        t <= asym,
        0.5 * (t / max(asym, 1e-4)),
        0.5 + 0.5 * ((t - asym) / max(1.0 - asym, 1e-4)),
    )
    arch = np.sin(np.pi * warped) ** 1.35
    f_inst = f_base + (f_peak - f_base) * arch
    f_inst += rng.uniform(20.0, 45.0) * np.sin(2.0 * np.pi * rng.uniform(35.0, 55.0) * np.arange(n) / sr)
    tone = _synthesize_harmonic_tone(f_inst, sr, rng, harmonic_weights=(1.0, 0.28, 0.07))
    return tone * _make_envelope(n, sr, attack_ms=10.0, decay_ms=26.0)


def synth_rapid_trill(
    sr: int,
    rng: np.random.Generator,
    f_low: float,
    f_high: float,
    n_pulses: int,
    pulse_dur_s: float = 0.028,
    gap_dur_s: float = 0.016,
) -> np.ndarray:
    """Synthesize a rapid multi-note birdsong trill with slight pitch drift."""
    segments = []
    drift = rng.uniform(-220.0, 220.0)
    for idx in range(n_pulses):
        frac = idx / max(n_pulses - 1, 1)
        f0 = f_low + drift * frac
        f1 = f_high + drift * frac
        n = max(int(round(pulse_dur_s * sr)), 48)
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        # Rapid upward-or-arched micro-chirp per trill syllable.
        f_inst = f0 + (f1 - f0) * np.sin(0.85 * np.pi * t)
        amp = 0.78 + 0.22 * np.sin(np.pi * (0.2 + 0.6 * frac))
        pulse = _synthesize_harmonic_tone(f_inst, sr, rng, harmonic_weights=(1.0, 0.22, 0.05))
        pulse *= _make_envelope(n, sr, attack_ms=5.0, decay_ms=9.0) * amp
        segments.append(pulse)
        if idx < n_pulses - 1:
            n_gap = max(int(round(gap_dur_s * sr)), 1)
            segments.append(np.zeros(n_gap, dtype=np.float64))
    return np.concatenate(segments)


def _add_early_reflections(sig: np.ndarray, sr: int) -> np.ndarray:
    """Add subtle outdoor early reflections without altering onset sharpness."""
    out = sig.copy()
    taps = ((0.014, 0.14), (0.027, 0.08), (0.043, 0.04))
    for delay_s, gain in taps:
        d = int(round(delay_s * sr))
        if 0 < d < len(out):
            out[d:] += gain * sig[:-d]
    return out


def _select_phrase_anchors(speech_mono: np.ndarray, sr: int, n_phrases: int) -> list[float]:
    """Use librosa RMS and upper-mid spectral availability to pick natural anchor times."""
    dur = len(speech_mono) / sr
    if dur < 0.6:
        return [max(0.05, 0.25 * dur)]

    hop = 256
    frame_len = 1024
    rms = librosa.feature.rms(y=speech_mono, frame_length=frame_len, hop_length=hop)[0]
    stft_mag = np.abs(librosa.stft(speech_mono, n_fft=frame_len, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=frame_len)
    upper_mask = (freqs >= 3150.0) & (freqs <= min(7500.0, 0.45 * sr))
    upper_energy = np.sqrt(np.mean(stft_mag[upper_mask] ** 2, axis=0)) if np.any(upper_mask) else rms

    # Prefer quieter pauses and frames with clean 3.15-7.5 kHz headroom.
    score = 1.0 / (1e-5 + rms / (np.median(rms) + 1e-8) + 1.4 * upper_energy / (np.median(upper_energy) + 1e-8))
    times = librosa.frames_to_time(np.arange(len(score)), sr=sr, hop_length=hop)

    margin_start = min(0.22, 0.1 * dur)
    margin_end = max(margin_start + 0.1, dur - 0.55)
    edges = np.linspace(margin_start, margin_end, n_phrases + 1)

    anchors: list[float] = []
    for i in range(n_phrases):
        mask = (times >= edges[i]) & (times < edges[i + 1])
        if np.any(mask):
            idx = np.argmax(score[mask])
            anchors.append(float(times[mask][idx]))
        else:
            anchors.append(float(0.5 * (edges[i] + edges[i + 1])))
    return anchors


def generate_birdsong_track(speech_mono: np.ndarray, sr: int, seed: int = 2026) -> np.ndarray:
    """Synthesize intermittent natural birdsong restricted strictly above 3 kHz."""
    rng = np.random.default_rng(seed)
    n_samples = len(speech_mono)
    dur = n_samples / sr
    bird = np.zeros(n_samples, dtype=np.float64)

    n_phrases = int(np.clip(round(dur / 1.1), 2, 5))
    anchors = _select_phrase_anchors(speech_mono, sr, n_phrases)

    phrase_builders = ("sweep_arc", "trill", "double_arc", "arc_sweep")

    for p_idx, anchor_t in enumerate(anchors):
        kind = phrase_builders[p_idx % len(phrase_builders)]
        parts: list[np.ndarray] = []

        if kind == "sweep_arc":
            parts.append(synth_fm_sweep(sr, rng, f_start=3350.0, f_end=5650.0, dur_s=rng.uniform(0.065, 0.095)))
            parts.append(np.zeros(int(round(rng.uniform(0.035, 0.06) * sr))))
            parts.append(synth_inverted_u_arc(sr, rng, f_base=3500.0, f_peak=6100.0, dur_s=rng.uniform(0.085, 0.12)))
        elif kind == "trill":
            parts.append(
                synth_rapid_trill(
                    sr,
                    rng,
                    f_low=rng.uniform(3300.0, 3650.0),
                    f_high=rng.uniform(4700.0, 5600.0),
                    n_pulses=int(rng.integers(5, 8)),
                    pulse_dur_s=rng.uniform(0.024, 0.032),
                    gap_dur_s=rng.uniform(0.013, 0.020),
                )
            )
        elif kind == "double_arc":
            parts.append(synth_inverted_u_arc(sr, rng, f_base=3450.0, f_peak=5450.0, dur_s=rng.uniform(0.075, 0.105), asym=0.42))
            parts.append(np.zeros(int(round(rng.uniform(0.045, 0.075) * sr))))
            parts.append(synth_fm_sweep(sr, rng, f_start=5200.0, f_end=3450.0, dur_s=rng.uniform(0.060, 0.090)))
        else:
            parts.append(synth_fm_sweep(sr, rng, f_start=3250.0, f_end=4850.0, dur_s=rng.uniform(0.055, 0.080)))
            parts.append(np.zeros(int(round(rng.uniform(0.025, 0.045) * sr))))
            parts.append(
                synth_rapid_trill(
                    sr,
                    rng,
                    f_low=3500.0,
                    f_high=5300.0,
                    n_pulses=int(rng.integers(4, 6)),
                    pulse_dur_s=0.025,
                    gap_dur_s=0.015,
                )
            )

        phrase = _add_early_reflections(np.concatenate(parts), sr)
        start_idx = int(round(anchor_t * sr))
        start_idx = max(0, min(start_idx, max(0, n_samples - len(phrase) - 1)))
        end_idx = min(n_samples, start_idx + len(phrase))
        if end_idx > start_idx:
            bird[start_idx:end_idx] += phrase[: end_idx - start_idx]

    # Zero-phase bandpass on the birdsong track ONLY so 0-3 kHz speech stays 100% untouched.
    low_cut = min(3080.0, 0.35 * sr)
    high_cut = min(7550.0, 0.45 * sr)
    if high_cut > low_cut + 200.0:
        sos = signal.butter(8, [low_cut, high_cut], btype="bandpass", fs=sr, output="sos")
        bird = signal.sosfiltfilt(sos, bird)

    # Scale birdsong naturally relative to active speech RMS.
    frame_rms = librosa.feature.rms(y=speech_mono, frame_length=1024, hop_length=256)[0]
    active_frames = frame_rms[frame_rms > 0.1 * np.max(frame_rms)] if np.max(frame_rms) > 0 else frame_rms
    speech_rms = float(np.sqrt(np.mean(active_frames ** 2))) if len(active_frames) > 0 else 0.05
    speech_rms = max(speech_rms, 1e-4)

    bird_nonzero = bird[np.abs(bird) > 1e-5]
    if len(bird_nonzero) > 0:
        bird_active_rms = float(np.sqrt(np.mean(bird_nonzero ** 2)))
        target_rms = speech_rms * 0.20  # ~ -14 dB relative to active speech
        bird *= target_rms / max(bird_active_rms, 1e-8)

    return bird


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    speech, sr = sf.read(in_wav, dtype="float64", always_2d=False)

    if speech.ndim == 1:
        speech_mono = speech
    else:
        speech_mono = np.mean(speech, axis=1)

    bird_mono = generate_birdsong_track(speech_mono, sr)

    if speech.ndim == 1:
        bird = bird_mono
    else:
        bird = np.repeat(bird_mono[:, None], speech.shape[1], axis=1)

    # Preserve speech at unity gain unless speech itself exceeds headroom.
    speech_peak = float(np.max(np.abs(speech))) if speech.size > 0 else 0.0
    mixed = speech + bird
    mixed_peak = float(np.max(np.abs(mixed))) if mixed.size > 0 else 0.0

    if mixed_peak > 0.98:
        if speech_peak <= 0.96 and np.max(np.abs(bird)) > 0:
            # Reduce only birdsong gain to prevent PCM_16 clipping while leaving speech unmodified.
            low, high = 0.0, 1.0
            for _ in range(24):
                mid = 0.5 * (low + high)
                if np.max(np.abs(speech + mid * bird)) <= 0.98:
                    low = mid
                else:
                    high = mid
            mixed = speech + low * bird
        else:
            mixed = mixed * (0.98 / mixed_peak)

    sf.write(out_wav, mixed, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
