#!/usr/bin/env python3
"""
Synthesize realistic intermittent birdsong chirps (2.5–7.5 kHz FM sweeps/warbles/trills)
timed naturally around speech pauses, and mix them onto a clean Mandarin speech WAV file.

Preserves exact audio duration, input sample rate, and 16-bit PCM (PCM_16) format.

Usage:
    python script.py <in_wav> <out_wav>
"""

import sys
import numpy as np
import scipy.signal as signal
import soundfile as sf
import librosa


def detect_pause_regions(y_mono, sr, min_pause_duration=0.25):
    """
    Detect speech pauses and low-energy intervals using frame-based RMS energy.
    Returns a list of (start_sample, end_sample) tuples.
    """
    frame_len = int(0.04 * sr)
    hop_len = int(0.01 * sr)

    rms = librosa.feature.rms(y=y_mono, frame_length=frame_len, hop_length=hop_len)[0]
    if len(rms) == 0:
        return [(0, len(y_mono))]

    # Relative decibel envelope
    rms_db = librosa.amplitude_to_db(rms, ref=np.max(rms) + 1e-9)

    # Threshold: frames under -26 dB below peak are considered speech pauses
    pause_frames = rms_db < -26.0

    # Group contiguous pause frames into sample intervals
    pause_intervals = []
    in_pause = False
    start_frame = 0

    for idx, is_silent in enumerate(pause_frames):
        if is_silent and not in_pause:
            in_pause = True
            start_frame = idx
        elif not is_silent and in_pause:
            in_pause = False
            duration_sec = (idx - start_frame) * hop_len / sr
            if duration_sec >= min_pause_duration:
                start_samp = start_frame * hop_len
                end_samp = min(idx * hop_len, len(y_mono))
                pause_intervals.append((start_samp, end_samp))

    if in_pause:
        duration_sec = (len(pause_frames) - start_frame) * hop_len / sr
        if duration_sec >= min_pause_duration:
            start_samp = start_frame * hop_len
            pause_intervals.append((start_samp, len(y_mono)))

    # Fallback to clip boundaries if no internal pauses are long enough
    if not pause_intervals:
        head_end = min(int(0.6 * sr), len(y_mono))
        tail_start = max(0, len(y_mono) - int(0.8 * sr))
        pause_intervals = [(0, head_end), (tail_start, len(y_mono))]

    return pause_intervals


def synthesize_chirp(sr, chirp_type="downsweep", duration=0.12):
    """
    Synthesize a single realistic bird syllable with smooth Tukey envelope
    and natural frequency modulation (2.5 kHz - 7.5 kHz range).
    """
    n_samples = int(duration * sr)
    t = np.linspace(0.0, duration, n_samples, endpoint=False)

    if chirp_type == "downsweep":
        # Sweeps down from high to mid-high (e.g. 6.8 kHz -> 3.3 kHz)
        f_start = np.random.uniform(6200, 7400)
        f_end = np.random.uniform(3200, 4200)
        freq_track = f_start + (f_end - f_start) * (t / duration) ** 1.3

    elif chirp_type == "upsweep":
        # Sweeps up rapidly (e.g. 3.4 kHz -> 6.9 kHz)
        f_start = np.random.uniform(3200, 4000)
        f_end = np.random.uniform(6200, 7300)
        freq_track = f_start + (f_end - f_start) * (t / duration) ** 0.85

    elif chirp_type == "warble":
        # Parabolic inverted-U frequency trajectory with vibrato
        f_base = np.random.uniform(3600, 4400)
        f_peak = np.random.uniform(6200, 7400)
        # Parabola reaching peak at mid-syllable
        freq_track = f_base + 4.0 * (f_peak - f_base) * (t / duration) * (1.0 - t / duration)
        # Micro-vibrato (tremolo in FM)
        vib_rate = np.random.uniform(28, 45)
        vib_depth = np.random.uniform(80, 220)
        freq_track += vib_depth * np.sin(2 * np.pi * vib_rate * t)

    else:  # "trill_syllable"
        f_center = np.random.uniform(4800, 6400)
        f_mod = np.random.uniform(300, 700)
        freq_track = f_center + f_mod * np.sin(2 * np.pi * 35.0 * t)

    # Keep strictly within 2.5–7.5 kHz target band
    freq_track = np.clip(freq_track, 2600.0, min(7400.0, sr * 0.46))

    # Phase integration for continuous FM
    phase = 2.0 * np.pi * np.cumsum(freq_track) / sr
    fundamental = np.sin(phase)

    # Add gentle second harmonic at -15 dB to enrich natural timbre
    harmonic2 = 0.18 * np.sin(2.0 * phase)
    waveform = fundamental + harmonic2

    # Smooth attack and release envelope (avoid clicks)
    envelope = signal.windows.tukey(n_samples, alpha=0.35)
    return waveform * envelope


def generate_bird_motif(sr):
    """
    Generate an organic bird motif consisting of a cluster/phrase of 2–5 chirps.
    """
    syllable_types = ["downsweep", "upsweep", "warble", "trill_syllable"]
    chosen_types = np.random.choice(syllable_types, size=np.random.randint(2, 5))

    motif_pieces = []
    for stype in chosen_types:
        dur = np.random.uniform(0.06, 0.14)
        chirp = synthesize_chirp(sr, chirp_type=stype, duration=dur)
        # Inter-syllable gap (30–80 ms)
        gap = np.zeros(int(np.random.uniform(0.03, 0.08) * sr))
        motif_pieces.extend([chirp, gap])

    return np.concatenate(motif_pieces)


def generate_birdsong_track(total_samples, sr, pause_regions):
    """
    Assemble intermittent bird motifs strategically distributed across pauses.
    """
    np.random.seed(42)  # Deterministic generation
    bird_track = np.zeros(total_samples, dtype=np.float32)

    for p_start, p_end in pause_regions:
        p_len = p_end - p_start
        if p_len < int(0.2 * sr):
            continue

        # Generate 1 to 2 motifs per detected pause region
        num_motifs = 1 if p_len < int(0.6 * sr) else 2
        for _ in range(num_motifs):
            motif = generate_bird_motif(sr)
            m_len = len(motif)

            if m_len >= p_len:
                motif = motif[:p_len]
                m_len = len(motif)
                insert_idx = p_start
            else:
                max_offset = p_len - m_len
                insert_idx = p_start + np.random.randint(0, max(1, max_offset))

            end_idx = min(insert_idx + m_len, total_samples)
            bird_track[insert_idx:end_idx] += motif[: end_idx - insert_idx]

    # Apply sharp bandpass filter (2.6 kHz - 7.5 kHz) to ensure
    # the 0–3 kHz Mandarin speech fundamentals & formant range stay 100% clean
    nyq = 0.5 * sr
    low_cut = 2600.0 / nyq
    high_cut = min(7500.0, sr * 0.45) / nyq
    sos = signal.butter(5, [low_cut, high_cut], btype="bandpass", output="sos")
    bird_track = signal.sosfiltfilt(sos, bird_track)

    # Subtle ambient room impulse response to place bird naturally in the space
    decay_time = int(0.08 * sr)
    ir = np.exp(-np.linspace(0, 5, decay_time)) * np.random.normal(0, 0.05, decay_time)
    ir[0] = 1.0
    bird_track = signal.convolve(bird_track, ir, mode="full")[:total_samples]

    return bird_track


def main():
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav = sys.argv[1]
    out_wav = sys.argv[2]

    # 1. Read input recording with full precision
    audio_in, sr = sf.read(in_wav, dtype="float32")
    orig_shape = audio_in.shape
    is_stereo = (audio_in.ndim == 2) and (audio_in.shape[1] > 1)

    # Mono projection for speech/pause analysis
    y_mono = np.mean(audio_in, axis=1) if is_stereo else audio_in
    total_samples = len(y_mono)

    # 2. Detect natural pauses in the speech
    pauses = detect_pause_regions(y_mono, sr)

    # 3. Synthesize intermittent birdsong chirps
    bird_track = generate_birdsong_track(total_samples, sr, pauses)

    # 4. Scale bird track for realistic, pleasant ambient volume (-22 dB relative to speech)
    speech_rms = np.sqrt(np.mean(y_mono**2) + 1e-12)
    active_bird_mask = np.abs(bird_track) > 1e-4
    if np.any(active_bird_mask):
        bird_active_rms = np.sqrt(np.mean(bird_track[active_bird_mask] ** 2) + 1e-12)
        target_bird_rms = speech_rms * (10.0 ** (-22.0 / 20.0))
        scale = target_bird_rms / bird_active_rms
        bird_track = bird_track * scale

    # 5. Mix onto speech preserving exact length and channel layout
    if is_stereo:
        bird_mixed = np.zeros_like(audio_in)
        # Slight stereo separation for realistic presence
        bird_mixed[:, 0] = bird_track
        bird_mixed[:, 1] = np.roll(bird_track, int(sr * 0.001))
        mixed = audio_in + bird_mixed
    else:
        mixed = audio_in + bird_track

    # 6. Guard against any peak clipping
    max_peak = np.max(np.abs(mixed))
    if max_peak > 0.98:
        mixed = mixed * (0.98 / max_peak)

    # 7. Write output keeping identical sample rate, length, and 16-bit PCM format
    sf.write(out_wav, mixed, sr, subtype="PCM_16")
    print(f"Successfully processed {in_wav} -> {out_wav} (sr={sr}, format=PCM_16)")


if __name__ == "__main__":
    main()
