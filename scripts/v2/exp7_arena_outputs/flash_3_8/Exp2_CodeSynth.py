import sys
import numpy as np
import soundfile as sf


def main():
    out_wav_path = sys.argv[1] if len(sys.argv) > 1 else "output.wav"
    sr = 44100
    seg_duration = 1.0
    N = int(sr * seg_duration)
    t = np.arange(N) / sr

    segments = []

    # 0.0s–6.0s: Individual notes with 1st, 2nd, 3rd harmonics (amplitudes 1.0, 0.5, 0.25)
    # Envelope: 10ms linear attack fade-in, exponential decay exp(-t / 0.35)
    note_freqs = [
        587.33,  # 0.0s–1.0s: D5
        493.88,  # 1.0s–2.0s: B4
        830.61,  # 2.0s–3.0s: G#5
        659.25,  # 3.0s–4.0s: E5
        554.37,  # 4.0s–5.0s: C#5
        880.00,  # 5.0s–6.0s: A5
    ]

    attack_single = np.clip(t / 0.010, 0.0, 1.0)
    decay_single = np.exp(-t / 0.35)
    env_single = attack_single * decay_single

    for freq in note_freqs:
        sig = (
            1.0 * np.sin(2 * np.pi * 1 * freq * t)
            + 0.5 * np.sin(2 * np.pi * 2 * freq * t)
            + 0.25 * np.sin(2 * np.pi * 3 * freq * t)
        )
        segments.append(sig * env_single)

    # 6.0s–7.0s: Simultaneous F-major triad F4 (349.23 Hz) + C5 (523.25 Hz) + A5 (880.00 Hz)
    # Each with 1st and 2nd harmonics (1.0, 0.4), 10ms attack, exponential decay exp(-t / 0.45)
    triad_freqs = [349.23, 523.25, 880.00]
    triad_sig = np.zeros(N)
    for freq in triad_freqs:
        triad_sig += (
            1.0 * np.sin(2 * np.pi * 1 * freq * t)
            + 0.4 * np.sin(2 * np.pi * 2 * freq * t)
        )
    attack_triad = np.clip(t / 0.010, 0.0, 1.0)
    decay_triad = np.exp(-t / 0.45)
    env_triad = attack_triad * decay_triad
    segments.append(triad_sig * env_triad)

    # 7.0s–8.0s: Continuous linear upward chirp from 500.0 Hz to 1500.0 Hz (instantaneous phase integral)
    # plus 0.35x 2nd harmonic sweeping from 1000.0 Hz to 3000.0 Hz, 10ms attack & 25ms release fade-out
    f_start = 500.0
    f_end = 1500.0
    # Phase integral: \int_0^t 2*pi*(f_start + (f_end - f_start)*tau) dtau
    phi = 2 * np.pi * (f_start * t + 0.5 * (f_end - f_start) * (t**2))
    chirp_sig = np.sin(phi) + 0.35 * np.sin(2.0 * phi)

    attack_chirp = np.clip(t / 0.010, 0.0, 1.0)
    release_chirp = np.clip((1.0 - t) / 0.025, 0.0, 1.0)
    env_chirp = attack_chirp * release_chirp
    segments.append(chirp_sig * env_chirp)

    # Concatenate all 8 1.0-second segments (exact 8.0s total duration)
    audio = np.concatenate(segments)

    # Normalize safely below 0.95 peak
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio * (0.94 / max_val)

    # Write 16-bit PCM WAV cleanly
    sf.write(out_wav_path, audio, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
