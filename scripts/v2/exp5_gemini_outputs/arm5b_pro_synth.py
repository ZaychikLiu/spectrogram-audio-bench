import os
import sys
import numpy as np
import soundfile as sf


def synth_harmonic_tone(
    freqs: tuple[float, ...],
    duration: float,
    sr: int,
    harmonic_amps: tuple[float, ...],
    decay_tau: float,
    attack_sec: float = 0.010,
) -> np.ndarray:
    """Synthesize one or more simultaneous harmonic notes with linear attack and exponential decay."""
    n_samples = int(round(duration * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr

    wave = np.zeros(n_samples, dtype=np.float64)
    for freq in freqs:
        for harmonic_idx, amp in enumerate(harmonic_amps, start=1):
            wave += amp * np.sin(2.0 * np.pi * (harmonic_idx * freq) * t)

    env = np.exp(-t / decay_tau)
    attack_samples = int(round(attack_sec * sr))
    if attack_samples > 0:
        env[:attack_samples] *= np.linspace(0.0, 1.0, attack_samples, endpoint=False)

    return wave * env


def synth_linear_chirp(
    f_start: float,
    f_end: float,
    duration: float,
    sr: int,
    second_harmonic_amp: float = 0.35,
    attack_sec: float = 0.010,
    release_sec: float = 0.025,
) -> np.ndarray:
    """Synthesize a linear upward chirp via instantaneous phase integral with a 2nd harmonic."""
    n_samples = int(round(duration * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr

    chirp_rate = (f_end - f_start) / duration
    phase = 2.0 * np.pi * (f_start * t + 0.5 * chirp_rate * (t ** 2))
    wave = np.sin(phase) + second_harmonic_amp * np.sin(2.0 * phase)

    env = np.ones(n_samples, dtype=np.float64)
    attack_samples = int(round(attack_sec * sr))
    if attack_samples > 0:
        env[:attack_samples] *= np.linspace(0.0, 1.0, attack_samples, endpoint=False)

    release_samples = int(round(release_sec * sr))
    if release_samples > 0:
        env[-release_samples:] *= np.linspace(1.0, 0.0, release_samples + 1)[1:]

    return wave * env


def build_sequence(sr: int = 44100) -> np.ndarray:
    """Synthesize the 8.0-second acoustic sequence and normalize safely below 0.95 peak."""
    melody_freqs = (
        587.33,  # 0.0s-1.0s: D5
        493.88,  # 1.0s-2.0s: B4
        830.61,  # 2.0s-3.0s: G#5
        659.25,  # 3.0s-4.0s: E5
        554.37,  # 4.0s-5.0s: C#5
        880.00,  # 5.0s-6.0s: A5
    )

    segments = [
        synth_harmonic_tone(
            freqs=(freq,),
            duration=1.0,
            sr=sr,
            harmonic_amps=(1.0, 0.5, 0.25),
            decay_tau=0.35,
            attack_sec=0.010,
        )
        for freq in melody_freqs
    ]

    # 6.0s-7.0s: Simultaneous F-major triad F4 + C5 + A5
    segments.append(
        synth_harmonic_tone(
            freqs=(349.23, 523.25, 880.00),
            duration=1.0,
            sr=sr,
            harmonic_amps=(1.0, 0.4),
            decay_tau=0.45,
            attack_sec=0.010,
        )
    )

    # 7.0s-8.0s: Linear chirp 500 Hz -> 1500 Hz + 0.35x 2nd harmonic 1000 Hz -> 3000 Hz
    segments.append(
        synth_linear_chirp(
            f_start=500.0,
            f_end=1500.0,
            duration=1.0,
            sr=sr,
            second_harmonic_amp=0.35,
            attack_sec=0.010,
            release_sec=0.025,
        )
    )

    audio = np.concatenate(segments).astype(np.float64)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        audio = audio * (0.90 / peak)

    return audio


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"Usage: {sys.argv[0]} <out_wav_path>")

    out_wav_path = sys.argv[1]
    sr = 44100
    audio = build_sequence(sr=sr)

    parent_dir = os.path.dirname(out_wav_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    sf.write(out_wav_path, audio, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
