import sys
import numpy as np
import soundfile as sf


def linear_attack(n_samples: int, sr: int, attack_s: float = 0.010) -> np.ndarray:
    env = np.ones(n_samples, dtype=np.float64)
    a_len = min(n_samples, int(round(attack_s * sr)))
    if a_len > 0:
        env[:a_len] = np.linspace(0.0, 1.0, a_len, endpoint=False)
    return env


def linear_release(n_samples: int, sr: int, release_s: float = 0.025) -> np.ndarray:
    env = np.ones(n_samples, dtype=np.float64)
    r_len = min(n_samples, int(round(release_s * sr)))
    if r_len > 0:
        env[-r_len:] = np.linspace(1.0, 0.0, r_len, endpoint=True)
    return env


def synth_note(
    freq: float,
    duration_s: float,
    sr: int,
    harmonic_amps: tuple[float, ...],
    decay_tau: float,
    attack_s: float = 0.010,
) -> np.ndarray:
    n_samples = int(round(duration_s * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr
    sig = np.zeros(n_samples, dtype=np.float64)
    for k, amp in enumerate(harmonic_amps, start=1):
        sig += amp * np.sin(2.0 * np.pi * (k * freq) * t)
    env = linear_attack(n_samples, sr, attack_s) * np.exp(-t / decay_tau)
    return sig * env


def synth_chirp(
    f0: float,
    f1: float,
    duration_s: float,
    sr: int,
    second_harmonic_amp: float = 0.35,
    attack_s: float = 0.010,
    release_s: float = 0.025,
) -> np.ndarray:
    n_samples = int(round(duration_s * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr
    slope = (f1 - f0) / duration_s
    phase = 2.0 * np.pi * (f0 * t + 0.5 * slope * t * t)
    sig = np.sin(phase) + second_harmonic_amp * np.sin(2.0 * phase)
    env = linear_attack(n_samples, sr, attack_s) * linear_release(n_samples, sr, release_s)
    return sig * env


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python script.py <out_wav_path>")
    out_wav_path = sys.argv[1]

    sr = 44100
    seg_dur = 1.0
    melody_harmonics = (1.0, 0.5, 0.25)
    melody_freqs = [
        587.33,  # 0.0s-1.0s: D5
        493.88,  # 1.0s-2.0s: B4
        830.61,  # 2.0s-3.0s: G#5
        659.25,  # 3.0s-4.0s: E5
        554.37,  # 4.0s-5.0s: C#5
        880.00,  # 5.0s-6.0s: A5
    ]

    segments = [
        synth_note(freq, seg_dur, sr, melody_harmonics, decay_tau=0.35, attack_s=0.010)
        for freq in melody_freqs
    ]

    # 6.0s-7.0s: Simultaneous F-major triad (F4 + C5 + A5)
    triad_freqs = (349.23, 523.25, 880.00)
    triad = sum(
        synth_note(freq, seg_dur, sr, (1.0, 0.4), decay_tau=0.45, attack_s=0.010)
        for freq in triad_freqs
    )
    segments.append(triad)

    # 7.0s-8.0s: Linear upward chirp 500 Hz -> 1500 Hz + 0.35x 2nd harmonic
    chirp = synth_chirp(
        f0=500.0,
        f1=1500.0,
        duration_s=seg_dur,
        sr=sr,
        second_harmonic_amp=0.35,
        attack_s=0.010,
        release_s=0.025,
    )
    segments.append(chirp)

    audio = np.concatenate(segments)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        audio = audio * (0.90 / peak)

    sf.write(out_wav_path, audio, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
