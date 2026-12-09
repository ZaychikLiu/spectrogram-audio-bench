import os
import sys
import numpy as np
import soundfile as sf


SR = 44100


def linear_attack_envelope(n_samples: int, attack_sec: float, sr: int = SR) -> np.ndarray:
    env = np.ones(n_samples, dtype=np.float64)
    n_attack = min(int(round(attack_sec * sr)), n_samples)
    if n_attack > 0:
        env[:n_attack] = np.linspace(0.0, 1.0, n_attack, endpoint=False)
    return env


def linear_release_envelope(n_samples: int, release_sec: float, sr: int = SR) -> np.ndarray:
    env = np.ones(n_samples, dtype=np.float64)
    n_release = min(int(round(release_sec * sr)), n_samples)
    if n_release > 0:
        env[-n_release:] = np.linspace(1.0, 0.0, n_release, endpoint=True)
    return env


def synth_harmonic_tone(
    freq: float,
    duration: float,
    harmonics: tuple[tuple[int, float], ...],
    attack_sec: float,
    decay_tau: float,
    sr: int = SR,
) -> np.ndarray:
    n_samples = int(round(duration * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr
    signal = np.zeros(n_samples, dtype=np.float64)
    for k, amp in harmonics:
        signal += amp * np.sin(2.0 * np.pi * (k * freq) * t)
    env = linear_attack_envelope(n_samples, attack_sec, sr) * np.exp(-t / decay_tau)
    return signal * env


def synth_triad(
    freqs: tuple[float, ...],
    duration: float,
    harmonics: tuple[tuple[int, float], ...],
    attack_sec: float,
    decay_tau: float,
    sr: int = SR,
) -> np.ndarray:
    n_samples = int(round(duration * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr
    signal = np.zeros(n_samples, dtype=np.float64)
    for freq in freqs:
        for k, amp in harmonics:
            signal += amp * np.sin(2.0 * np.pi * (k * freq) * t)
    signal /= float(len(freqs))
    env = linear_attack_envelope(n_samples, attack_sec, sr) * np.exp(-t / decay_tau)
    return signal * env


def synth_linear_chirp(
    f_start: float,
    f_end: float,
    duration: float,
    second_harmonic_amp: float,
    attack_sec: float,
    release_sec: float,
    sr: int = SR,
) -> np.ndarray:
    n_samples = int(round(duration * sr))
    t = np.arange(n_samples, dtype=np.float64) / sr
    slope = (f_end - f_start) / duration
    # Instantaneous phase integral: phi(t) = 2*pi * integral_0^t (f_start + slope * tau) dtau
    phase_1 = 2.0 * np.pi * (f_start * t + 0.5 * slope * (t ** 2))
    phase_2 = 2.0 * phase_1
    signal = np.sin(phase_1) + second_harmonic_amp * np.sin(phase_2)
    env = (
        linear_attack_envelope(n_samples, attack_sec, sr)
        * linear_release_envelope(n_samples, release_sec, sr)
    )
    return signal * env


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"Usage: {sys.argv[0]} <out_wav_path>")
    out_wav_path = sys.argv[1]

    solo_harmonics = ((1, 1.0), (2, 0.5), (3, 0.25))
    solo_notes_hz = (
        587.33,  # 0.0s-1.0s: D5
        493.88,  # 1.0s-2.0s: B4
        830.61,  # 2.0s-3.0s: G#5
        659.25,  # 3.0s-4.0s: E5
        554.37,  # 4.0s-5.0s: C#5
        880.00,  # 5.0s-6.0s: A5
    )

    segments = [
        synth_harmonic_tone(
            freq=freq,
            duration=1.0,
            harmonics=solo_harmonics,
            attack_sec=0.010,
            decay_tau=0.35,
            sr=SR,
        )
        for freq in solo_notes_hz
    ]

    # 6.0s-7.0s: Simultaneous F-major triad F4 + C5 + A5
    segments.append(
        synth_triad(
            freqs=(349.23, 523.25, 880.00),
            duration=1.0,
            harmonics=((1, 1.0), (2, 0.4)),
            attack_sec=0.010,
            decay_tau=0.45,
            sr=SR,
        )
    )

    # 7.0s-8.0s: Continuous linear upward chirp 500 Hz -> 1500 Hz + 0.35x 2nd harmonic
    segments.append(
        synth_linear_chirp(
            f_start=500.0,
            f_end=1500.0,
            duration=1.0,
            second_harmonic_amp=0.35,
            attack_sec=0.010,
            release_sec=0.025,
            sr=SR,
        )
    )

    audio = np.concatenate(segments)
    assert audio.shape == (int(8.0 * SR),), f"Expected exact 8.0s mono audio, got {audio.shape}"

    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        audio = audio * (0.90 / peak)

    out_dir = os.path.dirname(os.path.abspath(out_wav_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    sf.write(out_wav_path, audio, SR, subtype="PCM_16")


if __name__ == "__main__":
    main()