#!/usr/bin/env python3
import sys
import numpy as np
import scipy.signal as signal
import soundfile as sf
import noisereduce as nr


def denoise_channel(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Denoise a single audio channel based on observed spectrogram properties:
    - Bandpass filter to eliminate the silent upper band (>7.8 kHz) where only noise exists,
      as well as sub-speech low frequencies (<70 Hz).
    - Conservative stationary spectral gating with prop_decrease=0.82 to avoid musical noise.
    """
    # 1. Bandpass filtering: cut high frequencies above ~7.8 kHz and sub-bass rumble below 70 Hz
    nyq = 0.5 * sr
    high_cut = min(7800.0, nyq * 0.95)
    low_cut = 70.0
    sos = signal.butter(4, [low_cut, high_cut], btype="bandpass", fs=sr, output="sos")
    y_filtered = signal.sosfiltfilt(sos, y)

    # 2. Stationary spectral subtraction tailored to broadband additive noise:
    # Setting prop_decrease to 0.82 leaves a smooth, subtle residual noise floor
    # and prevents the isolated time-frequency island artifacts known as musical noise.
    y_denoised = nr.reduce_noise(
        y=y_filtered,
        sr=sr,
        stationary=True,
        prop_decrease=0.82,
        n_fft=1024,
        win_length=1024,
        hop_length=256,
    )
    return y_denoised


def main():
    if len(sys.argv) < 3:
        print("Usage: python script.py <in_wav> <out_wav>")
        sys.exit(1)

    in_wav = sys.argv[1]
    out_wav = sys.argv[2]

    # Read audio preserving original sample rate and sample length
    data, sr = sf.read(in_wav, dtype="float32")
    orig_len = len(data)

    # Process mono or multichannel inputs
    if data.ndim == 1:
        clean = denoise_channel(data, sr)
    else:
        channels = [denoise_channel(data[:, ch], sr) for ch in range(data.shape[1])]
        clean = np.column_stack(channels)

    # Guarantee exact original sample length
    if len(clean) > orig_len:
        clean = clean[:orig_len]
    elif len(clean) < orig_len:
        pad_width = [(0, orig_len - len(clean))] + [(0, 0)] * (clean.ndim - 1)
        clean = np.pad(clean, pad_width)

    # Prevent digital clipping prior to 16-bit integer quantization
    peak = np.max(np.abs(clean))
    if peak > 1.0:
        clean = clean / peak

    # Write output audio with identical sample rate and PCM_16 encoding
    sf.write(out_wav, clean, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
