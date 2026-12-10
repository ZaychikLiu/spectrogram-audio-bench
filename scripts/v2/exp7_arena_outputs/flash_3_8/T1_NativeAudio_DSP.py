#!/usr/bin/env python3
"""
Clean speech denoiser preserving natural timbre, transients, and high-frequency consonants.
Usage:
    python script.py <in_wav> <out_wav>
"""

import sys
import numpy as np
import soundfile as sf
import noisereduce as nr


def denoise_audio(in_wav: str, out_wav: str) -> None:
    # Load input audio preserving exact sampling rate and float32 fidelity
    data, sr = sf.read(in_wav, dtype="float32")
    orig_len = len(data)

    # Separate channels if multi-channel, or handle mono
    if data.ndim == 1:
        channels = [data]
    else:
        channels = [data[:, ch] for ch in range(data.shape[1])]

    # Optimal window configuration: 1024 for lower SR (<=24kHz), 2048 for high SR (44.1/48kHz)
    # to maintain fine temporal resolution and avoid smearing plosives/fricatives.
    n_fft = 1024 if sr <= 24000 else 2048
    hop_length = n_fft // 4

    processed_channels = []
    for ch in channels:
        # Stationary spectral noise reduction tuned to 0.80 prop_decrease:
        # Attenuates background hiss by ~16 dB while avoiding "musical noise" / phase swirl
        # and preventing erosion of unvoiced consonants (/s/, /sh/, /t/, /f/).
        denoised_ch = nr.reduce_noise(
            y=ch,
            sr=sr,
            stationary=True,
            prop_decrease=0.80,
            n_fft=n_fft,
            hop_length=hop_length,
        )
        processed_channels.append(denoised_ch)

    if data.ndim == 1:
        out = processed_channels[0]
    else:
        out = np.stack(processed_channels, axis=-1)

    # Strictly preserve the exact input sample count
    if len(out) > orig_len:
        out = out[:orig_len]
    elif len(out) < orig_len:
        pad_width = [(0, orig_len - len(out))] + (
            [(0, 0)] if out.ndim > 1 else []
        )
        out = np.pad(out, pad_width)

    # Prevent digital clipping prior to 16-bit PCM quantization
    out = np.clip(out, -1.0, 1.0)

    # Write output audio with exact sample rate and 16-bit linear PCM format
    sf.write(out_wav, out, sr, subtype="PCM_16")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python script.py <in_wav> <out_wav>")
        sys.exit(1)

    denoise_audio(sys.argv[1], sys.argv[2])
