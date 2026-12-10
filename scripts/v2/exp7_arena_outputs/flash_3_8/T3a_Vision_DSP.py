#!/usr/bin/env python3
"""
Excise the target word 'shocked' (~[3.90, 4.18] s) from speech audio and
smoothly join 'how much' into 'I was' with zero click artifacts.

Usage:
    python script.py <in_wav> <out_wav>
"""

import sys
import os
import numpy as np
import scipy.ndimage
import soundfile as sf


def find_refined_boundary(mono_audio: np.ndarray, sr: int, t_nominal: float,
                          search_window_sec: float = 0.08,
                          zc_search_sec: float = 0.005) -> int:
    """
    Locates the optimal cut boundary near a nominal timestamp by:
    1. Finding the local short-time RMS energy minimum (phoneme/word boundary valley).
    2. Snapping to the closest zero-crossing to prevent phase discontinuities.
    """
    total_len = len(mono_audio)
    target_idx = int(round(t_nominal * sr))
    
    half_search = int(round(search_window_sec * sr))
    search_start = max(0, target_idx - half_search)
    search_end = min(total_len, target_idx + half_search)

    # Compute continuous short-time RMS energy with ~10ms window
    win_len = max(1, int(round(0.010 * sr)))
    squared = mono_audio ** 2
    rms_curve = np.sqrt(scipy.ndimage.uniform_filter1d(squared, size=win_len, mode="reflect"))

    # Locate minimum energy valley in search window
    valley_idx = search_start + int(np.argmin(rms_curve[search_start:search_end]))

    # Snap to the nearest zero-crossing within +/- zc_search_sec
    zc_radius = max(1, int(round(zc_search_sec * sr)))
    zc_start = max(0, valley_idx - zc_radius)
    zc_end = min(total_len - 1, valley_idx + zc_radius)

    # Zero-crossing condition: sign change between adjacent samples
    signs = np.sign(mono_audio[zc_start:zc_end + 1])
    # Handle exact zero signs
    signs[signs == 0] = 1
    zero_crossings = np.where(signs[:-1] != signs[1:])[0] + zc_start

    if len(zero_crossings) > 0:
        best_zc = zero_crossings[np.argmin(np.abs(zero_crossings - valley_idx))]
        return int(best_zc)
    return int(valley_idx)


def splice_audio(in_wav: str, out_wav: str,
                 t_start_nominal: float = 3.90,
                 t_end_nominal: float = 4.18,
                 crossfade_sec: float = 0.010) -> None:
    """
    Loads in_wav, excises the target region, applies an equal-power crossfade,
    and saves the shortened PCM_16 audio to out_wav.
    """
    audio, sr = sf.read(in_wav)
    
    # Mono representation for boundary analysis
    if audio.ndim > 1:
        mono = np.mean(audio, axis=1)
    else:
        mono = audio

    # Refine cut start (onset of 'shocked' / offset of 'much')
    cut_start = find_refined_boundary(mono, sr, t_nominal=t_start_nominal)
    # Refine cut end (offset of 'shocked' / onset of 'I')
    cut_end = find_refined_boundary(mono, sr, t_nominal=t_end_nominal)

    if cut_start >= cut_end:
        raise ValueError(f"Refined start index ({cut_start}) >= end index ({cut_end}).")

    # Define crossfade parameters
    xfade_samples = int(round(crossfade_sec * sr))
    # Ensure crossfade length does not exceed available segments
    xfade_samples = min(xfade_samples, cut_start, len(mono) - cut_end)

    # Prefix (up to cut_start) and Suffix (from cut_end onwards)
    prefix = audio[:cut_start]
    suffix = audio[cut_end:]

    if xfade_samples > 1:
        # Equal-power sine/cosine crossfade windows
        phi = np.linspace(0.0, np.pi / 2.0, xfade_samples, dtype=np.float64)
        fade_out = np.cos(phi)
        fade_in = np.sin(phi)

        if audio.ndim > 1:
            fade_out = fade_out[:, None]
            fade_in = fade_in[:, None]

        # Blend overlapping transition region
        overlap_prefix = prefix[-xfade_samples:] * fade_out
        overlap_suffix = suffix[:xfade_samples] * fade_in
        blended = overlap_prefix + overlap_suffix

        # Recombine prefix, crossfaded bridge, and suffix
        out_audio = np.concatenate([
            prefix[:-xfade_samples],
            blended,
            suffix[xfade_samples:]
        ], axis=0)
    else:
        out_audio = np.concatenate([prefix, suffix], axis=0)

    # Prevent potential clipping and write as 16-bit PCM
    out_audio = np.clip(out_audio, -1.0, 1.0)
    
    out_dir = os.path.dirname(out_wav)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    sf.write(out_wav, out_audio, sr, subtype="PCM_16")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <in_wav> <out_wav>")
        sys.exit(1)

    in_path = sys.argv[1]
    out_path = sys.argv[2]
    splice_audio(in_path, out_path)
