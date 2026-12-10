#!/usr/bin/env python3
"""
Audio Inpainting Script for Voiced Speech Gap Reconstruction.
Usage:
    python script.py <in_wav> <out_wav> [t_start] [t_end]

Reconstructs ONLY the [1.835, 2.185] s gap using bidirectional pitch-synchronous
waveform similarity overlap-add (WSOLA) with midpoint phase alignment and C^1
continuous boundary tapering, keeping all samples outside the gap strictly
sample-accurate (PCM_16, original sample rate and duration, zero click artifacts).
"""

import sys
import os
import numpy as np
import scipy.signal
import scipy.interpolate
import soundfile as sf
import librosa


def estimate_pitch_period(audio_seg: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 350.0) -> int:
    """Estimates the fundamental pitch period in samples using YIN with autocorrelation fallback."""
    try:
        f0 = librosa.yin(audio_seg.astype(np.float64), fmin=fmin, fmax=fmax, sr=sr)
        valid = f0[np.isfinite(f0) & (f0 >= fmin) & (f0 <= fmax)]
        if len(valid) > 0:
            median_f0 = float(np.median(valid))
            return int(round(sr / median_f0))
    except Exception:
        pass

    # Normalized autocorrelation fallback
    p_min = int(round(sr / fmax))
    p_max = int(round(sr / fmin))
    x = audio_seg - np.mean(audio_seg)
    corr = np.correlate(x, x, mode='full')
    corr = corr[len(x) - 1 :]
    if len(corr) > p_max:
        peak_idx = p_min + int(np.argmax(corr[p_min : p_max + 1]))
        return max(p_min, min(p_max, peak_idx))
    return int(round(sr / 150.0))


def extrapolate_forward(ref_audio: np.ndarray, target_len: int, pitch_p: int) -> np.ndarray:
    """
    Extrapolates voiced speech forward using pitch-synchronous waveform similarity.
    Every appended cycle is selected to maximize phase cross-correlation with the tail.
    """
    p = max(16, pitch_p)
    out = []
    
    # Initialize tail with the last pitch period of reference audio
    tail = ref_audio[-p:].copy()
    
    # Safe search window in reference buffer (spanning 3 to 6 pitch periods back)
    search_start = max(0, len(ref_audio) - 6 * p)
    search_end = max(search_start + 1, len(ref_audio) - 2 * p)
    
    while len(out) < target_len:
        best_corr = -1e9
        best_idx = search_start
        
        # Find segment in history with maximum correlation to current tail
        for idx in range(search_start, search_end):
            candidate = ref_audio[idx : idx + p]
            if len(candidate) == p:
                c = np.dot(tail, candidate)
                if c > best_corr:
                    best_corr = c
                    best_idx = idx
        
        # Extract continuation cycle following the best match
        next_cycle = ref_audio[best_idx + p : best_idx + 2 * p]
        if len(next_cycle) < p:
            next_cycle = ref_audio[best_idx : best_idx + len(next_cycle)]
        
        # Smooth half-pitch overlap-add transition
        blend_len = min(p // 2, len(next_cycle), len(tail))
        if blend_len > 1 and len(out) > 0:
            fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(blend_len) / blend_len))
            fade_out = 1.0 - fade_in
            blended = fade_out * tail[-blend_len:] + fade_in * next_cycle[:blend_len]
            out[-blend_len:] = blended
            out.extend(next_cycle[blend_len:])
        else:
            out.extend(next_cycle)
            
        tail = np.array(out[-p:], dtype=np.float64)
        
    return np.array(out[:target_len], dtype=np.float64)


def inpaint_gap(channel_data: np.ndarray, sr: int, idx_start: int, idx_end: int) -> np.ndarray:
    """Inpaints channel_data[idx_start:idx_end] smoothly without touching outside samples."""
    gap_len = idx_end - idx_start
    if gap_len <= 0:
        return channel_data.copy()

    # Pre-gap and post-gap reference windows (~300 ms context)
    ctx_samples = int(0.30 * sr)
    pre_start = max(0, idx_start - ctx_samples)
    post_end = min(len(channel_data), idx_end + ctx_samples)

    pre_audio = channel_data[pre_start:idx_start]
    post_audio = channel_data[idx_end:post_end]

    # Estimate pitch from both boundaries
    p_pre = estimate_pitch_period(pre_audio, sr)
    p_post = estimate_pitch_period(post_audio, sr)

    # 1. Forward extrapolation from pre-gap context
    fwd_ext = extrapolate_forward(pre_audio, gap_len, p_pre)

    # 2. Backward extrapolation from post-gap context (via time-reversal)
    bwd_rev_ext = extrapolate_forward(post_audio[::-1], gap_len, p_post)
    bwd_ext = bwd_rev_ext[::-1]

    # 3. Midpoint phase alignment to eliminate destructive interference
    mid = gap_len // 2
    align_p = max(16, (p_pre + p_post) // 2)
    align_half_win = min(align_p, mid // 2)
    
    ref_mid = fwd_ext[mid - align_half_win : mid + align_half_win]
    best_lag = 0
    max_corr = -1e9
    
    # Search for peak cross-correlation lag tau in [-align_p, align_p]
    for lag in range(-align_p, align_p + 1):
        idx0 = mid - align_half_win + lag
        idx1 = mid + align_half_win + lag
        if 0 <= idx0 and idx1 <= gap_len:
            candidate = bwd_ext[idx0:idx1]
            if len(candidate) == len(ref_mid):
                corr = np.dot(ref_mid, candidate)
                if corr > max_corr:
                    max_corr = corr
                    best_lag = lag

    # Dynamically warp bwd_ext so the shift is best_lag at midpoint and 0 at boundaries
    indices = np.arange(gap_len, dtype=np.float64)
    warp_shift = np.zeros(gap_len, dtype=np.float64)
    if mid > 0:
        warp_shift[:mid] = best_lag * (indices[:mid] / float(mid))
        warp_shift[mid:] = best_lag * ((gap_len - 1.0 - indices[mid:]) / float(gap_len - 1 - mid))
    
    warped_indices = np.clip(indices + warp_shift, 0.0, float(gap_len - 1))
    interp_fn = scipy.interpolate.interp1d(indices, bwd_ext, kind='linear', fill_value='extrapolate')
    bwd_aligned = interp_fn(warped_indices)

    # 4. Smooth raised-cosine transition centered at midpoint
    blend_width = min(gap_len // 3, int(0.06 * sr))
    i1 = mid - blend_width // 2
    i2 = mid + blend_width // 2

    weights = np.ones(gap_len, dtype=np.float64)
    weights[i2:] = 0.0
    ramp_idx = np.arange(i1, i2)
    weights[ramp_idx] = 0.5 * (1.0 + np.cos(np.pi * (ramp_idx - i1) / float(i2 - i1)))

    gap_recon = weights * fwd_ext + (1.0 - weights) * bwd_aligned

    # 5. Boundary C^1 continuity matching to eliminate click artifacts
    # Left boundary: match incoming amplitude and slope
    y_pre_last = channel_data[idx_start - 1]
    slope_left = y_pre_last - channel_data[idx_start - 2] if idx_start >= 2 else 0.0
    expected_start = y_pre_last + slope_left
    delta_start = expected_start - gap_recon[0]

    # Right boundary: match outgoing amplitude and slope
    y_post_first = channel_data[idx_end]
    slope_right = channel_data[idx_end + 1] - y_post_first if idx_end + 1 < len(channel_data) else 0.0
    expected_end = y_post_first - slope_right
    delta_end = expected_end - gap_recon[-1]

    # Smooth 10 ms taper to distribute residual boundary offsets
    k_taper = min(gap_len // 4, int(0.010 * sr))
    if k_taper > 1:
        t_ramp = 0.5 * (1.0 + np.cos(np.pi * np.arange(k_taper) / float(k_taper)))
        gap_recon[:k_taper] += delta_start * t_ramp
        gap_recon[-k_taper:] += delta_end * t_ramp[::-1]

    # Assemble output with bit-level sample accuracy outside the gap
    out = channel_data.copy()
    out[idx_start:idx_end] = gap_recon
    return out


def main():
    if len(sys.argv) < 3:
        print("Usage: python script.py <in_wav> <out_wav> [t_start] [t_end]")
        sys.exit(1)

    in_wav = sys.argv[1]
    out_wav = sys.argv[2]
    t_start = float(sys.argv[3]) if len(sys.argv) > 3 else 1.835
    t_end = float(sys.argv[4]) if len(sys.argv) > 4 else 2.185

    # Read PCM_16 directly to preserve bit-exact integer values outside the gap
    raw_int16, sr = sf.read(in_wav, dtype='int16')
    idx_start = int(round(t_start * sr))
    idx_end = int(round(t_end * sr))

    # Convert to float for signal processing [-1.0, 1.0]
    float_audio = raw_int16.astype(np.float64) / 32768.0

    if float_audio.ndim == 1:
        inpainted_float = inpaint_gap(float_audio, sr, idx_start, idx_end)
        out_int16 = raw_int16.copy()
        # Quantize ONLY the gap region into 16-bit PCM
        gap_int16 = np.clip(np.round(inpainted_float[idx_start:idx_end] * 32767.0), -32768, 32767).astype(np.int16)
        out_int16[idx_start:idx_end] = gap_int16
    else:
        out_int16 = raw_int16.copy()
        for ch in range(float_audio.shape[1]):
            inp_ch = inpaint_gap(float_audio[:, ch], sr, idx_start, idx_end)
            gap_ch = np.clip(np.round(inp_ch[idx_start:idx_end] * 32767.0), -32768, 32767).astype(np.int16)
            out_int16[idx_start:idx_end, ch] = gap_ch

    # Write output WAV preserving sample rate, duration, and PCM_16 encoding
    sf.write(out_wav, out_int16, sr, subtype='PCM_16')
    print(f"Successfully inpainted [{t_start:.3f}, {t_end:.3f}] s in '{out_wav}' ({sr} Hz, PCM_16).")


if __name__ == '__main__':
    main()
