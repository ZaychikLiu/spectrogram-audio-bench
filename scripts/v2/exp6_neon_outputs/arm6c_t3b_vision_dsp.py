#!/usr/bin/env python3
"""Smoothly reconstruct/inpaint the [1.835, 2.185] s speech gap in a WAV file.

Usage:
    python script.py <in_wav> <out_wav>

Method:
    1. Detects exact zeroed gap bounds inside [1.835, 2.185] s while keeping all
       untouched samples outside the gap bit-exact (PCM_16).
    2. Measures the clean speech upper-band cutoff (e.g., ~7.8-8 kHz) so the
       reconstructed gap preserves upper-band silence.
    3. Estimates stable Burg LPC vocal-tract filters at the left and right gap
       edges, converts them to Line Spectral Frequencies (LSFs), and glides the
       formants smoothly across the gap.
    4. Extends the left and right LPC residuals using pitch-synchronous WSOLA,
       band-limits them to the measured speech bandwidth, and drives forward and
       time-reversed Direct-Form I time-varying all-pole filters initialized
       directly from the untouched boundary samples for click-free C1/C2
       continuity at both edges.
    5. Combines the forward and backward syntheses with a smooth equal-power
       crossfade and boundary-anchored RMS envelope matching.
"""

from __future__ import annotations

import sys
import numpy as np
import librosa
import soundfile as sf
from scipy import ndimage, signal

GAP_START_SEC = 1.835
GAP_END_SEC = 2.185


def detect_gap_bounds(raw_col: np.ndarray, sr: int) -> tuple[int, int]:
    """Locate exact zeroed gap indices clamped strictly within [1.835, 2.185] s."""
    n_samples = len(raw_col)
    nom_start = int(round(GAP_START_SEC * sr))
    nom_end = int(round(GAP_END_SEC * sr))
    min_start = max(0, int(np.floor(GAP_START_SEC * sr)))
    max_end = min(n_samples, int(np.ceil(GAP_END_SEC * sr)))

    mid = (nom_start + nom_end) // 2
    if 0 <= mid < n_samples and raw_col[mid] == 0:
        z0 = mid
        while z0 > min_start and raw_col[z0 - 1] == 0:
            z0 -= 1
        z1 = mid + 1
        while z1 < max_end and raw_col[z1] == 0:
            z1 += 1
        if (z1 - z0) >= int(0.9 * max(1, nom_end - nom_start)):
            return z0, z1

    return max(0, nom_start), min(n_samples, nom_end)


def detect_upper_bandlimit(
    x: np.ndarray, gap_start: int, gap_end: int, sr: int
) -> float | None:
    """Estimate upper frequency cutoff where clean speech drops into upper-band silence."""
    ctx_sec = 1.0
    n_fft = 1024
    hop = 256
    left_clean = x[max(0, gap_start - int(ctx_sec * sr)) : gap_start]
    right_clean = x[gap_end : min(len(x), gap_end + int(ctx_sec * sr))]

    specs = []
    for seg in (left_clean, right_clean):
        if len(seg) >= n_fft:
            specs.append(np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=hop)))
    if not specs:
        return None

    S = np.concatenate(specs, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    spec_p90 = np.percentile(S, 90, axis=1)
    peak = float(np.max(spec_p90)) + 1e-12
    spec_db = 20.0 * np.log10(spec_p90 / peak + 1e-12)
    spec_db_smooth = ndimage.uniform_filter1d(spec_db, size=5, mode="nearest")

    active = np.where(spec_db_smooth > -46.0)[0]
    if len(active) == 0:
        return None

    f_cut = float(freqs[int(active[-1])])
    nyq = 0.5 * sr
    if 2000.0 < f_cut < 0.94 * nyq:
        return f_cut
    return None


def stable_lpc(frame: np.ndarray, order: int, rng: np.random.Generator) -> np.ndarray:
    """Compute bandwidth-expanded, strictly stable Burg LPC coefficients."""
    if len(frame) <= order + 2 or float(np.std(frame)) < 1e-6:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a

    std = float(np.std(frame))
    dithered = frame + (1e-7 * std) * rng.standard_normal(len(frame))
    a = librosa.lpc(dithered, order=order).astype(np.float64)
    if not np.all(np.isfinite(a)):
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a

    # Mild bandwidth expansion guarantees damped, well-separated poles
    gamma = 0.995
    for _ in range(8):
        a_exp = a * (gamma ** np.arange(order + 1, dtype=np.float64))
        roots = np.roots(a_exp)
        if len(roots) == 0 or float(np.max(np.abs(roots))) < 0.994:
            return a_exp
        gamma *= 0.985

    a_out = np.zeros(order + 1, dtype=np.float64)
    a_out[0] = 1.0
    return a_out


def lpc_to_lsf(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert even-order minimum-phase LPC polynomial to interlaced LSFs."""
    p = len(a) - 1
    a_ext = np.concatenate([a, [0.0]])
    a_rev = a_ext[::-1]
    P = a_ext + a_rev  # trivial root at z = -1
    Q = a_ext - a_rev  # trivial root at z = +1

    P_red, _ = np.polydiv(P, np.array([1.0, 1.0], dtype=np.float64))
    Q_red, _ = np.polydiv(Q, np.array([1.0, -1.0], dtype=np.float64))

    rp = np.roots(P_red)
    rq = np.roots(Q_red)

    ang_p = np.sort(np.abs(np.angle(rp)))[::2]
    ang_q = np.sort(np.abs(np.angle(rq)))[::2]
    half = p // 2
    if len(ang_p) != half or len(ang_q) != half:
        grid = np.linspace(0.05, np.pi - 0.05, p + 2)[1:-1]
        return grid[0::2], grid[1::2]
    return ang_p, ang_q


def lsf_to_lpc(ang_p: np.ndarray, ang_q: np.ndarray) -> np.ndarray:
    """Reconstruct strictly stable LPC polynomial from interlaced LSFs."""
    p = len(ang_p) + len(ang_q)
    rp = np.concatenate([np.exp(1j * ang_p), np.exp(-1j * ang_p), [-1.0 + 0j]])
    rq = np.concatenate([np.exp(1j * ang_q), np.exp(-1j * ang_q), [1.0 + 0j]])
    P = np.poly(rp).real
    Q = np.poly(rq).real
    a = 0.5 * (P + Q)[: p + 1]
    a[0] = 1.0
    return a


def allpole_rms_gain(a: np.ndarray, n_fft: int = 512) -> float:
    """Compute white-noise RMS gain of all-pole filter 1 / A(z)."""
    H = 1.0 / np.maximum(np.abs(np.fft.fft(a, n=n_fft)), 1e-6)
    return float(np.sqrt(np.mean(H * H)))


def extend_residual_wsola(res_src: np.ndarray, out_len: int, sr: int) -> np.ndarray:
    """Extend an LPC residual seamlessly via pitch-synchronous ping-pong WSOLA."""
    n_src = len(res_src)
    if n_src < 64:
        return np.zeros(out_len, dtype=np.float64)

    win_len = int(round(0.024 * sr))
    win_len += win_len % 2  # ensure even for exact COLA with 50% overlap
    win_len = min(win_len, max(32, (n_src // 3) * 2))
    hop = win_len // 2
    max_lag = min(int(round(0.012 * sr)), max(1, (n_src - win_len) // 2))
    max_start = n_src - win_len

    win = signal.windows.hann(win_len, sym=False)
    out = np.zeros(out_len + win_len, dtype=np.float64)
    wsum = np.zeros(out_len + win_len, dtype=np.float64)

    def best_match(ref: np.ndarray, center: int) -> int:
        lo = max(0, center - max_lag)
        hi = min(max_start, center + max_lag)
        if lo >= hi:
            return max(0, min(max_start, center))
        ref_e = float(np.dot(ref, ref))
        if ref_e < 1e-14:
            return max(0, min(max_start, center))
        cand = res_src[lo : hi + hop]
        corr = signal.correlate(cand, ref, mode="valid")
        cs = np.concatenate([[0.0], np.cumsum(cand * cand)])
        cand_e = np.maximum(cs[hop:] - cs[:-hop], 0.0)
        score = corr / np.sqrt(cand_e * ref_e + 1e-14)
        return lo + int(np.argmax(score))

    # First grain: find best pitch-synchronous continuation of res_src[-hop:]
    tail = res_src[-hop:]
    search_hi = max(0, n_src - win_len - hop - 1)
    if search_hi > 0:
        cand0 = res_src[: search_hi + hop]
        corr0 = signal.correlate(cand0, tail, mode="valid")
        cs0 = np.concatenate([[0.0], np.cumsum(cand0 * cand0)])
        e0 = np.maximum(cs0[hop:] - cs0[:-hop], 0.0)
        tail_e = float(np.dot(tail, tail)) + 1e-14
        idx0 = int(np.argmax(corr0 / np.sqrt(e0 * tail_e + 1e-14)))
        start_pos = min(max_start, idx0 + hop)
    else:
        start_pos = 0

    grain = res_src[start_pos : start_pos + win_len]
    out[:win_len] += grain * win
    wsum[:win_len] += win

    # Ping-pong pointer across res_src to avoid short mechanical loop periodicity
    target = start_pos
    direction = -1 if target > max_start // 2 else 1
    prev_grain = grain

    pos = hop
    while pos < out_len:
        target += direction * hop
        if target > max_start:
            target = max(0, max_start - (target - max_start))
            direction = -1
        elif target < 0:
            target = min(max_start, -target)
            direction = 1

        ref = prev_grain[hop:]
        idx = best_match(ref, target)
        grain = res_src[idx : idx + win_len]

        out[pos : pos + win_len] += grain * win
        wsum[pos : pos + win_len] += win
        prev_grain = grain
        pos += hop

    valid = wsum[:out_len]
    out_trimmed = out[:out_len]
    mask = valid > 1e-8
    out_trimmed[mask] /= valid[mask]
    return out_trimmed


def bandlimit_excitation(
    exc: np.ndarray, sr: int, f_cut: float | None
) -> np.ndarray:
    """Remove DC drift and match upper-band speech cutoff with zero-phase filtering."""
    if len(exc) <= 64:
        return exc - np.mean(exc)

    y = exc - float(np.mean(exc))
    nyq = 0.5 * sr
    if 35.0 < 0.2 * nyq:
        sos_hp = signal.butter(2, 35.0 / nyq, btype="high", output="sos")
        y = signal.sosfiltfilt(sos_hp, y)
    if f_cut is not None and 2000.0 < f_cut < 0.94 * nyq:
        sos_lp = signal.butter(6, f_cut / nyq, btype="low", output="sos")
        y = signal.sosfiltfilt(sos_lp, y)
    return y


def build_gliding_lpc_tables(
    lsf_start: tuple[np.ndarray, np.ndarray],
    lsf_end: tuple[np.ndarray, np.ndarray],
    length: int,
    n_knots: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate LSFs across the gap and return per-sample reversed LPC rows and gains."""
    ap0, aq0 = lsf_start
    ap1, aq1 = lsf_end
    p = len(ap0) + len(aq0)

    knots_t = np.linspace(0.0, 1.0, n_knots)
    knots_u = 0.5 * (1.0 - np.cos(np.pi * knots_t))
    a_knots = np.zeros((n_knots, p), dtype=np.float64)
    g_knots = np.zeros(n_knots, dtype=np.float64)

    for i, u in enumerate(knots_u):
        ap = (1.0 - u) * ap0 + u * ap1
        aq = (1.0 - u) * aq0 + u * aq1
        a = lsf_to_lpc(ap, aq)
        a_knots[i] = a[1:][::-1]  # reversed [a_p, ..., a_1] for Direct-Form I dot product
        g_knots[i] = allpole_rms_gain(a)

    sample_t = np.linspace(0.0, 1.0, length)
    A_rev = np.empty((length, p), dtype=np.float64)
    for k in range(p):
        A_rev[:, k] = np.interp(sample_t, knots_t, a_knots[:, k])
    G_vec = np.interp(sample_t, knots_t, g_knots)
    return A_rev, G_vec


def df1_time_varying_allpole(
    exc: np.ndarray, A_rev: np.ndarray, history: np.ndarray
) -> np.ndarray:
    """Direct-Form I time-varying all-pole synthesis initialized from boundary samples."""
    L = len(exc)
    p = A_rev.shape[1]
    buf = np.zeros(p + L, dtype=np.float64)
    buf[:p] = history[-p:]

    for n in range(L):
        idx = p + n
        val = float(exc[n]) - float(np.dot(A_rev[n], buf[idx - p : idx]))
        if val > 2.5:
            val = 2.5
        elif val < -2.5:
            val = -2.5
        buf[idx] = val

    return buf[p:]


def inpaint_channel(
    x: np.ndarray, gap_start: int, gap_end: int, sr: int
) -> np.ndarray:
    """Reconstruct strictly x[gap_start:gap_end] with smooth spectral & boundary continuity."""
    L = gap_end - gap_start
    if L <= 0:
        return np.empty(0, dtype=np.float64)

    rng = np.random.default_rng(42)
    p = 24  # even LPC order suited for 22.05 kHz speech formants

    ctx_len = int(round(0.160 * sr))
    L_ctx = x[max(0, gap_start - ctx_len) : gap_start]
    R_ctx = x[gap_end : min(len(x), gap_end + ctx_len)]

    if len(L_ctx) < p + 8 or len(R_ctx) < p + 8:
        t = np.linspace(0.0, 1.0, L)
        v0 = x[gap_start - 1] if gap_start > 0 else 0.0
        v1 = x[gap_end] if gap_end < len(x) else 0.0
        return (1.0 - t) * v0 + t * v1

    edge_len = min(int(round(0.040 * sr)), len(L_ctx), len(R_ctx))
    L_edge = L_ctx[-edge_len:]
    R_edge = R_ctx[:edge_len]

    f_cut = detect_upper_bandlimit(x, gap_start, gap_end, sr)

    # Fit boundary LPCs and extract LSFs for gliding vocal-tract synthesis
    a_L = stable_lpc(L_edge, order=p, rng=rng)
    a_R = stable_lpc(R_edge[::-1], order=p, rng=rng)
    lsf_L = lpc_to_lsf(a_L)
    lsf_R = lpc_to_lsf(a_R)

    # Compute target log-interpolated speech RMS envelope across the gap
    rms_L = max(float(np.sqrt(np.mean(L_edge * L_edge))), 1e-5)
    rms_R = max(float(np.sqrt(np.mean(R_edge * R_edge))), 1e-5)
    t_grid = np.linspace(0.0, 1.0, L)
    u_grid = 0.5 * (1.0 - np.cos(np.pi * t_grid))
    target_rms_fwd = np.exp((1.0 - u_grid) * np.log(rms_L) + u_grid * np.log(rms_R))
    target_rms_bwd = target_rms_fwd[::-1]

    # Build gliding LPC tables and white-noise RMS gains
    A_fwd_rev, G_fwd = build_gliding_lpc_tables(lsf_L, lsf_R, L)
    A_bwd_rev, G_bwd = build_gliding_lpc_tables(lsf_R, lsf_L, L)

    # Extract clean boundary residuals and extend via pitch-synchronous WSOLA
    res_L = signal.lfilter(a_L, [1.0], L_ctx)[p:]
    res_R_rev = signal.lfilter(a_R, [1.0], R_ctx[::-1])[p:]

    e_fwd_raw = bandlimit_excitation(extend_residual_wsola(res_L, L, sr), sr, f_cut)
    e_bwd_raw = bandlimit_excitation(extend_residual_wsola(res_R_rev, L, sr), sr, f_cut)

    sigma_env = max(1.0, 0.015 * sr)
    taper_len = min(max(8, int(round(0.0015 * sr))), L // 8)
    taper = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper_len, dtype=np.float64) / taper_len))

    def shape_excitation(
        e_raw: np.ndarray, target_rms: np.ndarray, g_vec: np.ndarray
    ) -> np.ndarray:
        loc_rms = np.sqrt(
            np.maximum(ndimage.gaussian_filter1d(e_raw * e_raw, sigma=sigma_env, mode="nearest"), 1e-12)
        )
        e_shaped = e_raw * (target_rms / np.maximum(g_vec * loc_rms, 1e-8))
        e_shaped[:taper_len] *= taper
        return e_shaped

    e_fwd = shape_excitation(e_fwd_raw, target_rms_fwd, G_fwd)
    e_bwd_rev = shape_excitation(e_bwd_raw, target_rms_bwd, G_bwd)

    # Forward and backward Direct-Form I synthesis anchored to exact boundary histories
    hist_fwd = x[gap_start - p : gap_start]
    hist_bwd = x[gap_end : gap_end + p][::-1]

    y_fwd = df1_time_varying_allpole(e_fwd, A_fwd_rev, hist_fwd)
    y_bwd = df1_time_varying_allpole(e_bwd_rev, A_bwd_rev, hist_bwd)[::-1]

    # Smooth equal-power crossfade over the central 50% of the gap
    # (keeps outer 25% edges purely anchored to each boundary's continuation)
    fade_start = int(0.25 * L)
    fade_end = int(0.75 * L)
    u_fade = np.zeros(L, dtype=np.float64)
    if fade_end > fade_start:
        s = np.linspace(0.0, 1.0, fade_end - fade_start)
        u_fade[fade_start:fade_end] = 0.5 * (1.0 - np.cos(np.pi * s))
    u_fade[fade_end:] = 1.0

    w_fwd = np.cos(0.5 * np.pi * u_fade)
    w_bwd = np.sin(0.5 * np.pi * u_fade)
    y_blend = w_fwd * y_fwd + w_bwd * y_bwd

    # Gentle interior-only RMS envelope stabilization (strictly 1.0 at both boundaries)
    padded = np.concatenate([L_edge, y_blend, R_edge])
    sm_pow = ndimage.gaussian_filter1d(padded * padded, sigma=sigma_env, mode="nearest")
    blend_rms = np.sqrt(np.maximum(sm_pow[len(L_edge) : len(L_edge) + L], 1e-12))
    ratio = np.clip(target_rms_fwd / blend_rms, 0.5, 2.0)
    interior_mask = np.sin(np.pi * t_grid) ** 2
    y_gap = y_blend * (1.0 + interior_mask * (ratio - 1.0))

    # Soft peak safety limit matched to surrounding speech ceiling
    max_ctx = max(float(np.max(np.abs(L_ctx))), float(np.max(np.abs(R_ctx))), 0.1)
    peak_limit = min(0.99, max(max_ctx * 1.15, 0.25))
    peak_val = float(np.max(np.abs(y_gap)))
    if peak_val > peak_limit:
        y_gap = peak_limit * np.tanh(y_gap / peak_limit)

    return np.clip(y_gap, -1.0, 32767.0 / 32768.0)


def main() -> None:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: python script.py <in_wav> <out_wav>\n")
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    info = sf.info(in_wav)
    raw_i16, sr = sf.read(in_wav, dtype="int16", always_2d=True)

    out_i16 = raw_i16.copy()
    x_float = raw_i16.astype(np.float64) / 32768.0

    for ch in range(raw_i16.shape[1]):
        gap_start, gap_end = detect_gap_bounds(raw_i16[:, ch], sr)
        y_gap = inpaint_channel(x_float[:, ch], gap_start, gap_end, sr)
        gap_i16 = np.clip(np.round(y_gap * 32768.0), -32768, 32767).astype(np.int16)
        out_i16[gap_start:gap_end, ch] = gap_i16

    out_data = out_i16[:, 0] if info.channels == 1 else out_i16
    sf.write(out_wav, out_data, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()