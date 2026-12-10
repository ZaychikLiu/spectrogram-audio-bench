import sys
import numpy as np
import scipy.interpolate
import scipy.linalg
import scipy.ndimage
import scipy.signal
import librosa
import soundfile as sf

GAP_START_S = 1.835
GAP_END_S = 2.185


def lpc_levinson(frame: np.ndarray, order: int = 24, reg: float = 1e-4):
    """Compute stable autocorrelation LPC coefficients, reflection coeffs, and residual RMS."""
    n = len(frame)
    if n <= order:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a, np.zeros(order, dtype=np.float64), 0.0

    win = np.hanning(n)
    w = frame * win
    r = np.correlate(w, w, mode="full")[n - 1 : n + order]
    if r[0] <= 1e-12:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        return a, np.zeros(order, dtype=np.float64), 0.0

    r[0] *= 1.0 + reg
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    k = np.zeros(order, dtype=np.float64)
    e = float(r[0])

    for m in range(1, order + 1):
        acc = r[m] + (np.dot(a[1:m], r[m - 1 : 0 : -1]) if m > 1 else 0.0)
        km = float(np.clip(-acc / max(e, 1e-15), -0.999, 0.999))
        k[m - 1] = km
        a_new = a.copy()
        for j in range(1, m):
            a_new[j] = a[j] + km * a[m - j]
        a_new[m] = km
        a = a_new
        e *= 1.0 - km * km
        if e <= 1e-15:
            break

    win_energy = max(float(np.sum(win * win)), 1e-12)
    rms_res = float(np.sqrt(max(e, 0.0) / win_energy))
    return a, k, rms_res


def k_to_lpc(k: np.ndarray) -> np.ndarray:
    """Convert reflection coefficients (|k| < 1) back to guaranteed-stable LPC coefficients."""
    order = len(k)
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    for m in range(1, order + 1):
        km = float(np.clip(k[m - 1], -0.999, 0.999))
        a_new = a.copy()
        for j in range(1, m):
            a_new[j] = a[j] + km * a[m - j]
        a_new[m] = km
        a = a_new
    return a


def estimate_f0_and_rms(seg: np.ndarray, sr: int, from_end: bool) -> tuple[float, float]:
    """Estimate voiced F0 and typical voiced RMS near the boundary of a speech segment."""
    if len(seg) < 1024:
        return 115.0, max(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.05, 0.02)

    win_seg = seg[-int(min(len(seg), 1.0 * sr)) :] if from_end else seg[: int(min(len(seg), 1.0 * sr))]
    frame_len = 1024
    hop_len = 256

    f0 = librosa.yin(
        win_seg.astype(np.float32),
        fmin=65.0,
        fmax=260.0,
        sr=sr,
        frame_length=frame_len,
        hop_length=hop_len,
    )
    rms = librosa.feature.rms(y=win_seg, frame_length=frame_len, hop_length=hop_len)[0]
    zcr = librosa.feature.zero_crossing_rate(y=win_seg, frame_length=frame_len, hop_length=hop_len)[0]

    n_frames = min(len(f0), len(rms), len(zcr))
    f0, rms, zcr = f0[:n_frames], rms[:n_frames], zcr[:n_frames]

    active = rms[rms > 1e-4]
    rms_thresh = 0.2 * float(np.median(active)) if len(active) else 1e-3
    voiced = (rms > rms_thresh) & (zcr < 0.20) & (f0 > 70.0) & (f0 < 245.0)

    voiced_rms = float(np.median(rms[voiced])) if np.any(voiced) else float(np.median(active)) if len(active) else 0.05
    if not np.any(voiced):
        return 115.0, max(voiced_rms, 0.02)

    voiced_f0 = f0[voiced]
    edge_f0 = voiced_f0[-6:] if from_end else voiced_f0[:6]
    return float(np.median(edge_f0)), max(voiced_rms, 0.02)


def extract_vowel_and_nasal_lars(left: np.ndarray, sr: int, order: int, fallback_k: np.ndarray):
    """Derive speaker-specific vowel and nasalized LAR prototypes from voiced frames in left context."""
    ctx = left[-int(min(len(left), 1.0 * sr)) :]
    frame_len = int(round(0.035 * sr))
    hop_len = int(round(0.010 * sr))

    vowel_lars = []
    vowel_frames = []
    if len(ctx) >= frame_len:
        frames = [ctx[i : i + frame_len] for i in range(0, len(ctx) - frame_len + 1, hop_len)]
        rms_vals = np.array([np.sqrt(np.mean(fr ** 2)) for fr in frames])
        zcr_vals = np.array([np.mean(np.abs(np.diff(np.signbit(fr)))) for fr in frames])
        thresh = 0.5 * float(np.max(rms_vals)) if len(rms_vals) else 0.0
        for fr, rv, zv in zip(frames, rms_vals, zcr_vals):
            if rv >= thresh and zv < 0.14:
                _, k, _ = lpc_levinson(fr, order=order)
                vowel_lars.append(np.arctanh(np.clip(k, -0.995, 0.995)))
                vowel_frames.append(fr)

    if vowel_lars:
        lar_vowel = np.mean(vowel_lars, axis=0)
        rep_vowel = vowel_frames[-1]
    else:
        lar_vowel = np.arctanh(np.clip(fallback_k, -0.995, 0.995))
        rep_vowel = ctx[-frame_len:] if len(ctx) >= frame_len else ctx

    sos_lp = scipy.signal.butter(2, min(1350.0 / (0.5 * sr), 0.9), btype="low", output="sos")
    if len(rep_vowel) > 12:
        nasal_frame = 0.78 * scipy.signal.sosfiltfilt(sos_lp, rep_vowel) + 0.22 * rep_vowel
        _, k_nasal, _ = lpc_levinson(nasal_frame, order=order)
        lar_nasal = np.arctanh(np.clip(k_nasal, -0.995, 0.995))
    else:
        lar_nasal = lar_vowel.copy()

    return lar_vowel, lar_nasal


def rosenberg_pulse_excitation(
    length: int,
    sr: int,
    f0_curve: np.ndarray,
    init_phase: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a differentiated Rosenberg glottal pulse train with subtle natural jitter."""
    phase = float(init_phase) % 1.0
    tp = 0.40
    tn = 0.16
    flow = np.zeros(length, dtype=np.float64)
    jitter = 1.0

    for n in range(length):
        if phase < tp:
            flow[n] = 0.5 * (1.0 - np.cos(np.pi * phase / tp))
        elif phase < tp + tn:
            flow[n] = np.cos(np.pi * (phase - tp) / (2.0 * tn))
        else:
            flow[n] = 0.0

        next_phase = phase + (f0_curve[n] * jitter) / sr
        if next_phase >= 1.0:
            next_phase -= np.floor(next_phase)
            jitter = float(np.clip(1.0 + rng.normal(0.0, 0.004), 0.985, 1.015))
        phase = next_phase

    dg = np.diff(flow, prepend=flow[0])
    # Mild spectral tilt adjustment to match lip radiation + glottal source balance
    dg = scipy.signal.lfilter([1.0, -0.35], [1.0], dg)
    rms = float(np.sqrt(np.mean(dg ** 2)))
    if rms > 1e-12:
        dg /= rms
    return dg


def filter_gain_from_lpc(a: np.ndarray) -> float:
    """Compute RMS gain of all-pole filter 1/A(z) to unit-variance excitation."""
    imp = np.zeros(256, dtype=np.float64)
    imp[0] = 1.0
    h = scipy.signal.lfilter([1.0], a, imp)
    return max(float(np.sqrt(np.sum(h ** 2))), 1e-6)


def run_time_varying_ar(
    init_hist: np.ndarray,
    exc: np.ndarray,
    lpc_frames: np.ndarray,
    hop: int,
    env: np.ndarray,
) -> np.ndarray:
    """Run causal AR synthesis initialized directly from boundary samples."""
    length = len(exc)
    order = len(init_hist)
    hist = init_hist.copy()
    out = np.zeros(length, dtype=np.float64)
    gains = np.array([filter_gain_from_lpc(a) for a in lpc_frames], dtype=np.float64)

    for n in range(length):
        f_idx = min(n // hop, len(lpc_frames) - 1)
        a = lpc_frames[f_idx]
        pred = -float(np.dot(a[1:], hist))
        scale = env[n] / gains[f_idx]
        val = pred + scale * exc[n]
        out[n] = val
        hist[1:] = hist[:-1]
        hist[0] = val

    return out


def refine_gap_bounds(raw_pcm: np.ndarray, sr: int, nom_start: int, nom_end: int) -> tuple[int, int]:
    """Snap nominal timestamps to exact zeroed gap edges within +-2 ms if present."""
    tol = int(round(0.002 * sr))
    start_idx = nom_start
    end_idx = nom_end

    # Walk slightly outward if adjacent samples are consecutive exact zeros
    while start_idx > 2 and start_idx > nom_start - tol and raw_pcm[start_idx - 1] == 0 and raw_pcm[start_idx - 2] == 0:
        start_idx -= 1
    while start_idx < end_idx - 1 and start_idx < nom_start + tol and raw_pcm[start_idx] != 0:
        start_idx += 1

    while end_idx < len(raw_pcm) - 2 and end_idx < nom_end + tol and raw_pcm[end_idx] == 0 and raw_pcm[end_idx + 1] == 0:
        end_idx += 1
    while end_idx > start_idx + 1 and end_idx > nom_end - tol and raw_pcm[end_idx - 1] != 0:
        end_idx -= 1

    return start_idx, end_idx


def reconstruct_gap(y: np.ndarray, sr: int, start_idx: int, end_idx: int) -> np.ndarray:
    """Reconstruct speech inside [start_idx, end_idx] with seamless AR boundary continuity."""
    gap_len = end_idx - start_idx
    if gap_len <= 0:
        return np.zeros(0, dtype=np.float64)

    order = max(12, min(32, int(round(sr / 1000.0)) + 2))
    left = y[:start_idx]
    right = y[end_idx:]

    f0_left, rms_left_voiced = estimate_f0_and_rms(left, sr, from_end=True)
    f0_right, rms_right_voiced = estimate_f0_and_rms(right, sr, from_end=False)
    rms_voiced = 0.5 * (rms_left_voiced + rms_right_voiced)

    ctx_len = int(round(0.035 * sr))
    left_ctx = left[-ctx_len:] if len(left) >= ctx_len else left
    right_ctx = right[:ctx_len] if len(right) >= ctx_len else right

    a_left, k_left, _ = lpc_levinson(left_ctx, order=order)
    a_right, k_right, _ = lpc_levinson(right_ctx, order=order)
    lar_left = np.arctanh(np.clip(k_left, -0.995, 0.995))
    lar_right = np.arctanh(np.clip(k_right, -0.995, 0.995))
    lar_vowel, lar_nasal = extract_vowel_and_nasal_lars(left, sr, order, k_left)

    rms_left_edge = max(float(np.sqrt(np.mean(left_ctx ** 2))) if len(left_ctx) else rms_voiced, 1e-4)
    rms_right_edge = max(float(np.sqrt(np.mean(right_ctx ** 2))) if len(right_ctx) else rms_voiced, 1e-4)
    zcr_right = float(np.mean(np.abs(np.diff(np.signbit(right_ctx))))) if len(right_ctx) > 1 else 0.0
    is_right_fricative = zcr_right > 0.22

    t_norm = np.linspace(0.0, 1.0, gap_len, dtype=np.float64)

    # Smooth F0 contour across the gap with gentle prosodic modulation
    f0_base = f0_left + (f0_right - f0_left) * 0.5 * (1.0 - np.cos(np.pi * t_norm))
    f0_curve = f0_base * (1.0 - 0.03 * np.sin(2.0 * np.pi * t_norm))

    # Smooth target RMS envelope: end of "curiosity" -> syllable boundary -> "in-" -> "-side"
    env_keys_t = np.array([0.0, 0.18, 0.44, 0.74, 1.0], dtype=np.float64)
    env_keys_v = np.array(
        [rms_left_edge, 0.52 * rms_voiced, 0.85 * rms_voiced, 0.55 * rms_voiced, rms_right_edge],
        dtype=np.float64,
    )
    env = np.clip(scipy.interpolate.PchipInterpolator(env_keys_t, env_keys_v)(t_norm), 1e-4, 0.95)

    # Voicing mix across the gap (transitions to frication if right edge starts on /s/)
    if is_right_fricative:
        v_frac = np.where(
            t_norm < 0.70,
            1.0,
            np.where(t_norm < 0.94, 0.5 * (1.0 + np.cos(np.pi * (t_norm - 0.70) / 0.24)), 0.0),
        )
        v_frac = 0.05 + 0.95 * v_frac
    else:
        v_frac = np.ones_like(t_norm) * 0.92

    # Interpolate LAR spectral envelopes at 32-sample hops
    hop = 32
    n_frames = (gap_len + hop - 1) // hop
    t_frames = np.minimum((np.arange(n_frames) * hop) / max(gap_len - 1, 1), 1.0)
    lar_keys_t = np.array([0.0, 0.18, 0.44, 0.74, 1.0], dtype=np.float64)
    lar_keys_v = np.vstack([lar_left, 0.5 * (lar_left + lar_vowel), lar_vowel, lar_nasal, lar_right])
    lar_interp = scipy.interpolate.interp1d(lar_keys_t, lar_keys_v, axis=0, kind="linear")(t_frames)
    lpc_frames = np.array([k_to_lpc(np.tanh(lar)) for lar in lar_interp], dtype=np.float64)

    # Phase-lock initial glottal pulse to last excitation peak in left context
    res_left = scipy.signal.lfilter(a_left, [1.0], left_ctx)
    t0_left = max(int(round(sr / max(f0_left, 65.0))), 20)
    tail_res = np.abs(res_left[-min(len(res_left), t0_left) :])
    samples_since_peak = (len(tail_res) - 1) - int(np.argmax(tail_res)) if len(tail_res) else 0
    init_phase = (samples_since_peak / float(t0_left)) % 1.0

    rng = np.random.default_rng(42)
    dg = rosenberg_pulse_excitation(gap_len, sr, f0_curve, init_phase, rng)
    noise = rng.normal(0.0, 1.0, size=gap_len)

    exc = v_frac * dg + np.sqrt(np.maximum(1.0 - 0.75 * (v_frac ** 2), 0.08)) * noise

    # Ramp excitation up smoothly over first 3 ms so n=0 matches pure AR continuation of left
    ramp_in = min(int(round(0.003 * sr)), gap_len)
    if ramp_in > 1:
        exc[:ramp_in] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_in) / (ramp_in - 1)))

    init_hist_fwd = left[-order:][::-1] if len(left) >= order else np.pad(left[::-1], (0, order - len(left)))
    y_fwd = run_time_varying_ar(init_hist_fwd, exc, lpc_frames, hop, env)

    # Gently regulate mid-gap RMS envelope after initial 10 ms warm-up
    smooth_sigma = max(0.015 * sr, 1.0)
    inst_rms = np.sqrt(scipy.ndimage.gaussian_filter1d(y_fwd ** 2, sigma=smooth_sigma) + 1e-12)
    gain_corr = np.clip(env / np.maximum(inst_rms, 1e-5), 0.4, 2.2)
    warm = min(int(round(0.015 * sr)), gap_len)
    blend = np.ones(gap_len, dtype=np.float64)
    if warm > 1:
        blend[:warm] = 0.5 * (1.0 - np.cos(np.pi * np.arange(warm) / (warm - 1)))
    y_fwd *= 1.0 + blend * (gain_corr - 1.0)

    # Backward AR synthesis anchored directly to right[:order] for click-free exit transition
    bwd_len = min(gap_len, int(round(0.055 * sr)))
    fade_len = min(bwd_len, int(round((0.035 if is_right_fricative else 0.015) * sr)))
    if len(right) >= order and fade_len > 4:
        bwd_n_frames = (bwd_len + hop - 1) // hop
        bwd_lpc = np.repeat(a_right[None, :], bwd_n_frames, axis=0)
        bwd_env = env[-bwd_len:][::-1]

        if is_right_fricative:
            exc_bwd = rng.normal(0.0, 1.0, size=bwd_len)
        else:
            res_right = scipy.signal.lfilter(a_right, [1.0], right_ctx[::-1])
            t0_right = max(int(round(sr / max(f0_right, 65.0))), 20)
            head_res = np.abs(res_right[-min(len(res_right), t0_right) :])
            dist_peak = (len(head_res) - 1) - int(np.argmax(head_res)) if len(head_res) else 0
            dg_bwd = rosenberg_pulse_excitation(bwd_len, sr, f0_curve[-bwd_len:][::-1], (dist_peak / float(t0_right)) % 1.0, rng)
            exc_bwd = 0.85 * dg_bwd + 0.45 * rng.normal(0.0, 1.0, size=bwd_len)

        ramp_bwd = min(int(round(0.003 * sr)), bwd_len)
        if ramp_bwd > 1:
            exc_bwd[:ramp_bwd] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_bwd) / (ramp_bwd - 1)))

        init_hist_bwd = right[:order].copy()
        y_bwd = run_time_varying_ar(init_hist_bwd, exc_bwd, bwd_lpc, hop, bwd_env)[::-1]

        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len) / max(fade_len - 1, 1)))
        y_fwd[-fade_len:] = (1.0 - w) * y_fwd[-fade_len:] + w * y_bwd[-fade_len:]

    return np.clip(y_fwd, -0.999, 0.999)


def main():
    if len(sys.argv) != 3:
        print("Usage: python script.py <in_wav> <out_wav>", file=sys.stderr)
        sys.exit(1)

    in_wav, out_wav = sys.argv[1], sys.argv[2]
    raw_pcm, sr = sf.read(in_wav, dtype="int16", always_2d=False)

    nom_start = max(0, min(len(raw_pcm), int(round(GAP_START_S * sr))))
    nom_end = max(nom_start, min(len(raw_pcm), int(round(GAP_END_S * sr))))

    out_pcm = raw_pcm.copy()
    if raw_pcm.ndim == 1:
        start_idx, end_idx = refine_gap_bounds(raw_pcm, sr, nom_start, nom_end)
        y = raw_pcm.astype(np.float64) / 32768.0
        reconstructed = reconstruct_gap(y, sr, start_idx, end_idx)
        out_pcm[start_idx:end_idx] = np.clip(np.round(reconstructed * 32768.0), -32768, 32767).astype(np.int16)
    else:
        for ch in range(raw_pcm.shape[1]):
            ch_pcm = raw_pcm[:, ch]
            start_idx, end_idx = refine_gap_bounds(ch_pcm, sr, nom_start, nom_end)
            y = ch_pcm.astype(np.float64) / 32768.0
            reconstructed = reconstruct_gap(y, sr, start_idx, end_idx)
            out_pcm[start_idx:end_idx, ch] = np.clip(np.round(reconstructed * 32768.0), -32768, 32767).astype(np.int16)

    sf.write(out_wav, out_pcm, sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
